"""Indexing pipeline — processes a folder of photos and populates the database.

M1: EXIF extraction, CLIP embeddings, dominant colors.
M2: Face detection and encoding.
M3: LLaVA scene descriptions via Ollama.
M8: Aesthetic quality scoring.
"""

import hashlib
import os
import sqlite3
import time
from pathlib import Path

from .colors import colors_to_json, extract_dominant_colors
from .clip_embed import embed_image, embed_images_batch, embed_images_stream, unload_model as unload_clip
from .db import MAX_PROCESS_ATTEMPTS, PhotoDB
from .exif import extract_exif, find_raw_pair

# File extensions we index. HEIC is iPhone/iPad's default container
# since iOS 11 — pillow-heif (registered in photosearch/__init__.py)
# makes PIL open them transparently, so every downstream pass (EXIF,
# CLIP, faces, thumbs) works without branching on format.
JPEG_EXTENSIONS = {".jpg", ".jpeg"}
HEIC_EXTENSIONS = {".heic", ".heif"}
# Screenshots, exports and edits. Every pixel reader converts to RGB, so an
# alpha channel or a palette never reaches a model or a JPEG encoder.
PNG_EXTENSIONS = {".png"}
RAW_EXTENSIONS = {".arw"}
SUPPORTED_EXTENSIONS = JPEG_EXTENSIONS | HEIC_EXTENSIONS | PNG_EXTENSIONS | RAW_EXTENSIONS

_STILL_MIME = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
               ".heic": "image/heic", ".heif": "image/heif"}


def still_mime_type(path: str) -> str:
    """Content type of a still original, by extension (JPEG when unknown)."""
    return _STILL_MIME.get(Path(path).suffix.lower(), "image/jpeg")


def file_hash(filepath: str, chunk_size: int = 8192) -> str:
    """Compute a fast SHA-256 hash of a file for deduplication."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _image_header_ok(head: bytes) -> bool:
    """True if ``head`` (first ~12 bytes) is the magic of a decodable still image.

    Positive allowlist of standard image signatures — anything not matching is
    rejected. The format we actually need to reject is a ZIP archive (``PK``
    magic): iOS Live Photo / motion bundles get saved with a ``.JPG`` extension
    but contain a zipped ``.mov``, which no decoder can open.
    """
    if len(head) < 3:
        return False
    if head[:3] == b"\xff\xd8\xff":                       # JPEG
        return True
    if head[:8] == b"\x89PNG\r\n\x1a\n":                  # PNG
        return True
    if head[:6] in (b"GIF87a", b"GIF89a"):               # GIF
        return True
    if head[:4] in (b"II*\x00", b"MM\x00*"):             # TIFF (and many RAWs)
        return True
    if head[:2] == b"BM":                                # BMP
        return True
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":    # WebP
        return True
    if head[4:8] == b"ftyp":                              # HEIF/HEIC/AVIF (ISO-BMFF)
        return True
    return False


def is_real_image(filepath: str) -> bool:
    """True if the file's *content* is a decodable still image.

    Guards against files whose extension lies about their content — most
    importantly ZIP-wrapped iOS Live Photo bundles saved as ``IMG_xxxx(1).JPG``
    (PK magic, a ``.mov`` inside) that PIL can't open. Such files must never get
    a ``photos`` row: they can't be CLIP-embedded, and even with the clip
    attempts cap every such row costs the fleet MAX_PROCESS_ATTEMPTS failed
    claims and leaves its batch reading ``blocked``.
    """
    try:
        with open(filepath, "rb") as f:
            head = f.read(12)
    except OSError:
        return False
    return _image_header_ok(head)


# ── faces attempts ledger for the in-process writers ─────────────────────
# Same contract as worker_api.submit_results so the fleet and `index --faces`
# agree: a clean run that found nobody is FINAL (marked straight to the
# attempts cap — there is no output row to prove it, and re-detecting the same
# empty frame twice more is pure waste); a detection error spends ONE attempt,
# so a transient failure is retried but a poison file is eventually retired.

def _faces_exhausted(db, photo_ids) -> set:
    """Photo ids whose faces attempts are exhausted (includes no-face photos)."""
    ids = list(photo_ids)
    out: set = set()
    for i in range(0, len(ids), 20000):
        chunk = ids[i:i + 20000]
        placeholders = ",".join("?" * len(chunk))
        out.update(r[0] for r in db.conn.execute(
            f"SELECT photo_id FROM worker_processed WHERE pass_type = 'faces' "
            f"AND attempts >= {MAX_PROCESS_ATTEMPTS} AND photo_id IN ({placeholders})",
            chunk,
        ).fetchall())
    return out


def _clear_faces_ledger(db, photo_ids) -> None:
    """--force-faces re-detects, so it must also forget the attempts."""
    ids = list(photo_ids)
    for i in range(0, len(ids), 20000):
        chunk = ids[i:i + 20000]
        placeholders = ",".join("?" * len(chunk))
        db.conn.execute(
            f"DELETE FROM worker_processed WHERE pass_type = 'faces' "
            f"AND photo_id IN ({placeholders})", chunk)


def _mark_faces_outcomes(db, no_face_ids, failed_ids) -> None:
    """Record the run's outcomes AFTER end_batch (mark_processed commits)."""
    try:
        if no_face_ids:
            db.mark_processed(no_face_ids, "faces", terminal=True)
        if failed_ids:
            db.mark_processed(failed_ids, "faces")
    except sqlite3.Error as e:
        # Bookkeeping only — the faces themselves already landed. A missed
        # mark just means the photo is looked at again next run.
        print(f"  Warning: could not record faces attempts: {e}")


# Subfolder names that are excluded from indexing.
# Built-in set covers project-internal folders. Deployment-specific
# folders (e.g. organizational duplicate trees) come from the
# PHOTOSEARCH_EXCLUDED_DIRS env var, colon-separated to allow names
# with spaces — set it in docker-compose.<env>.yml, not here.
_BUILTIN_EXCLUDED_DIRS = {"results", "references", ".references", "thumbnails", "_incoming"}
_user_excluded = os.environ.get("PHOTOSEARCH_EXCLUDED_DIRS", "")
EXCLUDED_DIRS = _BUILTIN_EXCLUDED_DIRS | {
    d.strip() for d in _user_excluded.split(":") if d.strip()
}


# NAS trash / snapshot / metadata directories (UGOS / Synology / QNAP). Never
# library content: `#recycle` holds deleted files, `@eaDir` and `.@__thumb`
# hold generated thumbnails.
_NAS_SYSTEM_DIRS = {"@eaDir", ".@__thumb", "#recycle", "#snapshot"}


def is_excluded_dir(name: str) -> bool:
    """Should a library walk skip a directory with this name? Shared by the
    image walk (find_photos) and the video registry walk."""
    return (name in EXCLUDED_DIRS or name in _NAS_SYSTEM_DIRS
            or name.startswith("#"))


import re as _re
_NUMBERED_COPY_RE = _re.compile(r'^(.+?)_\d+(\.[^.]+)$', _re.IGNORECASE)


def find_photos(directory: str) -> list[str]:
    """Recursively find all supported image files in a directory.

    Returns JPEG + HEIC files. ARW files are associated as raw pairs,
    not indexed separately. Skips folders named 'results', 'references',
    or 'thumbnails'.

    Two classes of files are always excluded:
      - macOS AppleDouble sidecars (filenames starting with '._')
        These are metadata blobs created by macOS on non-HFS volumes; they
        are not photos and share a hash, which pollutes duplicate detection.
      - Numbered copies (*_1.JPG, *_2.JPG, …) when the un-suffixed original
        exists in the same directory. These are byte-for-byte duplicates
        produced by some backup/copy tools and waste CLIP + face time.
    """
    photos = []
    # Directly-indexable formats — JPEG from cameras, HEIC from iPhones, PNG
    # from screenshots/exports. (ARW / other RAW formats are excluded from
    # direct indexing; they pair with a JPEG sibling the indexer picks up.)
    _DIRECT_INDEX_EXTS = JPEG_EXTENSIONS | HEIC_EXTENSIONS | PNG_EXTENSIONS

    for root, dirs, files in os.walk(directory):
        # Skip excluded subdirectories in-place so os.walk doesn't descend into them
        dirs[:] = [d for d in dirs if not is_excluded_dir(d)]

        # Build a lowercase set of all filenames in this dir for fast lookup
        file_set_lower = {f.lower() for f in files}

        for fname in sorted(files):
            # 1. Skip macOS AppleDouble metadata sidecars
            if fname.startswith("._"):
                continue

            ext = Path(fname).suffix.lower()
            if ext not in _DIRECT_INDEX_EXTS:
                continue

            # 2. Skip numbered copies (_1, _2, …) when the original exists here
            m = _NUMBERED_COPY_RE.match(fname)
            if m:
                original = f"{m.group(1)}{m.group(2)}"
                if original.lower() in file_set_lower:
                    continue  # original is present — this is a redundant copy

            photos.append(os.path.join(root, fname))
    return photos


def _merge_visual_tags(db, photo_id: int, perceived) -> list:
    """Derived-capture-fact merge for the in-process category-visual writers.

    Mirrors ``worker_api._merge_visual_tags`` — same shared rule, applied where
    the write happens. The VLM never decides `long-exposure` / `low-light` /
    `panoramic` / `sharp` / `blurry`; EXIF does. See
    ``photosearch/visual_tags_derive.py``.
    """
    from .visual_tags_derive import DERIVE_COLUMNS, merge_tags, merge_vlm_answer

    try:
        row = db.conn.execute(
            f"SELECT {', '.join(DERIVE_COLUMNS)}, visual_tags "
            f"FROM photos WHERE id=?",
            (photo_id,),
        ).fetchone()
    except sqlite3.Error:
        row = None
    if row is None:
        return merge_tags(perceived, [])
    # `existing` carries a stored `sharp`/`blurry` across a re-tag — frozen
    # terms are never re-decided here, only preserved.
    return merge_vlm_answer(perceived, row, existing=row["visual_tags"])


def _perceived_only(tags) -> list:
    """The half of a merged array the VLM produced — what `generations` logs."""
    from .visual_tags_derive import PERCEIVED_VOCABULARY

    perceived = set(PERCEIVED_VOCABULARY)
    return [t for t in (tags or []) if t in perceived]


def _write_geocode_results(db, ungeo) -> int:
    """Reverse-geocode the given rows and write place_name. Returns count filled.

    Tolerant of 'database is locked': a busy NAS — a heavy maintenance-sweep
    stage (match_faces / full-library stacking) plus the worker fleet writing
    submit results — can hold SQLite's single write lock past the 60s
    busy_timeout. Rather than abort the whole index over transient contention,
    DEFER: the GPS coordinates are already stored, so place_name simply stays
    NULL and the next index / maintenance geocode pass fills it in. Aborting here
    used to drop an entire folder's place names silently (observed 2026-07-17).
    """
    if not ungeo:
        return 0
    from .geocode import reverse_geocode_batch
    print(f"\nReverse geocoding {len(ungeo)} photo(s) with GPS data...")
    coords = [(row["gps_lat"], row["gps_lon"]) for row in ungeo]
    places = reverse_geocode_batch(coords)
    try:
        db.begin_batch(batch_size=200)
        geo_count = 0
        for row, place in zip(ungeo, places):
            if place:
                db.update_photo(row["id"], place_name=place)
                geo_count += 1
        db.end_batch()
        print(f"  Geocoded {geo_count}/{len(ungeo)} photos.")
        return geo_count
    except sqlite3.OperationalError as e:
        db.abort_batch()
        print(f"  Geocoding deferred — the database was busy ({e}). Place names "
              f"will fill on the next index / maintenance geocode pass.")
        return 0


def _index_collection(
    collection_id: int,
    db_path: str = "photo_index.db",
    batch_size: int = 8,
    enable_clip: bool = True,
    enable_colors: bool = True,
    enable_geocode: bool = True,
    enable_faces: bool = False,
    force_faces: bool = False,
    force_clip: bool = False,
    enable_describe: bool = False,
    force_describe: bool = False,
    describe_model: str = "llama3.2-vision",
    enable_quality: bool = False,
    force_quality: bool = False,
    enable_category_content: bool = False,
    force_category_content: bool = False,
    enable_category_visual: bool = False,
    force_category_visual: bool = False,
    enable_keywords: bool = False,
    force_keywords: bool = False,
    category_content_model: str = "llama3.2:3b",
    category_visual_model: str = "llava",
    keywords_model: str = "llama3.2:3b",
    enable_stacking: bool = True,
    expand_stacks: bool = False,
):
    """Re-index photos that belong to a specific collection.

    Photos are already in the database; this runs the selected processing
    passes (CLIP, faces, quality, describe, etc.) over them.

    Args:
        expand_stacks: If True, also include other photos that share a
            stack with any collection photo (e.g. 170 collection photos
            might expand to 306 when burst members are included).
    """
    errors: list[str] = []

    def _eta(t0: float, done: int, total: int) -> str:
        if done == 0:
            return ""
        elapsed = time.time() - t0
        rate = done / elapsed
        remaining = (total - done) / rate if rate > 0 else 0
        if remaining < 60:
            return f" ~{remaining:.0f}s left"
        elif remaining < 3600:
            return f" ~{remaining / 60:.0f}m left"
        else:
            return f" ~{remaining / 3600:.1f}h left"

    with PhotoDB(db_path) as db:
        def _report_error(step: str, path: str, exc: Exception):
            msg = f"[{step}] {os.path.basename(path)}: {exc}"
            errors.append(msg)
            print(f" ERROR: {exc}")
            try:
                db.log_error(step, os.path.basename(path), str(exc))
            except Exception:
                pass

        coll = db.get_collection(collection_id)
        if not coll:
            print(f"Collection {collection_id} not found.")
            return

        photo_pairs = db.get_collection_photo_pairs(collection_id)
        # Stills only (schema v35): every pass below decodes image pixels. The
        # partial idx_photos_media_video makes this a tiny index read.
        video_ids = {r[0] for r in db.conn.execute(
            "SELECT id FROM photos WHERE media_type IS NOT NULL")}
        if video_ids:
            photo_pairs = [pp for pp in photo_pairs if pp[0] not in video_ids]
        if not photo_pairs:
            print(f"Collection '{coll['name']}' (id={collection_id}) has no photos.")
            return

        base_count = len(photo_pairs)
        if expand_stacks:
            base_ids = [pid for pid, _ in photo_pairs]
            expanded_ids = set(db.expand_to_stacks(base_ids))
            # Add any newly-included photos not already in the pairs list
            existing_ids = {pid for pid, _ in photo_pairs}
            extra_ids = expanded_ids - existing_ids
            if extra_ids:
                placeholders = ",".join("?" * len(extra_ids))
                rows = db.conn.execute(
                    f"SELECT id, filepath FROM photos WHERE id IN ({placeholders})",
                    list(extra_ids),
                ).fetchall()
                for row in rows:
                    photo_pairs.append((row["id"], db.resolve_filepath(row["filepath"])))

        if expand_stacks and len(photo_pairs) > base_count:
            print(f"Re-indexing collection '{coll['name']}' ({base_count} photos, "
                  f"expanded to {len(photo_pairs)} with stacks)")
        else:
            print(f"Re-indexing collection '{coll['name']}' ({len(photo_pairs)} photos)")

        # ── Reverse geocoding ──────────────────────────────────────
        photo_id_set = {pid for pid, _ in photo_pairs}
        if enable_geocode and photo_id_set:
            placeholders = ",".join("?" * len(photo_id_set))
            ungeo = db.conn.execute(
                f"SELECT id, gps_lat, gps_lon FROM photos "
                f"WHERE id IN ({placeholders}) "
                f"AND gps_lat IS NOT NULL AND gps_lon IS NOT NULL AND place_name IS NULL",
                list(photo_id_set),
            ).fetchall()
            _write_geocode_results(db, ungeo)

        # ── CLIP embeddings ────────────────────────────────────────
        if enable_clip:
            if force_clip:
                clip_ids = [pid for pid, _ in photo_pairs]
                print(f"\nClearing CLIP embeddings for {len(clip_ids)} photos (--force-clip)...")
                if clip_ids:
                    placeholders = ",".join("?" * len(clip_ids))
                    db.conn.execute(
                        f"DELETE FROM clip_embeddings WHERE photo_id IN ({placeholders})",
                        clip_ids,
                    )
                    db.conn.commit()
                    db.log_activity("clip", "clear", len(clip_ids))
                clip_candidates = list(photo_pairs)
            else:
                # Only photos missing embeddings
                ids = [pid for pid, _ in photo_pairs]
                photos_with_clip = set()
                for i in range(0, len(ids), 500):
                    chunk = ids[i:i + 500]
                    placeholders = ",".join("?" * len(chunk))
                    rows = db.conn.execute(
                        f"SELECT photo_id FROM clip_embeddings WHERE photo_id IN ({placeholders})",
                        chunk,
                    ).fetchall()
                    photos_with_clip.update(row[0] for row in rows)
                clip_candidates = [(pid, path) for pid, path in photo_pairs if pid not in photos_with_clip]

            if clip_candidates:
                print(f"\nGenerating CLIP embeddings for {len(clip_candidates)} photo(s) (batch_size={batch_size})...")
                t0 = time.time()
                paths = [p for _, p in clip_candidates]
                embedded_count = 0
                db.begin_batch(batch_size=100)
                for idx, emb in embed_images_stream(paths, batch_size=batch_size):
                    photo_id, path = clip_candidates[idx]
                    try:
                        db.add_clip_embedding(photo_id, emb)
                        embedded_count += 1
                    except Exception as e:
                        _report_error("clip_store", path, e)
                db.end_batch()
                elapsed = time.time() - t0
                print(f"  Embedded {embedded_count}/{len(clip_candidates)} photos in {elapsed:.1f}s")
                db.log_activity("clip", "index", embedded_count)
                unload_clip()
                print("  CLIP model unloaded to free memory.")
            else:
                print("\nAll collection photos already have CLIP embeddings.")

        # ── Dominant colors ────────────────────────────────────────
        if enable_colors:
            ids = [pid for pid, _ in photo_pairs]
            placeholders = ",".join("?" * len(ids))
            already = set(
                r[0] for r in db.conn.execute(
                    f"SELECT id FROM photos WHERE id IN ({placeholders}) AND dominant_colors IS NOT NULL",
                    ids,
                ).fetchall()
            )
            color_candidates = [(pid, path) for pid, path in photo_pairs if pid not in already]
            if color_candidates:
                print(f"\nExtracting dominant colors for {len(color_candidates)} photo(s)...")
                t0 = time.time()
                db.begin_batch(batch_size=100)
                color_count = 0
                for i, (photo_id, path) in enumerate(color_candidates, 1):
                    try:
                        colors = extract_dominant_colors(path)
                        if colors:
                            db.update_photo(photo_id, dominant_colors=colors_to_json(colors))
                            color_count += 1
                    except Exception as e:
                        _report_error("colors", path, e)
                    if i % 500 == 0:
                        print(f"  [{i}/{len(color_candidates)}] colors extracted...{_eta(t0, i, len(color_candidates))}")
                db.end_batch()
                elapsed = time.time() - t0
                print(f"  Extracted colors for {color_count}/{len(color_candidates)} photos in {elapsed:.1f}s")

        # ── Face detection ─────────────────────────────────────────
        if enable_faces:
            from .faces import detect_faces, check_available
            try:
                check_available()
            except RuntimeError as e:
                print(f"\nSkipping face detection: {e}")
            else:
                photo_id_set = {pid for pid, _ in photo_pairs}
                if force_faces:
                    print("\nClearing existing face data for collection photos...")
                    cleared_faces = 0
                    for pid in photo_id_set:
                        cur = db.conn.execute("DELETE FROM faces WHERE photo_id = ?", (pid,))
                        cleared_faces += cur.rowcount
                    _clear_faces_ledger(db, photo_id_set)
                    db.conn.commit()
                    db.log_activity("faces", "clear", cleared_faces)
                    face_candidates = list(photo_pairs)
                else:
                    # Only photos without face data
                    ids = list(photo_id_set)
                    placeholders = ",".join("?" * len(ids))
                    already_processed = set(
                        r[0] for r in db.conn.execute(
                            f"SELECT DISTINCT photo_id FROM faces WHERE photo_id IN ({placeholders})",
                            ids,
                        ).fetchall()
                    ) | _faces_exhausted(db, ids)
                    face_candidates = [(pid, path) for pid, path in photo_pairs if pid not in already_processed]

                total = len(face_candidates)
                if total:
                    print(f"\nDetecting faces in {total} photo(s)...")
                    t0 = time.time()
                    db.begin_batch(batch_size=50)
                    face_count = 0
                    no_face_ids, failed_ids = [], []
                    for idx, (photo_id, path) in enumerate(face_candidates, 1):
                        fname = os.path.basename(path)
                        print(f"  [{idx}/{total}] {fname} ...", end="", flush=True)
                        try:
                            t_photo = time.time()
                            faces = detect_faces(path, use_cnn=False)
                            elapsed_photo = time.time() - t_photo
                            if faces:
                                print(f" {len(faces)} face(s) ({elapsed_photo:.1f}s){_eta(t0, idx, total)}")
                            else:
                                print(f" no faces ({elapsed_photo:.1f}s)")
                                no_face_ids.append(photo_id)
                            for face in faces:
                                db.add_face(
                                    photo_id=photo_id,
                                    bbox=face["bbox"],
                                    encoding=face["encoding"],
                                    det_score=face.get("det_score"),
                                )
                                face_count += 1
                        except Exception as e:
                            failed_ids.append(photo_id)
                            _report_error("faces", path, e)
                    db.end_batch()
                    _mark_faces_outcomes(db, no_face_ids, failed_ids)
                    elapsed = time.time() - t0
                    print(f"  Found {face_count} face(s) across {total} photos in {elapsed:.1f}s")
                    db.log_activity("faces", "index", face_count)
                    if face_count:
                        print("  Run `photosearch recluster-faces` to group new faces.")
                else:
                    print("\nAll collection photos already have face data.")

        # ── LLaVA scene descriptions ───────────────────────────────
        if enable_describe:
            from .describe import describe_photo, check_available as desc_check
            try:
                desc_check(model=describe_model)
            except RuntimeError as e:
                print(f"\nSkipping descriptions: {e}")
            else:
                if force_describe:
                    desc_candidates = list(photo_pairs)
                    print(f"\nGenerating descriptions for {len(desc_candidates)} photo(s) (--force-describe)...")
                else:
                    ids = [pid for pid, _ in photo_pairs]
                    placeholders = ",".join("?" * len(ids))
                    already = set(
                        r[0] for r in db.conn.execute(
                            f"SELECT id FROM photos WHERE id IN ({placeholders}) AND description IS NOT NULL",
                            ids,
                        ).fetchall()
                    )
                    desc_candidates = [(pid, path) for pid, path in photo_pairs if pid not in already]
                    if desc_candidates:
                        print(f"\nGenerating descriptions for {len(desc_candidates)} undescribed photo(s)...")
                    else:
                        print("\nAll collection photos already have descriptions.")

                if desc_candidates:
                    t0 = time.time()
                    desc_count = 0
                    total = len(desc_candidates)
                    for idx, (photo_id, path) in enumerate(desc_candidates, 1):
                        fname = os.path.basename(path)
                        print(f"  [{idx}/{total}] {fname} ...", end="", flush=True)
                        try:
                            t_photo = time.time()
                            desc = describe_photo(path, model=describe_model)
                            elapsed_photo = time.time() - t_photo
                            if desc:
                                db.update_photo(photo_id, description=desc)
                                db.conn.commit()
                                preview = desc[:80].replace("\n", " ")
                                print(f" ({elapsed_photo:.1f}s) {preview}...{_eta(t0, idx, total)}")
                                desc_count += 1
                            else:
                                print(f" ({elapsed_photo:.1f}s) no description")
                        except Exception as e:
                            _report_error("describe", path, e)
                    elapsed = time.time() - t0
                    print(f"  Described {desc_count}/{total} photos in {elapsed:.1f}s")
                    db.log_activity("describe", "index", desc_count)

        # ── Visual-quality tags (vision LLM) ───────────────────────
        if enable_category_visual:
            import json as _json
            from .describe import tag_visual_photo, check_available as tag_check
            try:
                tag_check(model=category_visual_model)
            except RuntimeError as e:
                print(f"\nSkipping category-visual: {e}")
            else:
                if force_category_visual:
                    visual_candidates = list(photo_pairs)
                    print(f"\nGenerating visual tags for {len(visual_candidates)} photo(s) (--force-category-visual)...")
                else:
                    ids = [pid for pid, _ in photo_pairs]
                    placeholders = ",".join("?" * len(ids))
                    already = set(
                        r[0] for r in db.conn.execute(
                            f"SELECT id FROM photos WHERE id IN ({placeholders}) AND visual_tags IS NOT NULL",
                            ids,
                        ).fetchall()
                    )
                    visual_candidates = [(pid, path) for pid, path in photo_pairs if pid not in already]
                    if visual_candidates:
                        print(f"\nGenerating visual tags for {len(visual_candidates)} untagged photo(s)...")
                    else:
                        print("\nAll collection photos already have visual tags.")

                if visual_candidates:
                    t0 = time.time()
                    visual_count = 0
                    total = len(visual_candidates)
                    for idx, (photo_id, path) in enumerate(visual_candidates, 1):
                        fname = os.path.basename(path)
                        print(f"  [{idx}/{total}] {fname} ...", end="", flush=True)
                        try:
                            t_photo = time.time()
                            vtags = tag_visual_photo(path, model=category_visual_model)
                            elapsed_photo = time.time() - t_photo
                            if vtags:
                                # Capture facts are decided from EXIF, not by
                                # the VLM — see visual_tags_derive.py.
                                merged = _merge_visual_tags(db, photo_id, vtags)
                                merged_json = _json.dumps(merged)
                                # Provenance records only what the VLM
                                # produced; the derived capture facts came
                                # from EXIF, not from this model.
                                perceived_json = _json.dumps(
                                    _perceived_only(merged))
                                db.update_photo(photo_id, visual_tags=merged_json)
                                db.conn.commit()
                                db.log_generation(photo_id, "visual_tags", perceived_json,
                                                  model_used=category_visual_model)
                                db.mark_processed([photo_id], "category-visual")
                                print(f" ({elapsed_photo:.1f}s) {', '.join(merged)}{_eta(t0, idx, total)}")
                                visual_count += 1
                            else:
                                print(f" ({elapsed_photo:.1f}s) no visual tags")
                        except Exception as e:
                            _report_error("category-visual", path, e)
                    elapsed = time.time() - t0
                    print(f"  Visual-tagged {visual_count}/{total} photos in {elapsed:.1f}s")
                    db.log_activity("category-visual", "index", visual_count)

        # ── Content categories (text-only LLM) ────────────────────
        if enable_category_content:
            import json as _json
            from .describe import extract_categories_from_description, check_available as cat_check
            try:
                cat_check(model=category_content_model)
            except RuntimeError as e:
                print(f"\nSkipping category-content: {e}")
            else:
                ids = [pid for pid, _ in photo_pairs]
                placeholders = ",".join("?" * len(ids))
                if force_category_content:
                    rows = db.conn.execute(
                        f"SELECT id, description FROM photos WHERE id IN ({placeholders}) AND description IS NOT NULL",
                        ids,
                    ).fetchall()
                    cat_candidates = [(r[0], r[1]) for r in rows]
                    print(f"\nGenerating content categories for {len(cat_candidates)} photo(s) (--force-category-content)...")
                else:
                    rows = db.conn.execute(
                        f"SELECT id, description FROM photos WHERE id IN ({placeholders}) AND description IS NOT NULL AND categories IS NULL",
                        ids,
                    ).fetchall()
                    cat_candidates = [(r[0], r[1]) for r in rows]
                    if cat_candidates:
                        print(f"\nGenerating content categories for {len(cat_candidates)} uncategorised photo(s)...")
                    else:
                        print("\nAll collection photos already have content categories.")

                if cat_candidates:
                    t0 = time.time()
                    cat_count = 0
                    total = len(cat_candidates)
                    for idx, (photo_id, description) in enumerate(cat_candidates, 1):
                        print(f"  [{idx}/{total}] photo {photo_id} ...", end="", flush=True)
                        try:
                            t_photo = time.time()
                            cat_report: dict = {}
                            cats = extract_categories_from_description(
                                description, model=category_content_model, report=cat_report)
                            elapsed_photo = time.time() - t_photo
                            raw = cat_report.get("raw_terms")
                            if raw and raw != cats:
                                # Same as worker_api.submit_results: the answer
                                # before grounding, so grounding stays measurable.
                                db.log_generation(photo_id, "category-content-raw",
                                                  _json.dumps(raw),
                                                  model_used=category_content_model)
                            if cats:
                                db.update_photo(photo_id, categories=_json.dumps(cats))
                                db.conn.commit()
                                db.log_generation(photo_id, "categories", _json.dumps(cats),
                                                  model_used=category_content_model)
                                db.mark_processed([photo_id], "category-content")
                                print(f" ({elapsed_photo:.1f}s) {', '.join(cats)}{_eta(t0, idx, total)}")
                                cat_count += 1
                            else:
                                print(f" ({elapsed_photo:.1f}s) no categories")
                        except Exception as e:
                            _report_error("category-content", str(photo_id), e)
                    elapsed = time.time() - t0
                    print(f"  Categorised {cat_count}/{total} photos in {elapsed:.1f}s")
                    db.log_activity("category-content", "index", cat_count)

        # ── Keywords (text-only LLM) ────────────────────────────────
        if enable_keywords:
            import json as _json
            from .describe import extract_keywords_from_description, check_available as kw_check
            try:
                kw_check(model=keywords_model)
            except RuntimeError as e:
                print(f"\nSkipping keywords: {e}")
            else:
                ids = [pid for pid, _ in photo_pairs]
                placeholders = ",".join("?" * len(ids))
                if force_keywords:
                    rows = db.conn.execute(
                        f"SELECT id, description FROM photos WHERE id IN ({placeholders}) AND description IS NOT NULL",
                        ids,
                    ).fetchall()
                    kw_candidates = [(r[0], r[1]) for r in rows]
                    print(f"\nGenerating keywords for {len(kw_candidates)} photo(s) (--force-keywords)...")
                else:
                    rows = db.conn.execute(
                        f"SELECT id, description FROM photos WHERE id IN ({placeholders}) AND description IS NOT NULL AND keywords IS NULL",
                        ids,
                    ).fetchall()
                    kw_candidates = [(r[0], r[1]) for r in rows]
                    if kw_candidates:
                        print(f"\nGenerating keywords for {len(kw_candidates)} un-keyworded photo(s)...")
                    else:
                        print("\nAll collection photos already have keywords.")

                if kw_candidates:
                    t0 = time.time()
                    kw_count = 0
                    total = len(kw_candidates)
                    for idx, (photo_id, description) in enumerate(kw_candidates, 1):
                        print(f"  [{idx}/{total}] photo {photo_id} ...", end="", flush=True)
                        try:
                            t_photo = time.time()
                            kws = extract_keywords_from_description(description, model=keywords_model)
                            elapsed_photo = time.time() - t_photo
                            if kws:
                                db.update_photo(photo_id, keywords=_json.dumps(kws))
                                db.conn.commit()
                                db.log_generation(photo_id, "keywords", _json.dumps(kws),
                                                  model_used=keywords_model)
                                db.mark_processed([photo_id], "keywords")
                                print(f" ({elapsed_photo:.1f}s) {', '.join(kws)}{_eta(t0, idx, total)}")
                                kw_count += 1
                            else:
                                print(f" ({elapsed_photo:.1f}s) no keywords")
                        except Exception as e:
                            _report_error("keywords", str(photo_id), e)
                    elapsed = time.time() - t0
                    print(f"  Keyworded {kw_count}/{total} photos in {elapsed:.1f}s")
                    db.log_activity("keywords", "index", kw_count)

        # ── Aesthetic quality scoring + concept analysis ────────────
        if enable_quality:
            import json as _json
            from .quality import (
                score_photos_batch, analyze_photos_batch,
                unload_models as unload_quality,
            )

            if force_quality:
                quality_candidates = list(photo_pairs)
                print(f"\nScoring aesthetic quality for {len(quality_candidates)} photo(s) (--force-quality)...")
            else:
                ids = [pid for pid, _ in photo_pairs]
                placeholders = ",".join("?" * len(ids))
                already = set(
                    r[0] for r in db.conn.execute(
                        f"SELECT id FROM photos WHERE id IN ({placeholders}) AND aesthetic_score IS NOT NULL",
                        ids,
                    ).fetchall()
                )
                quality_candidates = [(pid, path) for pid, path in photo_pairs if pid not in already]
                if quality_candidates:
                    print(f"\nScoring aesthetic quality for {len(quality_candidates)} unscored photo(s)...")
                else:
                    print("\nAll collection photos already have aesthetic scores.")

            if quality_candidates:
                t0 = time.time()
                paths = [p for _, p in quality_candidates]
                scored_count = 0

                from .quality import score_photos_stream as _score_stream
                valid_scores = []
                db.begin_batch(batch_size=100)
                for idx, score in _score_stream(paths, batch_size=batch_size):
                    photo_id = quality_candidates[idx][0]
                    db.update_photo(photo_id, aesthetic_score=score)
                    scored_count += 1
                    valid_scores.append(score)
                db.end_batch()

                elapsed = time.time() - t0
                print(f"  Scored {scored_count}/{len(quality_candidates)} photos in {elapsed:.1f}s")
                db.log_activity("quality", "index", scored_count)
                if valid_scores:
                    print(f"  Score range: {min(valid_scores):.2f} – {max(valid_scores):.2f} "
                          f"(mean: {sum(valid_scores)/len(valid_scores):.2f})")

            # Concept analysis. Non-force path is global on purpose — heals
            # photos left score-only by interrupted prior runs, even when this
            # invocation is targeting a different directory.
            backfill = 0
            if force_quality:
                concept_candidates = quality_candidates if quality_candidates else []
            else:
                unconcept = db.conn.execute(
                    "SELECT id, filepath FROM photos "
                    "WHERE aesthetic_concepts IS NULL AND aesthetic_score IS NOT NULL"
                ).fetchall()
                concept_candidates = [(row["id"], row["filepath"]) for row in unconcept]
                in_run_ids = {p for p, _ in photo_pairs}
                backfill = sum(1 for pid, _ in concept_candidates if pid not in in_run_ids)

            if concept_candidates:
                suffix = f" ({backfill} backfill from prior runs)" if backfill else ""
                print(f"\nAnalyzing aesthetic concepts for "
                      f"{len(concept_candidates)} photo(s){suffix}...")
                t0 = time.time()
                paths = [p for _, p in concept_candidates]
                concept_count = 0

                from .quality import analyze_photos_stream as _analyze_stream
                db.begin_batch(batch_size=100)
                for idx, concept_data in _analyze_stream(paths, batch_size=batch_size):
                    photo_id = concept_candidates[idx][0]
                    db.update_photo(photo_id, aesthetic_concepts=_json.dumps(concept_data))
                    concept_count += 1
                db.end_batch()

                elapsed = time.time() - t0
                print(f"  Analyzed concepts for {concept_count}/{len(concept_candidates)} photos in {elapsed:.1f}s")
                db.log_activity("concepts", "index", concept_count)

            unload_quality()

        # ── Aesthetic critiques ─────────────────────────────────────
        if enable_quality and enable_describe:
            from .describe import critique_photo, check_available as desc_check
            try:
                desc_check(model=describe_model)
            except RuntimeError as e:
                print(f"\nSkipping aesthetic critiques: {e}")
            else:
                if force_quality:
                    critique_candidates = quality_candidates if quality_candidates else []
                else:
                    ids = [pid for pid, _ in photo_pairs]
                    placeholders = ",".join("?" * len(ids))
                    uncritiqued = db.conn.execute(
                        f"SELECT id, filepath FROM photos WHERE id IN ({placeholders}) "
                        f"AND aesthetic_critique IS NULL AND aesthetic_score IS NOT NULL",
                        ids,
                    ).fetchall()
                    path_lookup = {pid: path for pid, path in photo_pairs}
                    critique_candidates = [(row["id"], path_lookup[row["id"]]) for row in uncritiqued
                                           if row["id"] in path_lookup]

                if critique_candidates:
                    print(f"\nGenerating aesthetic critiques for {len(critique_candidates)} photo(s)...")
                    t0 = time.time()
                    db.begin_batch(batch_size=20)
                    crit_count = 0
                    total = len(critique_candidates)
                    for idx, (photo_id, path) in enumerate(critique_candidates, 1):
                        fname = os.path.basename(path)
                        print(f"  [{idx}/{total}] {fname} ...", end="", flush=True)
                        try:
                            t_photo = time.time()
                            critique = critique_photo(path, model=describe_model)
                            elapsed_photo = time.time() - t_photo
                            if critique:
                                db.update_photo(photo_id, aesthetic_critique=critique)
                                preview = critique[:80].replace("\n", " ")
                                print(f" ({elapsed_photo:.1f}s) {preview}...{_eta(t0, idx, total)}")
                                crit_count += 1
                            else:
                                print(f" ({elapsed_photo:.1f}s) no critique")
                        except Exception as e:
                            _report_error("critique", path, e)
                    db.end_batch()
                    elapsed = time.time() - t0
                    print(f"  Generated {crit_count}/{total} critiques in {elapsed:.1f}s")
                else:
                    print("\nAll scored collection photos already have aesthetic critiques.")

        # ── Stacking ───────────────────────────────────────────────
        if enable_stacking and enable_clip:
            print("\n── Photo stacking ──")
            try:
                from .stacking import run_stacking
                # For collection mode, pass photo_ids to scope stacking
                stacks = run_stacking(db, photo_ids=[pid for pid, _ in photo_pairs])
                if stacks:
                    total_stacked = sum(len(s) for s in stacks)
                    print(f"  Detected {len(stacks)} stacks ({total_stacked} photos)")
                    db.log_activity("stacks", "index", len(stacks))
                else:
                    print("  No stacks detected.")
            except Exception as e:
                print(f"  Stacking failed: {e}")
                errors.append(f"stacking: {e}")

        # Summary
        print(f"\nDone! Database: {db_path} ({db.photo_count()} total photos)")
        if errors:
            print(f"\n{len(errors)} error(s) during indexing:")
            for err in errors[:20]:
                print(f"  - {err}")
            if len(errors) > 20:
                print(f"  ... and {len(errors) - 20} more.")


def index_directory(
    photo_dir: str = None,
    db_path: str = "photo_index.db",
    batch_size: int = 8,
    skip_existing: bool = True,
    enable_clip: bool = True,
    enable_colors: bool = True,
    enable_geocode: bool = True,
    enable_faces: bool = False,
    force_faces: bool = False,
    force_clip: bool = False,
    enable_describe: bool = False,
    force_describe: bool = False,
    describe_model: str = "llama3.2-vision",
    enable_quality: bool = False,
    force_quality: bool = False,
    enable_category_content: bool = False,
    force_category_content: bool = False,
    enable_category_visual: bool = False,
    force_category_visual: bool = False,
    enable_keywords: bool = False,
    force_keywords: bool = False,
    category_content_model: str = "llama3.2:3b",
    category_visual_model: str = "llava",
    keywords_model: str = "llama3.2:3b",
    enable_stacking: bool = True,
    collection_id: int = None,
    expand_stacks: bool = False,
):
    """Index photos from a directory or a collection.

    When photo_dir is given, scans the directory for new photos and indexes them.
    When collection_id is given, re-indexes existing photos in that collection
    (skips EXIF/insert since photos are already in the DB).

    Steps per photo:
      1. Extract EXIF metadata (directory mode only)
      2. Check for ARW raw pair (directory mode only)
      3. Compute file hash (directory mode only)
      4. Insert into database (directory mode only)
      5. Generate CLIP embedding (if enable_clip)
      6. Extract dominant colors (if enable_colors)
      7. Detect and encode faces (if enable_faces)
      8. Generate LLaVA description (if enable_describe)
      9. Aesthetic quality scoring (if enable_quality)

    Args:
        photo_dir: Directory to scan for photos. Required unless collection_id is set.
        db_path: Path to SQLite database file.
        batch_size: Batch size for CLIP embedding.
        skip_existing: If True, skip photos already in the database.
        enable_clip: If True, generate CLIP embeddings.
        enable_colors: If True, extract dominant colors.
        enable_faces: If True, detect and encode faces.
        force_faces: If True, clear existing face data and re-run detection on all photos.
        force_clip: If True, clear existing CLIP embeddings and regenerate for all photos.
                    Use this when switching CLIP models to avoid stale embeddings.
        enable_describe: If True, generate scene descriptions via LLaVA/Ollama.
        force_describe: If True, regenerate descriptions for all photos (even those
                        that already have one).
        describe_model: Ollama model name for descriptions (default: "llama3.2-vision").
        enable_quality: If True, compute aesthetic quality scores.
        force_quality: If True, rescore all photos (even those already scored).
        enable_category_content: If True, extract content categories from descriptions (text-only LLM).
        force_category_content: If True, regenerate content categories for all photos.
        enable_category_visual: If True, extract visual-quality tags from images (vision LLM).
        force_category_visual: If True, regenerate visual tags for all photos.
        enable_keywords: If True, extract free-form keywords from descriptions (text-only LLM).
        force_keywords: If True, regenerate keywords for all photos.
        collection_id: If set, re-index photos in this collection instead of scanning a directory.
    """

    # ── Collection mode: photos are already in the DB ──────────────
    if collection_id is not None:
        if photo_dir is not None:
            raise ValueError("Cannot specify both photo_dir and collection_id")
        return _index_collection(
            collection_id=collection_id,
            db_path=db_path,
            batch_size=batch_size,
            enable_clip=enable_clip,
            enable_colors=enable_colors,
            enable_geocode=enable_geocode,
            enable_faces=enable_faces,
            force_faces=force_faces,
            force_clip=force_clip,
            enable_describe=enable_describe,
            force_describe=force_describe,
            describe_model=describe_model,
            enable_quality=enable_quality,
            force_quality=force_quality,
            enable_category_content=enable_category_content,
            force_category_content=force_category_content,
            enable_category_visual=enable_category_visual,
            force_category_visual=force_category_visual,
            enable_keywords=enable_keywords,
            force_keywords=force_keywords,
            category_content_model=category_content_model,
            category_visual_model=category_visual_model,
            keywords_model=keywords_model,
            enable_stacking=enable_stacking,
            expand_stacks=expand_stacks,
        )

    # ── Directory mode (original behaviour) ────────────────────────
    if photo_dir is None:
        raise ValueError("Must specify either photo_dir or collection_id")

    photo_dir = str(Path(photo_dir).resolve())
    photos = find_photos(photo_dir)

    if not photos:
        print(f"No photos found in {photo_dir}")
        return

    print(f"Found {len(photos)} photos in {photo_dir}")

    # Error tracking — continue on individual photo failures
    errors: list[str] = []

    def _eta(t0: float, done: int, total: int) -> str:
        """Estimate time remaining."""
        if done == 0:
            return ""
        elapsed = time.time() - t0
        rate = done / elapsed
        remaining = (total - done) / rate if rate > 0 else 0
        if remaining < 60:
            return f" ~{remaining:.0f}s left"
        elif remaining < 3600:
            return f" ~{remaining / 60:.0f}m left"
        else:
            return f" ~{remaining / 3600:.1f}h left"

    with PhotoDB(db_path) as db:
        def _report_error(step: str, path: str, exc: Exception):
            msg = f"[{step}] {os.path.basename(path)}: {exc}"
            errors.append(msg)
            print(f" ERROR: {exc}")
            try:
                db.log_error(step, os.path.basename(path), str(exc))
            except Exception:
                pass

        # If photo_root is not set yet, store it from the common ancestor of photo_dir.
        # This enables relative paths in the DB for portability across machines.
        if not db.photo_root:
            db.set_photo_root(photo_dir)
            print(f"  Set photo root: {db.photo_root}")

        # Step 1: EXIF + metadata for all photos
        new_photos = []  # list of (photo_id, absolute_path)
        db.begin_batch(batch_size=100)
        skipped = 0
        invalid = 0
        for i, photo_path in enumerate(photos, 1):
            abs_path = str(Path(photo_path).resolve())
            stored_path = db.relative_filepath(abs_path)
            if skip_existing and db.get_photo_by_path(stored_path):
                skipped += 1
                if skipped % 500 == 0 or i == len(photos):
                    print(f"  [{i}/{len(photos)}] Skipped {skipped} already-indexed photos so far...")
                continue

            # Content sniff before creating a row: an image-extension file whose
            # bytes aren't a decodable image (e.g. a ZIP-wrapped Live Photo saved
            # as .JPG) must not get a photos row — it can never be CLIP-embedded
            # and would re-cycle through the clip claim queue forever.
            if not is_real_image(photo_path):
                invalid += 1
                if invalid <= 10:
                    print(f"  Skipping non-image content: {os.path.basename(photo_path)}")
                try:
                    db.log_error("index", os.path.basename(photo_path),
                                 "not a decodable image (extension/content mismatch)")
                except Exception:
                    pass
                continue

            try:
                meta = extract_exif(photo_path)
                # Convert to relative path for storage
                meta["filepath"] = stored_path

                # Check for ARW raw pair
                raw_path = find_raw_pair(photo_path)
                if raw_path:
                    meta["raw_filepath"] = db.relative_filepath(str(Path(raw_path).resolve()))

                # File hash for deduplication
                meta["file_hash"] = file_hash(photo_path)

                # Insert into DB
                photo_id = db.add_photo(**meta)
                new_photos.append((photo_id, abs_path))

                if len(new_photos) % 100 == 0:
                    print(f"  [{i}/{len(photos)}] Indexed {len(new_photos)} new photos so far...")

            except Exception as e:
                _report_error("metadata", photo_path, e)

        db.end_batch()

        if skipped:
            print(f"  Skipped {skipped} already-indexed photos.")
        if invalid:
            print(f"  Skipped {invalid} non-image files (extension/content mismatch).")

        # Build a set of stored paths for O(1) lookups at 200K scale.
        # Paths in the DB may be relative (to photo_root) or absolute.
        dir_photos = None  # lazy-loaded
        _stored_set = None

        def _get_dir_photos():
            """Return [(id, absolute_path)] for photos in the target directory."""
            nonlocal dir_photos, _stored_set
            if dir_photos is None:
                if _stored_set is None:
                    _stored_set = set(
                        db.relative_filepath(str(Path(p).resolve()))
                        for p in photos
                    )
                dir_photos = [
                    (row["id"], db.resolve_filepath(row["filepath"]))
                    for row in db.conn.execute("SELECT id, filepath FROM photos").fetchall()
                    if row["filepath"] in _stored_set
                ]
            return dir_photos

        # force_clip: wipe CLIP embeddings for photos in this directory and re-embed them.
        if force_clip and enable_clip:
            dir_photos_list = _get_dir_photos()
            dir_photo_ids_for_clip = [pid for pid, _ in dir_photos_list]
            print(f"\nClearing CLIP embeddings for {len(dir_photo_ids_for_clip)} photos in directory (--force-clip)...")
            if dir_photo_ids_for_clip:
                placeholders = ",".join("?" * len(dir_photo_ids_for_clip))
                db.conn.execute(
                    f"DELETE FROM clip_embeddings WHERE photo_id IN ({placeholders})",
                    dir_photo_ids_for_clip
                )
                db.conn.commit()
                db.log_activity("clip", "clear", len(dir_photo_ids_for_clip))
            new_photos = list(dir_photos_list)
            print(f"  Will re-embed {len(new_photos)} photo(s).")
        elif not new_photos and not enable_describe and not enable_faces and not enable_quality and not enable_category_content and not enable_category_visual and not enable_keywords:
            pass

        # When --clip is requested, also queue dir photos already in the DB but missing embeddings.
        if enable_clip and not force_clip:
            dir_photos_list = _get_dir_photos()
            if dir_photos_list:
                already_queued = {pid for pid, _ in new_photos}
                dir_photo_lookup = {pid: path for pid, path in dir_photos_list}
                # Chunk queries to stay within SQLite binding limits
                photos_with_clip = set()
                ids = list(dir_photo_lookup.keys())
                for i in range(0, len(ids), 500):
                    chunk = ids[i:i + 500]
                    placeholders = ",".join("?" * len(chunk))
                    rows = db.conn.execute(
                        f"SELECT photo_id FROM clip_embeddings WHERE photo_id IN ({placeholders})",
                        chunk
                    ).fetchall()
                    photos_with_clip.update(row[0] for row in rows)
                missing = [
                    (pid, path) for pid, path in dir_photos_list
                    if pid not in photos_with_clip and pid not in already_queued
                ]
                if missing:
                    print(f"  Found {len(missing)} photos in directory without CLIP embeddings.")
                    new_photos.extend(missing)

        if new_photos:
            print(f"\nIndexed {len(new_photos)} new photos into database.")

        # Step 1b: Reverse geocode GPS → place names (offline, fast)
        ungeo = db.conn.execute(
            "SELECT id, gps_lat, gps_lon FROM photos "
            "WHERE gps_lat IS NOT NULL AND gps_lon IS NOT NULL AND place_name IS NULL"
        ).fetchall()
        dir_photo_ids = set(pid for pid, _ in _get_dir_photos())
        ungeo = [r for r in ungeo if r["id"] in dir_photo_ids]

        if enable_geocode and ungeo:
            _write_geocode_results(db, ungeo)

        if not new_photos and not enable_describe and not enable_faces and not enable_quality and not enable_category_content and not enable_category_visual and not enable_keywords:
            if not ungeo:
                print("All photos already indexed. Nothing to do.")
            return

        # Step 2: CLIP embeddings (streamed — store each batch as it completes)
        if enable_clip:
            print(f"\nGenerating CLIP embeddings (batch_size={batch_size})...")
            t0 = time.time()
            paths = [p for _, p in new_photos]
            embedded_count = 0
            db.begin_batch(batch_size=100)
            for idx, emb in embed_images_stream(paths, batch_size=batch_size):
                photo_id, path = new_photos[idx]
                try:
                    db.add_clip_embedding(photo_id, emb)
                    embedded_count += 1
                except Exception as e:
                    _report_error("clip_store", path, e)
            db.end_batch()
            elapsed = time.time() - t0
            print(f"  Embedded {embedded_count}/{len(new_photos)} photos in {elapsed:.1f}s")
            db.log_activity("clip", "index", embedded_count)

            # Free CLIP model memory before loading other models
            unload_clip()
            print("  CLIP model unloaded to free memory.")

        # Step 3: Dominant colors
        if enable_colors:
            print("\nExtracting dominant colors...")
            t0 = time.time()
            db.begin_batch(batch_size=100)
            color_count = 0
            for i, (photo_id, path) in enumerate(new_photos, 1):
                try:
                    colors = extract_dominant_colors(path)
                    if colors:
                        db.update_photo(photo_id, dominant_colors=colors_to_json(colors))
                        color_count += 1
                except Exception as e:
                    _report_error("colors", path, e)
                if i % 500 == 0:
                    print(f"  [{i}/{len(new_photos)}] colors extracted...{_eta(t0, i, len(new_photos))}")

            db.end_batch()
            elapsed = time.time() - t0
            print(f"  Extracted colors for {color_count}/{len(new_photos)} photos in {elapsed:.1f}s")

        # Step 4: Face detection and encoding
        if enable_faces:
            from .faces import detect_faces, check_available
            try:
                check_available()
            except RuntimeError as e:
                print(f"\nSkipping face detection: {e}")
            else:
                # Scope to target directory only
                dir_ids = set(pid for pid, _ in _get_dir_photos())
                if force_faces:
                    print("\nClearing existing face data for target directory...")
                    cleared_faces = 0
                    for pid in dir_ids:
                        cur = db.conn.execute("DELETE FROM faces WHERE photo_id = ?", (pid,))
                        cleared_faces += cur.rowcount
                    _clear_faces_ledger(db, dir_ids)
                    db.conn.commit()
                    db.log_activity("faces", "clear", cleared_faces)
                    all_face_candidates = list(_get_dir_photos())
                else:
                    unprocessed_rows = db.conn.execute(
                        f"""SELECT p.id, p.filepath FROM photos p
                           WHERE NOT EXISTS (
                               SELECT 1 FROM faces f WHERE f.photo_id = p.id
                           )
                           AND NOT EXISTS (
                               SELECT 1 FROM worker_processed wp
                               WHERE wp.photo_id = p.id AND wp.pass_type = 'faces'
                                 AND wp.attempts >= {MAX_PROCESS_ATTEMPTS}
                           )"""
                    ).fetchall()
                    new_ids = {pid for pid, _ in new_photos}
                    all_face_candidates = list(new_photos) + [
                        (row["id"], db.resolve_filepath(row["filepath"]))
                        for row in unprocessed_rows
                        if row["id"] not in new_ids and row["id"] in dir_ids
                    ]

                total = len(all_face_candidates)
                print(f"\nDetecting faces in {total} photo(s)...")
                t0 = time.time()

                db.begin_batch(batch_size=50)
                face_count = 0
                no_face_ids, failed_ids = [], []
                for idx, (photo_id, path) in enumerate(all_face_candidates, 1):
                    fname = os.path.basename(path)
                    print(f"  [{idx}/{total}] {fname} ...", end="", flush=True)
                    try:
                        t_photo = time.time()
                        faces = detect_faces(path, use_cnn=False)
                        elapsed_photo = time.time() - t_photo
                        if faces:
                            print(f" {len(faces)} face(s) ({elapsed_photo:.1f}s){_eta(t0, idx, total)}")
                        else:
                            print(f" no faces ({elapsed_photo:.1f}s)")
                            no_face_ids.append(photo_id)
                        for face in faces:
                            db.add_face(
                                photo_id=photo_id,
                                bbox=face["bbox"],
                                encoding=face["encoding"],
                                det_score=face.get("det_score"),
                            )
                            face_count += 1
                    except Exception as e:
                        failed_ids.append(photo_id)
                        _report_error("faces", path, e)

                db.end_batch()
                _mark_faces_outcomes(db, no_face_ids, failed_ids)
                elapsed = time.time() - t0
                print(f"  Found {face_count} face(s) across {total} photos in {elapsed:.1f}s")
                db.log_activity("faces", "index", face_count)
                if face_count:
                    print("  Run `photosearch recluster-faces` to group new faces.")

        # Step 5: LLaVA scene descriptions via Ollama
        if enable_describe:
            from .describe import describe_photo, check_available as desc_check
            try:
                desc_check(model=describe_model)
            except RuntimeError as e:
                print(f"\nSkipping descriptions: {e}")
            else:
                if force_describe:
                    desc_candidates = list(_get_dir_photos())
                    print(f"\nGenerating descriptions for {len(desc_candidates)} photo(s) (--force-describe)...")
                else:
                    dir_ids = set(pid for pid, _ in _get_dir_photos())
                    undescribed = db.conn.execute(
                        "SELECT id, filepath FROM photos WHERE description IS NULL"
                    ).fetchall()
                    desc_candidates = [(row["id"], db.resolve_filepath(row["filepath"])) for row in undescribed
                                       if row["id"] in dir_ids]
                    if desc_candidates:
                        print(f"\nGenerating descriptions for {len(desc_candidates)} undescribed photo(s)...")
                    else:
                        print("\nAll photos in target directory already have descriptions.")

                if desc_candidates:
                    t0 = time.time()
                    # Do NOT use batch mode here — each Ollama call takes 30-200 seconds,
                    # and batching would hold SQLite's write lock for (batch_size × 200s).
                    # Committing immediately after each write keeps the lock free between
                    # LLM calls so the web UI can write (review toggles, etc.) concurrently.
                    desc_count = 0
                    total = len(desc_candidates)
                    for idx, (photo_id, path) in enumerate(desc_candidates, 1):
                        fname = os.path.basename(path)
                        print(f"  [{idx}/{total}] {fname} ...", end="", flush=True)
                        try:
                            t_photo = time.time()
                            desc = describe_photo(path, model=describe_model)
                            elapsed_photo = time.time() - t_photo
                            if desc:
                                db.update_photo(photo_id, description=desc)
                                db.conn.commit()  # release write lock immediately
                                preview = desc[:80].replace("\n", " ")
                                print(f" ({elapsed_photo:.1f}s) {preview}...{_eta(t0, idx, total)}")
                                desc_count += 1
                            else:
                                print(f" ({elapsed_photo:.1f}s) no description")
                        except Exception as e:
                            _report_error("describe", path, e)

                    elapsed = time.time() - t0
                    print(f"  Described {desc_count}/{total} photos in {elapsed:.1f}s")
                    db.log_activity("describe", "index", desc_count)

        # Step 5b: Visual-quality tags via Ollama (vision LLM)
        if enable_category_visual:
            import json as _json
            from .describe import tag_visual_photo, check_available as tag_check
            try:
                tag_check(model=category_visual_model)
            except RuntimeError as e:
                print(f"\nSkipping category-visual: {e}")
            else:
                if force_category_visual:
                    visual_candidates = list(_get_dir_photos())
                    print(f"\nGenerating visual tags for {len(visual_candidates)} photo(s) (--force-category-visual)...")
                else:
                    dir_ids = set(pid for pid, _ in _get_dir_photos())
                    untagged = db.conn.execute(
                        "SELECT id, filepath FROM photos WHERE visual_tags IS NULL"
                    ).fetchall()
                    visual_candidates = [(row["id"], db.resolve_filepath(row["filepath"])) for row in untagged
                                         if row["id"] in dir_ids]
                    if visual_candidates:
                        print(f"\nGenerating visual tags for {len(visual_candidates)} untagged photo(s)...")
                    else:
                        print("\nAll photos in target directory already have visual tags.")

                if visual_candidates:
                    t0 = time.time()
                    # Commit immediately after each LLM write to avoid holding
                    # SQLite's write lock during the Ollama call.
                    visual_count = 0
                    total = len(visual_candidates)
                    for idx, (photo_id, path) in enumerate(visual_candidates, 1):
                        fname = os.path.basename(path)
                        print(f"  [{idx}/{total}] {fname} ...", end="", flush=True)
                        try:
                            t_photo = time.time()
                            vtags = tag_visual_photo(path, model=category_visual_model)
                            elapsed_photo = time.time() - t_photo
                            if vtags:
                                # Capture facts are decided from EXIF, not by
                                # the VLM — see visual_tags_derive.py.
                                merged = _merge_visual_tags(db, photo_id, vtags)
                                merged_json = _json.dumps(merged)
                                # Provenance records only what the VLM
                                # produced; the derived capture facts came
                                # from EXIF, not from this model.
                                perceived_json = _json.dumps(
                                    _perceived_only(merged))
                                db.update_photo(photo_id, visual_tags=merged_json)
                                db.conn.commit()  # release write lock immediately
                                db.log_generation(photo_id, "visual_tags", perceived_json,
                                                  model_used=category_visual_model)
                                db.mark_processed([photo_id], "category-visual")
                                print(f" ({elapsed_photo:.1f}s) {', '.join(merged)}{_eta(t0, idx, total)}")
                                visual_count += 1
                            else:
                                print(f" ({elapsed_photo:.1f}s) no visual tags")
                        except Exception as e:
                            _report_error("category-visual", path, e)

                    elapsed = time.time() - t0
                    print(f"  Visual-tagged {visual_count}/{total} photos in {elapsed:.1f}s")
                    db.log_activity("category-visual", "index", visual_count)

        # Step 5c: Content categories from descriptions (text-only LLM)
        if enable_category_content:
            import json as _json
            from .describe import extract_categories_from_description, check_available as cat_check
            try:
                cat_check(model=category_content_model)
            except RuntimeError as e:
                print(f"\nSkipping category-content: {e}")
            else:
                dir_ids = set(pid for pid, _ in _get_dir_photos())
                if force_category_content:
                    rows = db.conn.execute(
                        "SELECT id, description FROM photos WHERE description IS NOT NULL"
                    ).fetchall()
                    cat_candidates = [(r["id"], r["description"]) for r in rows if r["id"] in dir_ids]
                    print(f"\nGenerating content categories for {len(cat_candidates)} photo(s) (--force-category-content)...")
                else:
                    rows = db.conn.execute(
                        "SELECT id, description FROM photos WHERE description IS NOT NULL AND categories IS NULL"
                    ).fetchall()
                    cat_candidates = [(r["id"], r["description"]) for r in rows if r["id"] in dir_ids]
                    if cat_candidates:
                        print(f"\nGenerating content categories for {len(cat_candidates)} uncategorised photo(s)...")
                    else:
                        print("\nAll photos in target directory already have content categories.")

                if cat_candidates:
                    t0 = time.time()
                    cat_count = 0
                    total = len(cat_candidates)
                    for idx, (photo_id, description) in enumerate(cat_candidates, 1):
                        print(f"  [{idx}/{total}] photo {photo_id} ...", end="", flush=True)
                        try:
                            t_photo = time.time()
                            cat_report: dict = {}
                            cats = extract_categories_from_description(
                                description, model=category_content_model, report=cat_report)
                            elapsed_photo = time.time() - t_photo
                            raw = cat_report.get("raw_terms")
                            if raw and raw != cats:
                                # Same as worker_api.submit_results: the answer
                                # before grounding, so grounding stays measurable.
                                db.log_generation(photo_id, "category-content-raw",
                                                  _json.dumps(raw),
                                                  model_used=category_content_model)
                            if cats:
                                db.update_photo(photo_id, categories=_json.dumps(cats))
                                db.conn.commit()  # release write lock immediately
                                db.log_generation(photo_id, "categories", _json.dumps(cats),
                                                  model_used=category_content_model)
                                db.mark_processed([photo_id], "category-content")
                                print(f" ({elapsed_photo:.1f}s) {', '.join(cats)}{_eta(t0, idx, total)}")
                                cat_count += 1
                            else:
                                print(f" ({elapsed_photo:.1f}s) no categories")
                        except Exception as e:
                            _report_error("category-content", str(photo_id), e)

                    elapsed = time.time() - t0
                    print(f"  Categorised {cat_count}/{total} photos in {elapsed:.1f}s")
                    db.log_activity("category-content", "index", cat_count)

        # Step 5d: Keywords from descriptions (text-only LLM)
        if enable_keywords:
            import json as _json
            from .describe import extract_keywords_from_description, check_available as kw_check
            try:
                kw_check(model=keywords_model)
            except RuntimeError as e:
                print(f"\nSkipping keywords: {e}")
            else:
                dir_ids = set(pid for pid, _ in _get_dir_photos())
                if force_keywords:
                    rows = db.conn.execute(
                        "SELECT id, description FROM photos WHERE description IS NOT NULL"
                    ).fetchall()
                    kw_candidates = [(r["id"], r["description"]) for r in rows if r["id"] in dir_ids]
                    print(f"\nGenerating keywords for {len(kw_candidates)} photo(s) (--force-keywords)...")
                else:
                    rows = db.conn.execute(
                        "SELECT id, description FROM photos WHERE description IS NOT NULL AND keywords IS NULL"
                    ).fetchall()
                    kw_candidates = [(r["id"], r["description"]) for r in rows if r["id"] in dir_ids]
                    if kw_candidates:
                        print(f"\nGenerating keywords for {len(kw_candidates)} un-keyworded photo(s)...")
                    else:
                        print("\nAll photos in target directory already have keywords.")

                if kw_candidates:
                    t0 = time.time()
                    kw_count = 0
                    total = len(kw_candidates)
                    for idx, (photo_id, description) in enumerate(kw_candidates, 1):
                        print(f"  [{idx}/{total}] photo {photo_id} ...", end="", flush=True)
                        try:
                            t_photo = time.time()
                            kws = extract_keywords_from_description(description, model=keywords_model)
                            elapsed_photo = time.time() - t_photo
                            if kws:
                                db.update_photo(photo_id, keywords=_json.dumps(kws))
                                db.conn.commit()  # release write lock immediately
                                db.log_generation(photo_id, "keywords", _json.dumps(kws),
                                                  model_used=keywords_model)
                                db.mark_processed([photo_id], "keywords")
                                print(f" ({elapsed_photo:.1f}s) {', '.join(kws)}{_eta(t0, idx, total)}")
                                kw_count += 1
                            else:
                                print(f" ({elapsed_photo:.1f}s) no keywords")
                        except Exception as e:
                            _report_error("keywords", str(photo_id), e)

                    elapsed = time.time() - t0
                    print(f"  Keyworded {kw_count}/{total} photos in {elapsed:.1f}s")
                    db.log_activity("keywords", "index", kw_count)

        # Step 6: Aesthetic quality scoring + concept analysis
        if enable_quality:
            import json as _json
            from .quality import (
                score_photos_batch, analyze_photos_batch,
                unload_models as unload_quality,
            )

            if force_quality:
                quality_candidates = list(_get_dir_photos())
                print(f"\nScoring aesthetic quality for {len(quality_candidates)} photo(s) (--force-quality)...")
            else:
                dir_ids = set(pid for pid, _ in _get_dir_photos())
                unscored = db.conn.execute(
                    "SELECT id, filepath FROM photos WHERE aesthetic_score IS NULL"
                ).fetchall()
                quality_candidates = [(row["id"], db.resolve_filepath(row["filepath"]))
                                      for row in unscored if row["id"] in dir_ids]
                if quality_candidates:
                    print(f"\nScoring aesthetic quality for {len(quality_candidates)} unscored photo(s)...")
                else:
                    print("\nAll photos in target directory already have aesthetic scores.")

            if quality_candidates:
                t0 = time.time()
                paths = [p for _, p in quality_candidates]
                scored_count = 0

                # Stream scores and write to DB per-batch so progress survives a crash.
                from .quality import score_photos_stream as _score_stream
                valid_scores = []
                db.begin_batch(batch_size=100)
                for idx, score in _score_stream(paths, batch_size=batch_size):
                    photo_id = quality_candidates[idx][0]
                    db.update_photo(photo_id, aesthetic_score=score)
                    scored_count += 1
                    valid_scores.append(score)
                db.end_batch()

                elapsed = time.time() - t0
                print(f"  Scored {scored_count}/{len(quality_candidates)} photos in {elapsed:.1f}s")
                db.log_activity("quality", "index", scored_count)

                if valid_scores:
                    print(f"  Score range: {min(valid_scores):.2f} – {max(valid_scores):.2f} "
                          f"(mean: {sum(valid_scores)/len(valid_scores):.2f})")

            # Concept analysis (scoped to target directory)
            if force_quality:
                concept_candidates = quality_candidates
            else:
                dir_ids_c = set(pid for pid, _ in _get_dir_photos())
                unconcept = db.conn.execute(
                    "SELECT id, filepath FROM photos WHERE aesthetic_concepts IS NULL AND aesthetic_score IS NOT NULL"
                ).fetchall()
                concept_candidates = [(row["id"], db.resolve_filepath(row["filepath"]))
                                      for row in unconcept if row["id"] in dir_ids_c]

            if concept_candidates:
                print(f"\nAnalyzing aesthetic concepts for {len(concept_candidates)} photo(s)...")
                t0 = time.time()
                paths = [p for _, p in concept_candidates]
                concept_count = 0

                from .quality import analyze_photos_stream as _analyze_stream
                db.begin_batch(batch_size=100)
                for idx, concept_data in _analyze_stream(paths, batch_size=batch_size):
                    photo_id = concept_candidates[idx][0]
                    db.update_photo(photo_id, aesthetic_concepts=_json.dumps(concept_data))
                    concept_count += 1
                db.end_batch()

                elapsed = time.time() - t0
                print(f"  Analyzed concepts for {concept_count}/{len(concept_candidates)} photos in {elapsed:.1f}s")
                db.log_activity("concepts", "index", concept_count)

            unload_quality()

        # Step 7: Aesthetic critique via Ollama
        if enable_quality and enable_describe:
            from .describe import critique_photo, check_available as desc_check
            try:
                desc_check(model=describe_model)
            except RuntimeError as e:
                print(f"\nSkipping aesthetic critiques: {e}")
            else:
                if force_quality:
                    critique_candidates = quality_candidates if quality_candidates else []
                else:
                    dir_ids_cr = set(pid for pid, _ in _get_dir_photos())
                    uncritiqued = db.conn.execute(
                        "SELECT id, filepath FROM photos WHERE aesthetic_critique IS NULL AND aesthetic_score IS NOT NULL"
                    ).fetchall()
                    critique_candidates = [(row["id"], db.resolve_filepath(row["filepath"]))
                                           for row in uncritiqued if row["id"] in dir_ids_cr]

                if critique_candidates:
                    print(f"\nGenerating aesthetic critiques for {len(critique_candidates)} photo(s)...")
                    t0 = time.time()
                    db.begin_batch(batch_size=20)
                    crit_count = 0
                    total = len(critique_candidates)
                    for idx, (photo_id, path) in enumerate(critique_candidates, 1):
                        fname = os.path.basename(path)
                        print(f"  [{idx}/{total}] {fname} ...", end="", flush=True)
                        try:
                            t_photo = time.time()
                            critique = critique_photo(path, model=describe_model)
                            elapsed_photo = time.time() - t_photo
                            if critique:
                                db.update_photo(photo_id, aesthetic_critique=critique)
                                preview = critique[:80].replace("\n", " ")
                                print(f" ({elapsed_photo:.1f}s) {preview}...{_eta(t0, idx, total)}")
                                crit_count += 1
                            else:
                                print(f" ({elapsed_photo:.1f}s) no critique")
                        except Exception as e:
                            _report_error("critique", path, e)

                    db.end_batch()
                    elapsed = time.time() - t0
                    print(f"  Generated {crit_count}/{total} critiques in {elapsed:.1f}s")
                else:
                    print("\nAll scored photos already have aesthetic critiques.")

        # ── Step: Photo stacking (burst/bracket detection) ──────────
        # Runs whenever CLIP embeddings are available.
        if enable_stacking and enable_clip:
            print("\n── Photo stacking ──")
            try:
                from .stacking import run_stacking
                stacks = run_stacking(db, directory=photo_dir)
                if stacks:
                    total_stacked = sum(len(s) for s in stacks)
                    print(f"  Detected {len(stacks)} stacks ({total_stacked} photos)")
                    db.log_activity("stacks", "index", len(stacks))
                else:
                    print("  No stacks detected.")
            except Exception as e:
                print(f"  Stacking failed: {e}")
                errors.append(f"stacking: {e}")

        # Summary
        print(f"\nDone! Database: {db_path} ({db.photo_count()} total photos)")
        if errors:
            print(f"\n{len(errors)} error(s) during indexing:")
            for err in errors[:20]:
                print(f"  - {err}")
            if len(errors) > 20:
                print(f"  ... and {len(errors) - 20} more.")
