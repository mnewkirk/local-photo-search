"""Sweep phone-synced photos out of /photos/_incoming/<source>/ into the
year/date library layout, dedup against existing photos by file hash, and
archive the source files so the next run only touches what arrived since.

Designed for a daily cron driven by Syncthing-style phone backups:

    /photos/_incoming/matt/...        # Android camera roll via Syncthing
    /photos/_incoming/wife/...        # iPhone camera roll via Möbius Sync

After a sweep:

    /photos/YYYY/YYYY-MM-DD_phone-matt/IMG_xxxx.jpg          # moved here
    /photos/_incoming/matt/.processed/<original-subpath>     # source archived

`.processed/` is hidden from `find_photos()` because it lives under the
incoming root, which is not part of the indexed library tree.
"""

from __future__ import annotations

import os
import re
import shutil
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Iterable, Iterator, Optional

try:  # POSIX only — the deployment (Linux container) and dev Mac both have it.
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX
    fcntl = None  # type: ignore[assignment]

from .db import PhotoDB
from .exif import extract_exif
from .index import file_hash, is_real_image, JPEG_EXTENSIONS, HEIC_EXTENSIONS, PNG_EXTENSIONS
from .ingest_batches import heartbeat_sweep, set_sweep_status, start_sweep

# Minimum spacing between DB heartbeat writes during the move loop, so the
# extra UPDATE stays negligible against the per-file work (hashing + move).
_HEARTBEAT_INTERVAL_S = 1.0

# Phones produce JPEG (Android default) and HEIC (iPhone default). These are
# the types we CLIP-index, plus PNG (screenshots, exports, edits added from
# the /upload page). Camera SD cards also bring RAW + video — we relocate
# those into the library too (so every file lands on the NAS) but never index
# them. See `_iter_source_files` / the photo-vs-companion split in the loop.
INGEST_EXTENSIONS = JPEG_EXTENSIONS | HEIC_EXTENSIONS | PNG_EXTENSIONS

# Companion media: moved into the dated library folder but NOT indexed (no DB
# row, no CLIP). RAW carries EXIF (so it date-routes + co-locates with its
# JPEG); video usually doesn't, so it falls back to file mtime.
RAW_EXTENSIONS = {
    ".arw", ".cr2", ".cr3", ".nef", ".nrw", ".dng", ".raf", ".rw2",
    ".orf", ".pef", ".srw", ".raw", ".rwl", ".sr2",
}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".avi", ".mts", ".m2ts", ".3gp"}
COMPANION_EXTENSIONS = RAW_EXTENSIONS | VIDEO_EXTENSIONS

# Everything ingest will physically relocate out of _incoming/.
ALL_MEDIA_EXTENSIONS = INGEST_EXTENSIONS | COMPANION_EXTENSIONS

# Subfolder inside each <source>/ where processed sources are archived.
# Leading dot keeps it out of phone-side galleries that re-scan the folder.
ARCHIVE_DIRNAME = ".processed"

# Folder used when neither EXIF date nor mtime yields anything sensible.
# Should be exceptionally rare for phone-sourced media.
UNDATED_DIRNAME = "_undated"

# Cross-process mutex for the sweep, held for the duration of one run. Lives
# next to the DB (the /data volume both the web container and the throwaway
# `compose run` ingest container share), NOT under _incoming/ — that tree is a
# Syncthing receive-only folder where a stray file shows up as a local change.
LOCKFILE_NAME = ".ingest-incoming.lock"

# A source label like 'ILCE-7RM6' / 'ILCE-7M4' / 'EOS R5' is an EXIF camera
# model (the SD-card import path names _incoming/<model>/ subdirs after the
# body). Those land in YYYY-MM-DD_<model>/ — no 'phone-' prefix. Human source
# labels like 'matt' / 'wife' (Syncthing phone roll) stay phone-<source>/.
# Discriminator: all-caps alnum token containing at least one digit.
_CAMERA_MODEL_RE = re.compile(r"^[A-Z0-9][A-Z0-9 ._-]*$")

# Fallback label the SD-card importer uses for media with no readable camera
# model (mostly video). Treated as bare so it doesn't masquerade as a phone
# roll (`_phone-unknown-camera`).
_DEFAULT_BARE_SOURCES = frozenset({"unknown-camera"})


class IngestAlreadyRunning(RuntimeError):
    """Another `ingest-incoming` sweep is already holding the lock.

    Two concurrent sweeps walk the same file list and move files out from under
    each other, so the second one crashes on a file the first already archived.
    Refusing to start is the fix; the caller should just wait for the running
    sweep (nothing is missed — the next run picks up whatever is left).
    """


@contextmanager
def _no_lock() -> Iterator[None]:
    """No-op stand-in for `_sweep_lock` (dry runs write nothing)."""
    yield None


def _read_lock_holder(fd: int) -> str:
    """The job name a `_sweep_lock` holder wrote, or a generic fallback.

    The file is `<pid> <holder> <started-utc>`. A lockfile written before the
    holder was recorded holds only a pid, so that reads as the generic label.
    """
    try:
        os.lseek(fd, 0, os.SEEK_SET)
        parts = os.read(fd, 512).decode("utf-8", "replace").split()
    except OSError:
        parts = []
    if len(parts) >= 2:
        return parts[1] + (f" (since {parts[2]})" if len(parts) >= 3 else "")
    return "ingest-incoming or another library-moving job"


@contextmanager
def _sweep_lock(db_path: str,
                holder: str = "ingest-incoming") -> Iterator[Optional[Path]]:
    """Hold an exclusive `flock` for one sweep; raise if another holds it.

    `flock` is per open-file-description and released by the kernel when the
    process exits, so a crashed/killed sweep never leaves a stale lock behind
    (unlike a PID file). It works across containers because the lockfile is one
    inode on the shared /data volume.

    It is not only ingest's: `unwrap-zip-videos --apply` and
    `refile-unknown-camera --apply` hold it too, because they move library
    files. `holder` names the job so a refusal can say which one it waited on
    (2026-10-18: an unwrap run was reported as "an ingest sweep is running").

    The file is opened WITHOUT truncating and rewritten only once the lock is
    ours. Opening it with "w" let every refused contender wipe the holder's
    record before learning it had lost.

    If the lockfile can't be created (read-only dir, no fcntl), the sweep runs
    unguarded rather than failing — losing the mutex is better than losing the
    daily ingest.
    """
    lock_path = Path(db_path).expanduser().resolve().parent / LOCKFILE_NAME
    if fcntl is None:
        yield None
        return
    try:
        fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT, 0o644)
    except OSError as exc:
        print(f"  [ingest] WARNING: no lockfile at {lock_path} ({exc}) — "
              f"running without a concurrency guard")
        yield None
        return
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise IngestAlreadyRunning(
                f"{_read_lock_holder(fd)} is already running "
                f"(lock held on {lock_path}) — wait for it to finish"
            ) from None
        started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        os.ftruncate(fd, 0)
        os.lseek(fd, 0, os.SEEK_SET)
        os.write(fd, f"{os.getpid()} {holder.replace(' ', '-')} {started}\n"
                 .encode())
        yield lock_path
    finally:
        os.close(fd)  # closing the fd releases our flock (and only ours)


def sweep_lock_holder(db_path: str) -> Optional[str]:
    """Which job holds `_sweep_lock` right now, or None if nobody does.

    Same probe as `sweep_lock_held`; use this one to word a refusal.
    """
    if fcntl is None or not db_path:
        return None
    lock_path = Path(db_path).expanduser().resolve().parent / LOCKFILE_NAME
    try:
        fd = os.open(str(lock_path), os.O_RDONLY)
    except OSError:
        return None
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except OSError:
            return _read_lock_holder(fd)
        fcntl.flock(fd, fcntl.LOCK_UN)
        return None
    finally:
        os.close(fd)


def sweep_lock_held(db_path: str) -> bool:
    """Is an `ingest-incoming` sweep holding `_sweep_lock` right now?

    For background jobs that must YIELD to ingest (the sharpness backfill —
    the 2026-09-19 disk-starvation incident) without ever blocking it. A
    PROBE, not a hold: takes a shared non-blocking `flock` on the same lockfile
    and drops it at once. Holding it for the duration instead would make the
    04:00 ingest cron fail with `IngestAlreadyRunning`, which is exactly
    backwards. The probe window is microseconds; a sweep starting inside it
    would see its `LOCK_EX|LOCK_NB` refused once and retry on its next run.

    Never creates the lockfile (a missing file means no sweep has run with it
    here), and answers False when `fcntl` is unavailable — the same "losing the
    mutex beats losing the job" rule `_sweep_lock` follows.
    """
    if fcntl is None or not db_path:
        return False
    lock_path = Path(db_path).expanduser().resolve().parent / LOCKFILE_NAME
    try:
        fd = os.open(str(lock_path), os.O_RDONLY)
    except OSError:
        return False
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except OSError:
            return True
        fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    finally:
        os.close(fd)


def _looks_like_camera_model(source: str) -> bool:
    """Heuristic: uppercase alnum model code with a digit (e.g. 'ILCE-7RM6').

    Phone source labels ('matt', 'wife') contain lowercase letters, so they
    fail this and keep the 'phone-' prefix.
    """
    return bool(_CAMERA_MODEL_RE.match(source)) and any(c.isdigit() for c in source)


def _folder_suffix(source: str,
                   bare_sources: Optional[Iterable[str]] = None,
                   phone_sources: Optional[Iterable[str]] = None) -> str:
    """Dated/undated folder suffix for one source label.

    Precedence: explicit phone_sources (force 'phone-') > explicit
    bare_sources (force bare) > camera-model heuristic > default 'phone-'.
    """
    bare = set(bare_sources or ())
    phone = set(phone_sources or ())
    if source in phone:
        return f"phone-{source}"
    if source in bare or source in _DEFAULT_BARE_SOURCES or _looks_like_camera_model(source):
        return source
    return f"phone-{source}"


def _file_suffix(source: str, source_suffix: str, meta: dict) -> str:
    """Folder suffix for ONE file: the source's, unless the source is only a fallback.

    'unknown-camera' means the importer could not read a model, not that there
    isn't one. The Windows importer asks the shell property store, which has no
    codec for a new body's RAWs — so every ILCE-7RM6 .ARW arrived as
    'unknown-camera' and was filed away from its own JPEG. The file's EXIF is
    already in hand here, so believe it.

    Only the fallback label defers to EXIF. A person's label ('nicole') is whose
    camera roll it is whatever body took the shot, and a named model dir was
    chosen deliberately. The model must pass the same camera-model shape check
    as a source label, which also keeps path separators out of a folder name.
    """
    if source not in _DEFAULT_BARE_SOURCES:
        return source_suffix
    model = " ".join(str(meta.get("camera_model") or "").split())
    if model and _looks_like_camera_model(model):
        return model
    return source_suffix


def _iter_source_files(source_root: Path) -> list[Path]:
    """Yield every media file under one source dir, excluding the archive folder.

    Includes photos (JPEG/HEIC), RAW, and video — the photo-vs-companion split
    happens in the ingest loop. Non-media (Sony db sidecars, AppleDouble, etc.)
    is left in place.
    """
    out: list[Path] = []
    for root, dirs, files in os.walk(source_root):
        dirs[:] = [d for d in dirs if d != ARCHIVE_DIRNAME]
        for fname in sorted(files):
            if fname.startswith("._"):
                continue
            ext = Path(fname).suffix.lower()
            if ext not in ALL_MEDIA_EXTENSIONS:
                continue
            out.append(Path(root) / fname)
    return out


def scan_incoming(incoming_root: str) -> dict:
    """Classify every file under _incoming/<source>/ by ingest disposition.

    A *cheap* read-only preview of what the next `ingest-incoming` sweep will do
    — a directory walk plus a 12-byte magic-byte read per image-extension file.
    It does NOT hash or read EXIF, so unlike the full `--dry-run` sweep it can't
    tell a genuinely-new photo from one that will dedup against an existing
    `photos.file_hash`; both count as ``staged``. That split needs the hash
    sweep. Being cheap, this is safe to call from a web request on every poll.

    Returns per-source + total counts across four disposition buckets:

      - ``staged``    — JPEG/HEIC whose content is a decodable image. Gets a
                        ``photos`` row + CLIP embedding on the next sweep (unless
                        it dedups away).
      - ``blocked``   — image *extension* but the content is NOT a decodable
                        image (e.g. a ZIP-wrapped iOS Live Photo saved as .JPG).
                        Relocated as a move-only companion, never searchable.
      - ``companion`` — RAW/video. Moved into the dated library folder so it
                        reaches the NAS, but never indexed (no DB row, no CLIP).
      - ``other``     — non-media (Sony sidecars, .aae edits, etc.). Left in
                        place entirely; ``ingest-incoming`` never touches it.

    Shape::

        {
          "incoming_root": str, "exists": bool,
          "sources": { "<source>": {staged, blocked, companion, other,
                                    total, bytes}, ... },
          "totals":  {staged, blocked, companion, other, total, bytes},
        }
    """
    incoming = Path(incoming_root).resolve()
    _zero = lambda: {"staged": 0, "blocked": 0, "companion": 0, "other": 0,
                     "total": 0, "bytes": 0}
    result: dict = {"incoming_root": str(incoming), "exists": incoming.is_dir(),
                    "sources": {}, "totals": _zero()}
    if not incoming.is_dir():
        return result

    sources = [p for p in sorted(incoming.iterdir())
               if p.is_dir() and not p.name.startswith(".")]
    totals = result["totals"]
    for source_root in sources:
        counts = _zero()
        for root, dirs, files in os.walk(source_root):
            dirs[:] = [d for d in dirs if d != ARCHIVE_DIRNAME]
            for fname in sorted(files):
                # Skip AppleDouble sidecars (._*) and other hidden clutter
                # (.DS_Store, Thumbs.db) — never user media, so counting them as
                # "cannot ingest" would just be noise.
                if fname.startswith("."):
                    continue
                fpath = Path(root) / fname
                ext = fpath.suffix.lower()
                if ext in INGEST_EXTENSIONS:
                    bucket = "staged" if is_real_image(str(fpath)) else "blocked"
                elif ext in COMPANION_EXTENSIONS:
                    bucket = "companion"
                else:
                    bucket = "other"
                counts[bucket] += 1
                counts["total"] += 1
                try:
                    counts["bytes"] += fpath.stat().st_size
                except OSError:
                    pass
        result["sources"][source_root.name] = counts
        for k in totals:
            totals[k] += counts[k]
    return result


def _parse_date_taken(exif_value: Optional[str]) -> Optional[datetime]:
    """extract_exif returns 'YYYY-MM-DD HH:MM:SS' (already normalized)."""
    if not exif_value:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(exif_value, fmt)
        except ValueError:
            continue
    return None


def _target_dir(photo_root: Path, suffix: str, taken: Optional[datetime]) -> Path:
    """Compute the year/date subfolder for one photo.

    YYYY-MM-DD_<suffix>/ keeps origin visible at the path level, matching the
    M20 Takeout convention of `_gphotos` suffixes. `suffix` is precomputed by
    `_folder_suffix` (e.g. 'phone-matt' for phones, 'ILCE-7RM6' for cameras).
    """
    if taken is None:
        return photo_root / UNDATED_DIRNAME / suffix
    return photo_root / f"{taken.year:04d}" / f"{taken.strftime('%Y-%m-%d')}_{suffix}"


def _unique_target_path(target_dir: Path, filename: str) -> Path:
    """Avoid clobbering an unrelated file at the same DSC name."""
    candidate = target_dir / filename
    if not candidate.exists():
        return candidate
    stem = Path(filename).stem
    ext = Path(filename).suffix
    n = 1
    while True:
        candidate = target_dir / f"{stem}_{n}{ext}"
        if not candidate.exists():
            return candidate
        n += 1


def _archive_path(source_root: Path, src_file: Path) -> Path:
    """Where a successfully-processed source file gets moved to."""
    rel = src_file.relative_to(source_root)
    return source_root / ARCHIVE_DIRNAME / rel


def ingest_incoming(
    incoming_root: str,
    photo_root: str,
    db_path: str,
    dry_run: bool = False,
    bare_sources: Optional[Iterable[str]] = None,
    phone_sources: Optional[Iterable[str]] = None,
) -> dict:
    """Sweep every direct subdir of incoming_root into photo_root/YYYY/...

    Each direct subdir under incoming_root is treated as one "source" label.
    Anything else at the top level is ignored.

    `bare_sources` forces the bare `_<source>/` folder suffix (no 'phone-'
    prefix); `phone_sources` forces the `_phone-<source>/` suffix. Sources not
    listed in either fall back to the camera-model heuristic (`_folder_suffix`).

    Photos (JPEG/HEIC) are deduped against `photos.file_hash`, moved into the
    dated library folder, and their folder is queued for CLIP indexing. RAW +
    video are "companions": moved into the same dated folder so every file
    reaches the NAS, but never added to the DB or indexed. Companions dedup
    against the destination (same name + same hash already present) since they
    have no DB row.

    Only one sweep may run at a time (cross-process `flock`); a second one
    raises `IngestAlreadyRunning` instead of racing the first for the same
    files. `dry_run` skips the lock — it writes nothing, so previewing while a
    sweep runs is safe.

    Returns a stats dict:
        {
          "sources": {
            <source>: {
              "scanned": int, "imported": int, "deduped": int,
              "companions_moved": int, "companions_deduped": int,
              "vanished": int, "errors": int, "new_dirs": [str, ...],
            }, ...
          },
          "totals": {"scanned", "imported", "deduped", "companions_moved",
                     "companions_deduped", "vanished", "errors"},
          "dry_run": bool,
          "run_id": str | None,
        }

    `vanished` counts files that disappeared between the directory walk and the
    move — the importer or a phone sync still writing into _incoming/. They are
    skipped, never fatal, and picked up by the next sweep if they reappear.

    `run_id` identifies the `ingest_sweeps` row this call created (see
    `photosearch/ingest_batches.py`), so a status page can tell running /
    stalled / done without walking the filesystem. A sweep row is created
    lazily — only once a file is actually moved or archived, and never on a
    `dry_run` — so a no-op sweep (empty `_incoming/`, or a preview) leaves
    `run_id` as None and writes no row. The row is left in status 'moving' on
    a normal return; the caller (`cli.py:ingest_incoming_cmd`) advances it
    through 'indexing' / 'registered' once it has run the post-move index
    pass. A crash partway through re-raises after stamping the row 'failed'
    so it never sits as a phantom 'moving' row.
    """
    incoming = Path(incoming_root).resolve()
    photo_dir = Path(photo_root).resolve()
    if not incoming.is_dir():
        raise FileNotFoundError(f"incoming_root not found: {incoming}")
    if not photo_dir.is_dir():
        raise FileNotFoundError(f"photo_root not found: {photo_dir}")

    sources = [p for p in sorted(incoming.iterdir())
               if p.is_dir() and not p.name.startswith(".")]

    per_source: dict[str, dict] = {}
    _zero = lambda: {"scanned": 0, "imported": 0, "deduped": 0,
                     "companions_moved": 0, "companions_deduped": 0,
                     "videos_registered": 0,
                     "non_image_reclassified": 0, "vanished": 0, "errors": 0}
    totals = _zero()

    # Content hashes already relocated by THIS sweep, hash -> destination.
    # The DB-hash dedup below can't see them: ingest never inserts photo rows
    # itself (the follow-up index_directory pass does, after every source has
    # been swept), so two copies of one photo under two source labels would
    # both look new and both land in the library. That is exactly how a
    # truncated 'LCE-7RM6' importer label produced 236 duplicate files
    # alongside their 'ILCE-7RM6' originals. First source wins (sorted order).
    seen_hashes: dict[str, Path] = {}

    # Sweep-progress bookkeeping (schema v30 `ingest_sweeps`). The row is
    # created lazily — see the `run_id` docstring above — and heartbeats are
    # throttled so this adds negligible cost to the move loop.
    run_id: Optional[str] = None
    sweep_files_seen = 0
    sweep_files_moved = 0
    last_heartbeat = 0.0

    # A dry run touches nothing, so it doesn't need (or take) the mutex.
    lock = _sweep_lock(db_path) if not dry_run else _no_lock()
    with lock, PhotoDB(db_path) as db:

        def _start_sweep_if_needed() -> None:
            nonlocal run_id
            if run_id is None and not dry_run:
                # Progress telemetry must never take the sweep down. If the
                # sweep row can't be created (busy timeout, disk error),
                # leave run_id None -- _heartbeat below is then a no-op for
                # the rest of the run -- and let the move loop continue.
                try:
                    run_id = start_sweep(db)
                except Exception as exc:
                    print(f"  WARNING: start_sweep failed, continuing without "
                          f"progress tracking: {exc}")

        def _heartbeat(force: bool = False) -> None:
            nonlocal last_heartbeat
            if run_id is None:
                return
            now = time.monotonic()
            if not force and (now - last_heartbeat) < _HEARTBEAT_INTERVAL_S:
                return
            # Same swallow-and-log guard as _start_sweep_if_needed -- a
            # heartbeat write failing (busy timeout, disk error) must not
            # abort the move loop.
            try:
                heartbeat_sweep(db, run_id, files_seen=sweep_files_seen,
                                files_moved=sweep_files_moved)
            except Exception as exc:
                print(f"  WARNING: heartbeat_sweep failed, continuing: {exc}")
            last_heartbeat = now

        try:
            for source_root in sources:
                source = source_root.name
                suffix = _folder_suffix(source, bare_sources, phone_sources)
                stats = _zero()
                stats["new_dirs"] = []
                new_dirs: set[Path] = set()

                for src_file in _iter_source_files(source_root):
                    stats["scanned"] += 1
                    sweep_files_seen += 1
                    # The listing is a snapshot; the SD-card importer / phone sync
                    # may still be writing (and moving) files under _incoming/. A
                    # file that's gone by the time we reach it is skipped, not an
                    # error, and certainly not fatal to the rest of the sweep.
                    if not src_file.exists():
                        stats["vanished"] += 1
                        _heartbeat()
                        continue
                    is_photo = src_file.suffix.lower() in INGEST_EXTENSIONS
                    # Videos are still companions (moved, never indexed by the
                    # CLIP pass) but since schema v35 they get a `photos` row
                    # (media_type='video') — so they dedup against the DB too.
                    is_video = src_file.suffix.lower() in VIDEO_EXTENSIONS
                    # An image-extension file whose content isn't a decodable image
                    # (e.g. a ZIP-wrapped iOS Live Photo saved as .JPG) is moved into
                    # the library like a companion but never gets a DB row / CLIP pass
                    # — those rows can't be embedded and re-cycle the clip queue forever.
                    if is_photo and not is_real_image(str(src_file)):
                        is_photo = False
                        stats["non_image_reclassified"] += 1
                    try:
                        h = file_hash(str(src_file))
                    except Exception as exc:
                        stats["errors"] += 1
                        print(f"  [{source}] HASH FAIL {src_file.name}: {exc}")
                        _heartbeat()
                        continue

                    # Same bytes already relocated earlier in this sweep (usually a
                    # second source label for the same camera). Archive the copy
                    # instead of landing it in the library a second time.
                    if h in seen_hashes:
                        stats["deduped" if is_photo else "companions_deduped"] += 1
                        if not dry_run:
                            _start_sweep_if_needed()
                            _archive(source_root, src_file, source, stats)
                        _heartbeat()
                        continue

                    if is_photo or is_video:
                        # Dedup by content hash against the photos table. The
                        # file_hash column has been populated on every newly-indexed
                        # photo for a long time; an older un-hashed match would just
                        # route as a new import, which is safe but slightly redundant.
                        existing = db.conn.execute(
                            "SELECT id, filepath FROM photos WHERE file_hash = ? LIMIT 1",
                            (h,),
                        ).fetchone()
                        if existing is not None:
                            stats["deduped" if is_photo else "companions_deduped"] += 1
                            if not dry_run:
                                _start_sweep_if_needed()
                                _archive(source_root, src_file, source, stats)
                            _heartbeat()
                            continue

                    # Date routing. extract_exif is photo-oriented and may not read
                    # a date from video — fall back to file mtime so videos still
                    # land in a dated folder instead of _undated.
                    try:
                        meta = extract_exif(str(src_file))
                    except Exception:
                        meta = {}
                    taken = (_parse_date_taken(meta.get("date_taken"))
                             or _parse_date_taken(meta.get("date_created")))
                    if taken is None and not is_photo:
                        # Video rarely carries EXIF — use file mtime so it still
                        # lands in a dated folder. Photos keep the original behavior
                        # (no date → _undated) so a truly-dateless photo is visible.
                        try:
                            taken = datetime.fromtimestamp(src_file.stat().st_mtime)
                        except OSError:
                            taken = None

                    tdir = _target_dir(photo_dir, _file_suffix(source, suffix, meta), taken)

                    if not is_photo:
                        # Companion (RAW/video): no DB row to dedup against, so
                        # dedup at the destination — same filename + identical bytes
                        # already there means we've moved this exact file before.
                        cand = tdir / src_file.name
                        if cand.exists():
                            try:
                                same = file_hash(str(cand)) == h
                            except Exception:
                                same = False
                            if same:
                                stats["companions_deduped"] += 1
                                if not dry_run:
                                    _start_sweep_if_needed()
                                    _archive(source_root, src_file, source, stats)
                                _heartbeat()
                                continue

                    target = _unique_target_path(tdir, src_file.name)

                    if dry_run:
                        # Record even on a dry run so the preview counts a
                        # duplicate pair the same way a real sweep would.
                        seen_hashes[h] = target
                        if is_photo:
                            stats["imported"] += 1
                            new_dirs.add(tdir)
                        else:
                            stats["companions_moved"] += 1
                            if is_video:
                                new_dirs.add(tdir)
                        continue

                    try:
                        tdir.mkdir(parents=True, exist_ok=True)
                        shutil.move(str(src_file), str(target))
                    except FileNotFoundError:
                        stats["vanished"] += 1
                        _heartbeat()
                        continue
                    except Exception as exc:
                        stats["errors"] += 1
                        print(f"  [{source}] MOVE FAIL {src_file.name} -> {target}: {exc}")
                        _heartbeat()
                        continue

                    # A file actually moved — this is what starts the sweep row
                    # (see the run_id docstring above): a sweep that only ever
                    # deduped-and-archived still counts (handled above), but a
                    # sweep that found nothing at all never gets here.
                    _start_sweep_if_needed()
                    seen_hashes[h] = target
                    if is_photo:
                        # new_dirs drives the follow-up CLIP index pass. Companion
                        # folders are deliberately left out — RAW/video are never
                        # indexed (a photo from the same shoot adds the dir anyway).
                        new_dirs.add(tdir)
                        stats["imported"] += 1
                    else:
                        stats["companions_moved"] += 1
                        if is_video and _register_moved_video(
                                db, photo_dir, target, h, taken, source):
                            # The folder joins new_dirs so register_batch sees
                            # it. The CLIP index pass that also walks new_dirs
                            # only picks up JPEG/HEIC (index.find_photos), so a
                            # video-only folder costs it nothing.
                            stats["videos_registered"] += 1
                            new_dirs.add(tdir)
                    sweep_files_moved += 1
                    _heartbeat()

                stats["new_dirs"] = sorted(str(p) for p in new_dirs)
                per_source[source] = stats
                for k in totals:
                    totals[k] += stats[k]

            # Always emit a final heartbeat so the last few files aren't lost
            # to the throttle window.
            _heartbeat(force=True)
        except Exception as exc:
            # A crash must never leave a phantom 'moving' row — stamp it
            # failed (if a row was ever created) and re-raise so the caller
            # (cron / the CLI) still sees the failure. The status update
            # itself must not mask the ORIGINAL exception: if set_sweep_status
            # also raises (e.g. the same DB error that caused exc in the
            # first place), swallow that secondary failure and still surface
            # exc — a masked root cause is far harder to debug than a stuck
            # 'failed' status message.
            if run_id is not None:
                try:
                    set_sweep_status(db, run_id, "failed", error=str(exc))
                except Exception as status_exc:
                    print(f"  WARNING: set_sweep_status(failed) also failed: {status_exc}")
            raise

    return {"sources": per_source, "totals": totals, "dry_run": dry_run, "run_id": run_id}


def _register_moved_video(db, photo_dir: Path, target: Path, h: str,
                          taken: Optional[datetime], source: str) -> bool:
    """Give a just-moved video its `photos` row (schema v35).

    Uses the hash ingest already computed and the date the file was routed by
    (provisional — the desktop `video-probe` pass replaces it). Bookkeeping
    must never abort a file-moving sweep: a failure is printed and the
    `register-videos` backfill picks the file up later.
    """
    from .video_registry import register_video
    try:
        if not db.photo_root:
            # Same root the files were routed under, so the stored path is
            # relative like every other row (index_directory would otherwise
            # adopt the first dated folder it is handed as the root).
            db.set_photo_root(str(photo_dir))
        register_video(db, str(target), h,
                       date_taken=taken.strftime("%Y-%m-%d %H:%M:%S") if taken else None)
        return True
    except Exception as exc:
        print(f"  [{source}] VIDEO REGISTER FAIL {target.name}: {exc}")
        return False


def _archive(source_root: Path, src_file: Path, source: str, stats: dict) -> None:
    """`_move_to_archive` that records failures instead of aborting the sweep.

    Archiving is bookkeeping for an already-safe outcome (the photo is in the
    library or was a dedup) — a file that vanished under us, or a permission
    blip, must never take down the remaining thousands of files.
    """
    try:
        _move_to_archive(source_root, src_file)
    except FileNotFoundError:
        stats["vanished"] += 1
    except Exception as exc:
        stats["errors"] += 1
        print(f"  [{source}] ARCHIVE FAIL {src_file.name}: {exc}")


def _move_to_archive(source_root: Path, src_file: Path) -> None:
    """Move a deduped source file into <source>/.processed/ preserving subpath."""
    dest = _archive_path(source_root, src_file)
    dest.parent.mkdir(parents=True, exist_ok=True)
    # If the archive already has a file at this path (e.g. user re-synced the
    # exact same camera roll twice), overwrite — the bytes are identical by
    # definition (we got here via hash match).
    if dest.exists():
        dest.unlink()
    shutil.move(str(src_file), str(dest))
