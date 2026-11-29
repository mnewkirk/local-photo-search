#!/usr/bin/env python3
"""CLI entry point for local-photo-search."""

import warnings
# Suppress FutureWarning from insightface/utils/face_align.py (scikit-image API change).
# Must be set before any imports that might trigger it.
warnings.filterwarnings("ignore", category=FutureWarning, module="insightface")

import json
import logging
import logging.handlers
import os
from pathlib import Path

import click

from photosearch.book import BookStore
from photosearch.db import PhotoDB
from photosearch.index import index_directory
from photosearch.search import (
    search_combined,
    symlink_results,
    make_results_subdir,
)
from photosearch import shutterfly_export as sfx


@click.group()
@click.version_option(version="0.1.0")
@click.pass_context
def cli(ctx):
    """Local photo search — find photos by person, place, description, or color."""
    # Changes this command makes are attributed to it in the per-photo audit log.
    from photosearch import audit
    token = audit.set_context(
        source="cli", intent=f"photosearch {ctx.invoked_subcommand or ''}".strip())
    ctx.call_on_close(lambda: audit.reset_context(token))


# ---------------------------------------------------------------------------
# index
# ---------------------------------------------------------------------------

@cli.command()
@click.argument("photo_dir", type=click.Path(exists=True), required=False, default=None)
@click.option("--collection", "collection_id", type=int, default=None,
              help="Re-index photos in this collection (by ID). Replaces PHOTO_DIR.")
@click.option("--expand-stacks", is_flag=True, default=False,
              help="With --collection, also include other photos from the same stacks.")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB", help="Path to the SQLite database file.")
@click.option("--batch-size", default=8, help="Batch size for CLIP embedding.")
@click.option("--clip", is_flag=True, help="Generate CLIP embeddings (required for semantic search).")
@click.option("--no-colors", is_flag=True, help="Skip dominant color extraction.")
@click.option("--no-geocode", is_flag=True,
              help="Skip the reverse-geocoding stage (loads the GeoNames dataset — "
                   "memory-heavy on the N100; leave it to the maintenance sweep).")
@click.option("--faces", is_flag=True, help="Detect and encode faces.")
@click.option("--force-faces", is_flag=True, help="Clear all face data and re-run detection on every photo.")
@click.option("--force-clip", is_flag=True, help="Clear and regenerate CLIP embeddings for photos in this directory. Use to fix stale embeddings.")
@click.option("--describe", is_flag=True, help="Generate scene descriptions via LLaVA (requires Ollama).")
@click.option("--force-describe", is_flag=True, help="Regenerate descriptions for all photos, even those that already have one.")
@click.option("--describe-model", default="llama3.2-vision", show_default=True, help="Ollama model for descriptions.")
@click.option("--quality", is_flag=True, help="Compute aesthetic quality scores (1–10 scale).")
@click.option("--force-quality", is_flag=True, help="Rescore quality for all photos, even those already scored.")
@click.option("--category-content", is_flag=True, help="Extract content categories from descriptions (text-only LLM).")
@click.option("--force-category-content", is_flag=True, help="Regenerate content categories for all photos.")
@click.option("--category-visual", is_flag=True, help="Extract visual-quality tags from images (vision LLM).")
@click.option("--force-category-visual", is_flag=True, help="Regenerate visual tags for all photos.")
@click.option("--keywords", is_flag=True, help="Extract free-form keywords from descriptions (text-only LLM).")
@click.option("--force-keywords", is_flag=True, help="Regenerate keywords for all photos.")
@click.option("--category-content-model", default="llama3.2:3b", show_default=True,
              help="Ollama model for the category-content pass.")
@click.option("--category-visual-model", default="llava", show_default=True,
              help="Ollama model for the category-visual pass.")
@click.option("--keywords-model", default="llama3.2:3b", show_default=True,
              help="Ollama model for the keywords pass.")
@click.option("--full", is_flag=True, help="Enable all optional pipelines: --faces --describe --quality --category-content --category-visual --keywords.")
@click.option("--verify", is_flag=True, help="Run hallucination verification after indexing (requires descriptions).")
def index(photo_dir, collection_id, expand_stacks, db, batch_size, clip, no_colors, no_geocode, faces,
          force_faces, force_clip, describe, force_describe, describe_model, quality, force_quality,
          category_content, force_category_content, category_visual, force_category_visual,
          keywords, force_keywords, category_content_model, category_visual_model, keywords_model,
          full, verify):
    """Index a directory of photos, or re-index a collection.

    \b
    Directory mode:  photosearch index /photos/2026/2026-04-06 --clip
    Collection mode: photosearch index --collection 2 --describe --force-describe
    Expanded:        photosearch index --collection 2 --expand-stacks --quality
    """
    if not photo_dir and not collection_id:
        raise click.UsageError("Provide PHOTO_DIR or --collection ID.")
    if photo_dir and collection_id:
        raise click.UsageError("Cannot use both PHOTO_DIR and --collection.")
    if expand_stacks and not collection_id:
        raise click.UsageError("--expand-stacks requires --collection.")

    if full:
        clip = True
        faces = True
        describe = True
        quality = True
        category_content = True
        category_visual = True
        keywords = True
    index_directory(
        photo_dir=photo_dir,
        collection_id=collection_id,
        expand_stacks=expand_stacks,
        db_path=db,
        batch_size=batch_size,
        enable_clip=clip or force_clip,
        enable_colors=not no_colors,
        enable_geocode=not no_geocode,
        enable_faces=faces or force_faces,
        force_faces=force_faces,
        force_clip=force_clip,
        enable_describe=describe or force_describe,
        force_describe=force_describe,
        describe_model=describe_model,
        enable_quality=quality or force_quality,
        force_quality=force_quality,
        enable_category_content=category_content or force_category_content,
        force_category_content=force_category_content,
        enable_category_visual=category_visual or force_category_visual,
        force_category_visual=force_category_visual,
        enable_keywords=keywords or force_keywords,
        force_keywords=force_keywords,
        category_content_model=category_content_model,
        category_visual_model=category_visual_model,
        keywords_model=keywords_model,
    )

    if verify and (describe or force_describe or category_content or force_category_content or
                   keywords or force_keywords or category_visual or force_category_visual or full):
        click.echo("\n--- Verification pass ---")
        from photosearch.db import PhotoDB
        from photosearch.verify import verify_photos
        if collection_id:
            photo_db = PhotoDB(db)
        else:
            photo_db = PhotoDB(db, photo_root=photo_dir)
        photos_to_verify = None
        if collection_id:
            photos_to_verify = photo_db.get_collection_photos(collection_id)
        stats = verify_photos(photo_db, photos=photos_to_verify,
                              verify_model="llava", regen_model=describe_model)
        click.echo(f"Verification: {stats['passed']} passed, "
                    f"{stats['regenerated']} regenerated, {stats['failed']} failed")


# ---------------------------------------------------------------------------
# search
# ---------------------------------------------------------------------------

@cli.command()
@click.option("--query", "-q", help="Semantic search query (natural language).")
@click.option("--person", "-p", help="Search by person name.")
@click.option("--place", help="Search by place name.")
@click.option("--color", "-c", help="Search by dominant color (name or #hex).")
@click.option("--face", type=click.Path(exists=True), help="Search by reference face image.")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB", help="Path to the SQLite database file.")
@click.option("--limit", "-n", default=10, help="Max number of results.")
@click.option("--results-dir", default="results", help="Base directory for result subfolders.")
@click.option("--no-results", is_flag=True, help="Don't write a results folder.")
@click.option("--json-output", is_flag=True, help="Output results as JSON.")
@click.option("--min-score", default=-0.25, show_default=True,
              help="Minimum CLIP similarity score to return a result (-1 to 1). "
                   "Raise toward 0 for stricter matching; lower to be more permissive.")
@click.option("--min-quality", type=float, default=None,
              help="Minimum aesthetic quality score (1–10). "
                   "Try 5.0 for good photos, 6.0 for excellent, 7.0 for outstanding.")
@click.option("--sort-quality", is_flag=True, help="Sort results by aesthetic quality (highest first) instead of relevance.")
@click.option("--debug", is_flag=True, help="Write step-by-step search log to debug.log in the results folder.")
@click.option("--tag-match", type=click.Choice(["dict", "tags", "both"]), default="both",
              show_default=True, help="Text matching mode: dict (term expansion), tags (LLM tags), both (take best).")
@click.option("--date", "date_exact", default=None,
              help="Filter by date: YYYY, YYYY-MM, or YYYY-MM-DD. Also supports natural language in --query.")
@click.option("--from", "date_from", default=None,
              help="Filter photos taken on or after this date (YYYY-MM-DD or YYYY-MM).")
@click.option("--to", "date_to", default=None,
              help="Filter photos taken on or before this date (YYYY-MM-DD or YYYY-MM).")
@click.option("--location", "-l", default=None,
              help="Filter by location/place name (matched against geocoded place names).")
def search(query, person, place, color, face, db, limit, results_dir, no_results, json_output, min_score,
           min_quality, sort_quality, debug, tag_match, date_exact, date_from, date_to, location):
    """Search indexed photos."""
    # When --debug is used, capture log lines in a buffer (written to file later).
    debug_handler = None
    if debug:
        debug_handler = logging.handlers.MemoryHandler(capacity=100000, flushLevel=logging.CRITICAL)
        debug_handler.setFormatter(logging.Formatter("%(message)s"))
        search_logger = logging.getLogger("photosearch.search")
        search_logger.setLevel(logging.INFO)
        search_logger.addHandler(debug_handler)

    # Resolve --date into --from / --to range
    if date_exact:
        from photosearch.date_parse import _parse_single_date
        parsed = _parse_single_date(date_exact)
        if parsed:
            date_from = date_from or parsed[0]
            date_to = date_to or parsed[1]
        else:
            click.echo(f"Could not parse date: {date_exact}")
            return

    if not any([query, person, place, color, face, min_quality is not None,
                date_from, date_to, location]):
        click.echo("Please provide at least one search criterion. See --help for options.")
        return

    with PhotoDB(db) as photo_db:
        results = search_combined(
            db=photo_db,
            query=query,
            color=color,
            place=place,
            person=person,
            face_image=face,
            limit=limit,
            min_score=min_score,
            min_quality=min_quality,
            sort_quality=sort_quality,
            debug=debug,
            tag_match=tag_match,
            date_from=date_from,
            date_to=date_to,
            location=location,
        )

        if not results:
            click.echo("No matching photos found.")
            return

        # Always show the summary table in the CLI
        click.echo(f"\nFound {len(results)} matching photos:\n")
        has_quality = any(r.get("aesthetic_score") is not None for r in results)
        if has_quality:
            click.echo(f"{'#':<4} {'Filename':<20} {'Date':<22} {'Score':<8} {'Quality':<8} {'Colors'}")
            click.echo("-" * 90)
        else:
            click.echo(f"{'#':<4} {'Filename':<20} {'Date':<22} {'Score':<8} {'Colors'}")
            click.echo("-" * 80)
        for i, r in enumerate(results, 1):
            filename = r.get("filename", "?")
            date = r.get("date_taken", "")[:19] if r.get("date_taken") else ""
            score = f"{r.get('score', 0):.3f}" if "score" in r else ""
            quality = f"{r['aesthetic_score']:.1f}" if r.get("aesthetic_score") is not None else ""
            colors = ""
            if r.get("dominant_colors"):
                try:
                    color_list = json.loads(r["dominant_colors"])
                    colors = " ".join(color_list[:3])
                except (json.JSONDecodeError, TypeError):
                    pass
            if has_quality:
                click.echo(f"{i:<4} {filename:<20} {date:<22} {score:<8} {quality:<8} {colors}")
            else:
                click.echo(f"{i:<4} {filename:<20} {date:<22} {score:<8} {colors}")

        # If --json-output, also print JSON to stdout (for piping)
        if json_output:
            clean = [{k: v for k, v in r.items() if v is not None} for r in results]
            click.echo(json.dumps(clean, indent=2))

        if not no_results and results:
            subfolder = make_results_subdir(
                results_dir,
                {"query": query, "color": color, "place": place, "person": person},
            )
            result_path = symlink_results(results, output_dir=subfolder)
            click.echo(f"\nResults folder: {result_path}")

            # Always write results.json to the results folder
            json_path = os.path.join(result_path, "results.json")
            clean_results = [{k: v for k, v in r.items() if v is not None} for r in results]
            with open(json_path, "w") as f:
                json.dump(clean_results, f, indent=2)
            click.echo(f"JSON results:   {json_path}")

            # Write debug log to file if --debug was used
            if debug and debug_handler:
                debug_log_path = os.path.join(result_path, "debug.log")
                with open(debug_log_path, "w") as f:
                    for record in debug_handler.buffer:
                        f.write(debug_handler.formatter.format(record) + "\n")
                click.echo(f"Debug log:      {debug_log_path}")

        elif debug and debug_handler:
            # --no-results but --debug: dump debug log to a temp location
            debug_log_path = os.path.join(results_dir, "debug.log")
            os.makedirs(results_dir, exist_ok=True)
            with open(debug_log_path, "w") as f:
                for record in debug_handler.buffer:
                    f.write(debug_handler.formatter.format(record) + "\n")
            click.echo(f"Debug log:      {debug_log_path}")


# ---------------------------------------------------------------------------
# add-person
# ---------------------------------------------------------------------------

@cli.command("add-person")
@click.argument("name")
@click.option("--photo", "photos", multiple=True, type=click.Path(exists=True),
              help="Reference photo(s) containing this person's face. Can be repeated.")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB", help="Path to the SQLite database file.")
def add_person(name, photos, db):
    """Register a named person using one or more reference photos.

    \b
    Example:
      python cli.py add-person "Matt" --photo ~/Desktop/matt.jpg
      python cli.py add-person "Matt" --photo photo1.jpg --photo photo2.jpg
    """
    from photosearch.faces import encode_reference_photo, check_available
    from photosearch.db import FACE_DIMENSIONS
    import struct

    try:
        check_available()
    except RuntimeError as e:
        click.echo(str(e))
        return

    with PhotoDB(db) as photo_db:
        # Create or retrieve the person
        existing = photo_db.get_person_by_name(name)
        if existing:
            person_id = existing["id"]
            click.echo(f"Person '{name}' already exists (id={person_id}). Adding new reference(s).")
        else:
            person_id = photo_db.add_person(name)
            click.echo(f"Created person '{name}' (id={person_id}).")

        if not photos:
            click.echo("No reference photos provided. Use --photo to add reference images.")
            click.echo("Run 'match-faces' after adding references to apply them to indexed photos.")
            return

        added = 0
        for photo_path in photos:
            click.echo(f"  Encoding face from: {photo_path}")
            encoding = encode_reference_photo(photo_path)
            if encoding is None:
                click.echo(f"  Skipping — no face found in {photo_path}")
                continue

            # Insert into face_references table
            cur = photo_db.conn.execute(
                "INSERT INTO face_references (person_id, source_path) VALUES (?, ?)",
                (person_id, str(photo_path)),
            )
            ref_id = cur.lastrowid

            # Store encoding in sqlite-vec table
            photo_db.conn.execute(
                "INSERT INTO face_ref_encodings (ref_id, encoding) VALUES (?, ?)",
                (ref_id, struct.pack(f"{FACE_DIMENSIONS}f", *encoding)),
            )
            photo_db.conn.commit()
            added += 1
            click.echo(f"  ✓ Reference added.")

        if added:
            click.echo(f"\nAdded {added} reference(s) for '{name}'.")
            click.echo("Now run: python cli.py match-faces")


# ---------------------------------------------------------------------------
# add-persons  (batch version — reads a YAML config, one model load)
# ---------------------------------------------------------------------------

@cli.command("add-persons")
@click.option("--config", "config_path", required=True, type=click.Path(exists=True),
              help="Path to a YAML file mapping person names to reference photo paths.")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB", help="Path to the SQLite database file.")
def add_persons(config_path, db):
    """Register multiple persons from a YAML config — one model load, all at once.

    \b
    Config format (references.yml):
      Matt:
        - /references/matt_reference.jpg
      Calvin:
        - /references/calvin_reference.jpg
        - /references/calvin_reference2.JPG

    \b
    Example (Docker on NAS):
      docker compose -f docker-compose.nas.yml run --rm \\
        -v /home/user/references:/references:ro \\
        photosearch add-persons --config /references/references.yml
    """
    import struct
    try:
        import yaml
    except ImportError:
        click.echo("PyYAML is required: pip install pyyaml")
        return

    from photosearch.faces import encode_reference_photo, check_available, _get_face_app
    from photosearch.db import FACE_DIMENSIONS

    try:
        check_available()
    except RuntimeError as e:
        click.echo(str(e))
        return

    with open(config_path) as f:
        config = yaml.safe_load(f)

    if not config or not isinstance(config, dict):
        click.echo("Config file is empty or not a valid YAML mapping.")
        return

    # Load the model once before processing anyone
    click.echo("Loading InsightFace model (buffalo_l)...")
    _get_face_app()
    click.echo("")

    with PhotoDB(db) as photo_db:
        total_added = 0
        for name, photos in config.items():
            if not photos:
                click.echo(f"[{name}] No photos listed — skipping.")
                continue

            click.echo(f"[{name}]")

            existing = photo_db.get_person_by_name(name)
            if existing:
                person_id = existing["id"]
                click.echo(f"  Person already exists (id={person_id}). Adding new reference(s).")
            else:
                person_id = photo_db.add_person(name)
                click.echo(f"  Created person (id={person_id}).")

            added = 0
            for photo_path in photos:
                click.echo(f"  Encoding: {photo_path}")
                encoding = encode_reference_photo(str(photo_path))
                if encoding is None:
                    click.echo(f"  ✗ No face found — skipping.")
                    continue

                cur = photo_db.conn.execute(
                    "INSERT INTO face_references (person_id, source_path) VALUES (?, ?)",
                    (person_id, str(photo_path)),
                )
                ref_id = cur.lastrowid
                photo_db.conn.execute(
                    "INSERT INTO face_ref_encodings (ref_id, encoding) VALUES (?, ?)",
                    (ref_id, struct.pack(f"{FACE_DIMENSIONS}f", *encoding)),
                )
                photo_db.conn.commit()
                added += 1
                click.echo(f"  ✓ Reference added.")

            click.echo(f"  → {added} reference(s) added for '{name}'.\n")
            total_added += added

    click.echo(f"Done. {total_added} total reference(s) added.")
    click.echo("Now run: python cli.py match-faces")


# ---------------------------------------------------------------------------
# match-faces
# ---------------------------------------------------------------------------

@cli.command("video-match-margin-report")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB", help="Path to the SQLite database file.")
@click.option("--tolerance", type=float, default=None, help="Default: faces.MATCH_TOLERANCE (1.15).")
@click.option("--margin", type=float, default=None,
              help="Default: faces.VIDEO_MATCH_MARGIN (0.15; PHOTOSEARCH_VIDEO_MATCH_MARGIN).")
@click.option("--json", "as_json", is_flag=True, help="Print the raw counts as JSON.")
def video_match_margin_report(db, tolerance, margin, as_json):
    """READ-ONLY: what the video-face margin rule changes.

    The strict matcher names a VIDEO face only when its best person is within
    tolerance AND the nearest other person is >= margin farther. This opens
    the DB mode=ro and counts, for video faces: currently strict-named ones the
    rule would keep / unname / rename (hypothetical — the matcher never touches
    a named face), and unnamed matchable ones the old rule would name but the
    new rule leaves unnamed (what the nightly sweep will now decline).
    """
    import json as _json
    from photosearch import faces as F
    from photosearch.model_eval import open_db_readonly

    conn = open_db_readonly(db)
    try:
        r = F.video_match_margin_report(
            conn, F.MATCH_TOLERANCE if tolerance is None else tolerance,
            F.VIDEO_MATCH_MARGIN if margin is None else margin)
    finally:
        conn.close()
    if as_json:
        click.echo(_json.dumps(r, indent=1))
        return
    click.echo(f"video faces: {r['video_faces']:,}  (tolerance {r['tolerance']}, margin "
               f"{r['margin']}, {r['reference_people']} people with references)")
    click.echo("named, by source: " + (", ".join(f"{k} {v:,}" for k, v in sorted(r["named"].items()))
                                       or "none"))
    click.echo(f"  strict re-checked: keep {r['strict_keep']:,} · would unname "
               f"{r['strict_would_unname']:,} · would rename {r['strict_would_change']:,} "
               "(hypothetical: the matcher never touches a named face)")
    click.echo(f"unnamed + matchable: {r['unnamed_matchable']:,} — old rule would name "
               f"{r['legacy_would_name']:,}, margin rule names {r['margin_would_name']:,}, "
               f"left unnamed by the margin {r['left_unnamed_by_margin']:,}")
    click.echo(f"rejected (never auto-matched): {r['unnamed_not_matchable']:,}; "
               f"no encoding: {r['no_encoding']:,}")


@cli.command("match-faces")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB", help="Path to the SQLite database file.")
@click.option("--collection", "collection_id", type=int, default=None,
              help="Only match faces in photos belonging to this collection (by ID).")
@click.option("--expand-stacks", is_flag=True, default=False,
              help="With --collection, also include photos from the same stacks.")
@click.option("--tolerance", default=1.15, help="Match tolerance — L2 distance on 512-dim ArcFace vectors (lower = stricter). Default: 1.15")
@click.option("--temporal", is_flag=True, default=False,
              help="After standard matching, propagate identities to nearby unmatched faces "
                   "using EXIF timestamps (same-session context). Safe for family photos; "
                   "use with caution if photos include team sports or uniformed crowds.")
@click.option("--temporal-tolerance", default=1.45,
              help="Looser ArcFace L2 tolerance used for temporal propagation. Default: 1.45")
@click.option("--temporal-window", default=30,
              help="Time window in minutes defining a 'session' for temporal matching. Default: 30")
def match_faces(db, collection_id, expand_stacks, tolerance, temporal, temporal_tolerance, temporal_window):
    """Match unidentified faces against registered persons.

    Run this after 'add-person' to apply name labels to indexed faces.

    \b
    Two-pass matching:
      Pass 1 (always): strict ArcFace distance matching against reference photos.
      Pass 2 (--temporal): looser matching for faces where the best-match person
        appears in a photo taken within --temporal-window minutes, AND their
        ArcFace distance is clearly better than the runner-up. This handles small
        or angled faces that fall just outside the strict threshold when photos
        were taken in the same session (same clothes, same lighting).

    \b
    Use --collection to limit matching to faces in a specific collection:
      photosearch match-faces --collection 2 --temporal
    """
    from photosearch.faces import (
        match_faces_to_persons, match_faces_temporal, check_available,
    )

    try:
        check_available()
    except RuntimeError as e:
        click.echo(str(e))
        return

    with PhotoDB(db) as photo_db:
        photo_ids = None
        if collection_id:
            coll = photo_db.get_collection(collection_id)
            if not coll:
                click.echo(f"Collection {collection_id} not found.")
                return
            photo_ids = photo_db.get_collection_photo_ids(collection_id)
            base_count = len(photo_ids)
            if expand_stacks:
                photo_ids = photo_db.expand_to_stacks(photo_ids)
            if expand_stacks and len(photo_ids) > base_count:
                click.echo(f"Scoping to collection '{coll['name']}' ({base_count} photos, "
                           f"expanded to {len(photo_ids)} with stacks)")
            else:
                click.echo(f"Scoping to collection '{coll['name']}' ({len(photo_ids)} photos)")

        click.echo(f"Matching faces (tolerance={tolerance})...")
        matched = match_faces_to_persons(photo_db, tolerance=tolerance, photo_ids=photo_ids)
        click.echo(f"  Pass 1: matched {matched} face(s) to known persons.")

        if temporal:
            click.echo(
                f"Running temporal propagation "
                f"(tolerance={temporal_tolerance}, window={temporal_window}min)..."
            )
            t_matched = match_faces_temporal(
                photo_db,
                temporal_tolerance=temporal_tolerance,
                window_minutes=temporal_window,
                photo_ids=photo_ids,
            )
            click.echo(f"  Pass 2: matched {t_matched} additional face(s) via session context.")
            matched += t_matched

        click.echo(f"Total: {matched} face(s) matched.")


# ---------------------------------------------------------------------------
# list-persons
# ---------------------------------------------------------------------------

@cli.command("list-persons")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB", help="Path to the SQLite database file.")
def list_persons(db):
    """List all registered persons and their photo counts."""
    with PhotoDB(db) as photo_db:
        rows = photo_db.conn.execute(
            """SELECT p.id, p.name,
                      COUNT(DISTINCT f.photo_id) as photo_count,
                      COUNT(DISTINCT f.id) as face_count
               FROM persons p
               LEFT JOIN faces f ON f.person_id = p.id
               GROUP BY p.id
               ORDER BY p.name"""
        ).fetchall()

        if not rows:
            click.echo("No persons registered. Use 'add-person' to get started.")
            return

        click.echo(f"\n{'ID':<6} {'Name':<24} {'Photos':<10} {'Faces'}")
        click.echo("-" * 50)
        for row in rows:
            click.echo(f"{row['id']:<6} {row['name']:<24} {row['photo_count']:<10} {row['face_count']}")


# ---------------------------------------------------------------------------
# recluster-faces
# ---------------------------------------------------------------------------

@cli.command("recluster-faces")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB", help="Path to the SQLite database file.")
@click.option("--eps", default=None, type=float,
              help="DBSCAN eps (L2 radius on normalized ArcFace vectors). "
                   "Lower = stricter / more clusters. Default: 0.55.")
@click.option("--min-samples", default=None, type=int,
              help="DBSCAN min_samples. Faces with fewer than this many neighbors "
                   "become noise (cluster_id=NULL, hidden from /faces). Default: 3.")
@click.option("--no-session-stacking", is_flag=True, default=False,
              help="Disable the second-pass session-stacking step that groups "
                   "DBSCAN noise points by tight face similarity + time proximity.")
@click.option("--session-eps", default=None, type=float,
              help="L2 cutoff for session-stacking pairs. Default: 0.50.")
@click.option("--session-window", default=None, type=float,
              help="Max minutes between two noise faces to be considered the "
                   "same session. Default: 60.")
@click.option("--min-det-score", default=None, type=float,
              help="Exclude faces with InsightFace detection confidence below this "
                   "threshold from clustering. NULL (pre-v20) rows are grandfathered. "
                   "Default: 0.65.")
@click.option("--min-bbox-edge", default=None, type=int,
              help="Exclude faces whose shorter bbox edge (pixels) is below this "
                   "threshold from clustering. Default: 60.")
@click.option("--dry-run", is_flag=True, default=False,
              help="Compute clusters and print histogram without writing to the DB.")
def recluster_faces(db, eps, min_samples, no_session_stacking, session_eps,
                    session_window, min_det_score, min_bbox_edge, dry_run):
    """Rebuild all unknown face clusters from scratch using global DBSCAN.

    Loads every face with person_id IS NULL, runs DBSCAN over the ArcFace
    embeddings, then optionally runs a second "session-stacking" pass over the
    DBSCAN noise points: faces taken within ``--session-window`` minutes of
    each other whose L2 distance is within ``--session-eps`` get grouped into
    new clusters. This recovers same-person-same-event groups that DBSCAN's
    ``min_samples=3`` rule rejected as noise.

    Noise points that remain after session stacking become NULL cluster_id
    and are hidden from /faces.

    \b
    Important: cluster IDs are fully renumbered on every run, so the
    ignored_clusters table is cleared in the same transaction. Any "ignore"
    decisions on unknown clusters will need to be reapplied after reclustering.
    Named persons (person_id IS NOT NULL) are not touched.
    """
    from photosearch.faces import (
        recluster_unknown_faces, RECLUSTER_EPS, RECLUSTER_MIN_SAMPLES,
        SESSION_STACK_EPS, SESSION_STACK_WINDOW_MINUTES,
        CLUSTER_MIN_DET_SCORE, CLUSTER_MIN_BBOX_EDGE,
    )

    effective_eps = eps if eps is not None else RECLUSTER_EPS
    effective_min = min_samples if min_samples is not None else RECLUSTER_MIN_SAMPLES
    effective_session_eps = session_eps if session_eps is not None else SESSION_STACK_EPS
    effective_session_window = (
        session_window if session_window is not None else SESSION_STACK_WINDOW_MINUTES
    )
    effective_min_det = min_det_score if min_det_score is not None else CLUSTER_MIN_DET_SCORE
    effective_min_edge = min_bbox_edge if min_bbox_edge is not None else CLUSTER_MIN_BBOX_EDGE

    with PhotoDB(db) as photo_db:
        click.echo(
            f"Reclustering unknown faces (eps={effective_eps}, "
            f"min_samples={effective_min}, "
            f"session_stacking={'off' if no_session_stacking else 'on'}, "
            f"min_det_score={effective_min_det}, min_bbox_edge={effective_min_edge}, "
            f"dry_run={dry_run})..."
        )
        summary = recluster_unknown_faces(
            photo_db, eps=effective_eps, min_samples=effective_min, dry_run=dry_run,
            session_stacking=(not no_session_stacking),
            session_eps=effective_session_eps,
            session_window_minutes=effective_session_window,
            min_det_score=effective_min_det,
            min_bbox_edge=effective_min_edge,
        )
        click.echo(f"  Faces processed: {summary['face_count']}")
        click.echo(f"  Clusters formed: {summary['cluster_count']}")
        if not no_session_stacking:
            click.echo(
                f"    of which session-stacked: {summary.get('session_cluster_count', 0)} "
                f"(new clusters from noise)"
            )
        click.echo(f"  Noise (singletons + sparse): {summary['noise_count']}")

        hist = summary["histogram"]
        if hist:
            sizes = sorted(hist.values(), reverse=True)
            top = sizes[:10]
            click.echo(f"  Largest clusters (top 10 sizes): {top}")
            size_buckets = {"2-5": 0, "6-20": 0, "21-100": 0, "100+": 0}
            for s in sizes:
                if s <= 5:
                    size_buckets["2-5"] += 1
                elif s <= 20:
                    size_buckets["6-20"] += 1
                elif s <= 100:
                    size_buckets["21-100"] += 1
                else:
                    size_buckets["100+"] += 1
            click.echo(f"  Size buckets: {size_buckets}")

        if dry_run:
            click.echo("\nDry run — no changes written. Re-run without --dry-run to apply.")
        else:
            click.echo("\nDone. ignored_clusters was cleared; reapply any ignore flags on /faces.")


# ---------------------------------------------------------------------------
# split-cluster
# ---------------------------------------------------------------------------

def _write_face_dedupe_report(decisions, path, nas_url, person, limit=120):
    """HTML gallery of keep-vs-remove FACE crops for the dedupe spot-check.
    Least-confident decisions first (smallest gap) so the riskiest calls are at
    the top. Crops fetched from the NAS face-crop endpoint, base64-embedded."""
    import base64
    import html as _html
    import urllib.request

    # Least-confident (smallest distance gap) first; source-gated decisions
    # (gap=None) are high-confidence, so sort them last.
    shown = sorted(decisions, key=lambda d: d["gap"] if d["gap"] is not None else 1e9)[:limit]
    cache = {}

    def crop(fid):
        if fid not in cache:
            try:
                with urllib.request.urlopen(f"{nas_url}/api/faces/crop/{fid}", timeout=20) as r:
                    cache[fid] = base64.b64encode(r.read()).decode("ascii")
            except Exception:
                cache[fid] = None
        b = cache[fid]
        return (f'<img src="data:image/jpeg;base64,{b}"/>' if b
                else '<div class="missing">no crop</div>')

    rows = []
    for d in shown:
        keep_fid = d["keep"][1]
        keep_html = (f'<div class="face keep">{crop(keep_fid)}'
                     f'<div class="lbl">KEEP · d={d["keep"][0]:.2f} · face {keep_fid}</div></div>')
        rem_html = "".join(
            f'<div class="face remove">{crop(fid)}'
            f'<div class="lbl">REMOVE · d={dist:.2f} · face {fid}</div></div>'
            for dist, fid in d["remove"])
        tag = f'gap {d["gap"]:.2f}' if d.get("gap") is not None else (d.get("rule") or "source")
        rows.append(
            f'<div class="row"><div class="meta">photo {d["photo_id"]}<br>'
            f'{tag}</div>{keep_html}<div class="arrow">vs</div>{rem_html}</div>')

    doc = f"""<!doctype html><html><head><meta charset="utf-8">
<title>{_html.escape(person)} face dedupe spot-check</title><style>
 body{{font:14px system-ui,sans-serif;margin:24px;background:#fafafa;}}
 h1{{font-size:20px;}} .note{{color:#555;margin-bottom:16px;}}
 .row{{display:flex;align-items:center;gap:12px;padding:8px;border-bottom:1px solid #e3e3e3;}}
 .meta{{width:130px;font:12px monospace;color:#666;}}
 .face{{text-align:center;}} .face img{{width:128px;height:128px;object-fit:cover;border-radius:6px;}}
 .keep img{{border:4px solid #2ca02c;}} .remove img{{border:4px solid #d62728;}}
 .lbl{{font:11px monospace;margin-top:3px;}}
 .keep .lbl{{color:#2ca02c;}} .remove .lbl{{color:#d62728;}}
 .arrow{{color:#999;font-weight:bold;}} .missing{{width:128px;height:128px;background:#eee;border-radius:6px;}}
</style></head><body>
<h1>{_html.escape(person)} — face dedupe spot-check</h1>
<div class="note">Showing {len(shown)} of {len(decisions)} confident decisions, least-confident
(smallest gap) FIRST. <b style="color:#2ca02c">Green = KEEP</b> as {_html.escape(person)};
<b style="color:#d62728">Red = UNMATCH</b> (not {_html.escape(person)}). If the green face is
{_html.escape(person)} and the red one isn't, the call is correct.</div>
{''.join(rows)}
</body></html>"""
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(doc)


@cli.command("dedupe-person-faces")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB",
              help="Path to the SQLite database file.")
@click.option("--person", required=True, help="Person name to dedupe.")
@click.option("--references", required=True,
              help="Comma-separated PHOTO ids of known-good reference photos for this "
                   "person (one clear face of them each, ideally spanning their years).")
@click.option("--min-gap", default=0.15, type=float,
              help="Only resolve a double-match when the distance gap between the best "
                   "and 2nd-best candidate face exceeds this (confidence gate).")
@click.option("--apply", is_flag=True, default=False,
              help="Unmatch the losing faces (person_id=NULL). Default: dry-run.")
@click.option("--report", default=None, metavar="PATH",
              help="Write an HTML spot-check gallery of keep-vs-remove FACE crops "
                   "(fetched from PHOTOSEARCH_NAS_URL). Least-confident decisions first.")
def dedupe_person_faces(db, person, references, min_gap, apply, report):
    """Fix photos where 2+ faces are wrongly matched to the SAME person.

    A photo contains a person at most once, so any photo with 2+ faces tagged
    the same person has >=1 false match (usually temporal over-matching that
    propagated the label to another kid at the same event). Using a small set
    of REFERENCE faces (the person's face in the --references photos), keep the
    candidate closest to those references and unmatch the rest — but only when
    the call is confident (gap > --min-gap). Dry-run by default.
    """
    import numpy as np
    with PhotoDB(db) as pdb:
        c = pdb.conn
        prow = c.execute("SELECT id FROM persons WHERE LOWER(name)=LOWER(?)", (person,)).fetchone()
        if not prow:
            click.echo(f"Person '{person}' not found.")
            return
        pid = prow["id"]
        ref_ids = [int(x) for x in references.split(",") if x.strip()]
        R = []
        for rpid in ref_ids:
            for r in c.execute(
                "SELECT e.encoding FROM faces f JOIN face_encodings e ON e.face_id = f.id "
                "WHERE f.photo_id = ? AND f.person_id = ?", (rpid, pid)):
                R.append(np.frombuffer(r["encoding"], dtype=np.float32))
        if not R:
            click.echo("No reference faces for this person in the given photos.")
            return
        R = np.stack(R)
        R = R / np.linalg.norm(R, axis=1, keepdims=True)
        click.echo(f"Reference set: {len(R)} faces of {person} from {len(ref_ids)} photos.")

        def mindist(blob):
            v = np.frombuffer(blob, dtype=np.float32)
            v = v / np.linalg.norm(v)
            return float(np.min(np.linalg.norm(R - v, axis=1)))

        dbl = c.execute(
            "SELECT photo_id FROM faces WHERE person_id = ? "
            "GROUP BY photo_id HAVING COUNT(*) >= 2", (pid,)).fetchall()
        TRUSTED = ("strict", "manual")
        to_unmatch, decisions = [], []
        n_source, n_distance, ambiguous, review = 0, 0, 0, 0
        for row in dbl:
            faces = c.execute(
                "SELECT f.id, f.match_source AS src, e.encoding FROM faces f "
                "JOIN face_encodings e ON e.face_id = f.id "
                "WHERE f.photo_id = ? AND f.person_id = ?", (row["photo_id"], pid)).fetchall()
            ranked = sorted((mindist(f["encoding"]), f["id"], (f["src"] or "")) for f in faces)
            trusted = [r for r in ranked if r[2] in TRUSTED]
            if len(trusted) == 1:
                # One human-verified / strict face → it's the person; the rest are
                # over-matches. Decided by source, no distance needed, no TP risk.
                keep = trusted[0]
                rem = [r for r in ranked if r[1] != keep[1]]
                to_unmatch.extend(r[1] for r in rem)
                decisions.append({"photo_id": row["photo_id"], "gap": None, "rule": "source",
                                  "keep": (keep[0], keep[1]),
                                  "remove": [(r[0], r[1]) for r in rem]})
                n_source += 1
            elif len(trusted) == 0:
                # All temporal → fall back to the reference-distance gap.
                gap = ranked[1][0] - ranked[0][0]
                if gap > min_gap:
                    to_unmatch.extend(r[1] for r in ranked[1:])
                    decisions.append({"photo_id": row["photo_id"], "gap": gap, "rule": "distance",
                                      "keep": (ranked[0][0], ranked[0][1]),
                                      "remove": [(r[0], r[1]) for r in ranked[1:]]})
                    n_distance += 1
                else:
                    ambiguous += 1
            else:
                # 2+ trusted faces — never auto-drop a confident match. Left for
                # resolve-duplicate-persons / manual review.
                review += 1
        click.echo(f"{len(dbl)} photos with 2+ {person} faces → unmatch {len(to_unmatch)} face(s):")
        click.echo(f"  source-gated (1 trusted face, drop temporal extras): {n_source} photo(s)")
        click.echo(f"  distance-gated (all-temporal, gap > {min_gap}):        {n_distance} photo(s)")
        click.echo(f"  ambiguous all-temporal (left unchanged):              {ambiguous} photo(s)")
        click.echo(f"  2+ trusted faces (left for manual review):            {review} photo(s)")
        if report:
            nas = (os.environ.get("PHOTOSEARCH_NAS_URL") or "").rstrip("/")
            if not nas:
                click.echo("  (set PHOTOSEARCH_NAS_URL to fetch face crops for the report)")
            else:
                _write_face_dedupe_report(decisions, report, nas, person)
                click.echo(f"  wrote spot-check gallery: {report}")
        if not apply:
            click.echo("Dry run — no changes written. Re-run with --apply.")
            return
        from photosearch.db import unmatch_faces_as_duplicates
        unmatch_faces_as_duplicates(c, to_unmatch, reason="dedupe_person_faces")
        pdb.conn.commit()
        click.echo(f"Applied: unmatched {len(to_unmatch)} face(s) from {person}. "
                   "Reversible via: photosearch restore-unmatched-faces.")


@cli.command("unmatch-person")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB",
              help="Path to the SQLite database file.")
@click.option("--person", required=True, help="Whose labels to remove.")
@click.option("--source", "sources", multiple=True, default=("temporal",),
              show_default=True,
              help="match_source values to clear. Repeatable.")
@click.option("--date-from", default=None, metavar="YYYY-MM-DD")
@click.option("--date-to", default=None, metavar="YYYY-MM-DD")
@click.option("--min-dist", default=None, type=float,
              help="Only clear faces farther than this from the person's MANUAL "
                   "references. Keeps the minority a bad source got right.")
@click.option("--window-years", default=None, type=float,
              help="Measure each face only against references taken within this "
                   "many years of it (children change). Default: all years.")
@click.option("--snapshot", default=None, metavar="PATH",
              help="Write the exact cleared set to JSON so restore-unmatch can "
                   "undo precisely this sweep. Required with --apply.")
@click.option("--apply", "do_apply", is_flag=True, default=False,
              help="Actually write. Without it this is a preview.")
def unmatch_person(db, person, sources, date_from, date_to, min_dist,
                   window_years, snapshot, do_apply):
    """Bulk-remove one person's labels from a whole match_source.

    The case: `temporal` matching over-tags one kid onto everyone at an event —
    measured ~4% accurate on the soccer shoots — so a person accumulates
    thousands of wrong faces that are not worth adjudicating one at a time.

    Cleared faces are marked 'rejected', NOT NULL, so the next match-faces
    sweep cannot put them straight back (which is exactly what happened on
    2026-09-14). --snapshot makes it reversible by pinned id; prefer that over
    restore-unmatched-faces, which restores every unmatch ever made.

    Run this where the DB is authoritative — on the NAS.

    \b
    Examples:
      photosearch unmatch-person --person Calvin                  # preview
      photosearch unmatch-person --person Calvin --min-dist 1.05 \\
          --snapshot /data/calvin-temporal.json --apply
    """
    import json
    from photosearch import bulk_unmatch

    if do_apply and not snapshot:
        raise click.ClickException(
            "--apply requires --snapshot: this clears thousands of labels and "
            "the snapshot is the only precise undo.")

    with PhotoDB(db) as pdb:
        rows, stats = bulk_unmatch.select(
            pdb, person=person, sources=tuple(sources), date_from=date_from,
            date_to=date_to, min_dist=min_dist, window_years=window_years)

        click.echo(f"{person}: {stats['candidates']} face(s) in "
                   f"{'/'.join(sources)}, {stats['references']} manual "
                   f"reference(s)")
        if stats.get("percentiles"):
            p = stats["percentiles"]
            click.echo(f"  distance to the manual set — p10 {p[10]}, "
                       f"p50 {p[50]}, p90 {p[90]}")
        if min_dist is not None:
            kept = stats["candidates"] - stats["selected"]
            click.echo(f"  gate >{min_dist}: clears {stats['selected']}, "
                       f"keeps {kept} as close enough to be real")
        if not rows:
            click.echo("Nothing to clear.")
            return

        for r in rows[:5]:
            d = "n/a" if r["dist"] is None else f"{r['dist']:.3f}"
            click.echo(f"    face {r['face_id']} (photo {r['photo_id']}, "
                       f"{r['match_source']}, d={d})")
        if len(rows) > 5:
            click.echo(f"    … and {len(rows) - 5} more")

        if not do_apply:
            click.echo(f"\nDry run — would clear {len(rows)} face(s). "
                       f"Re-run with --snapshot PATH --apply to write.")
            return

        with open(snapshot, "w") as fh:
            json.dump({"person": person, "sources": list(sources),
                       "min_dist": min_dist,
                       "faces": [{"face_id": r["face_id"],
                                  "person_id": r["person_id"],
                                  "match_source": r["match_source"]}
                                 for r in rows]}, fh)
        n = bulk_unmatch.apply(pdb, rows)
        click.echo(f"\nCleared {n} face(s), marked 'rejected'. "
                   f"Snapshot: {snapshot}")
        click.echo(f"Undo with: photosearch restore-unmatch --from {snapshot} --apply")


@cli.command("restore-unmatch")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB",
              help="Path to the SQLite database file.")
@click.option("--from", "src", required=True, metavar="PATH",
              help="Snapshot written by unmatch-person --snapshot.")
@click.option("--apply", "do_apply", is_flag=True, default=False)
def restore_unmatch(db, src, do_apply):
    """Undo exactly one unmatch-person sweep, by pinned face id.

    Deliberately narrower than restore-unmatched-faces, which re-applies every
    unmatch ever recorded — including cleanups you meant to keep. Faces labelled
    by hand since the sweep are skipped: this is an undo, not a replay.
    """
    import json
    from photosearch import bulk_unmatch

    with open(src) as fh:
        snap = json.load(fh)
    faces = snap.get("faces", [])
    click.echo(f"Snapshot: {snap.get('person')} · {len(faces)} face(s) · "
               f"sources {'/'.join(snap.get('sources') or [])}")
    if not do_apply:
        click.echo("Dry run — re-run with --apply to restore.")
        return
    with PhotoDB(db) as pdb:
        restored, skipped = bulk_unmatch.restore(pdb, faces)
    click.echo(f"Restored {restored}; skipped {skipped} "
               f"(labelled since, or gone).")


@cli.command("backfill-face-exclusions")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB",
              help="Path to the SQLite database file.")
@click.option("--apply", "do_apply", is_flag=True, default=False,
              help="Write the exclusions. Default: dry-run.")
def backfill_face_exclusions(db, do_apply):
    """Stop the historically de-duplicated faces from churning.

    Creates a face/person exclusion for every `face_dedupe_undo` snapshot whose
    face is still unmatched with match_source='dedupe_unmatched' — the ~5,500
    faces the nightly sweep re-matched and re-stripped every night before v31.
    Idempotent. The v31 migration runs this automatically on first open, so
    this command is for re-checking or for a DB that gained undo rows since.
    """
    from photosearch.db import backfill_exclusions_from_dedupe_undo
    with PhotoDB(db) as pdb:
        n = backfill_exclusions_from_dedupe_undo(pdb.conn, apply=do_apply)
        if not do_apply:
            click.echo(f"{n} exclusion(s) would be created. Re-run with --apply.")
            return
        pdb.conn.commit()
        click.echo(f"Created {n} exclusion(s).")


@cli.command("restore-unmatched-faces")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB",
              help="Path to the SQLite database file.")
@click.option("--apply", is_flag=True, default=False,
              help="Restore the original person_id/match_source. Default: dry-run.")
def restore_unmatched_faces(db, apply):
    """Undo dedupe-person-faces / resolve-duplicate-persons unmatches.

    Restores person_id + match_source from the face_dedupe_undo snapshot for any
    face that is still unmatched (person_id IS NULL). Faces re-assigned to a
    person since the unmatch are left alone. Clears the restored undo rows.
    """
    with PhotoDB(db) as pdb:
        c = pdb.conn
        if not c.execute("SELECT name FROM sqlite_master WHERE type='table' "
                         "AND name='face_dedupe_undo'").fetchone():
            click.echo("Nothing to restore (no face_dedupe_undo table).")
            return
        rows = c.execute(
            "SELECT u.face_id, u.person_id, u.match_source FROM face_dedupe_undo u "
            "JOIN faces f ON f.id = u.face_id WHERE f.person_id IS NULL").fetchall()
        click.echo(f"{len(rows)} unmatched face(s) can be restored to their prior person.")
        if not apply:
            click.echo("Dry run — no changes written. Re-run with --apply.")
            return
        from photosearch.db import clear_face_person_exclusion
        for r in rows:
            c.execute("UPDATE faces SET person_id = ?, match_source = ? WHERE id = ?",
                      (r["person_id"], r["match_source"], r["face_id"]))
            # The restore puts this exact pairing back, so its exclusion is
            # spent — leaving it would make the face permanently unmatchable
            # to the person we just restored it to.
            clear_face_person_exclusion(c, r["face_id"], r["person_id"])
            c.execute("DELETE FROM face_dedupe_undo WHERE face_id = ?", (r["face_id"],))
        pdb.conn.commit()
        click.echo(f"Restored {len(rows)} face(s).")


@cli.command("resolve-duplicate-persons")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB",
              help="Path to the SQLite database file.")
@click.option("--apply", is_flag=True, default=False,
              help="Unmatch the duplicate faces (person_id=NULL). Default: dry-run.")
def resolve_duplicate_persons(db, apply):
    """Enforce the invariant: no photo has the SAME person tagged in 2+ faces.

    A person appears in a photo at most once, so every (photo, person) group with
    2+ faces has >=1 false match. For each such group, keep ONE face and unmatch
    the rest. The keeper is chosen by confidence priority — manual > strict >
    temporal/other — then by detection score, then by face size (bbox area).
    Unmatched faces drop to person_id=NULL (reversible, re-matchable). This is the
    universal safety net (all persons); run the reference-based
    dedupe-person-faces first for precise, curated cleanup. Dry-run by default.
    """
    from collections import Counter
    with PhotoDB(db) as pdb:
        c = pdb.conn
        dups = c.execute(
            "SELECT photo_id, person_id FROM faces WHERE person_id IS NOT NULL "
            "GROUP BY photo_id, person_id HAVING COUNT(*) >= 2").fetchall()
        PRIORITY = {"manual": 0, "strict": 1}        # temporal/other/NULL → 2
        to_unmatch, per_person = [], Counter()
        for d in dups:
            faces = c.execute(
                "SELECT id, match_source AS src, det_score, "
                "(bbox_bottom - bbox_top) * (bbox_right - bbox_left) AS area "
                "FROM faces WHERE photo_id = ? AND person_id = ?",
                (d["photo_id"], d["person_id"])).fetchall()
            ranked = sorted(faces, key=lambda f: (
                PRIORITY.get(f["src"], 2), -(f["det_score"] or 0.0), -(f["area"] or 0)))
            for f in ranked[1:]:
                to_unmatch.append(f["id"])
                per_person[d["person_id"]] += 1
        click.echo(f"{len(dups)} (photo, person) groups with 2+ faces → "
                   f"unmatch {len(to_unmatch)} face(s).")
        if per_person:
            names = {r["id"]: r["name"] for r in c.execute("SELECT id, name FROM persons")}
            for pid_, n in sorted(per_person.items(), key=lambda kv: -kv[1])[:10]:
                click.echo(f"  {names.get(pid_, pid_)}: {n}")
        if not apply:
            click.echo("Dry run — no changes written. Re-run with --apply.")
            return
        from photosearch.db import unmatch_faces_as_duplicates
        unmatch_faces_as_duplicates(c, to_unmatch, reason="resolve_duplicate_persons")
        pdb.conn.commit()
        click.echo(f"Applied: unmatched {len(to_unmatch)} duplicate face(s). "
                   "Every photo now has each person at most once. "
                   "Reversible via: photosearch restore-unmatched-faces.")


@cli.command("export-face-state")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB",
              help="Source DB (the locally-computed replica).")
@click.option("--out", required=True, metavar="PATH",
              help="Output assignments SQLite file to ship to the NAS.")
def export_face_state(db, out):
    """Export computed face cluster_id/person_id assignments to a small SQLite
    file. Workflow: sync the replica, run recluster-faces / match-faces locally
    on this fast desktop, export here, ship the file to the NAS, then
    apply-face-state there. The file holds only the assignment columns
    (~a few MB), not the photos or encodings.

    (Distinct from export-face-assignments, which is JSON of MANUAL labels for
    rebuild preservation; this carries the full computed cluster+match state.)"""
    from photosearch.face_state import export_face_state as _export
    with PhotoDB(db) as pdb:
        n = _export(pdb, out)
    click.echo(f"Exported {n} face assignments to {out}.")


@cli.command("apply-face-state")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB",
              help="Target (authoritative) DB, e.g. the NAS /data/photo_index.db.")
@click.option("--from", "from_file", required=True, metavar="PATH",
              help="Assignments SQLite file from export-face-state.")
@click.option("--overwrite-persons", is_flag=True, default=False,
              help="Also overwrite EXISTING person assignments. Default: additive "
                   "(only fill faces currently unmatched here, preserving curation).")
@click.option("--apply", is_flag=True, default=False,
              help="Write changes. Default: dry-run.")
def apply_face_state(db, from_file, overwrite_persons, apply):
    """Apply locally-computed cluster/person assignments to this DB (the NAS).

    Person matches are ADDITIVE by default — only faces unmatched HERE get a
    person, so prior curation/dedup isn't clobbered (use --overwrite-persons to
    force). Clusters are applied to faces that remain unmatched. Faces absent
    from the file (e.g. ingested after the replica sync) are left untouched.
    After applying matches, re-run resolve-duplicate-persons to re-enforce the
    one-person-per-photo invariant (temporal matching can create duplicates)."""
    from photosearch.face_state import apply_face_state as _apply
    with PhotoDB(db) as pdb:
        summary = _apply(pdb, from_file, overwrite_persons=overwrite_persons,
                         apply=apply)
    newp, clus = summary["persons"], summary["clusters"]
    click.echo(f"{'Re-assign' if overwrite_persons else 'Add'} person on {newp} face(s); "
               f"update cluster on {clus} unmatched face(s).")
    if not apply:
        click.echo("Dry run — no changes written. Re-run with --apply.")
        return
    click.echo(f"Applied: persons on {newp}, clusters on {clus} face(s). "
               "Now run resolve-duplicate-persons to re-enforce the invariant.")


def _write_verify_report(suspects, path, nas_url, top_n):
    """HTML gallery of suspected mis-tagged faces, grouped by person, farthest
    (most likely wrong) first within each person. Crops fetched from the NAS."""
    import base64
    import html as _html
    import urllib.request
    from collections import defaultdict

    by_person = defaultdict(list)
    for s in suspects:
        by_person[s["person"]].append(s)
    cache = {}

    def crop(fid):
        if fid not in cache:
            try:
                with urllib.request.urlopen(f"{nas_url}/api/faces/crop/{fid}", timeout=20) as r:
                    cache[fid] = base64.b64encode(r.read()).decode("ascii")
            except Exception:
                cache[fid] = None
        b = cache[fid]
        return (f'<img src="data:image/jpeg;base64,{b}"/>' if b else '<div class="m"></div>')

    sections = []
    for name in sorted(by_person):
        rows = sorted(by_person[name], key=lambda s: -s["dist"])[:top_n]
        cells = "".join(
            f'<div class="c">{crop(s["face_id"])}'
            f'<div class="l">photo {s["photo_id"]}<br>{s["ym"]} · d={s["dist"]:.2f}</div></div>'
            for s in rows)
        sections.append(f'<h2>{_html.escape(name)} — {len(by_person[name])} suspect(s)</h2>'
                        f'<div class="grid">{cells}</div>')

    doc = f"""<!doctype html><meta charset="utf-8"><title>Mis-tag review</title><style>
 body{{font:13px system-ui;margin:20px;background:#fafafa}} h1{{font-size:18px}} h2{{font-size:15px;margin:18px 0 6px}}
 .grid{{display:flex;flex-wrap:wrap;gap:8px}} .c{{text-align:center;width:120px}}
 .c img{{width:114px;height:114px;object-fit:cover;border-radius:6px;border:3px solid #d62728}}
 .l{{font:10px monospace;color:#666;margin-top:3px}} .m{{width:114px;height:114px;background:#eee;border-radius:6px}}
</style><h1>Suspected mis-tagged faces — farthest from each person's trusted references</h1>
<p>Each face is tagged the named person but sits far from their strict/manual reference faces
(likely a temporal over-match onto someone else). Confirm which are wrong, then unmatch.
Catches non-sibling mis-tags well; sibling confusion stays close (embedder limit).</p>
{''.join(sections)}"""
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(doc)




def _write_team_review_report(path, nas_url, date, team_hue, tolerance, groups,
                              persons, stats, unknown_faces):
    """Mobile-first review gallery: one card per cluster, tap a name, apply.

    Crops are referenced by URL rather than inlined as base64 — the NAS already
    disk-caches /api/faces/crop/{id}, and a 1,000-face base64 page is tens of
    megabytes, which is exactly the thing you don't want to open on a phone.
    """
    import html as _html
    import json as _json

    def cell(f):
        return (f'<label class="c"><input type=checkbox checked value="{f["id"]}">'
                f'<img loading="lazy" src="{nas_url}/api/faces/crop/{f["id"]}?size=200">'
                f'<span class="l">{f["id"]}</span></label>')

    cards = []
    for gi, (label, faces) in enumerate(groups):
        cells = "".join(cell(f) for f in faces)
        opts = "".join(f'<option value="{_html.escape(p)}">{_html.escape(p)}</option>'
                       for p in persons)
        cards.append(f"""<section class="g" data-g="{gi}">
<h2>{_html.escape(label)} <small>{len(faces)} face(s)</small></h2>
<div class="grid">{cells}</div>
<div class="act">
  <select class="who"><option value="">— choose person —</option>{opts}
    <option value="__new__">+ new name…</option></select>
  <input class="newname" placeholder="new name" hidden>
  <button class="apply">Assign checked</button>
  <span class="status"></span>
</div></section>""")

    doc = f"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Team face review — {date}</title><style>
:root{{color-scheme:dark}}
body{{font:15px system-ui;margin:0;padding:12px;background:#14161a;color:#e8eaed}}
h1{{font-size:17px;margin:4px 0 2px}} h2{{font-size:15px;margin:14px 0 6px}}
small{{color:#9aa0a6;font-weight:400}}
.sum{{font:12px ui-monospace,monospace;color:#9aa0a6;margin-bottom:10px;line-height:1.5}}
.swatch{{display:inline-block;width:12px;height:12px;border-radius:3px;vertical-align:-2px;
  border:1px solid #0006;margin-right:4px}}
.grid{{display:flex;flex-wrap:wrap;gap:6px}}
.c{{position:relative;width:88px;cursor:pointer}}
.c img{{width:88px;height:88px;object-fit:cover;border-radius:8px;
  border:3px solid #3a3f46;background:#222;display:block}}
.c input{{position:absolute;top:4px;left:4px;z-index:2;width:18px;height:18px}}
.c input:checked ~ img{{border-color:#5bd75b}}
.l{{font:10px ui-monospace,monospace;color:#777;display:block;text-align:center}}
.g{{border-top:1px solid #2a2e34;padding-top:6px}}
.act{{margin:8px 0 14px;display:flex;gap:8px;flex-wrap:wrap;align-items:center}}
select,input[type=text],.newname{{font:14px system-ui;padding:8px;border-radius:8px;
  background:#1e2126;color:#e8eaed;border:1px solid #3a3f46;min-width:150px}}
button{{font:14px system-ui;padding:9px 14px;border-radius:8px;border:0;
  background:#3b82f6;color:#fff;font-weight:600}}
button:disabled{{opacity:.5}}
.status{{font:12px ui-monospace,monospace;color:#9aa0a6}}
.ok{{color:#5bd75b}} .err{{color:#f28b82}}
</style></head><body>
<h1>Team face review — {date}</h1>
<div class="sum">
<span class="swatch" style="background:hsl({team_hue:.0f} 85% 50%)"></span>
team hue {team_hue:.0f}&deg; &plusmn;{tolerance:.0f}&deg; (learned from named faces)<br>
kept {stats['team']} team &middot; rejected {stats['other']} other-team &middot;
{stats['unknown']} unreadable torso<br>
{stats['clusters']} group(s) + {stats['noise']} ungrouped
</div>
{''.join(cards)}
<script>
const NAS = {_json.dumps(nas_url)};
document.querySelectorAll('.who').forEach(s => s.addEventListener('change', e => {{
  const nn = e.target.closest('.act').querySelector('.newname');
  nn.hidden = e.target.value !== '__new__';
}}));
document.querySelectorAll('.apply').forEach(btn => btn.addEventListener('click', async e => {{
  const act = e.target.closest('.act'), sec = e.target.closest('.g');
  const sel = act.querySelector('.who'), nn = act.querySelector('.newname');
  const status = act.querySelector('.status');
  const name = sel.value === '__new__' ? nn.value.trim() : sel.value;
  if (!name) {{ status.className='status err'; status.textContent='pick a name'; return; }}
  const ids = [...sec.querySelectorAll('input[type=checkbox]:checked')].map(c => +c.value);
  if (!ids.length) {{ status.className='status err'; status.textContent='nothing checked'; return; }}
  btn.disabled = true; status.className='status'; status.textContent='saving…';
  try {{
    const r = await fetch(NAS + '/api/faces/bulk-assign', {{
      method:'POST', headers:{{'Content-Type':'application/json'}},
      body: JSON.stringify({{face_ids: ids, person_name: name}})}});
    if (!r.ok) throw new Error('HTTP ' + r.status);
    const j = await r.json();
    status.className='status ok'; status.textContent = `assigned ${{j.updated ?? ids.length}} → ${{name}}`;
    sec.style.opacity = .45;
  }} catch (err) {{
    status.className='status err'; status.textContent = 'failed: ' + err.message;
  }} finally {{ btn.disabled = false; }}
}}));
</script></body></html>"""
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(doc)


@cli.command("review-faces")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB",
              help="Path to the SQLite database file.")
@click.option("--date", "date_", required=True, metavar="YYYY-MM-DD",
              help="Shoot date to review.")
@click.option("--base-url", default=None, envvar="PHOTOSEARCH_NAS_URL",
              help="Server serving previews + face crops (the NAS).")
@click.option("--team-hue", default=None, type=float,
              help="Team jersey hue in degrees. Default: learn it from the faces "
                   "you have already named on this date.")
@click.option("--tolerance", default=25.0, show_default=True, type=float,
              help="Degrees of hue either side of the team colour to keep.")
@click.option("--min-det", default=0.65, show_default=True, type=float,
              help="Skip face detections below this confidence.")
@click.option("--min-edge", default=110, show_default=True, type=int,
              help="Skip faces whose shorter bbox edge is under this many pixels.")
@click.option("--eps", default=0.80, show_default=True, type=float,
              help="DBSCAN radius for grouping the surviving faces. Looser than the "
                   "global recluster's 0.55 on purpose — one team on one day is a sparse "
                   "space and a tight radius groups nothing (0.45 left 92%% as noise).")
@click.option("--min-samples", default=2, show_default=True, type=int,
              help="DBSCAN min_samples.")
@click.option("--include-known/--exclude-known", default=True, show_default=True,
              help="Always surface already-named faces regardless of jersey colour "
                   "(keeps coaches, who wear their own kit, reviewable).")
@click.option("--workers", default=6, show_default=True, type=int)
@click.option("--report", default=None, metavar="PATH",
              help="Write the mobile review gallery here.")
def review_faces(db, date_, base_url, team_hue, tolerance, min_det, min_edge,
                 eps, min_samples, include_known, workers, report):
    """Group one day's unknown faces down to your team, for review.

    Samples the jersey colour below each face, keeps the ones matching your
    team, and DBSCANs the survivors so you review a handful of groups instead
    of a thousand individual crops.

    The team colour is LEARNED from faces you have already named that day, so
    it follows the squad between kits — fluorescent yellow one week, blue the
    next — with no configuration. Override with --team-hue when a shoot has no
    named faces yet.

    \b
    Example:
      photosearch review-faces --date 2026-08-29 --report /tmp/review.html
    """
    import urllib.request
    from photosearch import face_review

    if not base_url:
        raise click.ClickException(
            "--base-url (or PHOTOSEARCH_NAS_URL) is required — previews and face "
            "crops are served by the NAS.")
    base_url = base_url.rstrip("/")

    with PhotoDB(db) as photo_db:
        rows = photo_db.conn.execute(
            face_review.TEAM_FACES_SQL, (date_, min_det, min_edge)).fetchall()
        faces = [dict(r) for r in rows]
        if not faces:
            raise click.ClickException(f"No faces on {date_} above the quality floor.")
        named = {f["id"] for f in faces if f["person_id"]}
        click.echo(f"{date_}: {len(faces)} faces above the floor "
                   f"({len(named)} already named, {len(faces) - len(named)} unknown)")

        def fetch(pid):
            with urllib.request.urlopen(f"{base_url}/api/photos/{pid}/preview",
                                        timeout=120) as r:
                return r.read()

        def prog(done, total):
            if done % 50 == 0 or done == total:
                click.echo(f"  sampled {done}/{total} photos", nl=True)

        click.echo("Sampling jersey colour below each face…")
        samples = face_review.sample_faces(faces, fetch, workers=workers, on_progress=prog)

        eff_hue = team_hue if team_hue is not None else face_review.learn_team_hue(samples, named)
        if eff_hue is None:
            raise click.ClickException(
                "Could not learn a team colour — too few named faces with a readable "
                "torso on this date. Name a few players first, or pass --team-hue.")
        src = "given" if team_hue is not None else "learned from named faces"
        click.echo(f"Team hue: {eff_hue:.0f}deg ({src}), tolerance +/-{tolerance:.0f}deg")

        classes = face_review.classify(
            samples, eff_hue, tolerance, always_include=named if include_known else set())
        keep = [f for f in faces if classes.get(f["id"]) == "team"]
        click.echo(f"  team {sum(1 for v in classes.values() if v=='team')} | "
                   f"other-team {sum(1 for v in classes.values() if v=='other')} | "
                   f"unreadable {sum(1 for v in classes.values() if v=='unknown')}")

        unknown_ids = [f["id"] for f in keep if not f["person_id"]]
        encs = photo_db.get_face_encodings_bulk(unknown_ids)
        clusters = face_review.cluster_faces(encs, eps=eps, min_samples=min_samples)
        stats = face_review.summarize(classes, clusters)
        click.echo(f"  grouped into {stats['clusters']} cluster(s), "
                   f"{stats['noise']} ungrouped")

        by_face = {f["id"]: f for f in keep}
        groups: dict[int, list] = {}
        for fid, c in clusters.items():
            groups.setdefault(c, []).append(by_face[fid])
        ordered = [(f"Group {c}", sorted(v, key=lambda f: -f["id"]))
                   for c, v in sorted(groups.items(), key=lambda kv: (kv[0] < 0, -len(kv[1])))
                   if c >= 0]
        if groups.get(-1):
            ordered.append((f"Ungrouped ({len(groups[-1])})", groups[-1]))

        if report:
            persons = [r[0] for r in photo_db.conn.execute(
                "SELECT name FROM persons ORDER BY name")]
            _write_team_review_report(report, base_url, date_, eff_hue, tolerance,
                                      ordered, persons, stats,
                                      [f for f in faces if classes.get(f["id"]) == "unknown"])
            click.echo(f"Wrote review gallery to {report}")


@cli.command("verify-face-labels")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB",
              help="Path to the SQLite database file.")
@click.option("--date-from", default=None, metavar="YYYY-MM-DD")
@click.option("--date-to", default=None, metavar="YYYY-MM-DD")
@click.option("--person", default=None, help="Restrict to one person.")
@click.option("--min-references", default=3, show_default=True, type=int,
              help="Skip people with fewer trusted (manual/strict) faces.")
@click.option("--decisive-only", is_flag=True, default=False,
              help="Only faces closer to another person than the two ever get.")
@click.option("--rivals-only", is_flag=True, default=False,
              help="Only faces another face in the SAME photo claims better.")
@click.option("--sources", default="manual,strict,merge_review", show_default=True,
              help="Which match_source labels to report on; 'all' for every source. "
                   "'temporal' is off by default — ~4% accurate on these shoots, "
                   "and a bulk clear, not a per-face verdict, is the right fix.")
@click.option("--limit", default=40, show_default=True, type=int)
def verify_face_labels(db, date_from, date_to, person, min_references,
                       decisive_only, rivals_only, sources, limit):
    """Find labelled faces that look more like SOMEONE ELSE in the same scope.

    Unlike verify-person-matches (global distance threshold) and
    label-conflicts (needs the right eps), this needs neither: each face is
    compared against every other person present and calibrated against how
    close those two people genuinely get. A face closer to Q than P and Q ever
    get to each other is flagged "DECISIVE".

    A finding marked "RIVAL" additionally has the answer sitting in the same
    photo: another face there is a better claimant to the label, and since a
    person appears in a photo at most once, the label is simply on the wrong
    face. Those are rare, near-certain, and fixable by a swap.

    Design + the Oliver/Franklin case it comes from:
    docs/plans/face-label-verification.md
    """
    from photosearch import face_verify
    label_sources = (None if sources.strip().lower() == "all"
                     else tuple(s.strip() for s in sources.split(",") if s.strip()))
    with PhotoDB(db) as pdb:
        try:
            findings, skipped, stats = face_verify.verify_labels(
                pdb, date_from=date_from, date_to=date_to, person=person,
                min_references=min_references, label_sources=label_sources)
        except ValueError as e:
            raise click.ClickException(str(e))

    click.echo(f"{stats['faces']} labelled faces, {stats['people']} people "
               f"with a usable reference set, {stats['pairs']} pairs calibrated")
    if stats.get("hidden_by_source"):
        by_src = ", ".join(f"{n} {src}" for src, n in stats["hidden_by_source"].items())
        by_who = ", ".join(f"{who} ({n})"
                           for who, n in list(stats["hidden_by_person"].items())[:5])
        click.echo(f"  not shown: {by_src} — {by_who}. These are a bulk problem "
                   f"(clear the person+scope), not a per-face verdict. "
                   f"--sources all to include them.")
    for s in skipped:
        click.echo(f"  skipped {s['person']}: {s['trusted']} trusted face(s) — "
                   f"{s['reason']}")
    if rivals_only:
        findings = [f for f in findings if f["rival"]]
    elif decisive_only:
        findings = [f for f in findings if f["decisive"]]
    if not findings:
        click.echo("\nNo faces look more like someone else. ")
        return
    click.echo(f"\n{len(findings)} face(s) look more like someone else "
               f"({sum(1 for f in findings if f['decisive'])} decisive, "
               f"{sum(1 for f in findings if f['rival'])} with a rival in the "
               f"same photo):\n")
    for f in findings[:limit]:
        flag = "RIVAL   " if f["rival"] else ("DECISIVE" if f["decisive"] else "suggest ")
        click.echo(
            f"  [{flag}] face {f['face_id']} (photo {f['photo_id']}, "
            f"{f['match_source']}): labelled {f['person']} but "
            f"{f['d_other']} from {f['candidate']} vs {f['d_own']} from "
            f"{f['person']} — the two are {f['separation']} apart at closest")
        r = f["rival"]
        if r:
            click.echo(
                f"             swap: face {r['rival_face_id']} in the same photo is "
                f"{r['d_rival']} from {f['person']} vs this face's {r['d_self']} "
                f"(a real {f['person']} lands within {r['radius']})"
                + (f" — currently labelled {r['rival_label']}" if r["rival_label"]
                   else " — currently unlabelled"))
            if r["burst_siblings"]:
                click.echo(f"             same mistake in {len(r['burst_siblings'])} "
                           f"other frame(s) of this burst: "
                           + ", ".join(f"face {b['face_id']}" for b in r["burst_siblings"]))


@cli.command("verify-person-matches")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB",
              help="Path to the SQLite database file.")
@click.option("--person", default=None, help="Only this person (default: all).")
@click.option("--min-refs", default=5, show_default=True,
              help="Skip persons with fewer than this many trusted (strict/manual) faces.")
@click.option("--min-dist", default=1.30, show_default=True, type=float,
              help="Flag faces whose distance to the trusted reference set exceeds this.")
@click.option("--top-n", default=40, show_default=True,
              help="Cap suspects surfaced per person (farthest first).")
@click.option("--max-refs", default=500, show_default=True,
              help="Sample at most this many trusted faces as references (perf).")
@click.option("--report", default=None, metavar="PATH",
              help="Write an HTML review gallery (needs PHOTOSEARCH_NAS_URL).")
def verify_person_matches(db, person, min_refs, min_dist, top_n, max_refs, report):
    """Surface likely MIS-TAGGED faces (a person tagged on someone else's face).

    For each person, the trusted (strict/manual) faces form a reference set; every
    face of that person is scored by min L2 distance to it, and the farthest
    (beyond --min-dist) are flagged — these are usually temporal over-matches onto
    a different person. Report-only (review the gallery, then unmatch the confirmed
    ones). Catches non-sibling mis-tags well; siblings stay close (the ArcFace
    limit). Run where the encodings are (the replica is fine)."""
    import numpy as np
    with PhotoDB(db) as pdb:
        c = pdb.conn
        if person:
            prows = c.execute("SELECT id, name FROM persons WHERE LOWER(name)=LOWER(?)", (person,)).fetchall()
        else:
            prows = c.execute("SELECT id, name FROM persons ORDER BY name").fetchall()
        suspects, skipped = [], 0
        for pr in prows:
            pid, name = pr["id"], pr["name"]
            refs = c.execute(
                "SELECT e.encoding FROM faces f JOIN face_encodings e ON e.face_id=f.id "
                "WHERE f.person_id=? AND f.match_source IN ('strict','manual')", (pid,)).fetchall()
            if len(refs) < min_refs:
                skipped += 1
                continue
            R = np.stack([np.frombuffer(r["encoding"], dtype=np.float32) for r in refs])
            R = R / np.linalg.norm(R, axis=1, keepdims=True)
            if len(R) > max_refs:
                R = R[np.linspace(0, len(R) - 1, max_refs).astype(int)]
            faces = c.execute(
                "SELECT f.id, f.photo_id, e.encoding, substr(p.date_taken,1,7) ym "
                "FROM faces f JOIN face_encodings e ON e.face_id=f.id JOIN photos p ON p.id=f.photo_id "
                "WHERE f.person_id=?", (pid,)).fetchall()
            F = np.stack([np.frombuffer(f["encoding"], dtype=np.float32) for f in faces])
            F = F / np.linalg.norm(F, axis=1, keepdims=True)
            # min L2 to any reference via cosine: L2^2 = 2 - 2*cos
            maxsim = (F @ R.T).max(axis=1)
            dist = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * maxsim))
            for i, f in enumerate(faces):
                if dist[i] > min_dist:
                    suspects.append({"person": name, "face_id": f["id"], "photo_id": f["photo_id"],
                                     "ym": f["ym"] or "?", "dist": float(dist[i])})
        # per-person counts (apply top_n cap for the printed summary too)
        from collections import Counter
        per = Counter(s["person"] for s in suspects)
        click.echo(f"{len(prows)} person(s) checked, {skipped} skipped (<{min_refs} trusted refs). "
                   f"{len(suspects)} suspect face(s) beyond dist {min_dist}:")
        for nm, n in sorted(per.items(), key=lambda kv: -kv[1]):
            click.echo(f"  {nm}: {n}")
        if report:
            nas = (os.environ.get("PHOTOSEARCH_NAS_URL") or "").rstrip("/")
            if not nas:
                click.echo("  (set PHOTOSEARCH_NAS_URL to fetch crops for the report)")
            else:
                _write_verify_report(suspects, report, nas, top_n)
                click.echo(f"  wrote review gallery: {report}")


@cli.command("split-cluster")
@click.argument("cluster_id", type=int)
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB",
              help="Path to the SQLite database file.")
@click.option("--eps", default=None, type=float,
              help="DBSCAN eps (L2 radius). Tighter than the global recluster "
                   "eps=0.55. Default: 0.45.")
@click.option("--min-samples", default=None, type=int,
              help="DBSCAN min_samples. Default: 2 (pairs count, since we're "
                   "splitting within a single already-linked group).")
@click.option("--min-det-score", default=None, type=float,
              help="Exclude faces with InsightFace detection confidence below "
                   "this from the split; they drop to cluster_id=NULL. NULL "
                   "(pre-v20) rows are grandfathered. Default: 0.65.")
@click.option("--min-bbox-edge", default=None, type=int,
              help="Exclude faces whose shorter bbox edge (pixels) is below "
                   "this threshold. Default: 60.")
@click.option("--dry-run", is_flag=True, default=False,
              help="Preview the split without writing to the DB.")
def split_cluster_cmd(cluster_id, db, eps, min_samples, min_det_score, min_bbox_edge, dry_run):
    """Re-run DBSCAN on one unknown cluster with tighter params.

    Use this on "attractor" clusters that lumped multiple people together
    during the global recluster-faces pass — e.g. a 100+-face cluster
    spanning years. New sub-clusters get freshly-minted cluster_ids past
    the current max; noise faces drop back to cluster_id=NULL.

    \b
    Example:
      photosearch split-cluster 15 --dry-run         # preview
      photosearch split-cluster 15 --eps 0.40        # tighter
      photosearch split-cluster 15                    # apply at 0.45
    """
    from photosearch.faces import (
        split_cluster, SPLIT_DEFAULT_EPS, SPLIT_DEFAULT_MIN_SAMPLES,
        CLUSTER_MIN_DET_SCORE, CLUSTER_MIN_BBOX_EDGE,
    )

    eff_eps = eps if eps is not None else SPLIT_DEFAULT_EPS
    eff_min = min_samples if min_samples is not None else SPLIT_DEFAULT_MIN_SAMPLES
    eff_min_det = min_det_score if min_det_score is not None else CLUSTER_MIN_DET_SCORE
    eff_min_edge = min_bbox_edge if min_bbox_edge is not None else CLUSTER_MIN_BBOX_EDGE

    with PhotoDB(db) as photo_db:
        click.echo(
            f"Splitting cluster #{cluster_id} "
            f"(eps={eff_eps}, min_samples={eff_min}, "
            f"min_det_score={eff_min_det}, min_bbox_edge={eff_min_edge}, "
            f"dry_run={dry_run})..."
        )
        try:
            summary = split_cluster(
                photo_db, cluster_id=cluster_id,
                eps=eff_eps, min_samples=eff_min, dry_run=dry_run,
                min_det_score=eff_min_det, min_bbox_edge=eff_min_edge,
            )
        except ValueError as err:
            raise click.ClickException(str(err))

        click.echo(f"  Faces in cluster:   {summary['face_count']}")
        click.echo(f"  Sub-clusters formed: {summary['sub_cluster_count']}")
        click.echo(f"  Noise (→ NULL):      {summary['noise_count']}")
        if summary.get("filtered_out_count"):
            click.echo(f"  Filtered out (low quality): {summary['filtered_out_count']}")
        if summary["histogram"]:
            sizes = sorted(summary["histogram"].items())
            click.echo("  New cluster sizes:")
            for cid, n in sizes:
                click.echo(f"    #{cid}: {n} faces")

        if dry_run:
            click.echo("\nDry run — no changes written. Re-run without --dry-run to apply.")
        else:
            click.echo("\nDone. Re-run `suggest-face-merges` to get fresh suggestions.")


# ---------------------------------------------------------------------------
# suggest-face-merges
# ---------------------------------------------------------------------------

@cli.command("suggest-face-merges")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB",
              help="Path to the SQLite database file.")
@click.option("--centroid-cutoff", default=None, type=float,
              help="Pairs with centroid L2 > this are skipped before min-pair calc. "
                   "Default: 0.95.")
@click.option("--min-pair-cutoff", default=None, type=float,
              help="Pairs with min-pair L2 > this are not suggested. Default: 0.60.")
@click.option("--max-members", default=None, type=int,
              help="Per-group face sample cap (biggest-bbox first). Default: 60.")
@click.option("--min-group-size", default=1, type=int,
              help="Skip groups smaller than this. Default: 1 (include singletons).")
@click.option("--include-ignored", is_flag=True, default=False,
              help="Include ignored clusters (they are skipped by default).")
@click.option("--limit", default=50, type=int,
              help="Max suggestions to print. Default: 50. Use --all for everything.")
@click.option("--all", "show_all", is_flag=True, default=False,
              help="Print every suggestion, ignoring --limit.")
@click.option("--json-out", type=click.Path(), default=None,
              help="Also write all suggestions (not just the top --limit) as JSON.")
@click.option("--verify-pair", multiple=True,
              help="Known-ground-truth pair, e.g. 'cluster:2035=person:Matt Newkirk' "
                   "or 'cluster:798!=cluster:745'. Repeatable. The suggester prints "
                   "whether each pair would be caught at the current cutoffs.")
@click.option("--base-url", default=None,
              help="If set, each suggestion line also prints clickable URLs to "
                   "the /faces page (e.g. http://nas:8000). Uses ?cluster_id= and "
                   "?person_id= so links resolve even for hidden singletons.")
def suggest_face_merges(
    db, centroid_cutoff, min_pair_cutoff, max_members, min_group_size,
    include_ignored, limit, show_all, json_out, verify_pair, base_url,
):
    """Find likely merges between face groups (named + unknown clusters).

    Loads every face group, computes pairwise centroid + min-pair L2 distances,
    and prints pairs that pass both cutoffs. Read-only — no merges are applied;
    this is the review step before the accept/reject UI lands.

    \b
    Example:
      photosearch suggest-face-merges \\
        --verify-pair 'cluster:2035=person:Matt Newkirk' \\
        --verify-pair 'cluster:1772=person:Jane Canulla' \\
        --verify-pair 'cluster:1776=cluster:1339' \\
        --verify-pair 'cluster:798!=cluster:745' \\
        --verify-pair 'cluster:547!=cluster:539' \\
        --verify-pair 'cluster:1979!=person:Theresa Cabalette'
    """
    import json as _json
    import time as _time

    from photosearch.face_merge import (
        CENTROID_CUTOFF, MIN_PAIR_CUTOFF, MAX_MEMBERS_PER_GROUP,
        compute_suggestions, load_groups, parse_verify_pair,
        resolve_group_spec, score_pair,
    )

    eff_cent = centroid_cutoff if centroid_cutoff is not None else CENTROID_CUTOFF
    eff_min = min_pair_cutoff if min_pair_cutoff is not None else MIN_PAIR_CUTOFF
    eff_max_members = max_members if max_members is not None else MAX_MEMBERS_PER_GROUP

    # Parse verify pairs up front so we fail fast on bad syntax.
    parsed_verify: list[tuple[str, str, bool]] = []
    for vp in verify_pair:
        try:
            parsed_verify.append(parse_verify_pair(vp))
        except ValueError as e:
            raise click.BadParameter(str(e), param_hint="--verify-pair")

    with PhotoDB(db) as photo_db:
        click.echo(
            f"Loading face groups (max_members={eff_max_members}, "
            f"min_group_size={min_group_size}, include_ignored={include_ignored})..."
        )
        t0 = _time.time()
        groups = load_groups(
            photo_db,
            include_ignored_clusters=include_ignored,
            max_members=eff_max_members,
            min_group_size=min_group_size,
        )
        t_load = _time.time()
        persons_n = sum(1 for g in groups if g.type == "person")
        clusters_n = sum(1 for g in groups if g.type == "cluster")
        click.echo(
            f"  Loaded {len(groups)} groups "
            f"({persons_n} persons, {clusters_n} clusters) in {t_load - t0:.1f}s."
        )

        click.echo(
            f"Computing suggestions "
            f"(centroid_cutoff={eff_cent:.2f}, min_pair_cutoff={eff_min:.2f})..."
        )
        suggestions = compute_suggestions(
            groups, centroid_cutoff=eff_cent, min_pair_cutoff=eff_min,
        )
        t_sugg = _time.time()
        click.echo(f"  {len(suggestions)} suggestions in {t_sugg - t_load:.1f}s.")

        # ----- Print suggestions -----
        click.echo("")
        click.echo(f"=== Merge suggestions (top {'all' if show_all else limit}) ===")
        click.echo("")
        shown = suggestions if show_all else suggestions[:limit]
        if not shown:
            click.echo("  (none)")

        def _group_url(side) -> str:
            if not base_url:
                return ""
            stem = base_url.rstrip("/") + "/faces"
            if side.type == "cluster":
                return stem + f"?cluster_id={side.id}"
            return stem + f"?person_id={side.id}"

        for s in shown:
            overlap = "—" if s.shared_days is None else f"{s.shared_days}d"
            click.echo(
                f"  {s.left.label} ({s.left.face_count} face"
                f"{'s' if s.left.face_count != 1 else ''}) "
                f"→ {s.right.label} ({s.right.face_count})   "
                f"min={s.min_pair_dist:.3f} cent={s.centroid_dist:.3f} "
                f"overlap={overlap}"
            )
            if base_url:
                click.echo(f"      left:  {_group_url(s.left)}")
                click.echo(f"      right: {_group_url(s.right)}")
        if not show_all and len(suggestions) > limit:
            click.echo(f"  ... {len(suggestions) - limit} more. "
                       f"Use --all or --limit N to see more.")

        # ----- Verification against known pairs -----
        if parsed_verify:
            click.echo("")
            click.echo("=== Verification against known pairs ===")
            click.echo("")
            tp_caught = tp_total = fp_avoided = fp_total = 0
            for left_spec, right_spec, should_match in parsed_verify:
                lg = resolve_group_spec(photo_db, groups, left_spec)
                rg = resolve_group_spec(photo_db, groups, right_spec)
                label = "TP" if should_match else "FP"
                header = f"  {label}: {left_spec} {'==' if should_match else '!='} {right_spec}"
                if lg is None or rg is None:
                    missing = []
                    if lg is None:
                        missing.append(left_spec)
                    if rg is None:
                        missing.append(right_spec)
                    click.echo(f"{header}   → UNRESOLVED ({', '.join(missing)})")
                    continue
                cd, md = score_pair(lg, rg)
                suggested = (cd <= eff_cent) and (md <= eff_min)
                tag = "SUGGESTED" if suggested else "not suggested"
                mark = ("✓" if (should_match == suggested) else "✗")
                click.echo(
                    f"{header}   min={md:.3f} cent={cd:.3f}   → {tag} {mark}"
                )
                if should_match:
                    tp_total += 1
                    if suggested:
                        tp_caught += 1
                else:
                    fp_total += 1
                    if not suggested:
                        fp_avoided += 1
            click.echo("")
            click.echo(
                f"  TP recall:  {tp_caught}/{tp_total}   "
                f"FP avoided: {fp_avoided}/{fp_total}"
            )

        # ----- Optional JSON dump -----
        if json_out:
            with open(json_out, "w") as f:
                _json.dump(
                    {
                        "centroid_cutoff": eff_cent,
                        "min_pair_cutoff": eff_min,
                        "max_members": eff_max_members,
                        "min_group_size": min_group_size,
                        "group_count": len(groups),
                        "suggestions": [s.as_dict() for s in suggestions],
                    },
                    f, indent=2,
                )
            click.echo(f"\nWrote {len(suggestions)} suggestions to {json_out}.")


@cli.command("infer-locations")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB",
              help="Path to the SQLite database file.")
@click.option("--window-minutes", default=30, type=int,
              help="Max time gap to a GPS anchor.")
@click.option("--max-drift-km", default=25.0, type=float,
              help="Reject if flanking anchors disagree by more than this.")
@click.option("--min-confidence", default=0.0, type=float,
              help="Filter inferences below this confidence (0..1).")
@click.option("--cascade/--no-cascade", default=True,
              help="Let inferred photos serve as anchors for further inference.")
@click.option("--max-cascade-rounds", default=10, type=int,
              help="Defensive ceiling on cascade iterations.")
@click.option("--apply", is_flag=True, default=False,
              help="Write inferences. Without it, prints a dry-run report.")
def infer_locations_cmd(db, window_minutes, max_drift_km, min_confidence,
                         cascade, max_cascade_rounds, apply):
    """Infer gps_lat/gps_lon for photos lacking GPS from temporal neighbors.

    Read-only without --apply. With --apply, reverse-geocodes the inferred
    coords via the offline GeoNames geocoder and writes
    gps_lat/gps_lon/place_name/location_source='inferred'/location_confidence
    in a single transaction.
    """
    from collections import Counter
    from photosearch.db import PhotoDB
    from photosearch.infer_location import infer_locations
    from photosearch.geocode import reverse_geocode_batch

    with PhotoDB(db) as pdb:
        result = infer_locations(
            pdb,
            window_minutes=window_minutes,
            max_drift_km=max_drift_km,
            min_confidence=min_confidence,
            cascade=cascade,
            max_cascade_rounds=max_cascade_rounds,
        )
        candidates = result["candidates"]
        summary = result["summary"]

        click.echo(
            f"Scanning {summary['total_photos']:,} photos... "
            f"{summary['no_gps_count']:,} have no GPS, "
            f"{summary['gps_count']:,} have GPS."
        )
        click.echo(
            f"Inferring with window={window_minutes}min, "
            f"max_drift={max_drift_km}km, min_conf={min_confidence}, "
            f"cascade={'on' if cascade else 'off'}..."
        )
        click.echo("")
        click.echo(
            f"Cascade: {summary['cascade_rounds_used']} rounds to fixpoint."
        )
        click.echo(
            f"Candidates: {summary['candidate_count']:,} of "
            f"{summary['no_gps_count']:,} no-GPS photos"
        )
        click.echo("Skipped:")
        for k, v in summary["skipped"].items():
            click.echo(f"  {k:<22} {v:,}")

        if candidates:
            # Confidence buckets
            def _bucket(c: float) -> str:
                if c >= 0.90:   return ">=0.90"
                if c >= 0.75:   return "0.75-0.90"
                if c >= 0.50:   return "0.50-0.75"
                if c >= 0.25:   return "0.25-0.50"
                return "<0.25"
            buckets = Counter(_bucket(c["confidence"]) for c in candidates)
            click.echo("\nConfidence distribution:")
            for name in (">=0.90", "0.75-0.90", "0.50-0.75", "0.25-0.50", "<0.25"):
                click.echo(f"  {name:<12} {buckets.get(name, 0):,}")

            # Hop distribution
            hops = Counter(c["hop_count"] for c in candidates)
            click.echo("\nHop distribution:")
            for h in sorted(hops):
                click.echo(f"  {h:<4} {hops[h]:,}")

            click.echo("\nSample inferences:")
            import random
            for c in random.sample(candidates, min(10, len(candidates))):
                click.echo(
                    f"  {c['filepath']}\n"
                    f"    -> {c['lat']:.4f}, {c['lon']:.4f}  "
                    f"gap={c['time_gap_min']:.0f}min, "
                    f"drift={c['drift_km']:.1f}km, "
                    f"confidence={c['confidence']:.2f}, "
                    f"hops={c['hop_count']}"
                )

        if not apply:
            click.echo("\nRe-run with --apply to write these.")
            return

        # --apply path
        if not candidates:
            click.echo("\nNothing to apply.")
            return

        click.echo(f"\nWriting {len(candidates):,} inferences...")
        coords = [(c["lat"], c["lon"]) for c in candidates]
        places = reverse_geocode_batch(coords)
        geocoded = sum(1 for p in places if p)
        click.echo(f"  Reverse-geocoded {geocoded:,} place_names.")

        updated = 0
        cur = pdb.conn.cursor()
        for c, place in zip(candidates, places):
            # Guard: only fill rows that still have gps_lat IS NULL.
            cur.execute(
                "UPDATE photos "
                "SET gps_lat=?, gps_lon=?, place_name=COALESCE(place_name, ?), "
                "    location_source='inferred', location_confidence=? "
                "WHERE id=? AND gps_lat IS NULL",
                (c["lat"], c["lon"], place, c["confidence"], c["photo_id"]),
            )
            updated += cur.rowcount
        pdb.conn.commit()
        click.echo(f"  Transaction committed. Wrote {updated:,} inferences.")


# ---------------------------------------------------------------------------
# cleanup-orphans
# ---------------------------------------------------------------------------

@cli.command("backfill-dates")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB", help="Path to the SQLite database file.")
@click.option("--batch-size", default=500, type=int, help="Commit every N rows.")
@click.option("--dry-run", is_flag=True, default=False, help="Report counts without writing.")
def backfill_dates(db, batch_size, dry_run):
    """Populate photos.date_created from file mtime for existing rows.

    Added in schema v16 as a fallback sort key for photos whose EXIF has
    no capture date. Safe to re-run — only touches rows where
    date_created IS NULL. Uses resolve_filepath() so portable (relative)
    paths work against the configured photo_root.
    """
    import os
    from datetime import datetime

    with PhotoDB(db) as photo_db:
        rows = photo_db.conn.execute(
            "SELECT id, filepath FROM photos WHERE date_created IS NULL"
        ).fetchall()
        total = len(rows)
        click.echo(f"  {total:,} photos missing date_created")

        if total == 0 or dry_run:
            if dry_run and total > 0:
                click.echo("Dry run — no changes written.")
            return

        updated = 0
        missing = 0
        pending = 0
        for r in rows:
            abs_path = photo_db.resolve_filepath(r["filepath"]) or r["filepath"]
            try:
                ts = os.path.getmtime(abs_path)
            except OSError:
                missing += 1
                continue
            iso = datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")
            photo_db.conn.execute(
                "UPDATE photos SET date_created = ? WHERE id = ?",
                (iso, r["id"]),
            )
            updated += 1
            pending += 1
            if pending >= batch_size:
                photo_db.conn.commit()
                pending = 0
                click.echo(f"  {updated:,} / {total:,} …")
        photo_db.conn.commit()
        click.echo(f"\nUpdated: {updated:,}  skipped (file not found): {missing:,}")


@cli.command("prune-missing")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB", help="Path to the SQLite database file.")
@click.option("--apply", is_flag=True, default=False, help="Actually delete missing rows. Default is dry-run.")
@click.option("--sample", default=10, show_default=True, help="Number of missing-file samples to print.")
def prune_missing(db, apply, sample):
    """Delete photos rows whose files no longer exist on disk.

    Cascades via FK to faces, stack_members, collection_photos, review_selections,
    and sets cover_photo_id NULL. Empty photo_stacks are cleaned up after.
    Run cleanup-orphans afterward to drop dangling vec0 rows.
    """
    with PhotoDB(db) as photo_db:
        if photo_db.photo_root and not os.path.isdir(photo_db.photo_root):
            click.echo(f"Photo root not accessible: {photo_db.photo_root}")
            click.echo("Refusing to scan — every photo would look 'missing'. Mount the volume and retry.")
            return

        rows = photo_db.conn.execute("SELECT id, filepath FROM photos").fetchall()
        total = len(rows)
        click.echo(f"Scanning {total:,} photos…")

        missing_ids = []
        missing_paths = []
        for r in rows:
            abs_path = photo_db.resolve_filepath(r["filepath"])
            if not abs_path or not os.path.exists(abs_path):
                missing_ids.append(r["id"])
                missing_paths.append(abs_path or r["filepath"])

        click.echo(f"\nMissing: {len(missing_ids):,} of {total:,}")
        if missing_paths:
            click.echo("\nSample:")
            for p in missing_paths[:sample]:
                click.echo(f"  {p}")
            if len(missing_paths) > sample:
                click.echo(f"  … and {len(missing_paths) - sample:,} more")

        if not missing_ids:
            click.echo("\nNothing to prune.")
            return

        if not apply:
            click.echo("\nDry run — no changes written. Re-run with --apply to delete.")
            return

        click.echo("\nDeleting…")
        chunk = 500
        deleted = 0
        for i in range(0, len(missing_ids), chunk):
            batch = missing_ids[i : i + chunk]
            placeholders = ",".join("?" * len(batch))
            photo_db.conn.execute(
                f"DELETE FROM photos WHERE id IN ({placeholders})", batch
            )
            deleted += len(batch)

        orphan_stacks = photo_db.conn.execute("""
            DELETE FROM photo_stacks
             WHERE id NOT IN (SELECT DISTINCT stack_id FROM stack_members)
        """).rowcount

        photo_db.conn.commit()
        click.echo(f"  Deleted {deleted:,} photos rows (+ cascaded faces/stack_members/collection_photos/review_selections).")
        click.echo(f"  Removed {orphan_stacks:,} now-empty photo_stacks.")
        click.echo("\nNext: run `cleanup-orphans` to drop dangling clip_embeddings / face_encodings rows.")


@cli.command("purge-nonimage-photos")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB", help="Path to the SQLite database file.")
@click.option("--apply", is_flag=True, default=False, help="Actually delete the bogus rows. Default is dry-run.")
@click.option("--all", "scan_all", is_flag=True, default=False,
              help="Scan every photo. Default scans only photos with no CLIP embedding "
                   "(the stuck set) — far faster and where these files always land.")
@click.option("--audit", "audit_path", default=None,
              help="Write a CSV audit (id,filepath,file_hash,magic) of purged rows before deleting.")
@click.option("--sample", default=15, show_default=True, help="Number of sample paths to print.")
def purge_nonimage_photos(db, apply, scan_all, audit_path, sample):
    """Delete photos rows whose file content is not a decodable image.

    Targets ZIP-wrapped iOS Live Photo bundles saved as IMG_xxxx(1).JPG (PK
    magic, a .mov inside) that PIL can't open: they never get a CLIP embedding.
    The clip claim path is attempts-capped now, so the fleet gives up after
    MAX_PROCESS_ATTEMPTS failures (it used to re-claim them forever), but each
    one still leaves its batch's clip step `blocked` until it is purged.

    Default scans only photos with no CLIP embedding (the stuck set). Cascades
    via FK to faces/stack_members/collection_photos/review_selections; run
    cleanup-orphans afterward to drop any dangling vec0 rows.
    """
    import csv
    from photosearch.index import is_real_image

    with PhotoDB(db) as photo_db:
        if photo_db.photo_root and not os.path.isdir(photo_db.photo_root):
            click.echo(f"Photo root not accessible: {photo_db.photo_root}")
            click.echo("Refusing to scan — run this where the photo files are mounted (the NAS).")
            return

        # Stills only, in BOTH scopes (schema v35). A video row is never
        # CLIP-embedded and an old MOV (no leading `ftyp`) fails
        # is_real_image, so without this every registered video would be
        # "purged" — and the FK cascade would take its faces and collection
        # links with it. See docs/plans/video-support.md step 1.
        from photosearch.db import STILL_SQL
        if scan_all:
            rows = photo_db.conn.execute(
                f"SELECT id, filepath, file_hash FROM photos WHERE {STILL_SQL}"
            ).fetchall()
        else:
            rows = photo_db.conn.execute(
                "SELECT id, filepath, file_hash FROM photos "
                "WHERE id NOT IN (SELECT photo_id FROM clip_embeddings) "
                f"AND {STILL_SQL}"
            ).fetchall()
        n_videos = photo_db.conn.execute(
            f"SELECT COUNT(*) FROM photos WHERE NOT ({STILL_SQL})").fetchone()[0]
        click.echo(f"Scanning {len(rows):,} candidate photos "
                   f"({'all' if scan_all else 'no-CLIP-embedding'} set; "
                   f"{n_videos:,} video rows never considered)…")

        bad = []  # (id, filepath, file_hash, magic)
        missing = 0
        for r in rows:
            abs_path = photo_db.resolve_filepath(r["filepath"])
            if not abs_path or not os.path.exists(abs_path):
                missing += 1
                continue
            if not is_real_image(abs_path):
                try:
                    with open(abs_path, "rb") as f:
                        magic = f.read(4).hex()
                except OSError:
                    magic = "?"
                bad.append((r["id"], r["filepath"], r["file_hash"], magic))

        click.echo(f"\nNon-image rows: {len(bad):,}   (skipped {missing:,} missing files)")
        if bad:
            click.echo("\nSample:")
            for bid, fp, _h, magic in bad[:sample]:
                click.echo(f"  [{bid}] {fp}  (magic 0x{magic})")
            if len(bad) > sample:
                click.echo(f"  … and {len(bad) - sample:,} more")

        if not bad:
            click.echo("\nNothing to purge.")
            return

        if audit_path:
            with open(audit_path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["id", "filepath", "file_hash", "magic_hex"])
                w.writerows(bad)
            click.echo(f"\nWrote audit of {len(bad):,} rows to {audit_path}")

        if not apply:
            click.echo("\nDry run — no changes written. Re-run with --apply to delete.")
            return

        if audit_path is None:
            click.echo("\nRefusing to --apply without --audit (deletes are reversible only by "
                       "re-import; keep a record). Re-run with --audit PATH.")
            return

        click.echo("\nDeleting…")
        ids = [b[0] for b in bad]
        deleted = 0
        for i in range(0, len(ids), 500):
            batch = ids[i:i + 500]
            ph = ",".join("?" * len(batch))
            photo_db.conn.execute(f"DELETE FROM photos WHERE id IN ({ph})", batch)
            deleted += len(batch)
        orphan_stacks = photo_db.conn.execute(
            "DELETE FROM photo_stacks WHERE id NOT IN "
            "(SELECT DISTINCT stack_id FROM stack_members)"
        ).rowcount
        photo_db.conn.commit()
        vec = photo_db.cleanup_vec_orphans(dry_run=False)
        click.echo(f"  Deleted {deleted:,} photos rows (+ cascaded faces/stack_members/etc.).")
        click.echo(f"  Removed {orphan_stacks:,} now-empty photo_stacks.")
        click.echo(f"  Cleaned {vec['clip_deleted']} clip + {vec['face_deleted']} face vec0 orphans.")


@cli.command("cleanup-orphans")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB", help="Path to the SQLite database file.")
@click.option("--dry-run", is_flag=True, default=False, help="Report orphan counts without deleting.")
def cleanup_orphans(db, dry_run):
    """Delete rows in clip_embeddings / face_encodings whose parent is gone.

    SQLite virtual tables (sqlite-vec vec0) can't carry foreign-key constraints,
    so ON DELETE CASCADE on photos/faces doesn't reach them. This command
    removes any leftover vector rows whose photo_id (or face_id) no longer
    exists. AUTOINCREMENT prevents ID reuse, so deletion is always safe.
    """
    import shutil
    from photosearch.video_api import frames_root
    from photosearch.video_proxy import proxies_root, stale_proxy_files
    from photosearch.video_scan_store import stale_frame_dirs

    with PhotoDB(db) as photo_db:
        result = photo_db.cleanup_vec_orphans(dry_run=dry_run)
        # video_frames/{pid}/v* asset dirs of deleted videos, or of versions
        # neither the current scan nor the current probe uses (a SCAN_VERSION
        # bump leaves the old keyframes/crops behind).
        stale = stale_frame_dirs(photo_db.conn, frames_root(photo_db.db_path))
        # video_proxies/{pid}.v{N}.mp4 of deleted videos, of versions the
        # row no longer names (a PROXY_VERSION bump, a clear-pass), and
        # crashed-upload temp files.
        stale_px = stale_proxy_files(photo_db.conn, proxies_root(photo_db.db_path))
        click.echo(f"  clip_embeddings orphans: {result['clip_orphans']}")
        click.echo(f"  face_encodings  orphans: {result['face_orphans']}")
        click.echo(f"  stale video_frames dirs: {len(stale)}")
        for d in stale[:10]:
            click.echo(f"    {d}")
        click.echo(f"  stale video proxies:     {len(stale_px)}")
        for f in stale_px[:10]:
            click.echo(f"    {f}")
        if dry_run:
            click.echo("\nDry run — no changes written. Re-run without --dry-run to delete.")
            return
        for d in stale:
            shutil.rmtree(d, ignore_errors=True)
        for f in stale_px:
            try:
                f.unlink()
            except OSError:
                pass
        if result["clip_deleted"] or result["face_deleted"] or stale or stale_px:
            click.echo(
                f"\nDeleted {result['clip_deleted']} clip_embeddings "
                f"and {result['face_deleted']} face_encodings rows, "
                f"{len(stale)} stale video_frames dirs "
                f"and {len(stale_px)} stale video proxies."
            )
        else:
            click.echo("\nNo orphans found — nothing to delete.")


@cli.command("cleanup-orphan-faces")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB",
              help="Path to the SQLite database file.")
@click.option("--apply", is_flag=True, default=False,
              help="Delete the orphan faces. Default: dry-run.")
def cleanup_orphan_faces(db, apply):
    """Delete face rows whose photo no longer exists (orphans from deleted photos).

    When photos are removed (culls, re-imports), their face rows can survive — they
    show broken thumbnails in /faces, pollute clustering, and inflate person counts
    with phantom faces. This deletes faces whose photo_id is gone, then clears their
    now-dangling face_encodings (via cleanup_vec_orphans). Safe: the photos these
    point at don't exist, and AUTOINCREMENT prevents id reuse.
    """
    with PhotoDB(db) as pdb:
        c = pdb.conn
        n = c.execute("SELECT COUNT(*) FROM faces WHERE photo_id NOT IN "
                      "(SELECT id FROM photos)").fetchone()[0]
        matched = c.execute("SELECT COUNT(*) FROM faces WHERE person_id IS NOT NULL "
                            "AND photo_id NOT IN (SELECT id FROM photos)").fetchone()[0]
        click.echo(f"orphan faces (photo deleted): {n}  ({matched} matched to a person)")
        if not apply:
            click.echo("Dry run — no changes written. Re-run with --apply.")
            return
        c.execute("DELETE FROM faces WHERE photo_id NOT IN (SELECT id FROM photos)")
        pdb.conn.commit()
        res = pdb.cleanup_vec_orphans(dry_run=False)
        click.echo(f"Deleted {n} orphan faces; cleared {res['face_deleted']} dangling "
                   "encodings. Re-run recluster-faces to regroup the affected clusters.")


@cli.command("find-duplicate-photos")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB",
              help="Path to the SQLite database file.")
@click.option("--json-out", default=None, metavar="PATH",
              help="Write the full duplicate-group plan as JSON.")
@click.option("--sample", default=15, show_default=True,
              help="How many duplicate groups to print as a sample.")
@click.option("--apply", is_flag=True, default=False,
              help="DELETE the redundant (non-canonical) photo rows. Default: dry-run.")
def find_duplicate_photos(db, json_out, sample, apply):
    """Report (and optionally prune) duplicate photos — the SAME image imported twice.

    The Google Takeout + phone imports left the library full of duplicate images:
    exact re-uploads (same file_hash) AND re-exports of the same picture under a
    different file (e.g. `DSC04898.JPG` + `DSC04898 (1).JPG`, or one photo present
    as two photo_ids). Both produce byte-identical face encodings, which is what
    drives the bogus "STRONG · 0.000" merge suggestions on /merges.

    Detection is DB-only (no image reads, so it runs fine off the replica):
      - exact file dup    — two photos share a `file_hash`
      - same-image dup    — two photos share a byte-identical face encoding
                            (catches re-exports the file_hash dedup missed)

    Photos are unioned across both signals into duplicate groups. Within each
    group one CANONICAL photo is kept (the most-curated: most person-tagged
    faces, then most faces, then a description, then lowest id); the rest are
    the redundant copies. Limitation: a duplicate pair where NEITHER copy has a
    detected face and the files differ can't be seen here — that needs a perceptual
    hash over the originals on the NAS (future work).

    Dry-run by default. `--apply` deletes the redundant photo rows (faces cascade);
    follow with `cleanup-orphans` to drop the dangling vec0 encoding rows.
    """
    import json as _json
    from photosearch.maintenance import find_duplicate_photo_plan
    with PhotoDB(db) as pdb:
        c = pdb.conn
        click.echo("Scanning file_hash + byte-identical face encodings…")
        result = find_duplicate_photo_plan(pdb)
        groups = result["groups"]
        redundant_ids = result["redundant_ids"]

        if not groups:
            click.echo("\nNo duplicate photos found (by file_hash or identical encoding).")
            return

        total_redundant = result["n_redundant"]
        click.echo(
            f"\n{result['n_groups']:,} duplicate group(s) — {total_redundant:,} "
            f"redundant copies (keeping 1 per group). Scanned "
            f"{result['n_encodings']:,} encodings.")

        click.echo("\nSample (largest groups first):")
        for p in groups[:sample]:
            members = {m["id"]: m for m in p["members"]}
            k = members.get(p["keep"], {})
            click.echo(f"  group of {len(p['members'])}: KEEP #{p['keep']} "
                       f"({(k.get('filepath') or '').split('/')[-1]}, "
                       f"{k.get('n_named',0)} named / {k.get('n_faces',0)} faces)")
            for pid in p["drop"][:4]:
                m = members.get(pid, {})
                click.echo(f"      drop #{pid}  {(m.get('filepath') or '').split('/')[-1]}  "
                           f"{m.get('n_named',0)} named / {m.get('n_faces',0)} faces")
            if len(p["drop"]) > 4:
                click.echo(f"      … and {len(p['drop']) - 4} more")

        if json_out:
            with open(json_out, "w") as f:
                _json.dump({"groups": groups, "redundant_ids": sorted(redundant_ids)}, f, indent=2)
            click.echo(f"\nWrote plan: {json_out}")

        if not apply:
            click.echo("\nDry run — no changes written. Re-run with --apply to delete "
                       "the redundant copies (then run `cleanup-orphans`).")
            return

        click.echo(f"\nDeleting {total_redundant:,} redundant photo rows (faces cascade)…")
        deleted = 0
        for i in range(0, len(redundant_ids), 500):
            batch = redundant_ids[i:i + 500]
            ph = ",".join("?" * len(batch))
            c.execute(f"DELETE FROM photos WHERE id IN ({ph})", batch)
            deleted += len(batch)
        orphan_stacks = c.execute(
            "DELETE FROM photo_stacks WHERE id NOT IN "
            "(SELECT DISTINCT stack_id FROM stack_members)").rowcount
        pdb.conn.commit()
        vec = pdb.cleanup_vec_orphans(dry_run=False)
        click.echo(f"  Deleted {deleted:,} photos (+ cascaded faces); "
                   f"removed {orphan_stacks:,} now-empty stacks; "
                   f"cleared {vec.get('clip_deleted',0) + vec.get('face_deleted',0):,} "
                   "dangling encodings.")
        click.echo("\nNext: run `recluster-faces` to regroup the affected clusters.")


@cli.command("backfill-image-orientation")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB",
              help="Path to the SQLite database file.")
@click.option("--apply", is_flag=True, default=False,
              help="Write the corrected dimensions. Default: dry-run.")
@click.option("--limit", default=None, type=int, help="Process only the first N photos (testing).")
def backfill_image_orientation(db, apply, limit):
    """Store EXIF-ORIENTED image_width/height so face-box overlays line up.

    EXIF width/height are raw sensor dims, but InsightFace bboxes are computed on
    the EXIF-oriented image, and previews are exif_transposed — so for 90/270
    rotations (orientation 5-8) the raw dims are swapped relative to the bboxes,
    and overlay boxes land in the wrong place. This reads each file's EXIF
    orientation (header only — fast) and sets dims to the oriented values.
    Idempotent. Run where the photo files live (the NAS).
    """
    from PIL import Image
    with PhotoDB(db) as pdb:
        c = pdb.conn
        # Stills only (schema v35): a video's display dims come from the probe.
        rows = c.execute("SELECT id, filepath, image_width, image_height FROM photos "
                         "WHERE media_type IS NULL").fetchall()
        if limit:
            rows = rows[:limit]
        checked = fixed = errs = 0
        for i, r in enumerate(rows):
            path = pdb.resolve_filepath(r["filepath"])
            if not path or not os.path.exists(path):
                continue
            try:
                im = Image.open(path)
                w, h = im.size                      # raw pixel dims (PIL does not auto-rotate)
                orient = im.getexif().get(274, 1)
            except Exception:
                errs += 1
                continue
            checked += 1
            if orient in (5, 6, 7, 8):
                w, h = h, w
            if (w, h) != (r["image_width"], r["image_height"]):
                fixed += 1
                if apply:
                    c.execute("UPDATE photos SET image_width=?, image_height=? WHERE id=?",
                              (w, h, r["id"]))
            if apply and i % 10000 == 0 and i:
                pdb.conn.commit()
                click.echo(f"  ...{i} scanned, {fixed} fixed")
        if apply:
            pdb.conn.commit()
        click.echo(f"checked {checked}, {'fixed' if apply else 'would fix'} {fixed} photo(s), "
                   f"{errs} unreadable. (Rotated photos get width/height swapped.)")


@cli.command("backfill-folders")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB",
              help="Path to the SQLite database file.")
@click.option("--apply", is_flag=True, default=False,
              help="Write the folder column. Default: dry-run.")
@click.option("--force", is_flag=True, default=False,
              help="Re-derive every row (default: only rows where folder IS NULL).")
def backfill_folders(db, apply, force):
    """Populate the indexed photos.folder column (dirname of filepath).

    The schema v24 migration backfills existing rows automatically on upgrade,
    so this is the manual safety net: re-run it after a bulk filepath change,
    or with --force to re-derive every row. Pure SQL (no per-row Python), so it
    finishes in well under a second even on the full library. Idempotent.
    """
    with PhotoDB(db) as pdb:
        where = "filepath IS NOT NULL" if force else "filepath IS NOT NULL AND folder IS NULL"
        n = pdb.conn.execute(f"SELECT COUNT(*) FROM photos WHERE {where}").fetchone()[0]
        if not apply:
            click.echo(f"Would set folder on {n} photo(s) "
                       f"({'all rows' if force else 'rows with NULL folder'}). "
                       f"Re-run with --apply.")
            return
        pdb.conn.execute(
            f"UPDATE photos SET folder = CASE "
            f"WHEN filepath LIKE '%/' || filename "
            f"THEN substr(filepath, 1, length(filepath) - length(filename) - 1) "
            f"ELSE '' END "
            f"WHERE {where}"
        )
        pdb.conn.execute("CREATE INDEX IF NOT EXISTS idx_photos_folder ON photos(folder)")
        pdb.conn.commit()
        click.echo(f"Set folder on {n} photo(s).")


@cli.command("recompute-aesthetic-overall")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB",
              help="Path to the SQLite database file.")
@click.option("--apply", is_flag=True, default=False,
              help="Write the recomputed scores. Default: dry-run.")
def recompute_aesthetic_overall(db, apply):
    """Re-derive aes_overall (+ per-dimension scores) from the stored VLM
    sub-attribute scores using the current DIMENSION_WEIGHTS. No VLM calls —
    run this after retuning the weights in photosearch/aesthetics.py, then
    re-run `normalize-aesthetics` to refresh the percentiles.
    """
    from photosearch.aesthetics import recompute_overall_scores
    with PhotoDB(db) as pdb:
        n = recompute_overall_scores(pdb, apply=apply)
        if not apply:
            click.echo(f"Would recompute aes_overall for {n} scored photo(s). "
                       f"Re-run with --apply.")
        else:
            click.echo(f"Recomputed aes_overall for {n} photo(s). "
                       f"Run `normalize-aesthetics --apply` to refresh percentiles.")


@cli.command("normalize-aesthetics")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB",
              help="Path to the SQLite database file.")
@click.option("--apply", is_flag=True, default=False,
              help="Write aes_overall_pct. Default: dry-run.")
def normalize_aesthetics(db, apply):
    """Compute the library-relative percentile (aes_overall_pct, 0-100) of every
    photo's aes_overall. Search/ranking use the percentile, so this is what
    makes the best photo read as top-tier despite the raw model's compressed
    scale. Re-run after each large scoring batch or a weight recompute.
    """
    from photosearch.aesthetics import normalize_overall, normalize_overall_by_day
    with PhotoDB(db) as pdb:
        n = normalize_overall(pdb, apply=apply)
        if apply:
            normalize_overall_by_day(pdb, apply=True)  # per-day percentile (v28)
        if not apply:
            click.echo(f"Would normalize percentiles across {n} scored photo(s). "
                       f"Re-run with --apply.")
        else:
            click.echo(f"Normalized aes_overall_pct (+ per-day) across {n} photo(s).")


@cli.command("normalize-subject-aesthetics")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB",
              help="Path to the SQLite database file.")
@click.option("--apply", is_flag=True, default=False,
              help="Write aes_subject_overall_pct. Default: dry-run.")
def normalize_subject_aesthetics(db, apply):
    """Compute the library-relative percentile (aes_subject_overall_pct, 0-100)
    of every photo's subject-crop score. `sort=subject_aesthetic_desc` and
    min_subject_aesthetic use the percentile. Re-run after each subject-scoring
    batch. See docs/plans/subject-aware-quality.md.
    """
    from photosearch.aesthetics import (normalize_subject_overall,
                                         normalize_subject_overall_by_day)
    with PhotoDB(db) as pdb:
        n = normalize_subject_overall(pdb, apply=apply)
        if apply:
            normalize_subject_overall_by_day(pdb, apply=True)  # per-day (v28)
        if not apply:
            click.echo(f"Would normalize subject percentiles across {n} scored "
                       f"photo(s). Re-run with --apply.")
        else:
            click.echo(f"Normalized aes_subject_overall_pct (+ per-day) across {n} photo(s).")


# ---------------------------------------------------------------------------
# maintenance-sweep / validate-data / repair-data (M25)
# ---------------------------------------------------------------------------

@cli.command("maintenance-sweep")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB",
              help="Path to the SQLite database file.")
@click.option("--apply", is_flag=True, default=False,
              help="Run the stages. Default: dry-run (reports what each WOULD touch).")
@click.option("--no-colors", is_flag=True, default=False, help="Skip the colors backfill stage.")
@click.option("--no-stacking", is_flag=True, default=False, help="Skip the stacking stage.")
@click.option("--no-match", is_flag=True, default=False,
              help="Skip face match-faces (the heaviest CPU stage).")
@click.option("--match-temporal", is_flag=True, default=False,
              help="Also run the TEMPORAL face matcher in the match stage. Off by "
                   "default: it over-matches badly on kids'-sport shoots, and this "
                   "sweep runs unattended over shoots nobody has reviewed yet.")
@click.option("--light", is_flag=True, default=False,
              help="Only the fast stages (geocode/normalize/infer/resolve-dups) — skips "
                   "colors+stacking+match. Safe to run while the web UI is live (those "
                   "heavy stages peg the N100 and starve the server).")
@click.option("--recluster", is_flag=True, default=False,
              help="Include recluster-faces (clears ignored_clusters — off by default).")
@click.option("--dedup-photos", is_flag=True, default=False,
              help="Include duplicate-photo pruning (DELETES redundant copies — off "
                   "by default; runs first so later stages skip the dups).")
@click.option("--requeue", is_flag=True, default=False,
              help="Re-open stuck worker passes (describe/category-content/"
                   "category-visual/keywords): clears the worker_processed markers "
                   "for photos missing the output that the fleet will never re-claim "
                   "(non-NULL empty values or attempts-capped). Bypasses the retry "
                   "cap — use after fixing a root cause. The fleet does the work.")
@click.option("--requeue-passes", default=None,
              help="Comma-separated subset of passes for --requeue (default: all four).")
@click.option("--normalize-aesthetics", is_flag=True, default=False,
              help="Force a full re-rank of the full-frame aesthetic percentile "
                   "(aes_overall_pct) across the whole library, even with nothing "
                   "missing — after a scoring batch or a weight retune.")
@click.option("--normalize-subject-aesthetics", is_flag=True, default=False,
              help="Force a full re-rank of the subject-crop aesthetic percentile "
                   "(aes_subject_overall_pct) across the whole library.")
@click.option("--sharpness", "do_sharpness", is_flag=True, default=False,
              help="Opt-in: measure photos.sharpness from the ORIGINAL pixels "
                   "(heavy full-res decode; missing-only, paced, niced; skipped "
                   "while an ingest sweep or batch advance is running).")
@click.option("--sharpness-limit", default=5000, show_default=True, type=int,
              help="Per-run cap for --sharpness.")
@click.option("--window-minutes", default=30, show_default=True, help="infer-locations window.")
@click.option("--max-drift-km", default=25.0, show_default=True, help="infer-locations drift guard.")
@click.option("--min-confidence", default=0.0, show_default=True, help="infer-locations min confidence.")
def maintenance_sweep(db, apply, no_colors, no_stacking, no_match, match_temporal, light, recluster,
                      dedup_photos, requeue, requeue_passes, normalize_aesthetics,
                      normalize_subject_aesthetics, do_sharpness, sharpness_limit,
                      window_minutes, max_drift_km, min_confidence):
    """Idempotent, dependency-ordered backfill sweep over only-the-missing rows.

    Backfills nothing else schedules: structured locations, inferred GPS, colors,
    stacking, face match, duplicate-person resolution (recluster is opt-in).
    The heavy stages (colors/stacking/match) peg the N100 — use `--light` to run
    only the fast ones live; let a cron run the full sweep off-hours. Dry-run by
    default. Cancel with Ctrl-C.
    """
    from photosearch.maintenance import run_maintenance_sweep
    if light:
        no_colors = no_stacking = no_match = True
    rq_passes = None
    if requeue_passes:
        rq_passes = tuple(p.strip() for p in requeue_passes.split(",") if p.strip())

    def on_prog(ev):
        if ev.get("status") == "scanning":
            return
        bits = []
        if ev.get("would"):
            bits.append(f"would {ev['would']}")
        # A finished stage always states its applied count, even 0: "done:
        # would 1373" with no applied reads as if the count were missing.
        if ev.get("applied") or (ev.get("status") == "done" and "applied" in ev):
            bits.append(f"applied {ev.get('applied') or 0}")
        if ev.get("message"):
            bits.append(ev["message"])
        click.echo(f"  [{ev.get('stage')}] {ev.get('status')}"
                   + (": " + ", ".join(bits) if bits else ""))

    with PhotoDB(db) as pdb:
        try:
            res = run_maintenance_sweep(
                pdb, apply=apply, do_colors=not no_colors, do_stacking=not no_stacking,
                do_match=not no_match, match_temporal=match_temporal,
                do_recluster=recluster, do_dedup=dedup_photos,
                do_requeue=requeue, requeue_passes=rq_passes,
                do_sharpness=do_sharpness, sharpness_limit=sharpness_limit,
                force_normalize_aesthetics=normalize_aesthetics,
                force_normalize_subject_aesthetics=normalize_subject_aesthetics,
                window_minutes=window_minutes,
                max_drift_km=max_drift_km, min_confidence=min_confidence,
                on_progress=on_prog)
        except KeyboardInterrupt:
            click.echo("Aborted."); return
    total_would = sum(s.get("would", 0) for s in res["stages"])
    total_applied = sum(s.get("applied", 0) for s in res["stages"])
    click.echo(f"Sweep {'applied' if apply else 'dry-run'}: "
               f"{len(res['stages'])} stages, "
               + (f"{total_applied} rows changed." if apply
                  else f"{total_would} rows would change. Re-run with --apply."))


@cli.command("sharpness")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB",
              help="Path to the SQLite database file.")
@click.option("--limit", default=None, type=int,
              help="Measure at most N photos this run (newest first).")
@click.option("--apply", "apply_", is_flag=True, default=False,
              help="Measure and write. Default: dry run (counts, writes nothing, "
                   "opens the DB read-only).")
@click.option("--pause", default=0.2, show_default=True, type=float,
              help="Seconds to sleep between photos (disk courtesy on the NAS).")
@click.option("--folder", default=None,
              help="Only photos in this folder (or below), e.g. 2026/2026-09-19_ILCE-7RM6.")
def sharpness_cmd(db, limit, apply_, pause, folder):
    """Backfill photos.sharpness from the ORIGINAL pixels (schema v33).

    Missing-only (sharpness_version NULL or older than the code's
    SHARPNESS_VERSION), and only for photos whose faces pass is done. A decode
    error is stored with the version so it is never retried; a file that is not
    on this machine (the replica) is skipped and counted `not_local`.

    Runs where the originals are: the NAS. Niced + idle I/O class, pauses
    between photos, commits every 25, and refuses to start while an
    ingest-incoming sweep or a batch-advance NAS step is running. Ctrl-C stops
    after committing what was measured. See photosearch/sharpness_backfill.py.
    """
    import sqlite3 as _sqlite3
    from photosearch import sharpness_backfill as sb

    if limit is not None and limit <= 0:
        raise click.BadParameter("must be positive", param_hint="--limit")

    def on_prog(ev):
        click.echo(f"  {ev['done']}/{ev['total']}  measured {ev['measured']}  "
                   f"errors {ev['errors']}  not_local {ev['not_local']}"
                   + (f"  raced {ev['raced']}" if ev.get("raced") else ""))

    try:
        if apply_:
            pdb = PhotoDB(db)
        else:
            pdb = sb.open_readonly(db)
            click.echo("Opened the database read-only (dry run).")
    except FileNotFoundError:
        raise click.ClickException(f"no such database: {db}")
    try:
        try:
            res = sb.run_sharpness_backfill(
                pdb, limit=limit, folder=folder, apply=apply_, pause_s=pause,
                on_progress=on_prog)
        except _sqlite3.OperationalError as exc:
            if "sharpness" in str(exc):
                raise click.ClickException(
                    f"{exc} -- this database predates schema v33. Open it once "
                    "read-write (restart the web server, or run any read-write "
                    "command such as `photosearch stats`) to migrate.")
            raise
        except (KeyboardInterrupt, InterruptedError):
            click.echo("Stopped; everything measured so far is committed.")
            return
    finally:
        pdb.close()

    status = res.get("status")
    if res.get("busy"):
        if status == "preview":
            click.echo(f"Note: {res['busy']} -- an --apply now would refuse to start.")
        else:
            click.echo(f"Not running: {res['busy']}.")
    if not apply_:
        click.echo(f"Dry run: {res.get('would', 0)} photo(s) would be measured "
                   f"(sharpness v{res.get('version')}). Re-run with --apply.")
        return
    click.echo(f"sharpness {status}: measured {res.get('measured', 0)}, "
               f"errors stored {res.get('errors', 0)}, "
               f"not_local {res.get('not_local', 0)}, raced {res.get('raced', 0)}"
               + (f" -- {res['message']}" if res.get("message") else ""))


@cli.command("register-videos")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB",
              help="Path to the SQLite database file.")
@click.option("--photo-root", default=None,
              help="Library root. Precedence: this flag, then PHOTO_ROOT, then "
                   "the root stored in the DB.")
@click.option("--folder", default=None,
              help="Only this folder (or below), relative to the photo root, "
                   "e.g. 2026 or 2026/2026-09-19_phone-matt.")
@click.option("--limit", default=None, type=int,
              help="Register at most N new videos this run.")
@click.option("--apply", "apply_", is_flag=True, default=False,
              help="Insert the rows. Default: dry run (counts only, DB opened "
                   "read-only).")
def register_videos_cmd(db, photo_root, folder, limit, apply_):
    """Give every video file under the photo root a photos row (schema v35).

    Walks the library for VIDEO_EXTENSIONS files that have no row (matched by
    stored filepath) and inserts media_type='video' rows plus an empty
    video_meta row each — the queue the desktop video-probe pass drains. No
    ffprobe, no decode, no hashing: file_hash stays NULL and date_taken is the
    file mtime until the probe replaces it. Skips _incoming (and its
    .processed archive), hidden dirs and AppleDouble ._ files. Commits every
    25 rows. Run on the NAS, where the files are.
    """
    from photosearch.video_registry import register_videos

    if limit is not None and limit <= 0:
        raise click.BadParameter("must be positive", param_hint="--limit")

    def on_prog(ev):
        click.echo(f"  registered {ev['registered']:,} (files seen {ev['files']:,})")

    try:
        res = register_videos(db, photo_root=photo_root, folder=folder,
                              limit=limit, apply=apply_, on_progress=on_prog)
    except FileNotFoundError as exc:
        raise click.ClickException(str(exc))
    except ValueError as exc:
        raise click.ClickException(str(exc))

    click.echo(f"photo root: {res['root']}")
    click.echo(f"video files: {res['files']:,}   already registered: {res['already']:,}")
    if res["per_year"]:
        click.echo("new by year: " + "  ".join(
            f"{y} {n:,}" for y, n in res["per_year"].items()))
    if not apply_:
        click.echo(f"Dry run: {res['would_register']:,} video(s) would be registered. "
                   f"Re-run with --apply.")
        return
    click.echo(f"Registered {res['registered']:,} video(s).")


@cli.command("validate-data")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB",
              help="Path to the SQLite database file.")
@click.option("--sample", default=5, show_default=True, help="Sample rows to show per category.")
def validate_data_cmd(db, sample):
    """Scan for invalid rows (corrupt date_taken, bad GPS, malformed JSON,
    orphaned-vec / garbage-tag). Read-only — see repair-data to fix."""
    from photosearch.maintenance import validate_data
    with PhotoDB(db) as pdb:
        report = validate_data(pdb, sample=sample)
    for cat, info in report.items():
        click.echo(f"{cat}: {info.get('count', '?')}"
                   + (f"   → {info['hint']}" if info.get("hint") else ""))
        for s in info.get("sample", [])[:sample]:
            click.echo(f"    {s}")


@cli.command("repair-data")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB",
              help="Path to the SQLite database file.")
@click.option("--apply", is_flag=True, default=False, help="Write repairs. Default: dry-run.")
def repair_data_cmd(db, apply):
    """Repair auto-fixable invalid rows from validate-data: corrupt date_taken
    (cascade EXIF→folder→mtime→NULL), out-of-range GPS, malformed JSON columns."""
    from photosearch.maintenance import repair_data
    with PhotoDB(db) as pdb:
        summary = repair_data(pdb, apply=apply)
    for cat, info in summary.items():
        if cat == "apply":
            continue
        click.echo(f"{cat}: {info}")
    if not apply:
        click.echo("Dry run — no changes written. Re-run with --apply.")


# ---------------------------------------------------------------------------
# batch-advance (M "ingest batch" Task 6)
# ---------------------------------------------------------------------------

@cli.command("batch-advance")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB",
              help="Path to the SQLite database file.")
@click.option("--batch", "batch_id", type=int, required=True,
              help="Ingest batch id (see the /batches page).")
@click.option("--apply", is_flag=True, default=False,
              help="Run the steps. Default: dry-run (reports what WOULD run and "
                   "writes nothing — not even a job row).")
def batch_advance_cmd(db, batch_id, apply):
    """Run the NAS-side steps one ingest batch still needs, in order.

    Stacking, aesthetic-percentile refresh, strict face matching,
    duplicate-person resolution, face-crop warming and the optional
    native-resolution sharpness measurement (`rank_measure`, which writes the
    cache `scripts/rank_shoot.py --date D` reads) — the steps that run where
    the DB and the photo files live. Stops at the first step that is
    waiting on something this command can't do (a worker pass, typically
    `faces`): launch the fleet for those from /status or /batches.

    Run this on the NAS — it writes, and the NAS is the sole writer.
    """
    from photosearch.batch_advance import advance_nas_steps

    def on_prog(ev):
        if ev.get("status") in ("running", "scanning"):
            return
        bits = [f"{k}={v}" for k, v in ev.items()
                if k not in ("phase", "step", "status", "reason", "error")
                and not isinstance(v, (dict, list))]
        extra = ev.get("reason") or ev.get("error") or ", ".join(bits)
        click.echo(f"  [{ev.get('step')}] {ev.get('status')}"
                   + (f": {extra}" if extra else ""))

    from contextlib import nullcontext
    from photosearch.batch_catchup import CatchupLockHeld, catchup_lock

    try:
        # --apply takes the catch-up lock so a manual advance never races the
        # 30-minute `batch-catchup --apply` cron on one batch.
        with (catchup_lock(db) if apply else nullcontext()):
            with PhotoDB(db) as pdb:
                try:
                    res = advance_nas_steps(pdb, batch_id, apply=apply,
                                            on_progress=on_prog)
                except ValueError as e:
                    raise click.ClickException(str(e))
                except KeyboardInterrupt:
                    click.echo("Aborted."); return
    except CatchupLockHeld:
        raise click.ClickException(
            "a catch-up advance is running — try again in a few minutes")

    planned = [s["step"] for s in res["steps"] if s["status"] == "would_run"]
    if apply:
        click.echo(f"Advanced batch {batch_id} ({res['directory']}): "
                   + (f"ran {', '.join(res['ran'])}." if res["ran"]
                      else "nothing to run."))
    else:
        click.echo(f"Batch {batch_id} ({res['directory']}) dry-run: "
                   + (f"would run {', '.join(planned)}. Re-run with --apply."
                      if planned else "nothing to run."))
    deferred = [s for s in res["steps"] if s["status"] == "deferred"]
    if deferred:
        click.echo("Deferred (run batch-advance again once these finish): "
                   + "; ".join(f"{s['step']} ({s['reason']})" for s in deferred))
    if res["error"]:
        raise click.ClickException(res["error"])


@cli.command("batch-catchup")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB",
              help="Path to the SQLite database file.")
@click.option("--apply", is_flag=True, default=False,
              help="Run the steps and record the status. Default: dry-run "
                   "(opens the DB read-only, writes nothing, takes no lock).")
def batch_catchup_cmd(db, apply):
    """Advance every unfinished ingest batch's NAS steps in one loop.

    The 30-minute NAS cron runs `batch-catchup --apply` while one catch-up
    worker fleet drains every unfinished batch: as passes finish, each
    batch's now-runnable NAS steps run (via `batch-advance`'s own code path).
    Yields to an ingest sweep, skips settled batches, and gives up on a batch
    after repeated failures until it grows. Run this on the NAS.
    """
    from photosearch.batch_catchup import run_catchup, summary_line

    if apply:
        with PhotoDB(db) as pdb:
            res = run_catchup(pdb, db_path=db, apply=True, on_line=click.echo)
    else:
        from photosearch.batch_catchup import open_readonly
        try:
            ro = open_readonly(db)
        except FileNotFoundError:
            raise click.ClickException(f"no database at {db}")
        try:
            res = run_catchup(ro, db_path=db, apply=False, on_line=click.echo)
        finally:
            ro.conn.close()
    click.echo(summary_line(res, apply))


# ---------------------------------------------------------------------------
# ingest-incoming
# ---------------------------------------------------------------------------

@cli.command("ingest-incoming")
@click.option("--incoming-root", default="/photos/_incoming", show_default=True,
              help="Root containing per-source subdirs (matt/, wife/, ...).")
@click.option("--photo-root", default="/photos", show_default=True,
              help="Library root — files land under photo-root/YYYY/YYYY-MM-DD_<suffix>/.")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB",
              help="Path to the SQLite database file.")
@click.option("--dry-run", is_flag=True, default=False,
              help="Scan + dedup, report what would happen, write nothing.")
@click.option("--index/--no-index", default=True, show_default=True,
              help="After move, run index_directory on each new date folder "
                   "(CLIP + colors). Heavier passes (faces/quality/describe) "
                   "get picked up by the worker fleet on its next claim.")
@click.option("--no-colors", is_flag=True, default=False,
              help="Skip dominant-color extraction in the post-move index "
                   "pass (CLIP only). Lighter + faster for the daily cron; "
                   "colors are not a worker pass, so backfill them later with "
                   "`photosearch index <dir>`.")
@click.option("--no-clip", is_flag=True, default=False,
              help="Register new photos (hash, EXIF, geocode) in the post-move "
                   "index pass but skip CLIP and colors, leaving CLIP to the "
                   "worker fleet's `clip` pass. Unlike --no-index, the photos "
                   "still get DB rows, so the fleet can claim them and later "
                   "sweeps can dedup against them. Stacking is skipped too "
                   "(it needs embeddings); maintenance-sweep picks it up.")
@click.option("--bare-source", "bare_sources", multiple=True, metavar="LABEL",
              help="Source label that should land in YYYY-MM-DD_<label>/ with "
                   "NO 'phone-' prefix (e.g. a camera model like ILCE-7RM6). "
                   "Repeatable. Camera-model-looking labels (all-caps + digit) "
                   "are treated this way automatically. Also via "
                   "PHOTOSEARCH_INGEST_BARE_SOURCES (comma-separated).")
@click.option("--phone-source", "phone_sources", multiple=True, metavar="LABEL",
              help="Force the 'phone-' prefix for a source even if it looks "
                   "like a camera model. Repeatable. Also via "
                   "PHOTOSEARCH_INGEST_PHONE_SOURCES (comma-separated).")
def ingest_incoming_cmd(incoming_root, photo_root, db, dry_run, index, no_colors,
                        no_clip, bare_sources, phone_sources):
    """Sweep synced media out of _incoming/<source>/ into the library.

    Designed to run daily from cron. Each direct subdir of --incoming-root is
    treated as one source label (a phone name like 'matt'/'wife', or a camera
    model like 'ILCE-7RM6'); media under it moves to
    photo-root/YYYY/YYYY-MM-DD_<suffix>/ based on EXIF (or mtime) date. The
    suffix is 'phone-<source>' for human labels and a bare '<source>' for
    camera-model labels (see --bare-source / --phone-source).

    Photos (JPEG/HEIC) dedup against photos.file_hash and get CLIP-indexed.
    RAW + video are moved into the same folder but NOT indexed (every file
    reaches the NAS; they dedup against the destination). Videos also get a
    photos row (media_type='video', schema v35) and dedup against file_hash
    like photos. Files that imported successfully are physically moved, not
    copied.
    """
    from photosearch.ingest import ingest_incoming, IngestAlreadyRunning
    from photosearch.ingest_batches import register_batch, set_sweep_status

    def _csv_env(name):
        return [s.strip() for s in os.environ.get(name, "").split(",") if s.strip()]

    bare = set(bare_sources) | set(_csv_env("PHOTOSEARCH_INGEST_BARE_SOURCES"))
    phone = set(phone_sources) | set(_csv_env("PHOTOSEARCH_INGEST_PHONE_SOURCES"))

    try:
        result = ingest_incoming(
            incoming_root=incoming_root,
            photo_root=photo_root,
            db_path=db,
            dry_run=dry_run,
            bare_sources=bare,
            phone_sources=phone,
        )
    except IngestAlreadyRunning as exc:
        # Expected when the cron and the /status button overlap — a clean
        # message, not a traceback. Nothing is missed: the running sweep
        # covers these files.
        raise click.ClickException(str(exc)) from None

    totals = result["totals"]
    click.echo(f"Scanned {totals['scanned']:,} files across {len(result['sources'])} sources.")
    for source, stats in result["sources"].items():
        click.echo(
            f"  [{source}] scanned={stats['scanned']:,} "
            f"imported={stats['imported']:,} deduped={stats['deduped']:,} "
            f"companions={stats['companions_moved']:,} "
            f"(deduped={stats['companions_deduped']:,}) "
            f"vanished={stats['vanished']:,} "
            f"errors={stats['errors']:,}"
        )
        for new_dir in stats["new_dirs"]:
            click.echo(f"     -> {new_dir}")
    click.echo(
        f"Totals: imported={totals['imported']:,}  "
        f"deduped={totals['deduped']:,}  "
        f"companions(RAW/video)={totals['companions_moved']:,}  "
        f"vanished={totals['vanished']:,}  "
        f"errors={totals['errors']:,}"
    )
    if totals["vanished"]:
        click.echo(
            f"  ({totals['vanished']:,} file(s) disappeared mid-sweep — the SD-card "
            f"importer or a phone sync was still writing. They'll be picked up "
            f"by the next run.)"
        )

    if dry_run:
        click.echo("\nDry run — no files moved, no DB rows written.")
        return

    # run_id is None when the sweep moved/archived nothing (ingest_incoming
    # creates no ingest_sweeps row in that case) — nothing below needs a
    # status transition then.
    run_id = result.get("run_id")

    # (source, new_dir) pairs across all sources — feeds both the post-move
    # index pass and the batch registration that follows it.
    dir_sources: list[tuple[str, str]] = []
    for source, stats in result["sources"].items():
        for d in stats["new_dirs"]:
            dir_sources.append((source, d))

    if not dir_sources and run_id is None:
        return

    with PhotoDB(db) as pdb:
        try:
            if run_id is not None:
                set_sweep_status(pdb, run_id, "indexing")

            if index and dir_sources:
                if no_clip:
                    passes = "register only; CLIP left to the worker fleet"
                else:
                    passes = "CLIP only" if no_colors else "CLIP + colors"
                click.echo(f"\nIndexing {len(dir_sources)} new folder(s) ({passes})...")
                for source, d in dir_sources:
                    click.echo(f"  -> {d}")
                    try:
                        index_directory(
                            photo_dir=d,
                            db_path=db,
                            enable_clip=not no_clip,
                            enable_colors=not (no_colors or no_clip),
                            enable_faces=False,
                            enable_describe=False,
                            enable_quality=False,
                            enable_category_content=False,
                            enable_category_visual=False,
                            enable_keywords=False,
                        )
                    except Exception as exc:
                        click.echo(f"     ERROR indexing {d}: {exc}", err=True)

                    # Register (or widen) the batch for this folder now that
                    # index_directory has had a chance to add its photo rows.
                    # A folder register_batch can't find any rows for (the
                    # index pass above failed, or found nothing new) is
                    # skipped, never fatal to the rest of the sweep. Bookkeeping
                    # must never abort a file-moving sweep, so any exception
                    # (not just ValueError — e.g. sqlite3.OperationalError
                    # "database is locked") is caught here too, or the folders
                    # after the failing one would never get indexed/registered.
                    try:
                        register_batch(pdb, d, source=source, run_id=run_id)
                    except Exception as exc:
                        click.echo(f"     WARNING: not registering {d}: {exc}", err=True)
            elif dir_sources:
                # --no-index: no fresh photo rows were created by this run,
                # so only register folders that already have rows from an
                # earlier, indexed sweep into the same dated folder today —
                # register_batch's ValueError silently covers the rest. Same
                # never-abort-the-sweep guard as the --index branch above.
                for source, d in dir_sources:
                    try:
                        register_batch(pdb, d, source=source, run_id=run_id)
                    except Exception as exc:
                        click.echo(f"     WARNING: not registering {d}: {exc}", err=True)

            if run_id is not None:
                set_sweep_status(pdb, run_id, "registered")
        except Exception as exc:
            # A crash here must never leave the sweep stuck 'indexing'
            # forever — stamp it failed and re-raise.
            if run_id is not None:
                set_sweep_status(pdb, run_id, "failed", error=str(exc))
            raise


# ---------------------------------------------------------------------------
# refile-unknown-camera
# ---------------------------------------------------------------------------

@cli.command("refile-unknown-camera")
@click.option("--photo-root", default=None,
              help="Library root. Precedence: this flag, then PHOTO_ROOT, then "
                   "the DB's stored photo_root (the NAS stores none).")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB",
              help="Path to the SQLite database file.")
@click.option("--apply", is_flag=True, default=False,
              help="Actually move files. Default is a DRY RUN that writes nothing.")
@click.option("--audit", "audit_path", default=None,
              help="CSV audit written per file (action,source,destination,model,"
                   "size,hash,reason). REQUIRED with --apply — it is the undo.")
@click.option("--only", "only", multiple=True, metavar="DIR",
              help="Restrict to this *_unknown-camera folder (name or path). "
                   "Repeatable — do one small folder first.")
@click.option("--limit", default=None, type=int, help="Stop after N moves.")
@click.option("--include-indexed", is_flag=True, default=False,
              help="Also move files that have a photos row (or are some photo's "
                   "raw_filepath), updating filepath/folder/raw_filepath after "
                   "the move. Default skips them.")
@click.option("--infer-from-sibling", is_flag=True, default=False,
              help="For a file whose EXIF names no model, adopt the model of the "
                   "ONLY other folder for that date when it holds a same-stem "
                   "sibling. Off by default — a wrong guess mixes two bodies.")
@click.option("--undo", "undo_path", default=None, metavar="AUDIT.csv",
              help="Reverse the moves recorded in an audit CSV instead of refiling.")
def refile_unknown_camera_cmd(photo_root, db, apply, audit_path, only, limit,
                              include_indexed, infer_from_sibling, undo_path):
    """Re-file YYYY-MM-DD_unknown-camera/ onto the body each file's EXIF names.

    'unknown-camera' is the SD-card importer's fallback label, not a fact — it
    could not read a new body's RAW model, so those .ARW files were filed away
    from their own JPEGs. ingest._file_suffix self-corrects now; this repairs
    the files already on disk.

    The model comes ONLY from the file's own EXIF (never the date, never a
    sibling folder — two bodies were in use on several of these days). The date
    comes ONLY from the source folder's name.

    Nothing can be overwritten: the move is os.link + unlink (EEXIST instead of
    clobbering), because the nightly ingest writes into these same dated folders
    and the check-then-move window is real. A taken destination is hash-compared
    and reported as duplicate_left or conflict; the source is always left alone.

    A pre-flight refuses to run at all while any photos row stores a
    non-canonical path (absolute / './' / backslash / '//'): the DB link lookup
    matches paths as strings, so such a row could be missed and its file moved
    out from under it. --apply also takes ingest's sweep lock.

    Dry run by default (and read-only on the DB, and it never hashes). --apply
    requires --audit; that CSV, written intent-then-confirm per file, reverses
    the run:

        photosearch refile-unknown-camera --undo /data/refile.csv --apply
    """
    from photosearch.ingest import IngestAlreadyRunning
    from photosearch.refile import refile_unknown_camera, undo_refile, render_report

    if undo_path:
        stats = undo_refile(undo_path, db, apply=apply)
        click.echo(f"Undo from {undo_path}: {stats['candidates']:,} candidate rows")
        click.echo(f"  restored={stats['restored']:,}  "
                   f"would_restore={stats['would_restore']:,}  "
                   f"refused={stats['refused']:,}  "
                   f"never_started={stats['no_op']:,}  errors={stats['errors']:,}")
        for path, why in stats["refusals"]:
            click.echo(f"  REFUSED {path}: {why}")
        if not apply:
            click.echo("\nDry run — nothing restored. Re-run with --apply.")
        return

    last = {"folder": None}

    def _progress(ev):
        if ev.get("event") == "folder" and ev["name"] != last["folder"]:
            last["folder"] = ev["name"]
            click.echo(f"  [{ev['index'] + 1}/{ev['total']}] {ev['name']}", err=True)

    try:
        stats = refile_unknown_camera(
            photo_root, db, apply=apply, audit_path=audit_path,
            only=list(only) or None, limit=limit,
            include_indexed=include_indexed,
            infer_from_sibling=infer_from_sibling,
            on_progress=_progress,
        )
    except IngestAlreadyRunning as exc:
        # An ingest sweep is moving files under _incoming/ right now; refiling
        # the same tree concurrently would race it. Nothing is lost by waiting.
        raise click.ClickException(str(exc)) from None
    except (ValueError, FileNotFoundError) as exc:
        raise click.ClickException(str(exc)) from None

    for line in render_report(stats):
        click.echo(line)
    if apply and audit_path:
        click.echo(f"\nAudit: {audit_path}  "
                   f"(undo with --undo {audit_path} --apply)")


# ---------------------------------------------------------------------------
# unwrap-zip-videos
# ---------------------------------------------------------------------------

@cli.command("unwrap-zip-videos")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB",
              help="Path to the SQLite database file.")
@click.option("--photo-root", default=None,
              help="Library root. Precedence: this flag, then PHOTO_ROOT, then "
                   "the DB's stored photo_root (the NAS stores none).")
@click.option("--folder", default=None,
              help="Only this folder (or below), relative to the photo root.")
@click.option("--year", default=None, help="Only this top-level year folder.")
@click.option("--limit", default=None, type=int,
              help="Unwrap (or validate) at most N ZIP-wrapped files.")
@click.option("--mbps", default=30.0, show_default=True, type=float,
              help="Byte-rate cap (MB/s) on the extract/verify copies.")
@click.option("--apply", is_flag=True, default=False,
              help="Unwrap. Default: dry run (DB opened read-only, nothing written).")
@click.option("--audit", "audit_path", default=None,
              help="CSV audit (REQUIRED with --apply; must be outside the photo "
                   "root, e.g. /data/unwrap.csv). It is the undo.")
@click.option("--undo", "undo_path", default=None,
              help="Restore the zips recorded in this audit file "
                   "(dry run unless --apply).")
def unwrap_zip_videos_cmd(db, photo_root, folder, year, limit, mbps, apply,
                          audit_path, undo_path):
    """Extract ZIP-wrapped videos in place; the zip is kept as <name>.zip.

    Finds VIDEO_EXTENSIONS files whose first bytes are PK\\x03\\x04 (iOS Live
    bundle exports), validates exactly one safe video member, extracts it beside
    the file and swaps it in under the ORIGINAL name (filepath unchanged, mtime
    and mode preserved); the archive survives as IMG_1234.MOV.zip. A matching
    video row is reset for re-probe. Run on the NAS:

    \b
        photosearch unwrap-zip-videos --year 2016
        photosearch unwrap-zip-videos --year 2016 --apply --audit /data/unwrap-2016.csv
        photosearch unwrap-zip-videos --undo /data/unwrap-2016.csv [--apply]
    """
    from photosearch.ingest import IngestAlreadyRunning
    from photosearch import unwrap_zip_videos as UZ

    if limit is not None and limit <= 0:
        raise click.BadParameter("must be positive", param_hint="--limit")
    try:
        if undo_path:
            res = UZ.undo_unwrap(undo_path, db, apply=apply, mbps=mbps)
            click.echo(UZ.render_undo_report(res))
            if not apply:
                click.echo("\nDry run — nothing restored. Re-run with --apply.")
            return
        res = UZ.unwrap_zip_videos(
            db, photo_root=photo_root, folder=folder, year=year, limit=limit,
            apply=apply, audit_path=audit_path, mbps=mbps,
            on_progress=lambda c: click.echo(
                f"  ... zip {c['zip_found']:,}, unwrapped {c['unwrapped']:,}", err=True))
    except (IngestAlreadyRunning, UZ.UnwrapRefused, ValueError,
            FileNotFoundError) as exc:
        raise click.ClickException(str(exc)) from None
    click.echo(UZ.render_report(res))
    if apply:
        click.echo(f"\nAudit: {audit_path}  (undo with --undo {audit_path} --apply)")
    else:
        click.echo("\nDry run — nothing written. Re-run with --apply --audit /data/<file>.csv.")


# ---------------------------------------------------------------------------
# face-clusters
# ---------------------------------------------------------------------------

@cli.command("download-geonames")
@click.option("--cache-dir", default=None,
              help="Where to store the downloaded files. Default: "
                   "/data/geonames (container) or ~/.cache/photosearch/"
                   "geonames (host). Override via PHOTOSEARCH_GEONAMES_DIR.")
@click.option("--force", is_flag=True, default=False,
              help="Re-filter the CSV from the source files already on disk. "
                   "Use after changing the population/feature filter. Does NOT "
                   "re-download.")
@click.option("--refresh-source", is_flag=True, default=False,
              help="Re-download allCountries.zip + admin codes first (~400 MB), "
                   "then rebuild. Use when you want newer GeoNames data.")
def download_geonames_cmd(cache_dir, force, refresh_source):
    """Download + build the rich GeoNames dataset for reverse geocoding.

    One-time ~400 MB download. Produces a filtered CSV covering
    populated places + named POIs (parks, beaches, monuments, etc)
    that the stock ``reverse_geocoder`` cities1000 dataset doesn't
    include. After this completes, ``normalize-places --force``
    re-labels existing photos with the richer data.

    Disk cost: ~1.5 GB peak during processing, ~400 MB steady state.
    RAM cost at lookup time: ~1.4 GB (one Python dict per row — see the
    geonames_rich module docstring; it is NOT the KDTree that dominates).
    Kept as a module-level singleton so the cost is paid once per process.
    """
    from photosearch.geonames_rich import build_rich_dataset
    path = build_rich_dataset(cache_dir, force=force,
                              refresh_source=refresh_source)
    click.echo(f"\nRich GeoNames dataset ready at: {path}")
    click.echo("Re-label existing photos with:")
    click.echo("  $DC run --rm photosearch normalize-places --force")


@cli.command("normalize-places")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB",
              help="Path to the SQLite database file.")
@click.option("--batch-size", default=2000, type=int,
              help="Photos per reverse_geocoder batch + SQL commit.")
@click.option("--limit", default=0, type=int,
              help="Max rows to process (0 = all).")
@click.option("--force", is_flag=True, default=False,
              help="Re-normalize even rows that already have structured columns.")
def normalize_places(db, batch_size, limit, force):
    """Backfill country / admin1 / admin2 / locality columns (schema v19).

    Runs reverse_geocoder over every photo with GPS and fills the
    structured columns. Safe to re-run — skips rows that already have
    values unless --force. Called after the v19 migration or any time
    new photos are added; the indexer could do this inline but the
    one-shot backfill covers existing libraries without re-indexing.
    """
    with PhotoDB(db) as photo_db:
        where = ("WHERE gps_lat IS NOT NULL AND gps_lon IS NOT NULL"
                 + ("" if force else
                    " AND (country IS NULL OR admin1 IS NULL)"))
        limit_sql = f" LIMIT {limit}" if limit else ""
        rows = photo_db.conn.execute(
            f"SELECT id, gps_lat, gps_lon FROM photos {where}{limit_sql}"
        ).fetchall()
        if not rows:
            click.echo("No photos to normalize.")
            return

        click.echo(f"Normalizing {len(rows):,} photos…")
        import reverse_geocoder as rg

        processed = 0
        updated = 0
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            coords = [(r["gps_lat"], r["gps_lon"]) for r in batch]
            try:
                rg_results = rg.search(coords)
            except Exception as err:
                click.echo(f"  reverse_geocoder error on batch "
                           f"{start}-{start + len(batch)}: {err}")
                continue
            for photo_row, rg_row in zip(batch, rg_results):
                photo_db.conn.execute(
                    "UPDATE photos SET country=?, admin1=?, admin2=?, locality=? "
                    "WHERE id=?",
                    (rg_row.get("cc"), rg_row.get("admin1"),
                     rg_row.get("admin2"), rg_row.get("name"),
                     photo_row["id"]),
                )
                updated += 1
            photo_db.conn.commit()
            processed += len(batch)
            click.echo(f"  {processed:,}/{len(rows):,} photos processed…")

        click.echo(f"\nDone. Updated {updated:,} photos.")


@cli.command("dump-db")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB",
              help="Source DB path.")
@click.option("--to", "out_path", required=True,
              help="Destination file path for the backup.")
def dump_db(db, out_path):
    """Write a WAL-consistent binary backup of the DB to --to.

    Uses SQLite's backup() API for an online, consistent snapshot
    without blocking writers on the source DB. Intended for
    debug-db.sh's pull step: write into a bind-mounted location
    (e.g. /data/debug-dump.db) inside the container, then stream the
    file out via `docker compose run --entrypoint cat`.
    """
    import os
    import sqlite3 as _sqlite3
    if os.path.exists(out_path):
        os.unlink(out_path)
    src = _sqlite3.connect(db)
    try:
        dst = _sqlite3.connect(out_path)
        try:
            src.backup(dst)
        finally:
            dst.close()
    finally:
        src.close()
    size = os.path.getsize(out_path)
    click.echo(f"Wrote {size:,} bytes to {out_path}")


@cli.command("request-stats")
@click.option("--last", "last_n", default=500, show_default=True,
              help="Only the most recent N requests (0 = all).")
@click.option("--since", default=None,
              help="Only requests at or after this UTC timestamp prefix, "
                   "e.g. 2026-10-05 or 2026-10-05T14.")
@click.option("--include-polling", is_flag=True,
              help="Include page polling (/batches, maintenance status, "
                   "worker queues) and the worker fleet's own traffic.")
@click.option("--slowest", default=10, show_default=True,
              help="Also list the N slowest individual requests.")
@click.option("--recent", default=0,
              help="Also list the N most recent requests with who made them "
                   "and why.")
@click.option("--source", "only_source", default=None,
              help="Only one source: ui, claude, claude-mcp, agent, script, "
                   "worker, other.")
@click.option("--file", "log_file", default=None,
              help="Request log to read (default: beside the DB).")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB",
              help="Path to the SQLite database file (locates the log).")
def request_stats(last_n, since, include_polling, slowest, recent, only_source,
                  log_file, db):
    """Latency per API endpoint, from the persistent request log (web API
    plus MCP tool calls), with who made each request and why."""
    import re
    import statistics
    from photosearch import request_log

    paths = ([log_file] if log_file else
             [p for p in (request_log.default_path(db, s)
                          for s in request_log.STREAMS) if p])
    if not any(os.path.exists(p) for p in paths):
        raise click.ClickException(f"No request log at {', '.join(paths)}")
    polling = re.compile(
        r"^/api/(batches|worker/|admin/(maintenance-|workers/|incoming-status"
        r"|version|replica-status))")
    recs = request_log.read_records(*paths)
    if only_source:
        recs = [r for r in recs if r.get("source") == only_source]
    if since:
        recs = [r for r in recs if r.get("ts", "") >= since]
    if not include_polling:
        recs = [r for r in recs if not polling.match(r.get("path", ""))]
    if last_n:
        recs = recs[-last_n:]
    if not recs:
        click.echo("No matching requests.")
        return

    def pct(vals, q):
        return vals[min(len(vals) - 1, int(q * len(vals)))]

    groups: dict = {}
    for r in recs:
        key = f"{r['method']} {re.sub(r'/[0-9]+', '/{id}', r['path'])}"
        groups.setdefault(key, []).append(r)
    allms = sorted(r["ms"] for r in recs)
    by_source: dict = {}
    for r in recs:
        by_source[r.get("source", "?")] = by_source.get(r.get("source", "?"), 0) + 1
    click.echo(f"{len(recs)} requests, {recs[0]['ts']} -> {recs[-1]['ts']}  "
               f"median {statistics.median(allms):.0f} ms  "
               f"p90 {pct(allms, 0.9):.0f} ms  max {allms[-1]:.0f} ms")
    click.echo("by source: " + ", ".join(
        f"{k} {v}" for k, v in sorted(by_source.items(), key=lambda kv: -kv[1])))
    click.echo(f"{'endpoint':52s} {'n':>5s} {'median':>8s} {'p90':>8s} "
               f"{'max':>8s} {'errors':>6s}")
    for key, rs in sorted(groups.items(), key=lambda kv: -sum(r["ms"] for r in kv[1])):
        ms = sorted(r["ms"] for r in rs)
        errors = sum(1 for r in rs if r["status"] >= 500)
        click.echo(f"{key[:52]:52s} {len(rs):5d} {statistics.median(ms):7.0f}ms "
                   f"{pct(ms, 0.9):7.0f}ms {ms[-1]:7.0f}ms {errors:6d}")
    if slowest:
        click.echo(f"\nSlowest {slowest}:")
        for r in sorted(recs, key=lambda r: -r["ms"])[:slowest]:
            q = f"?{r['query']}" if r.get("query") else ""
            sse = " (to headers; SSE)" if r.get("streaming") else ""
            click.echo(f"  {r['ms']:8.0f} ms  {r['status']}  {r['ts']}  "
                       f"{r['method']} {r['path']}{q}"[:220] + sse)
            click.echo(f"             {_intent_line(r)}")
    if recent:
        click.echo(f"\nMost recent {recent}:")
        for r in recs[-recent:]:
            click.echo(f"  {r['ts'][:19]}  {r.get('source', '?'):10s} "
                       f"{r['ms']:7.0f} ms  {r['status']}  {_intent_line(r)}")


def _intent_line(r: dict) -> str:
    """The intent, marked when it was inferred rather than stated."""
    intent = r.get("intent") or f"{r['method']} {r['path']}"
    return f"{intent} [inferred]" if r.get("intent_inferred") else intent


@cli.command("person-coverage")
@click.argument("name")
@click.option("--place-like", "place_pattern", default=None,
              help="Optional place_name LIKE pattern to scope the coverage report "
                   "(e.g. 'Lucas Valley' or 'Marin').")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB",
              help="Path to the SQLite database file.")
def person_coverage(name, place_pattern, db):
    """Report face-match coverage stats for NAME.

    Diagnostic for "X has many photos in Y but only N show up for
    Person-X" queries — tells you whether the gap is face detection,
    face matching, or something else.
    """
    with PhotoDB(db) as photo_db:
        conn = photo_db.conn
        person_row = conn.execute(
            "SELECT id, name FROM persons WHERE LOWER(name) = LOWER(?)", (name,),
        ).fetchone()
        if not person_row:
            click.echo(f"Person '{name}' not registered.")
            return
        pid = person_row["id"]

        n_photos_total = conn.execute("SELECT COUNT(*) FROM photos").fetchone()[0]
        n_photos_with_face = conn.execute(
            "SELECT COUNT(DISTINCT photo_id) FROM faces").fetchone()[0]
        n_person_photos = conn.execute(
            "SELECT COUNT(DISTINCT photo_id) FROM faces WHERE person_id = ?",
            (pid,),
        ).fetchone()[0]
        n_person_faces = conn.execute(
            "SELECT COUNT(*) FROM faces WHERE person_id = ?", (pid,),
        ).fetchone()[0]

        click.echo(f"\nCoverage report for {person_row['name']!r}:")
        click.echo(f"  Photos total                 {n_photos_total:,}")
        click.echo(f"  Photos with ANY face         {n_photos_with_face:,}")
        click.echo(f"  Photos with {person_row['name']!r}-matched face  "
                   f"{n_person_photos:,}")
        click.echo(f"  Face rows for {person_row['name']!r}             "
                   f"{n_person_faces:,}")

        if place_pattern:
            like = f"%{place_pattern}%"
            n_place = conn.execute(
                "SELECT COUNT(*) FROM photos WHERE place_name LIKE ?",
                (like,),
            ).fetchone()[0]
            n_place_with_face = conn.execute(
                """SELECT COUNT(DISTINCT p.id) FROM photos p
                   JOIN faces f ON f.photo_id = p.id
                   WHERE p.place_name LIKE ?""", (like,),
            ).fetchone()[0]
            n_place_person = conn.execute(
                """SELECT COUNT(DISTINCT p.id) FROM photos p
                   JOIN faces f ON f.photo_id = p.id
                   WHERE p.place_name LIKE ? AND f.person_id = ?""",
                (like, pid),
            ).fetchone()[0]
            click.echo(f"\n  Scoped to place_name LIKE {place_pattern!r}:")
            click.echo(f"    Photos in place              {n_place:,}")
            click.echo(f"    …with ANY face               {n_place_with_face:,}")
            click.echo(f"    …with {person_row['name']!r}-matched face  "
                       f"{n_place_person:,}")


@cli.command("face-clusters")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB", help="Path to the SQLite database file.")
def face_clusters(db):
    """Show a summary of unidentified face clusters.

    Clusters are groups of similar faces not yet matched to a named person.
    Use this to identify who to label with 'add-person'.
    """
    with PhotoDB(db) as photo_db:
        rows = photo_db.conn.execute(
            """SELECT f.cluster_id,
                      COUNT(DISTINCT f.id) as face_count,
                      COUNT(DISTINCT f.photo_id) as photo_count
               FROM faces f
               WHERE f.person_id IS NULL AND f.cluster_id IS NOT NULL
               GROUP BY f.cluster_id
               ORDER BY face_count DESC"""
        ).fetchall()

        if not rows:
            click.echo("No unidentified face clusters found.")
            return

        click.echo(f"\nUnidentified face clusters:\n")
        click.echo(f"{'Cluster':<10} {'Faces':<10} {'Photos'}")
        click.echo("-" * 35)
        for row in rows:
            click.echo(f"{row['cluster_id']:<10} {row['face_count']:<10} {row['photo_count']}")

        click.echo(f"\nTotal: {len(rows)} cluster(s)")
        click.echo("Use 'add-person <name> --photo <ref.jpg>' to identify people.")


# ---------------------------------------------------------------------------
# correct-face
# ---------------------------------------------------------------------------

@cli.command("correct-face")
@click.argument("filename")
@click.argument("face_number", type=int)
@click.argument("correct_person")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB", help="Path to the SQLite database file.")
def correct_face(filename, face_number, correct_person, db):
    """Correct a face match in a photo.

    FACE_NUMBER is the face index shown by 'diagnose-photo' (1-based).
    Use CORRECT_PERSON as 'unknown' to clear a wrong match without reassigning.

    \b
    Examples:
      # Reassign face 1 in DSC04922 from Jamie to Alex
      python cli.py correct-face DSC04922.JPG 1 "Alex"

      # Clear a wrong match (mark face as unidentified)
      python cli.py correct-face DSC04922.JPG 2 unknown
    """
    with PhotoDB(db) as photo_db:
        photo_row = photo_db.conn.execute(
            "SELECT id FROM photos WHERE filename = ?", (filename,)
        ).fetchone()
        if not photo_row:
            click.echo(f"Photo '{filename}' not found in database.")
            return

        face_rows = photo_db.conn.execute(
            """SELECT f.id, f.person_id, p.name as person_name
               FROM faces f
               LEFT JOIN persons p ON p.id = f.person_id
               WHERE f.photo_id = ?
               ORDER BY f.id""",
            (photo_row["id"],),
        ).fetchall()

        if not face_rows:
            click.echo(f"No faces found in {filename}.")
            return

        if face_number < 1 or face_number > len(face_rows):
            click.echo(f"Face number must be between 1 and {len(face_rows)}.")
            return

        target_face = face_rows[face_number - 1]
        old_name = target_face["person_name"] or "Unidentified"

        if correct_person.lower() == "unknown":
            # Clear the match
            photo_db.conn.execute(
                "UPDATE faces SET person_id = NULL WHERE id = ?", (target_face["id"],)
            )
            photo_db.conn.commit()
            click.echo(f"✓ Face {face_number} in {filename} cleared (was: {old_name}).")
        else:
            # Reassign to the named person, creating them if needed
            person = photo_db.get_person_by_name(correct_person)
            if not person:
                person_id = photo_db.add_person(correct_person)
                click.echo(f"Created new person '{correct_person}'.")
            else:
                person_id = person["id"]

            # Through the shared manual-assign primitive, not a raw UPDATE: a
            # human naming a face overrules the duplicate resolver, so this
            # must clear any face/person exclusion for the pairing (and stamp
            # the source, which the raw UPDATE left on whatever the matcher
            # had written).
            photo_db.assign_face_to_person(
                target_face["id"], person_id, match_source="manual")
            photo_db.conn.commit()
            click.echo(f"✓ Face {face_number} in {filename} reassigned: {old_name} → {correct_person}.")


# ---------------------------------------------------------------------------
# clear-matches
# ---------------------------------------------------------------------------

@cli.command("clear-matches")
@click.argument("photo_dir", type=click.Path(exists=True))
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB", help="Path to the SQLite database file.")
@click.option("--person", default=None, help="Only clear matches for this person (by name).")
@click.option("--all-faces", is_flag=True, help="Also delete the detected face data itself, not just the person assignments.")
@click.option("--include-manual", is_flag=True, help="Also clear manual (UI) assignments. By default these are preserved.")
def clear_matches(photo_dir, db, person, all_faces, include_manual):
    """Clear face matches for all photos in a directory.

    By default this resets person_id to NULL on every auto-matched face
    in the directory, preserving manual assignments made through the UI.
    Use --include-manual to clear those too.

    \b
    Examples:
      # Clear auto matches in a folder (keeps manual + face detections)
      python cli.py clear-matches ../Photos/2026-02-08

      # Clear all matches including manual UI assignments
      python cli.py clear-matches ../Photos/2026-02-08 --include-manual

      # Clear only Jamie matches (leave others intact)
      python cli.py clear-matches ../Photos/2026-02-08 --person "Jamie"

      # Nuke everything — clear detections too (will need --faces to re-detect)
      python cli.py clear-matches ../Photos/2026-02-08 --all-faces
    """
    photo_dir = str(Path(photo_dir).resolve())

    with PhotoDB(db) as photo_db:
        # Find photos in the target directory
        all_rows = photo_db.conn.execute(
            "SELECT id, filepath FROM photos"
        ).fetchall()
        dir_photo_ids = []
        for row in all_rows:
            abs_path = photo_db.resolve_filepath(row["filepath"])
            if abs_path and abs_path.startswith(photo_dir + "/"):
                dir_photo_ids.append(row["id"])

        if not dir_photo_ids:
            click.echo(f"No indexed photos found in {photo_dir}")
            return

        # Build the face query
        placeholders = ",".join("?" * len(dir_photo_ids))

        # Manual-assignment filter: by default preserve manual (UI) assignments
        manual_guard = "" if include_manual else " AND (match_source IS NULL OR match_source != 'manual')"

        if all_faces:
            # Delete face records entirely (respects --include-manual)
            if include_manual:
                count = photo_db.conn.execute(
                    f"SELECT COUNT(*) as c FROM faces WHERE photo_id IN ({placeholders})",
                    dir_photo_ids,
                ).fetchone()["c"]
                photo_db.conn.execute(
                    f"DELETE FROM faces WHERE photo_id IN ({placeholders})",
                    dir_photo_ids,
                )
            else:
                count = photo_db.conn.execute(
                    f"SELECT COUNT(*) as c FROM faces WHERE photo_id IN ({placeholders}){manual_guard}",
                    dir_photo_ids,
                ).fetchone()["c"]
                photo_db.conn.execute(
                    f"DELETE FROM faces WHERE photo_id IN ({placeholders}){manual_guard}",
                    dir_photo_ids,
                )
                manual_kept = photo_db.conn.execute(
                    f"SELECT COUNT(*) as c FROM faces WHERE photo_id IN ({placeholders}) AND match_source = 'manual'",
                    dir_photo_ids,
                ).fetchone()["c"]
                if manual_kept:
                    click.echo(f"  Preserved {manual_kept} manual assignment(s). Use --include-manual to clear those too.")
            photo_db.conn.commit()
            click.echo(f"Deleted {count} face detection(s) across {len(dir_photo_ids)} photos in {photo_dir}")
            click.echo("Re-run with --faces to re-detect.")
        elif person:
            # Clear matches for a specific person
            person_row = photo_db.conn.execute(
                "SELECT id FROM persons WHERE name = ?", (person,)
            ).fetchone()
            if not person_row:
                click.echo(f"Person '{person}' not found. Use list-persons to see registered people.")
                return
            person_id = person_row["id"]
            count = photo_db.conn.execute(
                f"SELECT COUNT(*) as c FROM faces WHERE photo_id IN ({placeholders}) AND person_id = ?{manual_guard}",
                dir_photo_ids + [person_id],
            ).fetchone()["c"]
            photo_db.conn.execute(
                f"UPDATE faces SET person_id = NULL, match_source = NULL WHERE photo_id IN ({placeholders}) AND person_id = ?{manual_guard}",
                dir_photo_ids + [person_id],
            )
            photo_db.conn.commit()
            click.echo(f"Cleared {count} '{person}' match(es) across {len(dir_photo_ids)} photos.")
            if not include_manual:
                manual_kept = photo_db.conn.execute(
                    f"SELECT COUNT(*) as c FROM faces WHERE photo_id IN ({placeholders}) AND person_id = ? AND match_source = 'manual'",
                    dir_photo_ids + [person_id],
                ).fetchone()["c"]
                if manual_kept:
                    click.echo(f"  Preserved {manual_kept} manual assignment(s). Use --include-manual to clear those too.")
        else:
            # Clear all person assignments (preserve manual by default)
            count = photo_db.conn.execute(
                f"SELECT COUNT(*) as c FROM faces WHERE photo_id IN ({placeholders}) AND person_id IS NOT NULL{manual_guard}",
                dir_photo_ids,
            ).fetchone()["c"]
            photo_db.conn.execute(
                f"UPDATE faces SET person_id = NULL, match_source = NULL WHERE photo_id IN ({placeholders}) AND person_id IS NOT NULL{manual_guard}",
                dir_photo_ids,
            )
            photo_db.conn.commit()
            click.echo(f"Cleared {count} face match(es) across {len(dir_photo_ids)} photos in {photo_dir}")
            if not include_manual:
                manual_kept = photo_db.conn.execute(
                    f"SELECT COUNT(*) as c FROM faces WHERE photo_id IN ({placeholders}) AND match_source = 'manual'",
                    dir_photo_ids,
                ).fetchone()["c"]
                if manual_kept:
                    click.echo(f"  Preserved {manual_kept} manual assignment(s). Use --include-manual to clear those too.")

        click.echo("Re-run match-faces to re-match.")


# ---------------------------------------------------------------------------
# export / import manual face assignments
# ---------------------------------------------------------------------------

@cli.command("export-face-assignments")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB", help="Path to the SQLite database file.")
@click.option("--output", "-o", default="face_assignments.json", help="Output JSON file path.")
def export_face_assignments(db, output):
    """Export manual face-to-person assignments to a JSON file.

    This lets you preserve UI-made assignments across database rebuilds.

    \b
    Example:
      python cli.py export-face-assignments -o my_assignments.json
    """
    import json as _json

    with PhotoDB(db) as photo_db:
        rows = photo_db.conn.execute(
            """SELECT f.id, f.bbox_top, f.bbox_right,
                      f.bbox_bottom, f.bbox_left,
                      p.name as person_name,
                      ph.filepath
               FROM faces f
               JOIN persons p ON p.id = f.person_id
               JOIN photos ph ON ph.id = f.photo_id
               WHERE f.match_source = 'manual'
               ORDER BY ph.filepath, f.id"""
        ).fetchall()

        assignments = []
        for r in rows:
            assignments.append({
                "filepath": r["filepath"],
                "person_name": r["person_name"],
                "bbox": {
                    "top": r["bbox_top"],
                    "right": r["bbox_right"],
                    "bottom": r["bbox_bottom"],
                    "left": r["bbox_left"],
                },
            })

    with open(output, "w") as f:
        _json.dump({"assignments": assignments, "count": len(assignments)}, f, indent=2)

    click.echo(f"Exported {len(assignments)} manual assignment(s) to {output}")


@cli.command("import-face-assignments")
@click.argument("input_file", type=click.Path(exists=True))
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB", help="Path to the SQLite database file.")
def import_face_assignments(input_file, db):
    """Re-apply manual face assignments from a previously exported JSON file.

    Matches by filepath + bounding box overlap (>50% IoU) so assignments
    survive face re-detection even if face IDs change.

    \b
    Example:
      python cli.py import-face-assignments face_assignments.json
    """
    import json as _json

    with open(input_file) as f:
        data = _json.load(f)

    assignments = data.get("assignments", [])
    if not assignments:
        click.echo("No assignments found in file.")
        return

    matched = 0
    skipped = 0

    with PhotoDB(db) as photo_db:
        for a in assignments:
            filepath = a.get("filepath")
            person_name = a.get("person_name")
            bbox = a.get("bbox")
            if not filepath or not person_name or not bbox:
                skipped += 1
                continue

            photo = photo_db.conn.execute(
                "SELECT id FROM photos WHERE filepath = ?", (filepath,)
            ).fetchone()
            if not photo:
                skipped += 1
                continue

            person = photo_db.get_person_by_name(person_name)
            if not person:
                pid = photo_db.add_person(person_name)
            else:
                pid = person["id"]

            faces = photo_db.conn.execute(
                """SELECT id, bbox_top, bbox_right, bbox_bottom, bbox_left
                   FROM faces WHERE photo_id = ?""",
                (photo["id"],),
            ).fetchall()

            best_face_id = None
            best_iou = 0.0
            for face in faces:
                if face["bbox_top"] is None:
                    continue
                t1, r1, b1, l1 = bbox["top"], bbox["right"], bbox["bottom"], bbox["left"]
                t2, r2, b2, l2 = face["bbox_top"], face["bbox_right"], face["bbox_bottom"], face["bbox_left"]
                inter_t, inter_l = max(t1, t2), max(l1, l2)
                inter_b, inter_r = min(b1, b2), min(r1, r2)
                inter_area = max(0, inter_b - inter_t) * max(0, inter_r - inter_l)
                union_area = (b1 - t1) * (r1 - l1) + (b2 - t2) * (r2 - l2) - inter_area
                iou = inter_area / union_area if union_area > 0 else 0
                if iou > best_iou:
                    best_iou = iou
                    best_face_id = face["id"]

            if best_face_id and best_iou > 0.5:
                photo_db.assign_face_to_person(best_face_id, pid, match_source="manual")
                matched += 1
            else:
                skipped += 1

        photo_db.conn.commit()

    click.echo(f"Imported {matched} assignment(s), skipped {skipped}.")


# ---------------------------------------------------------------------------
# tag-photo
# ---------------------------------------------------------------------------

@cli.command("tag-photo")
@click.argument("filename")
@click.argument("person_name")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB", help="Path to the SQLite database file.")
def tag_photo(filename, person_name, db):
    """Manually tag a person as appearing in a photo, bypassing face detection.

    Useful when a face is obscured, wearing a hat, or too small to auto-detect.

    \b
    Example:
      python cli.py tag-photo DSC04894.JPG "Sam"
    """
    with PhotoDB(db) as photo_db:
        # Find the photo
        photo_row = photo_db.conn.execute(
            "SELECT * FROM photos WHERE filename = ?", (filename,)
        ).fetchone()
        if not photo_row:
            click.echo(f"Photo '{filename}' not found in database.")
            return

        # Find or create the person
        person = photo_db.get_person_by_name(person_name)
        if not person:
            person_id = photo_db.add_person(person_name)
            click.echo(f"Created new person '{person_name}'.")
        else:
            person_id = person["id"]

        # Check if already tagged
        existing = photo_db.conn.execute(
            """SELECT id FROM faces
               WHERE photo_id = ? AND person_id = ? AND bbox_top IS NULL""",
            (photo_row["id"], person_id),
        ).fetchone()
        if existing:
            click.echo(f"'{person_name}' is already manually tagged in {filename}.")
            return

        # Insert a face row with no bounding box (manual tag marker)
        photo_db.conn.execute(
            """INSERT INTO faces (photo_id, person_id, bbox_top, bbox_right, bbox_bottom, bbox_left)
               VALUES (?, ?, NULL, NULL, NULL, NULL)""",
            (photo_row["id"], person_id),
        )
        photo_db.conn.commit()
        click.echo(f"✓ Tagged '{person_name}' in {filename}.")


# ---------------------------------------------------------------------------
# diagnose-photo
# ---------------------------------------------------------------------------

@cli.command("diagnose-photo")
@click.argument("filename")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB", help="Path to the SQLite database file.")
def diagnose_photo(filename, db):
    """Show face detection details and match distances for a specific photo.

    \b
    Example:
      python cli.py diagnose-photo DSC04922.JPG
    """
    import struct
    import numpy as np
    from photosearch.db import FACE_DIMENSIONS
    from photosearch.faces import MATCH_TOLERANCE

    with PhotoDB(db) as photo_db:
        # Find the photo
        row = photo_db.conn.execute(
            "SELECT * FROM photos WHERE filename = ?", (filename,)
        ).fetchone()
        if not row:
            click.echo(f"Photo '{filename}' not found in database.")
            return

        photo_id = row["id"]
        click.echo(f"\nPhoto: {filename} (id={photo_id})")

        # Faces detected in this photo
        face_rows = photo_db.conn.execute(
            """SELECT f.id, f.person_id, f.cluster_id,
                      f.bbox_top, f.bbox_right, f.bbox_bottom, f.bbox_left,
                      p.name as person_name
               FROM faces f
               LEFT JOIN persons p ON p.id = f.person_id
               WHERE f.photo_id = ?""",
            (photo_id,),
        ).fetchall()

        if not face_rows:
            click.echo("  No faces detected in this photo.")
            click.echo("  Try re-indexing with --faces to detect faces.")
            return

        click.echo(f"  {len(face_rows)} face(s) detected:\n")

        # Load all known person reference encodings
        ref_rows = photo_db.conn.execute(
            """SELECT fr.id, fr.person_id, p.name
               FROM face_references fr
               JOIN persons p ON p.id = fr.person_id"""
        ).fetchall()
        ref_data = []
        for ref_row in ref_rows:
            enc_row = photo_db.conn.execute(
                "SELECT encoding FROM face_ref_encodings WHERE ref_id = ?", (ref_row["id"],)
            ).fetchone()
            if enc_row:
                enc = np.array(struct.unpack(f"{FACE_DIMENSIONS}f", enc_row["encoding"]))
                ref_data.append((ref_row["person_id"], ref_row["name"], enc))

        # Thresholds for the ✓/~/✗ symbols (L2 distance on 512-dim ArcFace)
        match_thresh = MATCH_TOLERANCE          # 0.9 — definite match
        close_thresh = MATCH_TOLERANCE + 0.15   # 1.05 — borderline

        for i, face in enumerate(face_rows, 1):
            label = face["person_name"] or f"Unidentified (cluster {face['cluster_id']})"
            bbox = (face["bbox_top"], face["bbox_right"], face["bbox_bottom"], face["bbox_left"])
            size = (face["bbox_bottom"] - face["bbox_top"], face["bbox_right"] - face["bbox_left"])
            click.echo(f"  Face {i}: {label}")
            click.echo(f"    Bounding box: top={bbox[0]} right={bbox[1]} bottom={bbox[2]} left={bbox[3]}")
            click.echo(f"    Face size:    {size[0]}px × {size[1]}px")

            # Get this face's encoding
            enc_row = photo_db.conn.execute(
                "SELECT encoding FROM face_encodings WHERE face_id = ?", (face["id"],)
            ).fetchone()
            if not enc_row or not ref_data:
                click.echo(f"    (No encoding stored or no persons registered)")
                continue

            face_enc = np.array(struct.unpack(f"{FACE_DIMENSIONS}f", enc_row["encoding"]))
            click.echo(f"    Distances to known persons (ArcFace L2):")

            # One distance per person — keep the best (lowest) across all their references
            seen_persons: dict[str, float] = {}
            for _, person_name, ref_enc in ref_data:
                dist = float(np.linalg.norm(face_enc - ref_enc))
                if person_name not in seen_persons or dist < seen_persons[person_name]:
                    seen_persons[person_name] = dist

            for person_name, dist in sorted(seen_persons.items(), key=lambda x: x[1]):
                symbol = "✓" if dist <= match_thresh else ("~" if dist <= close_thresh else "✗")
                click.echo(f"      {symbol} {person_name}: {dist:.4f}")

            click.echo(
                f"    (✓ = match ≤{match_thresh} | "
                f"~ = borderline ≤{close_thresh:.2f}, try --tolerance {close_thresh:.2f} | "
                f"✗ = no match)"
            )
        click.echo("")


# ---------------------------------------------------------------------------
# find-dupes
# ---------------------------------------------------------------------------

@cli.command("find-dupes")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB", help="Path to the SQLite database file.")
@click.option("--output", "-o", default=None, help="Write a list of suggested deletions to this file (one path per line).")
@click.option("--named", is_flag=True, default=False, help="Also report _1/_2 naming-pattern duplicates even if hashes differ.")
@click.option("--remove-from-db", is_flag=True, default=False,
              help="Remove junk entries (._* sidecars, numbered copies whose original is also indexed) "
                   "from the database. Does NOT delete files on disk.")
def find_dupes(db, output, named, remove_from_db):
    """Find duplicate photos in the database.

    \b
    Two detection methods:
      Content duplicates  — same file_hash (byte-for-byte identical, any filename).
      Named duplicates    — files like DSC06241_1.JPG alongside DSC06241.JPG
                           (--named flag; useful for camera copy artifacts).

    \b
    The suggested deletion list (--output) always keeps the file with the
    shorter/simpler name (no _N suffix) and marks the rest for deletion.
    Photos are never deleted automatically — the list is yours to review first.
    """
    import re as _re

    with PhotoDB(db) as photo_db:

        # ── 1. Content duplicates (same file_hash) ──────────────────────────
        rows = photo_db.conn.execute(
            """SELECT file_hash, COUNT(*) as cnt,
                      GROUP_CONCAT(filepath, '|') as paths,
                      GROUP_CONCAT(filename, '|') as names
               FROM photos
               WHERE file_hash IS NOT NULL
               GROUP BY file_hash
               HAVING cnt > 1
               ORDER BY cnt DESC"""
        ).fetchall()

        content_groups = []
        for row in rows:
            paths = row["paths"].split("|")
            names = row["names"].split("|")
            content_groups.append(list(zip(names, paths)))

        total_content_dupes = sum(len(g) - 1 for g in content_groups)
        click.echo(f"\nContent duplicates (same file hash): {len(content_groups)} group(s), "
                   f"{total_content_dupes} extra file(s)\n")

        # Canonical-path scoring: lower tuple wins (kept), rest deleted.
        # 1. Not under canonical YYYY/YYYY-MM-DD[_suffix]/ structure → demote.
        #    Requires the date folder's year to match the parent year folder,
        #    so `duplicate filenames/2016-05-14/...` is correctly excluded.
        # 2. Filename has (N) or -NNN copy marker → demote (browser /
        #    Photos export numbering). _N is intentionally NOT detected
        #    — it overlaps with Canon's 100_0046.JPG naming.
        # 3. Shorter filename, then shorter path as final tiebreakers.
        _CANON_PATH = _re.compile(r'(?:^|/)(\d{4})/\1-\d{2}-\d{2}[^/]*/[^/]+$')
        _COPY_MARK = _re.compile(r'(?:\(\d+\)|-\d{3,})\.[^.]+$', _re.IGNORECASE)

        def _canonical_key(name_path):
            name, path = name_path
            return (
                0 if _CANON_PATH.search("/" + path) else 1,
                1 if _COPY_MARK.search(name) else 0,
                len(name),
                name,
                len(path),
                path,
            )

        to_delete = []

        for i, group in enumerate(content_groups, 1):
            group_sorted = sorted(group, key=_canonical_key)
            keep_name, keep_path = group_sorted[0]
            if i <= 50:
                click.echo(f"  Group {i}: keep {keep_path}")
            for name, path in group_sorted[1:]:
                if i <= 50:
                    click.echo(f"           del  {path}")
                to_delete.append(path)

        if len(content_groups) > 50:
            click.echo(f"  ... and {len(content_groups) - 50} more groups (full list in --output)")

        # ── 2. Named duplicates (_1, _2 suffix pattern) ─────────────────────
        named_extras = []
        if named:
            _suffix_re = _re.compile(r'^(.+?)_(\d+)(\.[^.]+)$', _re.IGNORECASE)
            all_photos = photo_db.conn.execute(
                "SELECT filename, filepath FROM photos ORDER BY filename"
            ).fetchall()

            # Build a set of all filenames for quick lookup
            all_names = {row["filename"].lower() for row in all_photos}

            for row in all_photos:
                m = _suffix_re.match(row["filename"])
                if not m:
                    continue
                stem, _num, ext = m.groups()
                original_name = f"{stem}{ext}"
                if original_name.lower() in all_names:
                    named_extras.append((original_name, row["filename"], row["filepath"]))

            click.echo(f"\nNamed duplicates (_N suffix with matching original): {len(named_extras)} file(s)\n")
            for orig, dupe_name, dupe_path in named_extras[:100]:
                click.echo(f"  original: {orig}  →  dupe: {dupe_path}")
                if dupe_path not in to_delete:
                    to_delete.append(dupe_path)

            if len(named_extras) > 100:
                click.echo(f"  ... and {len(named_extras) - 100} more (use --output to see all)")

        # ── Summary and optional output file ────────────────────────────────
        click.echo(f"\nTotal suggested deletions: {len(to_delete)} file(s)")
        click.echo("Nothing has been deleted — review the list before acting.")

        if output:
            with open(output, "w") as f:
                for path in to_delete:
                    f.write(path + "\n")
            click.echo(f"Deletion list written to: {output}")
            click.echo("To remove after review:  xargs rm < " + output)

        # ── Optional: purge junk entries from DB ──────────────────────────────
        if remove_from_db:
            click.echo("\n--- Purging junk from database (files not touched) ---")
            removed = 0

            # 1. Remove macOS AppleDouble sidecars (._*)
            sidecar_ids = [
                row["id"] for row in photo_db.conn.execute(
                    "SELECT id FROM photos WHERE filename LIKE '._%%'"
                ).fetchall()
            ]
            if sidecar_ids:
                placeholders = ",".join("?" * len(sidecar_ids))
                photo_db.conn.execute(f"DELETE FROM photos WHERE id IN ({placeholders})", sidecar_ids)
                click.echo(f"  Removed {len(sidecar_ids)} macOS sidecar entries (._*)")
                removed += len(sidecar_ids)

            # 2. Remove numbered copies (_1, _2 …) whose original is also in the DB
            all_rows = photo_db.conn.execute(
                "SELECT id, filename, filepath FROM photos"
            ).fetchall()
            all_filenames_lower = {row["filename"].lower() for row in all_rows}
            numbered_ids = []
            for row in all_rows:
                m = _re.match(r'^(.+?)_\d+(\.[^.]+)$', row["filename"], _re.IGNORECASE)
                if m:
                    original = f"{m.group(1)}{m.group(2)}"
                    if original.lower() in all_filenames_lower:
                        numbered_ids.append(row["id"])
            if numbered_ids:
                placeholders = ",".join("?" * len(numbered_ids))
                photo_db.conn.execute(f"DELETE FROM photos WHERE id IN ({placeholders})", numbered_ids)
                click.echo(f"  Removed {len(numbered_ids)} numbered-copy entries (*_1.JPG, *_2.JPG, …)")
                removed += len(numbered_ids)

            photo_db.conn.commit()
            click.echo(f"  Total DB entries removed: {removed} (files on disk unchanged)")


# ---------------------------------------------------------------------------
# stats
# ---------------------------------------------------------------------------

@cli.command()
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB", help="Path to the SQLite database file.")
def stats(db):
    """Show database statistics."""
    if not os.path.exists(db):
        click.echo(f"Database not found: {db}")
        return

    with PhotoDB(db) as photo_db:
        photo_count = photo_db.photo_count()
        clip_count = photo_db.conn.execute("SELECT COUNT(*) as c FROM clip_embeddings").fetchone()["c"]
        face_count = photo_db.conn.execute("SELECT COUNT(*) as c FROM faces").fetchone()["c"]
        person_count = photo_db.conn.execute("SELECT COUNT(*) as c FROM persons").fetchone()["c"]
        unmatched = photo_db.conn.execute(
            "SELECT COUNT(*) as c FROM faces WHERE person_id IS NULL"
        ).fetchone()["c"]
        described = photo_db.conn.execute(
            "SELECT COUNT(*) as c FROM photos WHERE description IS NOT NULL"
        ).fetchone()["c"]
        scored = photo_db.conn.execute(
            "SELECT COUNT(*) as c FROM photos WHERE aesthetic_score IS NOT NULL"
        ).fetchone()["c"]

        click.echo(f"Database:        {db}")
        click.echo(f"Photos indexed:  {photo_count}")
        click.echo(f"CLIP embedded:   {clip_count}/{photo_count}")
        click.echo(f"Faces detected:  {face_count} ({unmatched} unmatched)")
        click.echo(f"Persons named:   {person_count}")
        click.echo(f"Descriptions:    {described}/{photo_count}")
        click.echo(f"Quality scored:  {scored}/{photo_count}")

        if scored > 0:
            score_stats = photo_db.conn.execute(
                """SELECT MIN(aesthetic_score) as min_s, MAX(aesthetic_score) as max_s,
                          AVG(aesthetic_score) as avg_s
                   FROM photos WHERE aesthetic_score IS NOT NULL"""
            ).fetchone()
            click.echo(f"  Score range:   {score_stats['min_s']:.2f} – {score_stats['max_s']:.2f} "
                       f"(mean: {score_stats['avg_s']:.2f})")

        if photo_count > 0:
            rows = photo_db.conn.execute(
                "SELECT filename, date_taken, camera_model FROM photos LIMIT 5"
            ).fetchall()
            click.echo(f"\nSample photos:")
            for row in rows:
                click.echo(f"  {row['filename']}  {row['date_taken'] or ''}  {row['camera_model'] or ''}")


# ---------------------------------------------------------------------------
# show-descriptions
# ---------------------------------------------------------------------------

@cli.command("show-descriptions")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB", help="Path to the SQLite database file.")
@click.argument("filename", required=False)
def show_descriptions(db, filename):
    """Show LLaVA-generated descriptions for photos.

    If FILENAME is given, show that photo's description. Otherwise show all.

    \b
    Examples:
      python cli.py show-descriptions
      python cli.py show-descriptions DSC04894.JPG
    """
    with PhotoDB(db) as photo_db:
        if filename:
            row = photo_db.conn.execute(
                "SELECT filename, description FROM photos WHERE filename = ?", (filename,)
            ).fetchone()
            if not row:
                click.echo(f"Photo '{filename}' not found.")
                return
            desc = row["description"] or "(no description)"
            click.echo(f"\n{row['filename']}:\n  {desc}\n")
        else:
            rows = photo_db.conn.execute(
                "SELECT filename, description FROM photos ORDER BY filename"
            ).fetchall()
            for row in rows:
                desc = row["description"] or "(no description)"
                click.echo(f"\n{row['filename']}:")
                click.echo(f"  {desc}")
            click.echo()


# ---------------------------------------------------------------------------
# show-quality
# ---------------------------------------------------------------------------

@cli.command("show-quality")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB", help="Path to the SQLite database file.")
@click.option("--sort", "sort_order", type=click.Choice(["score", "name"]), default="score",
              help="Sort by aesthetic score (descending) or filename.")
@click.option("--min", "min_score", type=float, default=None, help="Only show photos above this score.")
@click.option("--detail", is_flag=True, help="Show concept breakdown and critique for each photo.")
@click.argument("directory", required=False, default=None)
def show_quality(db, sort_order, min_score, detail, directory):
    """Show aesthetic quality scores for photos.

    Optionally pass a DIRECTORY to show only photos indexed from that path.

    \b
    Examples:
      python cli.py show-quality
      python cli.py show-quality ../sample
      python cli.py show-quality --sort name
      python cli.py show-quality --min 5.0
      python cli.py show-quality --detail ../sample
    """
    with PhotoDB(db) as photo_db:
        if sort_order == "score":
            order = "aesthetic_score DESC"
        else:
            order = "filename"

        cols = "filename, aesthetic_score"
        if detail:
            cols = "filename, aesthetic_score, aesthetic_concepts, aesthetic_critique, tags"

        # Build WHERE clause
        conditions = []
        params = []

        if directory:
            resolved_dir = str(Path(directory).resolve())
            # Match both absolute and relative paths
            rel_dir = photo_db.relative_filepath(resolved_dir)
            conditions.append("(filepath LIKE ? OR filepath LIKE ?)")
            params.extend([resolved_dir + "/%", rel_dir + "/%"])

        if min_score is not None:
            conditions.append("aesthetic_score IS NOT NULL AND aesthetic_score >= ?")
            params.append(min_score)

        where = "WHERE " + " AND ".join(conditions) if conditions else ""

        rows = photo_db.conn.execute(
            f"SELECT {cols} FROM photos {where} ORDER BY {order}",
            params,
        ).fetchall()

        if not rows:
            click.echo("No photos with quality scores found. Run 'index --quality' first.")
            return

        scored = [r for r in rows if r["aesthetic_score"] is not None]
        unscored = [r for r in rows if r["aesthetic_score"] is None]

        if detail:
            for row in scored:
                score = row["aesthetic_score"]
                bar = "█" * int(score) + "░" * (10 - int(score))
                click.echo(f"\n{'─' * 70}")
                click.echo(f"  {row['filename']}  —  {score:.2f}  {bar}")

                # Concept breakdown
                if row["aesthetic_concepts"]:
                    try:
                        concepts = json.loads(row["aesthetic_concepts"])
                        strengths = concepts.get("strengths", [])
                        weaknesses = concepts.get("weaknesses", [])
                        if strengths:
                            click.echo(f"  Strengths:  {', '.join(strengths)}")
                        if weaknesses:
                            click.echo(f"  Weaknesses: {', '.join(weaknesses)}")
                    except (json.JSONDecodeError, TypeError):
                        pass

                # LLM critique
                if row["aesthetic_critique"]:
                    click.echo(f"  Critique:   {row['aesthetic_critique']}")

                # Semantic tags
                if row["tags"]:
                    try:
                        tags = json.loads(row["tags"])
                        click.echo(f"  Tags:       {', '.join(tags)}")
                    except (json.JSONDecodeError, TypeError):
                        pass

            click.echo(f"{'─' * 70}")
        else:
            click.echo(f"\n{'Filename':<55} {'Score'}")
            click.echo("-" * 65)
            for row in scored:
                score = row["aesthetic_score"]
                bar = "█" * int(score) + "░" * (10 - int(score))
                click.echo(f"{row['filename']:<55} {score:>5.2f}  {bar}")

        if unscored:
            click.echo(f"\n({len(unscored)} photo(s) not yet scored)")

        # Summary stats
        if scored:
            scores = [r["aesthetic_score"] for r in scored]
            click.echo(f"\n{len(scored)} scored — range: {min(scores):.2f}–{max(scores):.2f}, "
                        f"mean: {sum(scores)/len(scores):.2f}")

        if scored:
            scores = [r["aesthetic_score"] for r in scored]
            click.echo(f"\n{len(scored)} photos scored: "
                       f"{min(scores):.2f} – {max(scores):.2f} "
                       f"(mean: {sum(scores)/len(scores):.2f})")


# ---------------------------------------------------------------------------
# serve (web UI)
# ---------------------------------------------------------------------------

@cli.command()
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB", help="Path to the SQLite database file.")
@click.option("--host", default="0.0.0.0", help="Host to bind to.")
@click.option("--port", default=8000, help="Port to listen on.")
@click.option("--reload", is_flag=True, help="Enable auto-reload for development.")
def serve(db, host, port, reload):
    """Launch the web UI for browsing and searching photos.

    \b
    Example:
      python cli.py serve
      python cli.py serve --port 3000
      python cli.py serve --db /path/to/photo_index.db
    """
    import uvicorn
    os.environ["PHOTOSEARCH_DB"] = db
    click.echo(f"Starting photo search UI at http://{host}:{port}")
    click.echo(f"Database: {db}")
    click.echo("Press Ctrl+C to stop.\n")
    uvicorn.run(
        "photosearch.web:app",
        host=host,
        port=port,
        reload=reload,
        log_level="info",
    )


# ---------------------------------------------------------------------------
# remap-paths
# ---------------------------------------------------------------------------

@cli.command("remap-paths")
@click.argument("old_prefix")
@click.argument("new_prefix")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB", help="Path to the SQLite database file.")
@click.option("--dry-run", is_flag=True, help="Show what would change without modifying the database.")
def remap_paths(old_prefix, new_prefix, db, dry_run):
    """Rewrite stored filepaths when photos move to a new location.

    Replaces OLD_PREFIX with NEW_PREFIX in all photo filepaths.
    Essential when moving a Mac-built database to a NAS where photos
    are mounted at a different path.

    \b
    Examples:
      # Moving from Mac to Docker container:
      python cli.py remap-paths /Users/matt/Pictures /photos

      # Preview changes without modifying:
      python cli.py remap-paths /Users/matt/Pictures /photos --dry-run

      # Moving to a UGREEN NAS volume:
      python cli.py remap-paths /Users/matt/Pictures /volume1/photos
    """
    with PhotoDB(db) as photo_db:
        rows = photo_db.conn.execute(
            "SELECT id, filepath, raw_filepath FROM photos WHERE filepath LIKE ?",
            (f"{old_prefix}%",),
        ).fetchall()

        if not rows:
            click.echo(f"No photos found with prefix '{old_prefix}'.")
            return

        click.echo(f"Found {len(rows)} photo(s) matching '{old_prefix}'.")

        if dry_run:
            for row in rows[:5]:
                old = row["filepath"]
                new = new_prefix + old[len(old_prefix):]
                click.echo(f"  {old}")
                click.echo(f"  → {new}")
            if len(rows) > 5:
                click.echo(f"  ... and {len(rows) - 5} more")
            click.echo("\nNo changes made (dry run).")
            return

        updated = photo_db.remap_paths(old_prefix, new_prefix)
        click.echo(f"Updated {updated} filepath(s): '{old_prefix}' → '{new_prefix}'.")


@cli.command("relocate-into-year-dirs")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB", help="Path to the SQLite database file.")
@click.option("--dry-run", is_flag=True, help="Show what would change without modifying the database.")
@click.option("--conflicts-file", default="/data/relocate-conflicts.txt",
              help="Write the full list of skipped target-path conflicts here. "
                   "Defaults to /data/ so the file persists in the photosearch-data volume.")
def relocate_into_year_dirs(db, dry_run, conflicts_file):
    """Prepend a YYYY/ directory to filepaths, derived from the leading folder.

    Use when photos have been moved from 'SHOOT_DIR/photo.jpg' into
    'YYYY/SHOOT_DIR/photo.jpg', where the shoot directory already starts
    with the year (e.g. '2013-05-04 Cabalette 40th Anniversary').

    Rows whose first path component doesn't start with a 4-digit year are
    skipped (already relocated, or not year-organized).
    """
    import re
    year_re = re.compile(r"^(\d{4})")

    with PhotoDB(db) as photo_db:
        rows = photo_db.conn.execute(
            "SELECT id, filepath, raw_filepath FROM photos"
        ).fetchall()

        existing_paths = {r["filepath"] for r in rows if r["filepath"]}

        planned = []
        skipped_no_year = 0
        skipped_already = 0
        conflicts = []

        for row in rows:
            fp = row["filepath"] or ""
            first, _, _ = fp.partition("/")
            m = year_re.match(first)
            if not m:
                skipped_no_year += 1
                continue
            year = m.group(1)
            if first == year:
                skipped_already += 1
                continue
            new_fp = f"{year}/{fp}"
            if new_fp in existing_paths:
                conflicts.append((row["id"], fp, new_fp))
                continue
            new_raw = None
            raw = row["raw_filepath"]
            if raw:
                raw_first, _, _ = raw.partition("/")
                rm = year_re.match(raw_first)
                if rm and raw_first != rm.group(1):
                    new_raw = f"{rm.group(1)}/{raw}"
            planned.append((row["id"], fp, new_fp, raw, new_raw))

        click.echo(f"Found {len(rows)} photo(s).")
        click.echo(f"  {len(planned)} will be relocated.")
        click.echo(f"  {skipped_no_year} skipped (first folder has no leading year).")
        click.echo(f"  {skipped_already} skipped (already under a YYYY/ folder).")
        if conflicts:
            click.echo(f"  {len(conflicts)} skipped (target path already in DB — likely re-indexed duplicate).")
            with open(conflicts_file, "w") as f:
                f.write("# id\told_filepath\tnew_filepath (already in DB)\n")
                for _id, old, new in conflicts:
                    f.write(f"{_id}\t{old}\t{new}\n")
            click.echo(f"  Full conflict list written to: {conflicts_file}")

        if not planned:
            return

        if dry_run:
            for _id, old, new, _raw, _new_raw in planned[:5]:
                click.echo(f"  {old}")
                click.echo(f"  → {new}")
            if len(planned) > 5:
                click.echo(f"  ... and {len(planned) - 5} more")
            click.echo("\nNo changes made (dry run).")
            return

        from photosearch.db import set_photo_filepath, _KEEP
        for pid, _old, new_fp, _raw, new_raw in planned:
            # Shared primitive: also re-derives photos.folder, which a bare
            # UPDATE of filepath used to leave stale.
            set_photo_filepath(
                photo_db.conn, pid, new_fp,
                raw_filepath=new_raw if new_raw is not None else _KEEP,
            )
        photo_db.conn.commit()
        click.echo(f"Updated {len(planned)} filepath(s).")


@cli.command("diagnose-relocate-conflicts")
@click.argument("conflicts_file", default="/data/relocate-conflicts.txt")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB", help="Path to the SQLite database file.")
def diagnose_relocate_conflicts(conflicts_file, db):
    """Compare each (old, new) row pair from relocate-into-year-dirs conflicts.

    Prints per-pair summary of which row has descriptions, tags, scores,
    file_hash, faces, collection memberships, and related child rows, so
    you can decide whether to merge or just drop the orphaned old rows.
    """
    pairs = []
    with open(conflicts_file) as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            try:
                old_id = int(parts[0])
            except ValueError:
                continue
            pairs.append((old_id, parts[1], parts[2]))

    if not pairs:
        click.echo("No conflict entries found.")
        return

    def _row_summary(db_, row) -> dict:
        if not row:
            return {"exists": False}
        pid = row["id"]
        # CLIP embedding lives in a vec table
        try:
            has_clip = db_.conn.execute(
                "SELECT 1 FROM clip_embeddings WHERE photo_id = ? LIMIT 1", (pid,)
            ).fetchone() is not None
        except Exception:
            has_clip = None
        face_count = db_.conn.execute(
            "SELECT COUNT(*) FROM faces WHERE photo_id = ?", (pid,)
        ).fetchone()[0]
        coll_count = db_.conn.execute(
            "SELECT COUNT(*) FROM collection_photos WHERE photo_id = ?", (pid,)
        ).fetchone()[0]
        stack_count = db_.conn.execute(
            "SELECT COUNT(*) FROM stack_members WHERE photo_id = ?", (pid,)
        ).fetchone()[0]
        rev_count = db_.conn.execute(
            "SELECT COUNT(*) FROM review_selections WHERE photo_id = ?", (pid,)
        ).fetchone()[0]
        try:
            gp_count = db_.conn.execute(
                "SELECT COUNT(*) FROM google_photos_uploads WHERE photo_id = ?", (pid,)
            ).fetchone()[0]
        except Exception:
            gp_count = 0
        wp_count = db_.conn.execute(
            "SELECT COUNT(*) FROM worker_processed WHERE photo_id = ?", (pid,)
        ).fetchone()[0]
        return {
            "exists": True,
            "id": pid,
            "hash": bool(row["file_hash"]),
            "desc": bool(row["description"]),
            "tags": bool(row["tags"]),
            "aesth": row["aesthetic_score"] is not None,
            "concepts": bool(row["aesthetic_concepts"]),
            "critique": bool(row["aesthetic_critique"]),
            "clip": has_clip,
            "faces": face_count,
            "coll": coll_count,
            "stack": stack_count,
            "review": rev_count,
            "gphotos": gp_count,
            "wproc": wp_count,
        }

    def _fmt(s):
        if not s.get("exists"):
            return "(row missing)"
        parts = []
        for k in ("hash", "desc", "tags", "aesth", "concepts", "critique", "clip"):
            parts.append(f"{k}={'Y' if s[k] else '-'}")
        parts.append(f"faces={s['faces']}")
        parts.append(f"coll={s['coll']}")
        parts.append(f"stack={s['stack']}")
        parts.append(f"review={s['review']}")
        parts.append(f"gphotos={s['gphotos']}")
        parts.append(f"wproc={s['wproc']}")
        return " ".join(parts)

    totals = {"old_only": 0, "new_only": 0, "both": 0, "neither": 0}

    with PhotoDB(db) as pdb:
        click.echo(f"Comparing {len(pairs)} conflict pair(s):\n")
        for old_id, old_path, new_path in pairs:
            old_row = pdb.conn.execute(
                "SELECT * FROM photos WHERE id = ?", (old_id,)
            ).fetchone()
            new_row = pdb.conn.execute(
                "SELECT * FROM photos WHERE filepath = ?", (new_path,)
            ).fetchone()

            old_s = _row_summary(pdb, old_row)
            new_s = _row_summary(pdb, new_row)

            # Tally: does old have something new lacks?
            old_has_data = old_s.get("exists") and any([
                old_s.get("desc"), old_s.get("tags"),
                old_s.get("aesth"), old_s.get("clip"),
                old_s.get("faces"), old_s.get("coll"),
                old_s.get("stack"), old_s.get("review"),
                old_s.get("gphotos"),
            ])
            new_has_data = new_s.get("exists") and any([
                new_s.get("desc"), new_s.get("tags"),
                new_s.get("aesth"), new_s.get("clip"),
                new_s.get("faces"), new_s.get("coll"),
                new_s.get("stack"), new_s.get("review"),
                new_s.get("gphotos"),
            ])
            if old_has_data and new_has_data:
                totals["both"] += 1
            elif old_has_data:
                totals["old_only"] += 1
            elif new_has_data:
                totals["new_only"] += 1
            else:
                totals["neither"] += 1

            new_id = new_row["id"] if new_row else "?"
            click.echo(f"  {old_path}")
            click.echo(f"    old  (id={old_id}): {_fmt(old_s)}")
            click.echo(f"    new  (id={new_id}): {_fmt(new_s)}")
            click.echo("")

    click.echo("Summary:")
    click.echo(f"  Only old row has data:    {totals['old_only']}  → would lose work if deleted")
    click.echo(f"  Only new row has data:    {totals['new_only']}  → safe to delete old")
    click.echo(f"  Both have data:           {totals['both']}  → merge candidates")
    click.echo(f"  Neither has data:         {totals['neither']}  → safe to delete old")


@cli.command("merge-relocate-conflicts")
@click.argument("conflicts_file", default="/data/relocate-conflicts.txt")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB", help="Path to the SQLite database file.")
@click.option("--dry-run", is_flag=True, help="Show what would change without modifying the database.")
def merge_relocate_conflicts(conflicts_file, db, dry_run):
    """Merge each old → new row pair from the relocate conflicts file.

    For each (old_id, new_path) pair:
      1. Fill in NULL annotation fields on the new row from the old row.
      2. Re-point child-table rows (clip_embeddings, faces, collection_photos,
         stack_members, review_selections, google_photos_uploads, worker_processed)
         from old_id → new_id, skipping rows that would collide with an existing
         (photo_id, ...) row on the new side.
      3. Delete the old row.
    """
    pairs = []
    with open(conflicts_file) as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            try:
                old_id = int(parts[0])
            except ValueError:
                continue
            pairs.append((old_id, parts[2]))

    if not pairs:
        click.echo("No conflict entries found.")
        return

    # Annotation columns to copy from old → new when new is NULL
    copy_cols = [
        "file_hash", "date_taken", "gps_lat", "gps_lon", "place_name",
        "camera_make", "camera_model", "focal_length", "exposure_time",
        "f_number", "iso", "image_width", "image_height",
        "description", "dominant_colors", "aesthetic_score",
        "aesthetic_concepts", "aesthetic_critique", "tags", "raw_filepath",
    ]

    with PhotoDB(db) as pdb:
        merged = 0
        skipped = 0
        for old_id, new_path in pairs:
            new_row = pdb.conn.execute(
                "SELECT id FROM photos WHERE filepath = ?", (new_path,)
            ).fetchone()
            if not new_row:
                click.echo(f"  ⚠ new row not found for {new_path} — skipping")
                skipped += 1
                continue
            new_id = new_row["id"]
            if new_id == old_id:
                skipped += 1
                continue

            old_row = pdb.conn.execute(
                "SELECT * FROM photos WHERE id = ?", (old_id,)
            ).fetchone()
            if not old_row:
                click.echo(f"  ⚠ old row id={old_id} not found — skipping")
                skipped += 1
                continue

            if dry_run:
                click.echo(f"  would merge id={old_id} → id={new_id} ({new_path})")
                merged += 1
                continue

            # 1. Fill NULL columns on new from old
            set_parts, vals = [], []
            for col in copy_cols:
                set_parts.append(f"{col} = COALESCE({col}, ?)")
                vals.append(old_row[col])
            vals.append(new_id)
            pdb.conn.execute(
                f"UPDATE photos SET {', '.join(set_parts)} WHERE id = ?", vals,
            )

            # 2. Re-point child-table rows. Order matters for virtual vec tables.
            # clip_embeddings: UPSERT — if new has none, copy old's
            has_new_clip = pdb.conn.execute(
                "SELECT 1 FROM clip_embeddings WHERE photo_id = ? LIMIT 1", (new_id,)
            ).fetchone()
            if not has_new_clip:
                old_emb = pdb.conn.execute(
                    "SELECT embedding FROM clip_embeddings WHERE photo_id = ?", (old_id,)
                ).fetchone()
                if old_emb:
                    pdb.conn.execute(
                        "INSERT INTO clip_embeddings (photo_id, embedding) VALUES (?, ?)",
                        (new_id, old_emb["embedding"]),
                    )
            pdb.conn.execute(
                "DELETE FROM clip_embeddings WHERE photo_id = ?", (old_id,),
            )

            # Simple re-point (no uniqueness on photo_id)
            pdb.conn.execute(
                "UPDATE faces SET photo_id = ? WHERE photo_id = ?", (new_id, old_id),
            )
            pdb.conn.execute(
                "UPDATE google_photos_uploads SET photo_id = ? WHERE photo_id = ?",
                (new_id, old_id),
            )

            # Re-point with conflict tolerance (composite PKs / UNIQUE photo_id)
            for table in ("collection_photos", "stack_members",
                          "review_selections", "worker_processed"):
                pdb.conn.execute(
                    f"UPDATE OR IGNORE {table} SET photo_id = ? WHERE photo_id = ?",
                    (new_id, old_id),
                )
                pdb.conn.execute(
                    f"DELETE FROM {table} WHERE photo_id = ?", (old_id,),
                )

            # 3. Delete old row
            pdb.conn.execute("DELETE FROM photos WHERE id = ?", (old_id,))
            merged += 1

        if not dry_run:
            pdb.conn.commit()
        click.echo(f"\nMerged: {merged}, skipped: {skipped}"
                   + (" (dry run)" if dry_run else ""))


@cli.command("set-photo-root")
@click.argument("root_path")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB", help="Path to the SQLite database file.")
def set_photo_root(root_path, db):
    """Set or change the photo root directory.

    The photo root is the base directory that stored file paths are relative to.
    When you move the database to a different machine, just update the photo root
    to point to where photos live on that machine.

    \b
    Examples:
      # On your Mac:
      python cli.py set-photo-root /Volumes/personal_folder/Photos

      # On the NAS:
      python cli.py set-photo-root /Photos
    """
    with PhotoDB(db) as photo_db:
        old_root = photo_db.photo_root
        photo_db.set_photo_root(root_path)
        if old_root:
            click.echo(f"Updated photo root: {old_root} → {photo_db.photo_root}")
        else:
            click.echo(f"Set photo root: {photo_db.photo_root}")


# ---------------------------------------------------------------------------
# import-db
# ---------------------------------------------------------------------------

@cli.command("import-db")
@click.argument("source_db", type=click.Path(exists=True))
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB", help="Destination database path.")
@click.option("--remap", nargs=2, help="Remap paths: OLD_PREFIX NEW_PREFIX")
def import_db(source_db, db, remap):
    """Import a database built on another machine.

    Copies the source database to the destination path. If --remap is given,
    also rewrites filepaths. This is the recommended way to deploy a
    Mac-built database to a NAS.

    \b
    Examples:
      # Copy and remap in one step:
      python cli.py import-db /mnt/usb/photo_index.db \\
          --db /data/photo_index.db \\
          --remap /Users/matt/Pictures /photos
    """
    import shutil

    click.echo(f"Copying {source_db} → {db}")
    shutil.copy2(source_db, db)

    if remap:
        old_prefix, new_prefix = remap
        # Invoke the remap logic directly
        from click.testing import CliRunner
        runner = CliRunner()
        result = runner.invoke(remap_paths, [old_prefix, new_prefix, "--db", db])
        click.echo(result.output)
    else:
        click.echo("Done. Run 'remap-paths' if photo paths differ on this machine.")


# ---------------------------------------------------------------------------
# review — shoot culling
# ---------------------------------------------------------------------------

@cli.command()
@click.argument("photo_dir", type=click.Path(exists=True))
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB", help="Path to the SQLite database file.")
@click.option("--target-pct", default=10.0, help="Target percentage of photos to select (default 10).")
@click.option("--threshold", default=0.0, help="Clustering distance threshold (0 = adaptive, lower = tighter clusters).")
@click.option("--export", type=click.Path(), default=None,
              help="If set, copy selected JPGs to this directory.")
@click.option("--export-raw", type=click.Path(), default=None,
              help="If set, copy selected ARW files to this directory.")
@click.option("--list-only", is_flag=True, help="Just print selected file paths, don't copy.")
def review(photo_dir, db, target_pct, threshold, export, export_raw, list_only):
    """Review a shoot folder — select the best, most representative photos.

    Clusters visually similar photos using CLIP embeddings and picks the
    highest-quality photo from each cluster. Aims for ~10% of the folder.

    \b
    Examples:
      # Review and see the picks:
      python cli.py review ../Photos/2026-03-13

      # Review and copy selected JPGs to a new folder:
      python cli.py review ../Photos/2026-03-13 --export ~/Desktop/selects

      # Also grab the ARW raw files:
      python cli.py review ../Photos/2026-03-13 \\
          --export ~/Desktop/selects \\
          --export-raw ~/Desktop/selects/raw
    """
    from photosearch.cull import select_best_photos, save_selections

    with PhotoDB(db) as photo_db:
        click.echo(f"Analyzing {photo_dir}...")
        selections = select_best_photos(
            photo_db, photo_dir,
            target_pct=target_pct / 100.0,
            distance_threshold=threshold,
        )

        if not selections:
            click.echo("No indexed photos found in this directory.")
            click.echo("Run 'index' first: python cli.py index " + photo_dir)
            return

        # Save selections
        save_selections(photo_db, str(Path(photo_dir).resolve()), selections)

        total = len(selections)
        selected = [p for p in selections if p["selected"]]
        n_clusters = len(set(p.get("cluster_id") for p in selections if p.get("cluster_id") is not None))

        click.echo(f"\n{total} photos, {n_clusters} clusters, {len(selected)} selected ({len(selected)*100//total}%)")
        click.echo()

        # Print selected photos
        for p in selected:
            score = p.get("aesthetic_score")
            score_str = f" [{score:.1f}]" if score else ""
            raw_str = " +RAW" if p.get("raw_filepath") else ""
            click.echo(f"  \u2713 {p['filename']}{score_str} (cluster {p.get('cluster_id', '?')}){raw_str}")

        if list_only:
            click.echo("\n--- Selected file paths ---")
            for p in selected:
                abs_path = photo_db.resolve_filepath(p["filepath"])
                click.echo(abs_path)
            return

        # Copy files if requested
        if export:
            import shutil
            export_dir = Path(export)
            export_dir.mkdir(parents=True, exist_ok=True)
            copied = 0
            for p in selected:
                src = photo_db.resolve_filepath(p["filepath"])
                if src and os.path.exists(src):
                    shutil.copy2(src, export_dir / Path(src).name)
                    copied += 1
            click.echo(f"\nCopied {copied} JPG(s) to {export_dir}")

        if export_raw:
            import shutil
            raw_dir = Path(export_raw)
            raw_dir.mkdir(parents=True, exist_ok=True)
            copied = 0
            for p in selected:
                raw_path = p.get("raw_filepath")
                if raw_path:
                    abs_raw = photo_db.resolve_filepath(raw_path)
                    if abs_raw and os.path.exists(abs_raw):
                        shutil.copy2(abs_raw, raw_dir / Path(abs_raw).name)
                        copied += 1
            click.echo(f"Copied {copied} ARW file(s) to {raw_dir}")

        if not export and not export_raw and not list_only:
            click.echo(f"\nSelections saved. View in the web UI at /review")
            click.echo(f"Or use --export <dir> to copy selected JPGs.")


# ---------------------------------------------------------------------------
# verify — hallucination detection
# ---------------------------------------------------------------------------

@cli.command()
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB", help="Path to the SQLite database file.")
@click.option("--threshold", default=0.18, show_default=True,
              help="CLIP similarity threshold. Nouns below this are flagged.")
@click.option("--model", default="llama3.2-vision", show_default=True, help="Ollama model used to regenerate descriptions.")
@click.option("--verify-model", default="llava", show_default=True,
              help="Ollama vision model for verification (should differ from --model to avoid confirmation bias).")
@click.option("--force", is_flag=True, help="Re-verify even previously verified photos.")
@click.option("--no-regenerate", is_flag=True, help="Flag hallucinations but don't auto-regenerate.")
@click.option("--limit", default=0, help="Max photos to verify (0 = all).")
@click.option("--photo", default=None, type=click.Path(), help="Verify a specific photo by file path.")
@click.option("--llm-all", is_flag=True, help="Send ALL nouns to LLM, not just CLIP-flagged ones (slower but thorough).")
@click.option("-v", "--verbose", is_flag=True, help="Show detailed CLIP scores for every noun/tag.")
def verify(db, threshold, model, verify_model, force, no_regenerate, limit, photo, llm_all, verbose):
    """Verify photo descriptions and tags for hallucinations.

    Two-pass approach:
      1. CLIP check — flags nouns in descriptions that don't match the photo
      2. LLM verify — sends the photo to a DIFFERENT vision model to cross-check

    Uses a separate model for verification (default: llava, distinct from the
    llama3.2-vision describe/regen model) to avoid the problem where the same
    model confirms its own hallucinations.

    Confirmed hallucinations are automatically regenerated unless --no-regenerate.

    \b
    Examples:
      # Verify all unverified photos:
      python cli.py verify

      # Re-verify everything:
      python cli.py verify --force

      # Just flag, don't regenerate:
      python cli.py verify --no-regenerate

      # Verify with stricter threshold:
      python cli.py verify --threshold 0.20

      # Verify a single photo:
      python cli.py verify --photo /path/to/DSC00123.JPG
    """
    from photosearch.db import PhotoDB
    from photosearch.verify import verify_photos
    from photosearch.describe import check_available

    check_available(verify_model)
    if not no_regenerate:
        check_available(model)

    # Enable verbose logging for verify module (auto-enabled for --photo)
    if verbose or photo:
        verify_logger = logging.getLogger("photosearch.verify")
        verify_logger.setLevel(logging.INFO)
        verify_logger.propagate = False  # prevent duplicate output from root logger
        if not verify_logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter("%(message)s"))
            verify_logger.addHandler(handler)

    photo_db = PhotoDB(db)

    # Target a specific photo by filepath
    photos = None
    if photo:
        photo_path = os.path.abspath(photo)
        # Try absolute path first, then the path as given (may be relative in DB)
        row = photo_db.conn.execute(
            "SELECT * FROM photos WHERE filepath = ?", (photo_path,)
        ).fetchone()
        if row is None:
            row = photo_db.conn.execute(
                "SELECT * FROM photos WHERE filepath = ?", (photo,)
            ).fetchone()
        if row is None:
            # Also try matching just the filename or tail of the path
            row = photo_db.conn.execute(
                "SELECT * FROM photos WHERE filepath LIKE ?", (f"%{os.path.basename(photo)}",)
            ).fetchone()
        if row is None:
            click.echo(f"Error: photo not found in database: {photo}", err=True)
            raise SystemExit(1)
        row = dict(row)
        if row.get("description") is None and row.get("tags") is None:
            click.echo(f"Error: photo has no description or tags to verify: {photo_path}", err=True)
            raise SystemExit(1)
        photos = [row]
        force = True  # always verify when targeting a specific photo
        click.echo(f"Photo: {row['filepath']}")
        click.echo(f"Description: {row.get('description', '(none)')}")
        click.echo(f"Tags: {row.get('tags', '(none)')}")
        click.echo()
    elif limit > 0:
        if force:
            rows = photo_db.conn.execute(
                "SELECT * FROM photos WHERE description IS NOT NULL OR tags IS NOT NULL LIMIT ?",
                (limit,),
            ).fetchall()
        else:
            rows = photo_db.conn.execute(
                """SELECT * FROM photos
                   WHERE (description IS NOT NULL OR tags IS NOT NULL)
                   AND verified_at IS NULL LIMIT ?""",
                (limit,),
            ).fetchall()
        photos = [dict(r) for r in rows]

    # When targeting a single photo, use LLM-all mode (verify every noun, not just CLIP-flagged)
    use_llm_all = llm_all or (photo is not None)
    click.echo(f"Verifying (verify-model={verify_model}, regen-model={model}, threshold={threshold}{', llm-all=true' if use_llm_all else ''})...")
    stats = verify_photos(
        photo_db,
        photos=photos,
        clip_threshold=threshold,
        verify_model=verify_model,
        regen_model=model,
        auto_regenerate=not no_regenerate,
        force=force,
        llm_all=use_llm_all,
    )

    click.echo(f"\nDone. {stats['checked']}/{stats['total']} checked:")
    click.echo(f"  Passed:      {stats['passed']}")
    click.echo(f"  Failed:      {stats['failed']}")
    click.echo(f"  Regenerated: {stats['regenerated']}")


@cli.command()
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB", help="Database path.")
@click.option("--collection", "collection_id", type=int, default=None,
              help="Restrict to photos in this collection (by ID).")
@click.option("--expand-stacks", is_flag=True, default=False,
              help="With --collection, also include photos from the same stacks.")
@click.option("--time-window", default=5.0, type=float,
              help="Max seconds between shots to consider stacking (default: 5).")
@click.option("--clip-threshold", default=0.05, type=float,
              help="Max CLIP cosine distance for visual similarity (default: 0.05).")
@click.option("--directory", default=None, type=click.Path(),
              help="Restrict to photos in this directory.")
@click.option("--dry-run", is_flag=True,
              help="Show what would be stacked without saving to DB.")
@click.option("--clear", is_flag=True,
              help="Clear all existing stacks before detecting.")
def stack(db, collection_id, expand_stacks, time_window, clip_threshold, directory, dry_run, clear):
    """Detect and create photo stacks (burst/bracket groups).

    Finds photos taken within --time-window seconds AND with CLIP cosine
    distance < --clip-threshold, groups them into stacks, and picks the
    best photo (by aesthetic score) as the "top" of each stack.

    \b
    Use --collection to scope to a specific collection:
      photosearch stack --collection 2
    """
    from photosearch.db import PhotoDB
    from photosearch.stacking import run_stacking

    photo_db = PhotoDB(db)

    if clear and not dry_run:
        photo_db.clear_stacks()
        click.echo("Cleared all existing stacks.")

    photo_ids = None
    if collection_id:
        coll = photo_db.get_collection(collection_id)
        if not coll:
            click.echo(f"Collection {collection_id} not found.")
            return
        photo_ids = photo_db.get_collection_photo_ids(collection_id)
        base_count = len(photo_ids)
        if expand_stacks:
            photo_ids = photo_db.expand_to_stacks(photo_ids)
        if expand_stacks and len(photo_ids) > base_count:
            click.echo(f"Scoping to collection '{coll['name']}' ({base_count} photos, "
                       f"expanded to {len(photo_ids)} with stacks)")
        else:
            click.echo(f"Scoping to collection '{coll['name']}' ({len(photo_ids)} photos)")

    if directory:
        directory = os.path.abspath(directory)

    scope_label = ""
    if collection_id:
        scope_label = f", collection={collection_id}"
    elif directory:
        scope_label = f", directory={directory}"

    click.echo(f"Detecting stacks (window={time_window}s, clip_threshold={clip_threshold}"
               f"{scope_label}"
               f"{', dry-run' if dry_run else ''})...")

    stacks = run_stacking(
        photo_db,
        time_window_sec=time_window,
        clip_threshold=clip_threshold,
        directory=directory,
        dry_run=dry_run,
        photo_ids=photo_ids,
    )

    if not stacks:
        click.echo("No stacks detected.")
        return

    # Print summary
    total_stacked = sum(len(s) for s in stacks)
    click.echo(f"\n{'Would create' if dry_run else 'Created'} {len(stacks)} stacks "
               f"({total_stacked} photos stacked):")
    for i, s in enumerate(stacks[:20]):
        # Fetch filenames for display
        placeholders = ",".join("?" * len(s))
        rows = photo_db.conn.execute(
            f"SELECT id, filename, aesthetic_score FROM photos WHERE id IN ({placeholders})",
            s,
        ).fetchall()
        by_id = {r["id"]: dict(r) for r in rows}
        top = by_id.get(s[0])
        top_name = top["filename"] if top else f"id={s[0]}"
        top_score = f" (score: {top['aesthetic_score']:.1f})" if top and top["aesthetic_score"] else ""
        rest = [by_id.get(pid, {}).get("filename", f"id={pid}") for pid in s[1:]]
        rest_names = ", ".join(rest[:5])
        ellipsis = "..." if len(rest) > 5 else ""
        click.echo(f"  Stack {i+1}: {top_name}{top_score} + {len(rest)} more [{rest_names}{ellipsis}]")
    if len(stacks) > 20:
        click.echo(f"  ... and {len(stacks) - 20} more stacks")


# ---------------------------------------------------------------------------
# worker — distributed indexing (runs on fast laptop, talks to NAS server)
# ---------------------------------------------------------------------------

@cli.command()
@click.option("--server", "-s", required=True, help="NAS server URL (e.g. http://nas.local:8000).")
@click.option("--passes", "-p", default="clip", show_default=True,
              help="Comma-separated pass types: clip, faces, quality, aesthetics, describe, "
                   "verify, category-content, keywords, category-visual, video-probe, "
                   "video-proxy, video-scan, video-subjects, video-describe (video-proxy "
                   "needs ffmpeg + ffprobe: PATH, ~/.local/bin or PHOTOSEARCH_FFMPEG; "
                   "video-probe needs ffprobe: PATH, "
                   "~/.local/bin or PHOTOSEARCH_FFPROBE; video-scan needs cv2 + "
                   "InsightFace + CLIP, and ffprobe only for ZIP-wrapped files; "
                   "video-subjects needs a vision LLM, role `subject`; video-describe "
                   "a multi-image vision LLM, role `video` — on LM Studio "
                   "PHOTOSEARCH_LLM_VIDEO_MODEL must be set).")
@click.option("--collection", "collection_id", type=int, default=None,
              help="Scope work to a specific collection (by ID).")
@click.option("--directory", "-d", default=None,
              help="Scope work to a directory on the NAS (e.g. /photos/2026/2026-04-09).")
# Structured filter scope — resolved server-side to a photo-id set (the same
# vocabulary as `search`). Mutually exclusive with --collection/--directory.
@click.option("--from", "date_from", default=None,
              help="Filter scope: photos on/after this date (YYYY-MM-DD).")
@click.option("--to", "date_to", default=None,
              help="Filter scope: photos on/before this date (YYYY-MM-DD).")
@click.option("--person", "persons", multiple=True,
              help="Filter scope: registered person name (repeatable; AND-intersected).")
@click.option("--location", default=None,
              help="Filter scope: place name / location substring.")
@click.option("--min-quality", type=float, default=None,
              help="Filter scope: raw aesthetic floor (aes_overall/aesthetic_score).")
@click.option("--min-aesthetic", type=float, default=None,
              help="Filter scope: VLM aesthetic percentile floor (0-100).")
@click.option("--camera", default=None,
              help="Filter scope: exact camera_model.")
@click.option("--category", default=None,
              help="Filter scope: content category tag.")
@click.option("--visual-tag", default=None,
              help="Filter scope: visual tag.")
@click.option("--keyword", default=None,
              help="Filter scope: free-form keyword substring.")
@click.option("--style-tag", default=None,
              help="Filter scope: VLM style tag (e.g. golden-hour).")
@click.option("--catchup", is_flag=True,
              help="Scope work to every photo in an unfinished ingest batch "
                   "(resolved server-side). Exclusive with --collection, "
                   "--directory, the filter flags and --force.")
@click.option("--batch-size", default=16, show_default=True, help="Photos per batch.")
@click.option("--model-batch-size", default=8, show_default=True,
              help="Batch size for model inference (CLIP, quality).")
@click.option("--ttl", default=30, show_default=True, help="Claim TTL in minutes.")
@click.option("--one-shot", is_flag=True, help="Process one batch per pass and exit (don't loop).")
@click.option("--stay-alive", is_flag=True,
              help="Keep polling forever even when every queue is empty. By default a pass is "
                   "retired once its queue comes back empty and the worker exits when all are "
                   "done — idle polling holds the NAS write lock.")
@click.option("--sequential/--round-robin", default=True, show_default=True,
              help="--sequential (default) drains each pass completely before starting the "
                   "next, in the order given, so every photo is CLIP-searchable before the "
                   "slow LLM passes start and model weights aren't swapped every batch. "
                   "--round-robin claims one batch per pass per cycle instead.")
@click.option("--dry-run", is_flag=True, help="Resolve the scope and print per-pass queue depth, then exit (no claims).")
@click.option("--force", is_flag=True, help="Clear existing data and re-process from scratch (requires --collection, --directory, or a filter).")
@click.option("--describe-model", default="llama3.2-vision", show_default=True,
              help="Ollama model for descriptions.")
@click.option("--tags-model", default="llava", show_default=True,
              help="Ollama model for the tags pass.")
@click.option("--verify-model", default="llava", show_default=True,
              help="Ollama model for hallucination verification.")
@click.option("--category-content-model", default="llama3.2:3b", show_default=True,
              help="Ollama model for the category-content pass (text-only).")
@click.option("--category-visual-model", default="llava", show_default=True,
              help="Ollama model for the category-visual pass (vision).")
@click.option("--keywords-model", default="llama3.2:3b", show_default=True,
              help="Ollama model for the keywords pass (text-only).")
@click.option("--aesthetics-model", default="qwen2.5-vl", show_default=True,
              help="Vision model for the aesthetics scoring pass.")
@click.option("--subjects-model", default="qwen2.5-vl", show_default=True,
              help="Vision model for video-subjects grounding (Ollama route; on LM "
                   "Studio PHOTOSEARCH_LLM_SUBJECT_MODEL decides).")
@click.option("--bind-model", default="qwen2.5-vl", show_default=True,
              help="Vision model for people-bind (phrase -> face box grounding; role `bind`).")
@click.option("--video-describe-model", default="qwen2.5-vl", show_default=True,
              help="Multi-image vision model for video-describe (Ollama route; on LM "
                   "Studio PHOTOSEARCH_LLM_VIDEO_MODEL decides, with no fallback).")
def worker(server, passes, collection_id, directory,
           date_from, date_to, persons, location, min_quality, min_aesthetic,
           camera, category, visual_tag, keyword, style_tag, catchup,
           batch_size, model_batch_size, ttl,
           one_shot, stay_alive, sequential, dry_run, force, describe_model, tags_model, verify_model,
           category_content_model, category_visual_model, keywords_model,
           aesthetics_model, subjects_model, bind_model, video_describe_model):
    """Run a remote indexing worker that processes photos from a NAS server.

    The worker claims batches of unprocessed photos from the server,
    downloads them locally for fast processing, and submits results back.
    This lets you leverage a fast laptop/desktop GPU while keeping the
    database and photos on the NAS.

    \b
    Examples:
      # Run CLIP embeddings for a directory:
      python cli.py worker -s http://nas.local:8000 -p clip -d /photos/2026/2026-04-09

      # Run full pipeline on a directory:
      python cli.py worker -s http://nas.local:8000 -p clip,faces,quality,describe,tags,verify -d /photos/2026

      # Run CLIP + quality for a collection:
      python cli.py worker -s http://nas.local:8000 -p clip,quality --collection 3

      # Score aesthetics for a date range (no collection needed):
      python cli.py worker -s http://nas.local:8000 -p aesthetics --from 2026-06-27 --to 2026-08-06

      # Preview the scope's queue depth without claiming:
      python cli.py worker -s http://nas.local:8000 -p aesthetics --person Calvin --dry-run

      # Run descriptions with moondream model:
      python cli.py worker -s http://nas.local:8000 -p describe --describe-model moondream

      # Quick test — one batch only:
      python cli.py worker -s http://localhost:8000 -p clip -d /photos/2026/2026-04-09 --one-shot
    """
    from photosearch.worker import run_worker

    # Assemble the structured filter set (omit unset keys — an empty dict means
    # "no filter scope"). Mirrors the _build_filter_sql / search_photos vocabulary.
    filters = {}
    if date_from:
        filters["date_from"] = date_from
    if date_to:
        filters["date_to"] = date_to
    if persons:
        filters["people"] = list(persons)
    if location:
        filters["location"] = location
    if min_quality is not None:
        filters["min_quality"] = min_quality
    if min_aesthetic is not None:
        filters["min_aesthetic"] = min_aesthetic
    if camera:
        filters["camera"] = camera
    if category:
        filters["category"] = category
    if visual_tag:
        filters["visual_tag"] = visual_tag
    if keyword:
        filters["keyword"] = keyword
    if style_tag:
        filters["style_tag"] = style_tag
    filters = filters or None

    if catchup:
        # Batch catch-up is its own scope: combining it would either be
        # refused by the server (400) or, worse, narrow it silently.
        if collection_id is not None or directory is not None or filters is not None or force:
            click.echo("Error: --catchup cannot be combined with --collection, --directory, "
                       "the filter flags, or --force.", err=True)
            raise SystemExit(1)
        filters = {"catchup": True}

    scopes = [s for s in (collection_id is not None, directory is not None, filters is not None) if s]
    if len(scopes) > 1:
        click.echo("Error: --collection, --directory, and the filter flags are mutually exclusive.", err=True)
        raise SystemExit(1)

    pass_list = [p.strip() for p in passes.split(",")]
    valid_passes = {
        "clip", "faces", "quality", "describe", "verify",
        "category-content", "category-visual", "keywords", "aesthetics",
        # docs/plans/video-support.md step 2b: needs ffprobe on this machine
        "video-probe",
        # D12 fallback: H.264 playable copies, needs ffmpeg + ffprobe here
        "video-proxy",
        # step 3: one rate-capped download per video, cv2 + InsightFace + CLIP
        "video-scan",
        # step 3b: VLM grounding of each segment keyframe (role `subject`)
        "video-subjects",
        # step 5: one multi-image VLM call per clip (role `video`)
        "video-describe",
        # docs/plans/description-names.md: phrase -> face box binding (role
        # `bind`); not a batch step (db.NON_BATCH_PASSES)
        "people-bind",
        # schema v43: person boxes + keypoints (GPU, --native; people-bind
        # waits for it); not a batch step either
        "bodies",
    }
    # Note: "tags" is removed. Old clients that still pass --passes tags
    # will be rejected here with a clear error. They should be upgraded.
    for p in pass_list:
        if p not in valid_passes:
            click.echo(f"Error: unknown pass type '{p}'. Valid: {', '.join(sorted(valid_passes))}", err=True)
            raise SystemExit(1)

    if dry_run:
        from photosearch.worker import WorkerClient
        client = WorkerClient(server, probe=False)
        try:
            status = client.get_status(
                collection_id=collection_id, directory=directory,
                filters=filters, passes=pass_list,
            )
        except Exception as e:
            click.echo(f"Error: could not fetch scope status: {e}", err=True)
            raise SystemExit(1)
        scope_label = (f"collection {collection_id}" if collection_id
                       else f"directory {directory}" if directory
                       else f"filters {filters}" if filters
                       else "all photos")
        click.echo(f"Scope: {scope_label}")
        click.echo("Queue depth (photos still needing each pass):")
        for p in pass_list:
            click.echo(f"  {p}: {status['queue_depth'].get(p, 0)}")
        return

    from photosearch.worker import install_log_timestamps
    install_log_timestamps()
    run_worker(
        server=server,
        passes=pass_list,
        collection_id=collection_id,
        directory=directory,
        filters=filters,
        batch_size=batch_size,
        model_batch_size=model_batch_size,
        ttl_minutes=ttl,
        one_shot=one_shot,
        stay_alive=stay_alive,
        sequential=sequential,
        force=force,
        describe_model=describe_model,
        tags_model=tags_model,
        verify_model=verify_model,
        category_content_model=category_content_model,
        category_visual_model=category_visual_model,
        keywords_model=keywords_model,
        aesthetics_model=aesthetics_model,
        subjects_model=subjects_model,
        bind_model=bind_model,
        video_describe_model=video_describe_model,
    )


@cli.command("backfill-generations")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB",
              help="Path to the SQLite database file.")
@click.option("--describe-model", default=None,
              help="Model to record as having produced historical descriptions "
                   "(e.g. 'llava'). Applied to both new inserts and any existing "
                   "rows with model_used=NULL. Default: leave NULL (unknown).")
@click.option("--describe-model-version", default=None,
              help="Ollama digest (e.g. '8dd30f6b0cb1') to record alongside "
                   "--describe-model. Stamped only on rows where model_version "
                   "is currently NULL. Default: leave NULL.")
@click.option("--tags-model", default=None,
              help="Model to record for historical tags. See --describe-model.")
@click.option("--tags-model-version", default=None,
              help="Ollama digest for the tags model. See --describe-model-version.")
@click.option("--verify-model", default=None,
              help="Model to record for verify-regenerated descriptions. "
                   "This is the REGEN model (the one that produced the new text), "
                   "not the verifier — historically those defaulted to the same "
                   "thing as --describe-model.")
@click.option("--verify-model-version", default=None,
              help="Ollama digest for the verify-regen model. See --describe-model-version.")
@click.option("--dry-run", is_flag=True, help="Show what would be inserted without writing.")
def backfill_generations(db, describe_model, describe_model_version,
                         tags_model, tags_model_version,
                         verify_model, verify_model_version, dry_run):
    """Backfill the generations provenance table from existing photo data.

    Inserts one generation row per existing describe/tags artifact, plus a
    'verify' row for photos whose description was regenerated by the verify
    pass. created_at uses indexed_at (or verified_at for verify rows) as the
    best available proxy.

    By default model_used/model_version are NULL — historical artifacts have
    no recorded producing model. If you KNOW what model was used (e.g. you
    only ever ran the worker with the default --describe-model llava),
    pass --describe-model llava (and/or --tags-model, --verify-model) to
    stamp that across both new inserts and existing NULL rows. Same for the
    Ollama digest via --*-model-version (look it up via `ollama list`).

    Idempotent for inserts: skips any photo that already has a generation row
    of that text_type, so it's safe to re-run. The NULL→specified-model and
    NULL→specified-version updates ARE rerun-friendly too — each only touches
    rows still NULL on the column it owns, so you can stamp the version in a
    second pass after the initial backfill.
    """
    from photosearch.db import PhotoDB

    model_for = {
        "describe": (describe_model, describe_model_version),
        "tags":     (tags_model,     tags_model_version),
        "verify":   (verify_model,   verify_model_version),
    }

    # Each entry: (text_type, SELECT producing the rows to insert). The
    # NOT EXISTS guard makes the backfill idempotent and keeps it from
    # clobbering provenance rows already logged by workers. model_used /
    # model_version are SQL literals so the same SELECT covers NULL + values.
    def select_for(text_type: str, model_lit: str, version_lit: str) -> str:
        if text_type == "describe":
            return f"""
                SELECT p.id, 'describe', p.description, {model_lit}, {version_lit}, p.indexed_at
                FROM photos p
                WHERE p.description IS NOT NULL AND p.description != ''
                  AND NOT EXISTS (SELECT 1 FROM generations g
                                  WHERE g.photo_id = p.id AND g.text_type = 'describe')
            """
        if text_type == "tags":
            return f"""
                SELECT p.id, 'tags', p.tags, {model_lit}, {version_lit}, p.indexed_at
                FROM photos p
                WHERE p.tags IS NOT NULL AND p.tags != '' AND p.tags != '[]'
                  AND NOT EXISTS (SELECT 1 FROM generations g
                                  WHERE g.photo_id = p.id AND g.text_type = 'tags')
            """
        if text_type == "verify":
            return f"""
                SELECT p.id, 'verify', p.description, {model_lit}, {version_lit},
                       COALESCE(p.verified_at, p.indexed_at)
                FROM photos p
                WHERE p.verification_status = 'regenerated'
                  AND p.description IS NOT NULL AND p.description != ''
                  AND NOT EXISTS (SELECT 1 FROM generations g
                                  WHERE g.photo_id = p.id AND g.text_type = 'verify')
            """
        raise click.UsageError(f"unknown text_type {text_type!r}")

    def sql_lit(s):
        return "NULL" if s is None else "'" + s.replace("'", "''") + "'"

    with PhotoDB(db) as pdb:
        for text_type in ("describe", "tags", "verify"):
            model, version = model_for[text_type]
            model_lit = sql_lit(model)
            version_lit = sql_lit(version)
            select_sql = select_for(text_type, model_lit, version_lit)
            n_new = pdb.conn.execute(f"SELECT COUNT(*) FROM ({select_sql})").fetchone()[0]

            # Also update pre-existing NULL rows so a re-run can retroactively
            # stamp model + version once the operator remembers them. Each
            # column gates independently — letting you backfill the version
            # in a second pass after the first one set the model.
            n_model_updated = 0
            n_version_updated = 0
            if model is not None:
                n_model_updated = pdb.conn.execute(
                    "SELECT COUNT(*) FROM generations WHERE text_type = ? AND model_used IS NULL",
                    (text_type,),
                ).fetchone()[0]
            if version is not None:
                n_version_updated = pdb.conn.execute(
                    "SELECT COUNT(*) FROM generations "
                    "WHERE text_type = ? AND model_version IS NULL",
                    (text_type,),
                ).fetchone()[0]

            if dry_run:
                msg = f"  {text_type}: would insert {n_new} rows"
                if model is not None:
                    msg += f"; would set model='{model}' on {n_model_updated} NULL rows"
                if version is not None:
                    msg += f"; would set version='{version}' on {n_version_updated} NULL rows"
                click.echo(msg)
            else:
                pdb.conn.execute(
                    "INSERT INTO generations (photo_id, text_type, generated_text, "
                    f"model_used, model_version, created_at) {select_sql}"
                )
                msg = f"  {text_type}: inserted {n_new} rows"
                if model is not None:
                    pdb.conn.execute(
                        "UPDATE generations SET model_used = ? "
                        "WHERE text_type = ? AND model_used IS NULL",
                        (model, text_type),
                    )
                    msg += f"; stamped model='{model}' on {n_model_updated} NULL rows"
                if version is not None:
                    pdb.conn.execute(
                        "UPDATE generations SET model_version = ? "
                        "WHERE text_type = ? AND model_version IS NULL",
                        (version, text_type),
                    )
                    msg += f"; stamped version='{version}' on {n_version_updated} NULL rows"
                click.echo(msg)
        if dry_run:
            click.echo("Dry run — no rows written.")
        else:
            pdb.conn.commit()
            total = pdb.conn.execute("SELECT COUNT(*) FROM generations").fetchone()[0]
            click.echo(f"Done. generations table now has {total} rows.")


@cli.command("clean-garbage-tags")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB",
              help="Path to the SQLite database file.")
@click.option("--dry-run", is_flag=True, help="Show what would be cleaned without writing.")
def clean_garbage_tags(db, dry_run):
    """Clear regurgitated tag sets so the affected photos get re-tagged.

    Some vision models echo most of the TAG_PROMPT vocabulary back instead of
    selecting — producing photos tagged with 16+ of the 78 (largely mutually
    exclusive) vocabulary tags. Real photos draw ~4-14. This command NULLs
    photos.tags for any photo at/above that threshold (so a later tags pass
    re-tags them) and drops the matching 'tags' rows from the generations
    provenance log. The describe.py regurgitation guard prevents new ones.
    """
    from photosearch.db import PhotoDB
    from photosearch.describe import _MAX_PLAUSIBLE_TAGS as THRESH

    with PhotoDB(db) as pdb:
        photo_n = pdb.conn.execute(
            "SELECT COUNT(*) FROM photos "
            "WHERE tags IS NOT NULL AND json_valid(tags) "
            "AND json_array_length(tags) >= ?", (THRESH,),
        ).fetchone()[0]
        # generations table may not exist on a pre-v21 DB opened read-only;
        # PhotoDB() migrates on open, so it will exist here.
        gen_n = pdb.conn.execute(
            "SELECT COUNT(*) FROM generations "
            "WHERE text_type = 'tags' AND json_valid(generated_text) "
            "AND json_array_length(generated_text) >= ?", (THRESH,),
        ).fetchone()[0]

        click.echo(f"Threshold: >= {THRESH} tags = regurgitation")
        if dry_run:
            click.echo(f"  would NULL photos.tags on {photo_n} photos")
            click.echo(f"  would delete {gen_n} 'tags' rows from generations")
            click.echo("Dry run — no rows written.")
            return

        pdb.conn.execute(
            "UPDATE photos SET tags = NULL "
            "WHERE tags IS NOT NULL AND json_valid(tags) "
            "AND json_array_length(tags) >= ?", (THRESH,),
        )
        pdb.conn.execute(
            "DELETE FROM generations "
            "WHERE text_type = 'tags' AND json_valid(generated_text) "
            "AND json_array_length(generated_text) >= ?", (THRESH,),
        )
        pdb.conn.commit()
        click.echo(f"  cleared tags on {photo_n} photos (now eligible for re-tagging)")
        click.echo(f"  deleted {gen_n} regurgitated 'tags' rows from generations")


_DERIVE_VISUAL_CHUNK = 2000


@cli.command("derive-visual-tags")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB",
              help="Path to the SQLite database file.")
@click.option("--apply", "apply_", is_flag=True,
              help="Write the merged arrays. Default is a dry run.")
def derive_visual_tags(db, apply_):
    """Recompute capture-fact visual tags from EXIF across the whole library.

    Strips the terms the category-visual VLM cannot see (`long-exposure`,
    `low-light`, `panoramic`, plus the retired `motion-blur`) and re-adds the
    ones this photo's EXIF actually supports. Same shared rule the worker
    submit path applies — photosearch/visual_tags_derive.py.

    `sharp` / `blurry` are FROZEN and pass through untouched — their delta in
    the table below is always 0. They are imperfect, but deleting them would
    be a second unvalidated decision; see FROZEN_TAGS.

    DRY RUN by default: prints a per-term before/after frequency table and the
    number of rows that would change. The dry run opens the database
    READ-ONLY (`mode=ro`) so it can be pointed at a live or write-protected
    copy without touching it — `PhotoDB` migrates on open and would write.
    Nothing is logged to `generations` either way; derived tags are not LLM
    artifacts.

    Photos whose `visual_tags` is NULL are NEVER touched: NULL means "not yet
    tagged" and is what drives the category-visual worker queue.
    """
    import json as _json
    import sqlite3 as _sqlite3
    from collections import Counter

    from photosearch.db import PhotoDB
    from photosearch.visual_tags_derive import (
        CAPTURE_FACT_TAGS, DERIVE_COLUMNS, FROZEN_TAGS, RETIRED_TAGS,
        merge_stored_tags)

    cols = ", ".join(DERIVE_COLUMNS)
    select = (f"SELECT id, visual_tags, {cols} FROM photos "
              f"WHERE visual_tags IS NOT NULL")
    before, after = Counter(), Counter()
    pending = []          # (id, old_json, new_json)
    scanned = reordered = unparseable = 0

    if apply_:
        pdb = PhotoDB(db)
        conn = pdb.conn
    else:
        pdb = None
        conn = _sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        conn.row_factory = _sqlite3.Row
        click.echo("Opened the database read-only (dry run).")

    try:
        # One read, then bounded writes — never hold a cursor open across a
        # commit (the chunked-percentile-refresh discipline).
        for row in conn.execute(select).fetchall():
            scanned += 1
            raw = row["visual_tags"]
            try:
                old = _json.loads(raw)
            except (ValueError, TypeError):
                unparseable += 1
                continue
            if not isinstance(old, list):
                unparseable += 1
                continue
            before.update(t for t in old if isinstance(t, str))
            # `stored`, not `vlm`: this array is already in the column, so
            # FROZEN terms (`sharp` / `blurry`) pass through untouched.
            new = merge_stored_tags(old, row)
            after.update(new)
            new_json = _json.dumps(new)
            if new_json == raw:
                continue
            if sorted(set(old)) == new:
                reordered += 1
            pending.append((row["id"], raw, new_json))

        click.echo(f"Scanned {scanned:,} photos with visual_tags "
                   f"({unparseable:,} unparseable, skipped).")
        # Always show every affected term, including ones whose net count
        # happens to cancel out (a photo losing `long-exposure` while another
        # gains it is still two real changes).
        # FROZEN_TAGS are listed so their delta is visibly 0 — they are the
        # terms this command deliberately does NOT touch.
        affected = (set(CAPTURE_FACT_TAGS) | set(RETIRED_TAGS) | set(FROZEN_TAGS)
                    | {t for t in set(before) | set(after) if before[t] != after[t]})
        click.echo(f"\n{'tag':20s} {'before':>10s} {'after':>10s} {'delta':>10s}")
        for tag in sorted(affected):
            b, a = before[tag], after[tag]
            click.echo(f"{tag:20s} {b:10,d} {a:10,d} {a - b:+10,d}")

        total = len(pending)
        click.echo(f"\n{total:,} photo rows would change "
                   f"({total - reordered:,} change tags, "
                   f"{reordered:,} are re-ordering only).")

        if not apply_:
            click.echo("Dry run — no rows written. Re-run with --apply.")
            return

        written = skipped = 0
        for start in range(0, total, _DERIVE_VISUAL_CHUNK):
            chunk = pending[start:start + _DERIVE_VISUAL_CHUNK]
            for photo_id, old_json, new_json in chunk:
                # Guard on the old value: a worker that re-tagged this photo
                # between the read above and now must win, not be clobbered.
                cur = conn.execute(
                    "UPDATE photos SET visual_tags = ? "
                    "WHERE id = ? AND visual_tags IS ?",
                    (new_json, photo_id, old_json),
                )
                if cur.rowcount:
                    written += 1
                else:
                    skipped += 1
            conn.commit()
            done = min(start + len(chunk), total)
            click.echo(f"  ... committed {done:,}/{total:,} "
                       f"({100 * done // total}%)")

        click.echo(f"Updated {written:,} photos"
                   + (f" ({skipped:,} changed underneath us, left alone)"
                      if skipped else "") + ".")
    finally:
        if pdb is not None:
            pdb.close()
        else:
            conn.close()


_GROUND_CATEGORIES_CHUNK = 2000

#: --model -> how generations.model_used is matched (SQLite LIKE is
#: case-insensitive). The rows ARE told apart by the latest category-content
#: generation's model, never by date.
_GROUND_MODEL_MATCH = {"gemma": "gemma", "llama": "llama"}


def _ground_model_in_scope(choice: str, model_used) -> bool:
    if choice == "all":
        return True
    return bool(model_used) and _GROUND_MODEL_MATCH[choice] in model_used.lower()


@cli.command("ground-categories")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB",
              help="Path to the SQLite database file.")
@click.option("--apply", "apply_", is_flag=True,
              help="Write the grounded lists. Default is a dry run.")
@click.option("--model", "model_choice", type=click.Choice(["gemma", "llama", "all"]),
              default="gemma", show_default=True,
              help="Only rows whose latest category-content generation came from "
                   "this model family (matched on generations.model_used).")
@click.option("--folder", default=None,
              help="Limit to one folder and its subfolders (e.g. 2026/2026-10-17_ILCE-7RM6).")
@click.option("--requeue-recitations", is_flag=True,
              help="With --apply: NULL `categories` on rows judged a vocabulary "
                   "recitation and delete their category-content ledger row, so "
                   "the fleet re-extracts them.")
def ground_categories(db, apply_, model_choice, folder, requeue_recitations):
    """Drop the categories each photo's description contradicts (backfill).

    Applies the same rule the worker and the server apply to new answers —
    photosearch/category_grounding.py, docs/plans/category-grounding.md —
    to `photos.categories` already stored: `basketball` on a soccer
    description, `artificial lighting` on "outdoors under trees". It only
    ever REMOVES terms.

    \b
    Rows it never writes, and reports instead:
      - NULL categories (not yet extracted; that drives the worker queue);
      - no category-content generation at all (pre-logging rows);
      - stored list not a subset of its latest generation (hand-edited via
        set_photo_tags / bulk-set-tags — a human's choice wins);
      - a vocabulary recitation (only --requeue-recitations touches these);
      - a non-empty list grounding would EMPTY ('[]' is never written over a
        non-empty list).

    DRY RUN by default, opened READ-ONLY (`mode=ro`); a missing database is
    an error, never a stub. `--apply` writes in 2,000-row chunks with a commit
    between, each UPDATE guarded on the value it was computed from, so a
    concurrent worker write wins and is counted as a lost race. Nothing is
    logged to `generations`. Run the apply on the NAS — it is the sole writer.
    """
    import json as _json
    import sqlite3 as _sqlite3
    from collections import Counter, defaultdict

    from photosearch import category_grounding as cg

    if requeue_recitations and not apply_:
        click.echo("--requeue-recitations has no effect without --apply "
                   "(the dry run below reports what it would requeue).")
    if not os.path.exists(db):
        raise click.ClickException(f"database not found: {db}")

    scope_sql, params = "", []
    if folder:
        f = folder.strip("/")
        # "in f or any subfolder" on the indexed folder column (see
        # get_directory_photo_ids); '0' is the character after '/'.
        scope_sql = " AND (p.folder = ? OR (p.folder >= ? AND p.folder < ?))"
        params = [f, f + "/", f + "0"]
    select = (
        "SELECT p.id, p.description, p.categories, g.generated_text, g.model_used "
        "FROM photos p "
        "LEFT JOIN (SELECT photo_id, MAX(id) AS gid FROM generations "
        "           WHERE text_type = 'category-content' GROUP BY photo_id) lg "
        "       ON lg.photo_id = p.id "
        "LEFT JOIN generations g ON g.id = lg.gid "
        "WHERE p.categories IS NOT NULL" + scope_sql)

    def _load(text):
        try:
            v = _json.loads(text) if text else None
        except (ValueError, TypeError):
            return None
        return v if isinstance(v, list) and all(isinstance(t, str) for t in v) else None

    if apply_:
        pdb = PhotoDB(db)
        conn = pdb.conn
    else:
        pdb = None
        conn = _sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        click.echo("Opened the database read-only (dry run).")

    try:
        stats = defaultdict(Counter)          # model -> counters
        before, after = Counter(), Counter()  # over rows this run would write
        reasons = Counter()                   # reason -> tags it drops (all rows)
        pending = []                          # (id, old_json, new_json)
        recitations = []                      # (id, old_json, model, n, unsupported)
        emptied = []                          # (id, model, dropped terms)
        hand_edited = []                      # (id, model)
        scanned = no_generation = out_of_scope = unparseable = 0

        # One read, then bounded writes — never a cursor held across a commit.
        for pid, desc, raw, gen_raw, model in conn.execute(select, params).fetchall():
            scanned += 1
            if gen_raw is None:
                no_generation += 1
                continue
            if not _ground_model_in_scope(model_choice, model):
                out_of_scope += 1
                continue
            m = model or "(unknown model)"
            st = stats[m]
            st["rows"] += 1
            stored, gen = _load(raw), _load(gen_raw)
            if stored is None or gen is None:
                unparseable += 1
                st["unparseable"] += 1
                continue
            if not set(stored) <= set(gen):
                st["hand_edited"] += 1
                hand_edited.append((pid, m))
                continue
            st["eligible"] += 1
            if not stored:
                continue
            if not desc or not desc.strip():
                st["no_description"] += 1
                continue
            g = cg.ground(desc, stored)
            if g.dropped:
                st["rows_with_drops"] += 1
                st["tags_dropped"] += len(g.dropped)
                reasons.update(g.dropped.values())
            if g.recitation:
                s = cg.recitation_stats(desc, stored)
                st["recitation"] += 1
                recitations.append((pid, raw, m, len(stored), s["unsupported_obj"]))
                continue
            if not g.dropped:
                continue
            if not g.kept:
                st["would_empty"] += 1
                emptied.append((pid, m, list(g.dropped)))
                continue
            new_json = _json.dumps(g.kept)
            if new_json == raw:
                continue
            st["to_write"] += 1
            st["tags_written"] += len(g.dropped)
            before.update(stored)
            after.update(g.kept)
            pending.append((pid, raw, new_json))

        scope = f"folder {folder}" if folder else "library"
        click.echo(f"Scanned {scanned:,} photos with categories ({scope}); "
                   f"model filter: {model_choice}.")
        click.echo(f"  skipped: {no_generation:,} with no category-content generation "
                   f"(pre-logging), {out_of_scope:,} whose latest generation is "
                   f"another model, {unparseable:,} unparseable.")

        hdr = ["model", "rows", "eligible", "hand-edited", "with drops",
               "tags dropped", "would write", "would empty", "recitation"]
        click.echo("\nPer model:")
        click.echo("  " + " | ".join(hdr))
        tot = Counter()
        for m, st in sorted(stats.items(), key=lambda kv: -kv[1]["rows"]):
            vals = [st["rows"], st["eligible"], st["hand_edited"], st["rows_with_drops"],
                    st["tags_dropped"], st["to_write"], st["would_empty"], st["recitation"]]
            tot.update(st)
            click.echo("  " + " | ".join([m] + [f"{v:,}" for v in vals]))
        if len(stats) > 1:
            vals = [tot["rows"], tot["eligible"], tot["hand_edited"], tot["rows_with_drops"],
                    tot["tags_dropped"], tot["to_write"], tot["would_empty"], tot["recitation"]]
            click.echo("  " + " | ".join(["TOTAL"] + [f"{v:,}" for v in vals]))
        click.echo("  (\"with drops\" / \"tags dropped\" count every eligible row, "
                   "including recitation and would-empty rows, which are NOT written.)")

        if reasons:
            click.echo("\nPer reason (tags dropped, all eligible rows):")
            for why, n in reasons.most_common():
                click.echo(f"  {n:>8,}  {why}")

        changed_terms = sorted((t for t in set(before) | set(after) if before[t] != after[t]),
                               key=lambda t: after[t] - before[t])
        if changed_terms:
            click.echo(f"\n{'term (rows written)':32s} {'before':>8s} {'after':>8s} {'delta':>8s}")
            for t in changed_terms:
                click.echo(f"{t:32s} {before[t]:8,d} {after[t]:8,d} {after[t] - before[t]:+8,d}")

        if hand_edited:
            click.echo(f"\nHand-edited (stored list not a subset of its latest generation) — "
                       f"left alone: {len(hand_edited):,}; e.g. "
                       + ", ".join(str(p) for p, _ in hand_edited[:10]))
        if emptied:
            click.echo(f"\nWould EMPTY a non-empty list — never written as '[]', left alone: "
                       f"{len(emptied):,}")
            for pid, m, dropped in emptied[:20]:
                click.echo(f"  {pid} ({m}): {', '.join(dropped)}")
        if recitations:
            click.echo(f"\nVocabulary recitations — left alone"
                       f"{'' if requeue_recitations else ' (requeue with --requeue-recitations)'}: "
                       f"{len(recitations):,}")
            for pid, _raw, m, n, unsup in recitations[:20]:
                click.echo(f"  {pid} ({m}): {n} categories, {unsup} unsupported")

        total = len(pending)
        click.echo(f"\n{total:,} photo rows would change.")
        if not apply_:
            click.echo("Dry run — no rows written. Re-run with --apply.")
            return

        written = raced = 0
        for start in range(0, total, _GROUND_CATEGORIES_CHUNK):
            chunk = pending[start:start + _GROUND_CATEGORIES_CHUNK]
            for photo_id, old_json, new_json in chunk:
                # Guarded on the value it was computed from: a worker that
                # re-extracted this photo since the read must win.
                cur = conn.execute(
                    "UPDATE photos SET categories = ? WHERE id = ? AND categories IS ?",
                    (new_json, photo_id, old_json))
                if cur.rowcount:
                    written += 1
                else:
                    raced += 1
            conn.commit()
            done = min(start + len(chunk), total)
            click.echo(f"  ... committed {done:,}/{total:,} ({100 * done // total}%)")
        click.echo(f"Updated {written:,} photos"
                   + (f" ({raced:,} changed underneath us, left alone)" if raced else "")
                   + ".")

        if requeue_recitations and recitations:
            requeued = rq_raced = 0
            for start in range(0, len(recitations), _GROUND_CATEGORIES_CHUNK):
                chunk = recitations[start:start + _GROUND_CATEGORIES_CHUNK]
                for photo_id, old_json, *_ in chunk:
                    cur = conn.execute(
                        "UPDATE photos SET categories = NULL WHERE id = ? AND categories IS ?",
                        (photo_id, old_json))
                    if not cur.rowcount:
                        rq_raced += 1
                        continue
                    # As stale_descriptions.requeue: the ledger row goes too,
                    # so the photo is claimable with a fresh attempt count.
                    conn.execute("DELETE FROM worker_processed WHERE "
                                 "pass_type = 'category-content' AND photo_id = ?",
                                 (photo_id,))
                    requeued += 1
                conn.commit()
            click.echo(f"Requeued {requeued:,} recitation rows for category-content"
                       + (f" ({rq_raced:,} changed underneath us, left alone)"
                          if rq_raced else "") + ".")
    finally:
        if pdb is not None:
            pdb.close()
        else:
            conn.close()


@cli.command("bakeoff-keywords")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB")
@click.option("--sample", default=30, show_default=True,
              help="Number of descriptions to sample.")
@click.option("--models", default="llama3.2:3b,llama3.2-vision",
              show_default=True,
              help="Comma-separated model list to evaluate.")
@click.option("--out", default="/data/bakeoff_keywords.json",
              show_default=True,
              help="Output JSON path with side-by-side results.")
@click.option("--seed", default=17, show_default=True,
              help="Random seed for reproducible sampling.")
@click.option("--per-call-timeout", default=90, show_default=True,
              help="Max seconds per Ollama call; on timeout the call is recorded "
                   "as an error and the run continues.")
def bakeoff_keywords(db, sample, models, out, seed, per_call_timeout):
    """Run two candidate models on N descriptions; emit JSON for review."""
    import json
    import queue
    import random
    import threading
    import time
    from photosearch.db import PhotoDB
    from photosearch.bakeoff import build_keyword_prompt, parse_keywords_response
    from photosearch.describe import _ollama_chat_with_retry, HAS_OLLAMA

    if not HAS_OLLAMA:
        click.echo("Ollama client not available; install `ollama` Python package.", err=True)
        raise SystemExit(1)

    model_list = [m.strip() for m in models.split(",") if m.strip()]
    rng = random.Random(seed)

    with PhotoDB(db) as photo_db:
        rows = photo_db.conn.execute(
            "SELECT id, description FROM photos "
            "WHERE description IS NOT NULL AND length(description) > 40 "
            "ORDER BY id"
        ).fetchall()
    pool = [(r["id"], r["description"]) for r in rows]
    if len(pool) < sample:
        click.echo(f"Only {len(pool)} described photos found; using all.")
        chosen = pool
    else:
        chosen = rng.sample(pool, sample)

    # Each Ollama call runs in a daemon thread so a wedged request can't
    # stall the whole run or keep the process alive at exit. The thread leaks
    # on timeout (the ollama HTTP client can't be cleanly interrupted), but
    # daemon=True ensures it dies with the process.
    def _call_with_timeout(model: str, prompt: str, timeout: int) -> tuple[str, object]:
        """Returns ("ok", raw_text) | ("timeout", None) | ("err", Exception)."""
        result_q: queue.Queue = queue.Queue(maxsize=1)
        def worker():
            try:
                result_q.put(("ok", _ollama_chat_with_retry(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    options={"temperature": 0},
                )))
            except Exception as e:
                result_q.put(("err", e))
        threading.Thread(target=worker, daemon=True).start()
        try:
            return result_q.get(timeout=timeout)
        except queue.Empty:
            return ("timeout", None)

    results = []
    for photo_id, description in chosen:
        prompt = build_keyword_prompt(description)
        per_model = {}
        for model in model_list:
            t0 = time.time()
            kind, val = _call_with_timeout(model, prompt, per_call_timeout)
            elapsed = round(time.time() - t0, 3)
            if kind == "timeout":
                per_model[model] = {
                    "error": f"timeout after {per_call_timeout}s",
                    "elapsed_s": elapsed,
                }
                continue
            if kind == "err":
                per_model[model] = {"error": str(val), "elapsed_s": elapsed}
                continue
            per_model[model] = {
                "raw": val,
                "parsed": parse_keywords_response(val),
                "elapsed_s": elapsed,
            }
        results.append({
            "photo_id": photo_id,
            "description": description,
            "models": per_model,
        })
        click.echo(f"photo {photo_id}: " + " | ".join(
            f"{m}={len(per_model[m].get('parsed', []))} kw, "
            f"{per_model[m].get('elapsed_s', '-')}s"
            for m in model_list
        ))

    with open(out, "w") as f:
        json.dump({"sample": sample, "seed": seed, "models": model_list, "rows": results},
                  f, indent=2)
    click.echo(f"\nWrote {out} — review side-by-side and pick a model.")


@cli.command("mine-vocab")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB")
@click.option("--out", default="/data/vocab_candidates.json", show_default=True)
@click.option("--min-count", default=50, show_default=True,
              help="Drop phrases that occur fewer than N times.")
@click.option("--limit", default=0,
              help="Optional cap on descriptions processed (0 = all).")
def mine_vocab(db, out, min_count, limit):
    """Mine noun-phrase candidates from photo descriptions."""
    import json
    import time
    from photosearch.db import PhotoDB
    from photosearch.vocab_mining import mine_corpus

    with PhotoDB(db) as photo_db:
        rows = photo_db.conn.execute(
            "SELECT description FROM photos "
            "WHERE description IS NOT NULL AND length(description) > 20"
        ).fetchall()
    descriptions = [r["description"] for r in rows]
    if limit:
        descriptions = descriptions[:limit]

    click.echo(f"Mining noun phrases from {len(descriptions)} descriptions...")
    t0 = time.time()
    candidates = mine_corpus(descriptions, min_count=min_count)
    elapsed = time.time() - t0

    payload = {
        "source_count": len(descriptions),
        "min_count": min_count,
        "elapsed_s": round(elapsed, 1),
        "candidates": candidates,
    }
    with open(out, "w") as f:
        json.dump(payload, f, indent=2)
    click.echo(f"Wrote {len(candidates)} terms (count >= {min_count}) to {out}")
    click.echo(f"Top 20: {', '.join(c['term'] for c in candidates[:20])}")


@cli.command("group-vocab")
@click.option("--in", "in_path", default="/data/vocab_candidates.json",
              show_default=True, help="Output of mine-vocab.")
@click.option("--out", default="/data/vocab_proposal.json", show_default=True)
@click.option("--model", default="llama3.2:3b", show_default=True)
@click.option("--chunk-size", default=200, show_default=True)
def group_vocab(in_path, out, model, chunk_size):
    """Group mined candidates into semantic buckets via LLM."""
    import json
    from photosearch.vocab_grouping import group_terms

    with open(in_path) as f:
        payload = json.load(f)
    terms = [c["term"] for c in payload["candidates"]]
    click.echo(f"Grouping {len(terms)} terms via {model} (chunk size {chunk_size})...")
    grouped = group_terms(terms, chunk_size=chunk_size, model=model)
    with open(out, "w") as f:
        json.dump({
            "source_path": in_path,
            "model": model,
            "buckets": grouped,
        }, f, indent=2)
    click.echo(f"Wrote {len(grouped)} buckets to {out}")
    for bucket, items in grouped.items():
        click.echo(f"  {bucket}: {len(items)} terms")


@cli.command("retry-failed-describe")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB",
              help="Path to the SQLite database file.")
@click.option("--ext", multiple=True,
              help="Only retry photos with this extension (e.g. --ext .heic). "
                   "Repeatable. Default: all extensions.")
@click.option("--dry-run", is_flag=True, help="Show what would be cleared without writing.")
def retry_failed_describe(db, ext, dry_run):
    """Re-enqueue photos whose describe pass failed (no description was stored).

    Workers mark every claimed photo as processed in `worker_processed` —
    including ones where the describe model returned nothing — so a bad file
    doesn't get reclaimed forever. The side effect: photos that failed for
    *transient* reasons stay stuck (e.g. HEIC files indexed before pillow-heif
    was installed). This clears those markers so they get re-claimed and
    re-tried on the next describe pass.

    `--ext .heic` (repeatable) limits to specific extensions when you know the
    failure mode and don't want to retry genuinely-broken files. Use
    `--dry-run` to preview.
    """
    import os
    from photosearch.db import PhotoDB

    ext_norm = {("." + e.lower().lstrip(".")) for e in ext}  # normalize -> {".heic", ...}

    with PhotoDB(db) as pdb:
        rows = pdb.conn.execute("""
            SELECT p.id, p.filepath FROM photos p
            JOIN worker_processed wp ON wp.photo_id = p.id AND wp.pass_type = 'describe'
            WHERE p.description IS NULL OR p.description = ''
        """).fetchall()

        if ext_norm:
            rows = [r for r in rows if os.path.splitext(r[1])[1].lower() in ext_norm]

        # Show per-extension breakdown so the user can confirm before applying
        counts = {}
        for _, fp in rows:
            counts[os.path.splitext(fp)[1].lower() or "(no ext)"] = \
                counts.get(os.path.splitext(fp)[1].lower() or "(no ext)", 0) + 1

        click.echo(f"Photos with NULL description AND a 'describe' processed marker: {len(rows)}")
        if ext_norm:
            click.echo(f"  (filtered to: {', '.join(sorted(ext_norm))})")
        for k, n in sorted(counts.items(), key=lambda x: -x[1])[:10]:
            click.echo(f"    {n:6d}  {k}")

        if dry_run:
            click.echo("Dry run — no markers cleared.")
            return
        if not rows:
            click.echo("Nothing to do.")
            return

        ids = [r[0] for r in rows]
        # Batch the DELETE — SQLite has a default 999-parameter limit.
        BATCH = 500
        for i in range(0, len(ids), BATCH):
            chunk = ids[i:i + BATCH]
            placeholders = ",".join(["?"] * len(chunk))
            pdb.conn.execute(
                f"DELETE FROM worker_processed WHERE pass_type = 'describe' AND photo_id IN ({placeholders})",
                chunk,
            )
        pdb.conn.commit()
        click.echo(f"Cleared describe markers on {len(ids)} photos. The next describe worker will re-claim them.")


@cli.command("generation-history")
@click.argument("photo_id", type=int)
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB",
              help="Path to the SQLite database file.")
def generation_history(photo_id, db):
    """Show all describe/tags/verify generations for one photo.

    Lists every entry in the `generations` provenance table for the photo,
    most-recent first, with model + version + timestamp + the generated text.
    The `photos` table holds only the currently-promoted artifact; this command
    shows the full history (including prior models / regenerations / backfilled
    rows with model=unknown).
    """
    from photosearch.db import PhotoDB

    with PhotoDB(db) as pdb:
        photo = pdb.get_photo(photo_id)
        if not photo:
            click.echo(f"Photo {photo_id} not found", err=True)
            raise SystemExit(1)
        click.echo(f"Photo {photo_id}: {photo['filename']}")
        if photo.get("filepath"):
            click.echo(f"  {photo['filepath']}")
        click.echo()
        rows = pdb.conn.execute("""
            SELECT id, text_type, generated_text, model_used, model_version, created_at
            FROM generations
            WHERE photo_id = ?
            ORDER BY created_at DESC, id DESC
        """, (photo_id,)).fetchall()
        if not rows:
            click.echo("No generations recorded.")
            click.echo("(Run `photosearch backfill-generations` to seed from existing description/tags.)")
            return
        for r in rows:
            model = r["model_used"] or "(unknown)"
            version = ("@" + r["model_version"][:12]) if r["model_version"] else ""
            click.echo(f"── {r['text_type']:<8} {model}{version}  at  {r['created_at']}")
            text = r["generated_text"] or ""
            for line in text.splitlines() or [text]:
                click.echo(f"     {line}")
            click.echo()


@cli.command("warm-face-crops")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB", help="Path to the SQLite database file.")
@click.option("--person", "persons", multiple=True,
              help="Warm only this person's faces (case-insensitive name). Repeatable. "
                   "Overrides --matched-only/--all.")
@click.option("--matched-only/--all", "matched_only", default=True,
              help="Default: only faces assigned to a person. --all warms every detected "
                   "face (includes unknown clusters; ~5x the work).")
@click.option("--date-from", default=None, metavar="YYYY-MM-DD",
              help="Only faces in photos on/after this date. Combines with the other "
                   "scopes — warming one shoot is minutes, the library is hours.")
@click.option("--date-to", default=None, metavar="YYYY-MM-DD")
@click.option("--sizes", default="120,200",
              help="Comma-separated crop sizes to generate. Default: 120,200 (the grid + "
                   "rep-card sizes). All sizes come from one decode, so extra sizes are cheap.")
@click.option("--workers", default=3, type=int,
              help="Parallel decode workers. Default 3 (leaves a core free on the N100).")
@click.option("--force", is_flag=True, default=False,
              help="Regenerate crops even if already cached on disk.")
@click.option("--nas-url", default=None, envvar="PHOTOSEARCH_NAS_URL",
              help="When an original isn't on local disk (replica mode), proxy the crop from "
                   "this NAS web URL instead. Defaults to $PHOTOSEARCH_NAS_URL.")
def warm_face_crops(db, persons, matched_only, date_from, date_to, sizes, workers,
                    force, nas_url):
    """Pre-generate face-crop thumbnails so the cache is warm before browsing.

    The local read-replica generates face crops by proxying one cold round-trip
    per crop from the NAS (a full image decode on the N100, ~2s each), so opening
    a large person — e.g. one with 10k+ faces — crawls on first browse. This
    bulk-generates the crops ahead of time.

    \b
    Run it where the original photos live (NAS or Mac); it decodes each photo
    once and writes every --sizes crop. Then `sync-replica.sh` mirrors the
    thumbnails/face_crops directory down to the replica. In replica mode (no
    local originals), pass --nas-url to proxy+cache crops locally instead.

    \b
    Examples:
      photosearch warm-face-crops --person Nicole        # one person (fast)
      photosearch warm-face-crops                        # all matched persons
      photosearch warm-face-crops --all --workers 4      # every face (overnight)

    \b
      # One shoot, every face — what the review panels actually browse.
      photosearch warm-face-crops --all \\
          --date-from 2026-09-12 --date-to 2026-09-12
    """
    from photosearch.face_crop import warm_crops

    size_list = sorted({int(s) for s in sizes.split(",") if s.strip()})
    if not size_list:
        raise click.ClickException("--sizes must list at least one size.")

    person_ids = None
    scope_label = "all matched persons" if matched_only else "ALL faces"
    with PhotoDB(db) as pdb:
        if persons:
            placeholders = ",".join("?" for _ in persons)
            rows = pdb.conn.execute(
                f"SELECT id, name FROM persons WHERE LOWER(name) IN ({placeholders})",
                [p.lower() for p in persons],
            ).fetchall()
            found = {r["name"].lower(): r["id"] for r in rows}
            missing = [p for p in persons if p.lower() not in found]
            if missing:
                raise click.ClickException(f"Unknown person(s): {', '.join(missing)}")
            person_ids = list(found.values())
            scope_label = f"person(s) {', '.join(r['name'] for r in rows)}"
        if date_from or date_to:
            scope_label += f" in {date_from or '…'} → {date_to or '…'}"

        def on_prog(ev):
            if ev.get("status") == "scanning":
                click.echo(f"Scope: {scope_label} — {ev['found']} faces × sizes {size_list}")
                if ev.get("cached"):
                    click.echo(f"  {ev['cached']} already cached, {ev['total']} to generate.")
            elif ev.get("status") == "running":
                rate = ev.get("rate") or 0
                eta = (ev["total"] - ev["done"]) / rate if rate else 0
                click.echo(f"  {ev['done']}/{ev['total']}  ok={ev['ok']} "
                           f"miss={ev['missing']} err={ev['errors']}  "
                           f"{rate:.1f}/s  eta {eta/60:.1f}m")

        summary = warm_crops(
            pdb, person_ids=person_ids, matched_only=matched_only and not persons,
            date_from=date_from, date_to=date_to, sizes=size_list,
            workers=workers, force=force, nas_url=nas_url, on_progress=on_prog,
        )

    for sample in summary["error_samples"]:
        click.echo(f"  ! {sample}", err=True)
    if not summary["total"]:
        click.echo("Nothing to do — cache is warm.")
        return
    click.echo(f"Done in {summary['elapsed']/60:.1f}m — ok={summary['ok']} "
               f"missing={summary['missing']} errors={summary['errors']}")
    if summary["missing"]:
        click.echo("  (missing = original not on local disk; pass --nas-url to proxy in replica mode)")


@cli.command("export-face-crops")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB", help="Path to the SQLite database file.")
@click.option("--since", default=0.0, type=float,
              help="Only include crops modified after this Unix epoch. 0 = all (full export).")
@click.option("--to", "to_path", default=None,
              help="Write the tar to this file instead of stdout (used by sync-replica.sh to "
                   "avoid any stdout-banner corruption, mirroring the dump-db pattern).")
def export_face_crops(db, since, to_path):
    """Stream a tar of cached face crops (for the replica mirror; see sync-replica.sh).

    Crops are append-only and immutable per face_id, so --since yields an
    incremental delta. With no --to, the tar goes to stdout and ALL status is
    written to stderr so the stream stays clean.
    """
    import sys
    import tarfile

    from photosearch.face_crop import face_crop_cache_dir

    base = face_crop_cache_dir(db)
    out = open(to_path, "wb") if to_path else sys.stdout.buffer
    n = 0
    try:
        tf = tarfile.open(fileobj=out, mode="w|")
        if os.path.isdir(base):
            with os.scandir(base) as it:
                for entry in it:
                    if not entry.name.endswith(".jpg"):
                        continue
                    try:
                        if entry.stat().st_mtime > since:
                            tf.add(entry.path, arcname=entry.name)
                            n += 1
                    except FileNotFoundError:
                        continue
        tf.close()
    finally:
        if to_path:
            out.close()
    click.echo(f"exported {n} face crops (since={since})", err=True)


# ---------------------------------------------------------------------------
# shutterfly-manifest
# ---------------------------------------------------------------------------

def _books_db_default(db: str) -> str:
    return (os.environ.get("PHOTOSEARCH_BOOKS_DB")
            or str(Path(db).resolve().parent / "photobooks.db.local"))


def _photo_rows(pdb: PhotoDB, ids: list[int]) -> dict:
    if not ids:
        return {}
    ph = ",".join("?" * len(ids))
    return {r["id"]: {"filepath": r["filepath"], "filename": r["filename"],
                      "description": r["description"],
                      "media_type": r["media_type"]}
            for r in pdb.conn.execute(
                f"SELECT id, filepath, filename, description, media_type FROM photos "
                f"WHERE id IN ({ph})", ids).fetchall()}


@cli.command("shutterfly-manifest")
@click.option("--book", "book_id", type=int, required=True, help="Book id")
@click.option("--out", default=None, help="Output JSON path")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB")
@click.option("--books-db", "books_db", default=None, envvar="PHOTOSEARCH_BOOKS_DB")
def shutterfly_manifest(book_id, out, db, books_db):
    """Write the Shutterfly build manifest for a book."""
    books_db = books_db or _books_db_default(db)
    with BookStore(books_db) as bs, PhotoDB(db) as pdb:
        doc = bs.get_book(book_id)
        if not doc:
            raise click.ClickException(f"Book {book_id} not found")
        manifest = sfx.build_book_manifest(doc)
        ids = [int(p) for p in manifest["photos"].keys()]
        rows = _photo_rows(pdb, ids)
        sfx.enrich_manifest_filenames(manifest, rows)
    out = out or f"shutterfly-manifest-{book_id}.json"
    Path(out).write_text(json.dumps(manifest, indent=2))
    click.echo(f"Wrote {out} ({manifest['spread_count']} spreads, "
               f"{len(manifest['photos'])} photos)")


# ---------------------------------------------------------------------------
# shutterfly-gphotos-push
# ---------------------------------------------------------------------------

def _load_book_doc(book_id: int, db: str, books_db: str) -> dict | None:
    books_db = books_db or _books_db_default(db)
    with BookStore(books_db) as bs:
        return bs.get_book(book_id)


def _load_photo_rows_resolved(ids: list[int], db: str):
    with PhotoDB(db) as pdb:
        return _photo_rows(pdb, ids), pdb.resolve_filepath


@cli.command("shutterfly-gphotos-push")
@click.option("--book", "book_id", type=int, default=None,
              help="Book id (reads the books DB; run where the books DB lives)")
@click.option("--manifest", "manifest_path", default=None,
              help="Push from a shutterfly-manifest JSON instead of the books DB — "
                   "run NAS-side (photo files + Google Photos auth) with a manifest "
                   "generated on the replica (which owns the books DB)")
@click.option("--album-title", "album_title", default=None,
              help="GP album title (default: '2026 Summer — <book name>')")
@click.option("--dry-run", is_flag=True, help="List records without uploading")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB")
@click.option("--books-db", "books_db", default=None, envvar="PHOTOSEARCH_BOOKS_DB")
def shutterfly_gphotos_push(book_id, manifest_path, album_title, dry_run, db, books_db):
    """Upload a book's placed photos to a per-book Google Photos album.

    Give exactly one of --book (reads the books DB) or --manifest (reads a
    manifest JSON, so it can run on the NAS, which has the photo files and
    Google Photos auth but not the books DB).
    """
    from photosearch import google_photos as gp
    if (book_id is None) == (manifest_path is None):
        raise click.ClickException("Provide exactly one of --book or --manifest")
    if manifest_path is not None:
        manifest = json.loads(Path(manifest_path).read_text())
        ids = sfx.manifest_photo_ids(manifest)
        default_title = f"2026 Summer — {manifest.get('name')}"
    else:
        doc = _load_book_doc(book_id, db, books_db)
        if not doc:
            raise click.ClickException(f"Book {book_id} not found")
        ids = sfx.placed_photo_order(doc)
        default_title = f"2026 Summer — {doc['book'].get('name')}"
    rows, resolve = _load_photo_rows_resolved(ids, db)
    records = sfx.build_gphotos_records(ids, rows, resolve)
    title = album_title or default_title
    click.echo(f"{len(records)} photo(s) -> album {title!r}")
    for r in records:
        click.echo(f"  {r['filename']}  <-  {r['orig_filename']}")
    if dry_run:
        return
    album_id = gp.create_album(db, title)

    def _progress(done, total, filename, status, error, media_item_id):
        if status == "error":
            click.echo(f"  [{done}/{total}] ERROR {filename}: {error}")
        else:
            click.echo(f"  [{done}/{total}] {status} {filename}")

    results = gp.upload_photos(db, records, album_id=album_id,
                              progress_callback=_progress)
    ok = sum(1 for x in results if x.get("status") == "uploaded")
    click.echo(f"Uploaded {ok}/{len(results)} to album {album_id}")


@cli.command("upscale")
@click.argument("photo_ids", nargs=-1, type=int, required=True)
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB",
              help="Path to the SQLite database file.")
@click.option("--scale", type=float, default=None,
              help="Upscale factor. Any decimal in [1.05, 6] — ask for what "
                   "the output needs (1.3) instead of over-upscaling to the "
                   "next whole number. Default: let Topaz Autopilot decide.")
@click.option("--enhancement", "enhancements", multiple=True, default=("upscale",),
              help="Topaz enhancement to enable (repeatable): "
                   "upscale, noise, sharpen, lighting, color.")
@click.option("--model", default=None,
              help="Upscale model (e.g. 'Standard', 'High Fidelity V2'). "
                   "Default: let Autopilot pick.")
@click.option("--override/--merge-autopilot", "override", default=False,
              help="--override replaces Autopilot's settings instead of "
                   "merging into them. Use it to stop Autopilot's Sharpen "
                   "from riding along, a common source of artifacts.")
@click.option("--strength", type=float, default=0.25, show_default=True,
              help="Dial the enhancement back by blending toward a plain "
                   "resize. 1.0 = full Topaz. Defaults to 0.25, which is "
                   "where the house preference landed on a real photo; "
                   "Topaz has no working strength control of its own.")
@click.option("--overwrite", is_flag=True, default=False,
              help="Re-export photos that already have an output file.")
def upscale_cmd(photo_ids, db, scale, enhancements, model, override, strength,
                overwrite):
    """Upscale photos locally with Topaz Photo AI into the export tree.

    Runs the Topaz Photo AI CLI on THIS machine -- the Topaz cloud API is never
    used. Originals are pulled from the NAS (PHOTOSEARCH_NAS_URL) when running
    off a replica; results land under PHOTOSEARCH_UPSCALE_DIR and nothing is
    written to the DB or the library.

    Note --scale temporarily changes the Topaz Autopilot preference (the CLI's
    own scale flag is broken), restoring it afterward. Omit it to leave your
    Topaz settings untouched.
    """
    from photosearch import upscale as U

    if scale is not None and not (U.MIN_SCALE <= scale <= U.MAX_SCALE):
        raise click.ClickException(
            f"--scale must be between {U.MIN_SCALE} and {U.MAX_SCALE}")
    if not 0.0 <= strength <= 1.0:
        raise click.ClickException("--strength must be between 0 and 1")
    if model is not None and model not in U.UPSCALE_MODELS:
        raise click.ClickException(
            "--model must be one of: " + ", ".join(U.UPSCALE_MODELS))
    try:
        click.echo(f"Topaz CLI: {U.cli_path()}")
    except U.TopazError as e:
        raise click.ClickException(str(e))
    click.echo(f"Export dir: {U.export_root()}")

    failures = 0
    with PhotoDB(db) as pdb:
        for pid in photo_ids:
            try:
                res = U.upscale_photo(pdb, pid, scale=scale,
                                      enhancements=tuple(enhancements),
                                      model=model, override=override,
                                      strength=strength,
                                      overwrite=overwrite)
            except Exception as e:
                failures += 1
                click.echo(f"  {pid}: FAILED — {e}", err=True)
                continue
            # Prefer the Windows path: on WSL the POSIX one can't be pasted
            # into Explorer or a browser.
            shown = res.get("windows_path") or res["output"]
            if res.get("skipped"):
                click.echo(f"  {pid}: skipped ({res['reason']}) -> {shown}")
            else:
                click.echo(f"  {pid}: {shown} "
                           f"({res['bytes'] / 1e6:.1f} MB, scale={res['scale']})")
    if failures:
        raise click.ClickException(f"{failures} photo(s) failed")


@cli.command("split-export")
@click.argument("photo_id", type=int)
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB",
              help="Path to the SQLite database file.")
@click.option("--sheet", default="13x19", show_default=True,
              help="Sheet size in inches, WxH (orientation matters).")
@click.option("--grid", default="3x2", show_default=True,
              help="Panel grid as COLSxROWS.")
@click.option("--gutter", type=float, default=0.5, show_default=True,
              help="Wall gap between sheets, inches.")
@click.option("--mode", type=click.Choice(["window", "continue"]),
              default="window", show_default=True,
              help="window: the image continues behind the gaps. "
                   "continue: it does not.")
@click.option("--pan-x", "sx", type=float, default=0.0,
              help="Crop pan across the slack axis, -1..1.")
@click.option("--pan-y", "sy", type=float, default=0.0,
              help="Crop pan down the slack axis, -1..1.")
@click.option("--source", "source_path", default=None,
              help="Use a prior Topaz export instead of the original "
                   "(must be inside the export tree).")
@click.option("--format", "fmt", default="jpg", show_default=True,
              type=click.Choice(["jpg", "png", "tif", "tiff"]))
@click.option("--overwrite", is_flag=True, default=False,
              help="Re-export an arrangement that already has panel files.")
def split_export_cmd(photo_id, db, sheet, grid, gutter, mode, sx, sy,
                     source_path, fmt, overwrite):
    """Slice a photo into borderless panel files for a multi-panel wall piece.

    Every panel is one whole sheet -- nothing is trimmed -- so the piece's size
    is whatever the sheets add up to plus the gaps. Plan it visually at /split;
    this is the same export the page's button runs.

    A wall piece spreads one file over many sheets, so the original is usually
    short on resolution: upscale first, then pass the result with --source.
    """
    from photosearch import split_export as SX

    def _pair(text, what):
        try:
            a, b = text.lower().split("x")
            return float(a), float(b)
        except ValueError:
            raise click.ClickException(f"--{what} must look like AxB, got {text!r}")

    pw, ph = _pair(sheet, "sheet")
    cols, rows = _pair(grid, "grid")

    with PhotoDB(db) as pdb:
        try:
            res = SX.export_panels(
                pdb, photo_id, pw=pw, ph=ph, cols=int(cols), rows=int(rows),
                gutter=gutter, mode=mode, sx=sx, sy=sy,
                source_path=source_path, fmt=fmt, overwrite=overwrite)
        except SX.SplitError as e:
            raise click.ClickException(str(e))

    piece = res["piece_inches"]
    click.echo(f"{res['grid'][0]}x{res['grid'][1]} of "
               f"{res['sheet_inches'][0]}x{res['sheet_inches'][1]}\" "
               f"-> {piece[0]}\" x {piece[1]}\"")
    click.echo(f"  {res['dpi']} dpi · {res['crop_pct']}% crop · "
               f"binds on {res['binding_axis']}")
    if res.get("skipped"):
        click.echo(f"  skipped ({res['reason']})")
    click.echo(f"  {res.get('dest_windows') or res['dest']}")
    for p in res["panels"]:
        click.echo(f"    {p['name']}  ({p['bytes'] / 1e6:.1f} MB)")


@cli.command("stale-description-passes")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB",
              help="Path to the SQLite database file.")
@click.option("--folder", default=None,
              help="Limit to one folder and its subfolders (e.g. 2026/2026-10-03_ILCE-7RM6).")
@click.option("--collection", "collection_id", type=int, default=None,
              help="Limit to the photos of one collection (e.g. one saved by --save-collection).")
@click.option("--save-collection", is_flag=True,
              help="Save the stale photos as a collection, to requeue and run later.")
@click.option("--requeue", is_flag=True,
              help="Clear the stale passes now so the worker fleet re-claims them.")
@click.option("--save-truncated", is_flag=True,
              help="Save the descriptions cut off mid-sentence as a collection, to re-describe.")
def stale_description_passes(db, folder, collection_id, save_collection, requeue,
                             save_truncated):
    """Find photos whose categories / keywords / verification predate their description.

    A verify rewrite or a re-describe replaces the description; the passes
    extracted from the old text then describe something that is gone. The
    server re-queues them on every description write now; this finds the ones
    written before that (photosearch/stale_descriptions.py has the rules and
    the measured traps).

    DRY RUN by default, opened READ-ONLY. Run the writes on the NAS — it is the
    sole writer, and a replica collection would be wiped by the next sync.

    \b
    Later-run recipe:
      stale-description-passes --save-collection          # queue: writes a collection only
      stale-description-passes --collection N --requeue   # when ready: clear the stale passes
      run-workers.sh --native -s <NAS> --collection N -p verify,category-content,keywords

    \b
    Cut-off descriptions (re-describe; the server re-queues what derives from them):
      stale-description-passes --save-truncated           # writes a collection only
      POST /api/worker/clear-pass {"pass_type":"describe","collection_id":N}
      run-workers.sh --native -s <NAS> --collection N -p describe,verify,category-content,keywords
    """
    import sqlite3 as _sqlite3
    from datetime import date as _date
    from photosearch import stale_descriptions as SD

    if folder and collection_id is not None:
        raise click.UsageError("--folder and --collection are mutually exclusive")
    if not os.path.exists(db):
        raise click.ClickException(f"database not found: {db}")
    writes = save_collection or requeue or save_truncated
    conn = (_sqlite3.connect(db, timeout=60) if writes
            else _sqlite3.connect(f"file:{db}?mode=ro", uri=True))
    try:
        found = SD.find_stale(conn, folder=folder, collection_id=collection_id)
        ids = SD.stale_ids(found)
        scope = (f"folder {folder}" if folder else
                 f"collection {collection_id}" if collection_id is not None else "library")
        ts = found["by_timestamp"]
        click.echo(f"Stale description-derived passes ({scope}):")
        click.echo(f"  {'':<17} {'timestamp':>9} {'requeue':>9}")
        for p in SD.TEXT_PASSES:
            click.echo(f"  {p:<17} {len(ts[p]):>9,} {len(found[p]):>9,}")
        click.echo(f"  {'photos (any)':<17} {'':>9} {len(ids):>9,}")
        click.echo(f"  timestamp check can't judge (output predates logging): "
                   f"categories {found['unknown_category-content']:,}, "
                   f"keywords {found['unknown_keywords']:,}")
        mm = found["keyword_mismatch"]
        only = len(set(mm) - set(ts["keywords"]))
        click.echo(f"\nKeywords not found in the description (<{SD.KEYWORD_MATCH_MIN:.0%} match): "
                   f"{len(mm):,} — {only:,} not caught by the timestamp check")
        for reason, n in sorted(found["mismatch_reasons"].items(), key=lambda x: -x[1]):
            click.echo(f"  {reason:<34} {n:>7,}")
        click.echo(f"\nDescriptions cut off mid-sentence: {len(found['truncated_description']):,} "
                   f"(not requeued — re-extracting keywords cannot fix them; they need a re-describe)")
        if not writes:
            click.echo("\nDry run — nothing written. --save-collection to queue, --requeue to clear now, "
                       "--save-truncated to queue the cut-off descriptions for a re-describe.")
            return
        cut = found["truncated_description"]
        if save_truncated and cut:
            from photosearch.db import PhotoDB
            with PhotoDB(db) as pdb:
                cid = pdb.create_collection(
                    f"Cut-off descriptions — {scope} ({_date.today().isoformat()})",
                    f"{len(cut):,} descriptions that end mid-sentence (stopped at the token "
                    "limit). Re-describe: clear-pass describe on this collection, then the "
                    "fleet with -p describe,verify,category-content,keywords.")
                pdb.add_photos_to_collection(cid, cut)
            click.echo(f"\nSaved {len(cut):,} cut-off descriptions as collection {cid}.")
        if save_collection and ids:
            from photosearch.db import PhotoDB
            with PhotoDB(db) as pdb:
                passes = ",".join(p for p in SD.TEXT_PASSES if found[p])
                cid = pdb.create_collection(
                    f"Stale text passes — {scope} ({_date.today().isoformat()})",
                    f"Photos whose {passes} predate their current description. "
                    f"Requeue: photosearch stale-description-passes --collection <id> --requeue")
                pdb.add_photos_to_collection(cid, ids)
            click.echo(f"\nSaved {len(ids):,} photos as collection {cid}.")
        if requeue:
            counts = SD.requeue(conn, found)
            click.echo("\nRequeued: " + ", ".join(f"{p} {n:,}" for p, n in counts.items()))
    finally:
        conn.close()


@cli.command("visual-tag-collapse")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB",
              help="Path to the SQLite database file.")
@click.option("--folder", default=None,
              help="Limit to one folder and its subfolders (e.g. 2026).")
@click.option("--min-photos", type=int, default=None,
              help="Only judge folders with at least this many tagged photos (default 50).")
@click.option("--min-share", type=float, default=None,
              help="Flag when the commonest tag set covers this share (default 0.5).")
@click.option("--limit", type=int, default=40, help="Rows to print.")
@click.option("--save-collection", is_flag=True,
              help="Save the flagged folders' tagged photos as a collection for a re-run.")
@click.option("--top-set-only", is_flag=True,
              help="With --save-collection: only the photos carrying each folder's dominant set.")
@click.option("--exclude-folder", "exclude_folders", multiple=True,
              help="Leave out a folder you have judged genuinely uniform (repeatable).")
def visual_tag_collapse(db, folder, min_photos, min_share, limit, save_collection,
                        top_set_only, exclude_folders):
    """List folders where category-visual stamped one tag set on most photos.

    The visual pass can be plausible photo by photo and still collapse across a
    shoot: 1,211 of 1,260 photos on 2026-10-03 got exactly `colorful, sunny,
    vibrant`. This finds those cohorts — the targeted re-run CLAUDE.md
    recommends instead of a blanket ~44 h re-tag. Thresholds and their
    evidence: photosearch/visual_collapse.py.

    DRY RUN by default, opened READ-ONLY. --save-collection writes; run it on
    the NAS (a replica collection is wiped by the next sync).

    \b
    Re-run recipe:
      visual-tag-collapse --folder 2026 --save-collection      # on the NAS
      clear-pass + run-workers.sh --collection N -p category-visual
    """
    import sqlite3 as _sqlite3
    from datetime import date as _date
    from photosearch import visual_collapse as VC

    if top_set_only and not save_collection:
        raise click.UsageError("--top-set-only only applies with --save-collection")
    if not os.path.exists(db):
        raise click.ClickException(f"database not found: {db}")
    kw = {"min_photos": min_photos if min_photos is not None else VC.COLLAPSE_MIN_PHOTOS,
          "top_share": min_share if min_share is not None else VC.COLLAPSE_TOP_SHARE}
    conn = _sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        rows = VC.collapsed_folders(conn, folder_prefix=folder, **kw)
        # A flag measures uniformity, not wrongness: 2026-10-03 is a sunny match
        # in neon kits, and every model agrees on `sunny, colorful`.
        excluded = {f.rstrip("/") for f in exclude_folders}
        rows = [r for r in rows if r["folder"] not in excluded]
        ids = (VC.folder_photo_ids(conn, [r["folder"] for r in rows], top_set_only)
               if save_collection else [])
    finally:
        conn.close()
    scope = f"folder {folder}" if folder else "library"
    click.echo(f"category-visual collapse ({scope}; >= {kw['min_photos']} tagged photos, "
               f"top set >= {kw['top_share']:.0%}): {len(rows):,} folder(s), "
               f"{sum(r['top_count'] for r in rows):,} photos on the dominant set")
    for r in rows[:limit]:
        click.echo(f"  {r['top_share']:>4.0%}  {r['top_count']:>5,}/{r['tagged']:<5,} "
                   f"sets={r['distinct_sets']:<4} {r['folder']}  [{r['top_set']}]")
    if len(rows) > limit:
        click.echo(f"  … {len(rows) - limit:,} more (--limit)")
    if not save_collection:
        click.echo("\nDry run — nothing written. --save-collection to queue a re-run.")
        return
    if not ids:
        click.echo("\nNothing to save.")
        return
    from photosearch.db import PhotoDB
    with PhotoDB(db) as pdb:
        cid = pdb.create_collection(
            f"Visual-tag collapse — {scope} ({_date.today().isoformat()})",
            f"Tagged photos in {len(rows)} folder(s) where one category-visual set "
            f"covers >= {kw['top_share']:.0%}"
            + (" (dominant set only)" if top_set_only else "")
            + ". Re-run: clear-pass category-visual on this collection, then the fleet.")
        pdb.add_photos_to_collection(cid, ids)
    click.echo(f"\nSaved {len(ids):,} photos as collection {cid}.")


@cli.command("video-rescan-fragmented")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB",
              help="Path to the SQLite database file.")
@click.option("--min-detections", type=int, default=None,
              help="Gate: detections that earn a faces row (default "
                   "video_analysis.MIN_FACE_DETECTIONS, 3).")
@click.option("--min-presence", type=float, default=None,
              help="Gate: seconds present that earn a faces row with >= 2 detections "
                   "(default video_analysis.MIN_FACE_PRESENCE_S, 0.5).")
@click.option("--save-collection", "save_collection", default=None, metavar="NAME",
              help="Also save the affected videos as a collection (created, or added to).")
@click.option("--apply", is_flag=True,
              help="Re-queue video-scan for exactly these videos (clear-pass semantics).")
def video_rescan_fragmented(db, min_detections, min_presence, save_collection, apply):
    """Find videos whose scan wrote faces rows for identities below the
    faces-row gate, and (with --apply) re-queue video-scan for exactly those.

    The gate (video_analysis.face_row_eligible) keeps one-off crowd faces and
    film-grain fragments out of `faces`: a re-scan writes them as video_tracks
    rows with face_id NULL. The faces/tracks stay until the re-scan replaces
    them; human labels (manual / merge_review / rejected) and face/person
    exclusions carry across (D13); strict labels come back with the nightly
    matcher. The re-scan drops video-subjects for each video (re-queued);
    the video-describe description is NOT cleared.

    DRY RUN by default, opened READ-ONLY. Run on the NAS.

    \b
    Then run the fleet (desktop, --native):
      ./run-workers.sh --native -s http://<NAS>:8000 -p video-scan,video-subjects -n 2
    """
    import sqlite3 as _sqlite3
    from photosearch import video_scan_store as VSS

    if not os.path.exists(db):
        raise click.ClickException(f"database not found: {db}")
    conn = _sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        info = VSS.fragmented_videos(conn, min_detections, min_presence)
    finally:
        conn.close()
    g = info["params"]
    click.echo(f"faces-row gate: n_det >= {g['min_detections']} OR "
               f"(presence >= {g['min_presence_s']} s AND n_det >= "
               f"{g['min_presence_detections']})")
    click.echo(f"  videos with video faces rows:     {info['videos_scanned_with_faces']:,}")
    click.echo(f"  videos to re-scan:                {info['videos']:,}")
    click.echo(f"  faces rows below the gate:        {info['rows_below_gate']:,}")
    click.echo(f"    would disappear:                {info['rows_disappear']:,}")
    click.echo(f"    human-labelled (carried, kept): {info['human_labelled_kept']:,}")
    click.echo(f"    strict-labelled (rematched):    {info['strict_labelled']:,}")
    click.echo(f"  of those videos, video-subjects done (will re-run): {info['subjects_done']:,}")
    click.echo(f"  of those videos, described (kept, NOT cleared):      {info['described']:,}")
    ids = info["photo_ids"]
    if not apply and not save_collection:
        click.echo("\nDry run — nothing written. --apply to re-queue video-scan.")
        return
    if not ids:
        click.echo("\nNothing to do.")
        return
    from photosearch.db import PhotoDB
    with PhotoDB(db) as pdb:
        if save_collection:
            c = pdb.get_collection_by_name(save_collection)
            cid = c["id"] if c else pdb.create_collection(
                save_collection,
                "Videos with video-scan faces rows below the faces-row gate "
                "(video-rescan-fragmented).")
            added = pdb.add_photos_to_collection(cid, ids)
            click.echo(f"\nCollection {cid} ({save_collection}): {added:,} video(s) added.")
        if apply:
            n = VSS.requeue_scan(pdb.conn, ids)
            pdb.conn.commit()
            click.echo(f"\nRe-queued video-scan for {n:,} video(s). The fleet re-scans "
                       f"them; video-subjects re-queues as each scan lands.")


@cli.command("video-redecode-black")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB",
              help="Path to the SQLite database file.")
@click.option("--ext", "exts", default="",
              help="Also take every scanned video with these extensions "
                   "(comma-separated, e.g. m2ts,mts,avi), interlaced or not.")
@click.option("--empty-only", is_flag=True,
              help="Only videos whose stored subjects are [] (the visible symptom).")
@click.option("--save-collection", "save_collection", default=None, metavar="NAME",
              help="Also save the affected videos as a collection (created, or added to).")
@click.option("--apply", is_flag=True,
              help="Re-queue video-scan AND video-describe for exactly these videos.")
def video_redecode_black(db, exts, empty_only, save_collection, apply):
    """Re-run the video passes for videos scanned on BLACK frames.

    OpenCV returns all-black (or the previous video's) frames for interlaced
    H.264 in MPEG-TS (AVCHD .m2ts / .mts) instead of failing, so their scan
    (faces, CLIP, keyframes, quality, poster), subjects and description were
    computed on black. video_decode now reads interlaced streams with ffmpeg.
    Candidates: scanned non-Live videos whose stored probe says interlaced,
    plus any --ext extension.

    --apply re-queues video-scan (requeue_scan: faces/tracks/labels carried
    across by the re-scan; the re-scan replaces the black probe poster with
    its best keyframe and re-queues video-subjects) and clears the
    description (video-describe clear-pass: category-content/keywords
    re-queue with it). Probe metadata is unaffected and kept.

    DRY RUN by default, opened READ-ONLY. Run on the NAS.

    \b
    Then run the fleet (desktop, --native, LM Studio role env exported):
      ./run-workers.sh --native -s http://<NAS>:8000 \\
        -p video-scan,video-subjects,video-describe,category-content,keywords -n 2
    """
    import sqlite3 as _sqlite3
    from photosearch import video_scan_store as VSS
    from photosearch.video_describe_store import requeue_describe

    if not os.path.exists(db):
        raise click.ClickException(f"database not found: {db}")
    ext_list = [e.strip() for e in exts.split(",") if e.strip()]
    conn = _sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        info = VSS.black_decode_candidates(conn, ext_list, empty_only=empty_only)
    finally:
        conn.close()
    click.echo("candidates: scanned non-Live videos, interlaced per probe"
               + (f" or extension in {','.join(ext_list)}" if ext_list else "")
               + (", subjects [] only" if empty_only else ""))
    click.echo(f"  {'ext':<6} {'videos':>7} {'interlaced':>11} {'subjects []':>12} "
               f"{'described':>10} {'scan_error':>11}")
    for ext, b in sorted(info["by_ext"].items(), key=lambda kv: -kv[1]["videos"]):
        click.echo(f"  {ext:<6} {b['videos']:>7,} {b['interlaced']:>11,} "
                   f"{b['subjects_empty']:>12,} {b['described']:>10,} {b['scan_error']:>11,}")
    click.echo(f"  total  {info['videos']:>7,}")
    ids = info["photo_ids"]
    if not apply and not save_collection:
        click.echo("\nDry run — nothing written. --apply to re-queue video-scan + video-describe.")
        return
    if not ids:
        click.echo("\nNothing to do.")
        return
    from photosearch.db import PhotoDB
    with PhotoDB(db) as pdb:
        if save_collection:
            c = pdb.get_collection_by_name(save_collection)
            cid = c["id"] if c else pdb.create_collection(
                save_collection,
                "Videos scanned on black OpenCV frames (video-redecode-black).")
            added = pdb.add_photos_to_collection(cid, ids)
            click.echo(f"\nCollection {cid} ({save_collection}): {added:,} video(s) added.")
        if apply:
            n = VSS.requeue_scan(pdb.conn, ids)
            d = requeue_describe(pdb.conn, ids)
            pdb.conn.commit()
            click.echo(f"\nRe-queued video-scan for {n:,} video(s) and cleared {d:,} "
                       f"description(s). video-subjects re-queues as each scan lands; "
                       f"video-describe waits for it.")


@cli.command("sweep-description-subjects")
@click.option("--db", default="photo_index.db", envvar="PHOTOSEARCH_DB",
              help="Path to the SQLite database file.")
@click.option("--apply", "apply_", is_flag=True,
              help="Write the changes. Without it this is a dry run that only counts.")
@click.option("--limit", type=int, default=None, help="Only look at the first N rows.")
def sweep_description_subjects(db, apply_, limit):
    """Repair people-bind rows after a face re-detection.

    A face re-detected with a new id but the same box is re-paired (IoU >= 0.7,
    one to one). A row whose face is gone is deleted together with its
    people-bind ledger entry, so the photo is re-queued. Render-time validation
    already keeps a stale row from ever naming the wrong child; this makes the
    repair persistent. Run it on the NAS (the only writer) after
    clear-pass faces / redetect. docs/plans/description-names.md.
    """
    from photosearch.db import PhotoDB
    from photosearch.description_render import sweep_subjects
    pdb = PhotoDB(db)
    try:
        counts = sweep_subjects(pdb.conn, apply=apply_, limit=limit)
    finally:
        pdb.close()
    click.echo(("APPLIED " if apply_ else "DRY RUN ") + json.dumps(counts))


if __name__ == "__main__":
    cli()
