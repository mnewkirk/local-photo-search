"""Database schema and access layer for local-photo-search.

Uses SQLite with sqlite-vec for vector similarity search.
All photo annotations live here — original photos are never modified.
"""

import json
import logging
import re
import sqlite3
import struct
import time
import os
import threading
from pathlib import Path
from typing import Optional

from . import audit

logger = logging.getLogger(__name__)


# Throttle state for expire_worker_claims — see method docstring for the
# rationale. Process-wide is correct here: every FastAPI request opens its
# own PhotoDB connection, so a per-instance attribute would never see a
# cache hit.
_LAST_EXPIRE_SWEEP_MONO = 0.0
_EXPIRE_SWEEP_INTERVAL_SEC = 5.0


# Matches the project's /<year>/YYYY-MM-DD[_suffix]/filename convention,
# returning the date component from the parent directory. The suffix (e.g.
# `_gphotos` from a future Takeout import) is allowed. If the parent
# directory isn't date-named, returns None.
_FOLDER_DATE_RE = re.compile(r'/(\d{4}-\d{2}-\d{2})[^/]*/[^/]+$')


def _folder_date_from_path(filepath: Optional[str]) -> Optional[str]:
    """Return a YYYY-MM-DD 00:00:00 string derived from the parent folder, or None.

    Registered as a SQLite scalar function so queries can COALESCE it into
    ORDER BY clauses. The suffix "00:00:00" matches `date_taken`'s format
    so string comparison sorts correctly when both columns are mixed.
    """
    if not filepath:
        return None
    m = _FOLDER_DATE_RE.search(filepath)
    if not m:
        return None
    date_str = m.group(1)
    try:
        y, mo, d = date_str.split('-')
        if 1900 <= int(y) <= 2100 and 1 <= int(mo) <= 12 and 1 <= int(d) <= 31:
            return f"{date_str} 00:00:00"
    except ValueError:
        pass
    return None


def _folder_of(filepath: Optional[str], filename: Optional[str]) -> str:
    """Return the folder (directory) portion of a photo's filepath.

    Cheaper than ``Path(filepath).parent`` on a tight loop — photos store
    forward slashes even on Windows (the indexer normalizes), so a plain
    string strip is safe. ``filename`` is always the basename, so the fast
    path strips it directly; the rfind fallback handles odd rows. Returns
    "" for a path with no directory component. This is the canonical
    definition of the indexed ``photos.folder`` column (schema v25) and the
    SQL backfill in ``_init_schema`` mirrors it exactly.
    """
    if not filepath:
        return ""
    if filename and filepath.endswith("/" + filename):
        return filepath[: -(len(filename) + 1)]
    idx = filepath.rfind("/")
    return filepath[:idx] if idx > 0 else ""


def folder_for_path(filepath: Optional[str]) -> str:
    """``photos.folder`` for a filepath — ``_folder_of`` with the basename."""
    if not filepath:
        return ""
    return _folder_of(filepath, filepath.rsplit("/", 1)[-1])


_KEEP = object()


def set_photo_filepath(conn, photo_id: int, filepath: str,
                       raw_filepath=_KEEP) -> None:
    """THE write primitive for changing ``photos.filepath``.

    ``photos.folder`` is derived from ``filepath`` (schema v25) and is what
    ingest batches (``WHERE folder = ?``), /review, /geotag and worker
    directory scoping read. A bare ``UPDATE photos SET filepath = ?`` leaves
    it stale and silently drops the photo from all of those — which is what
    ``relocate-into-year-dirs`` and ``remap_paths`` used to do. Every writer
    that moves a photo goes through here so the two cannot drift.

    ``raw_filepath`` is left untouched unless passed (``None`` clears it).
    Logs the move to ``photo_audit`` on the same connection.
    Does NOT commit — callers batch their own transaction.
    """
    cols = {"filepath": filepath, "folder": folder_for_path(filepath)}
    if raw_filepath is not _KEEP:
        cols["raw_filepath"] = raw_filepath
    old = conn.execute("SELECT filepath FROM photos WHERE id = ?",
                       (photo_id,)).fetchone()
    set_clause = ", ".join(f"{k} = ?" for k in cols)
    conn.execute(f"UPDATE photos SET {set_clause} WHERE id = ?",
                 list(cols.values()) + [photo_id])
    if old is not None and old[0] != filepath:
        audit.record(conn, photo_id, audit.FILEPATH_CHANGED, field="filepath",
                     old=old[0], new=filepath)

# sqlite-vec will be imported at init time so we can fail gracefully
try:
    import sqlite_vec
    HAS_SQLITE_VEC = True
except ImportError:
    HAS_SQLITE_VEC = False

# Dimensions for our embedding vectors
CLIP_DIMENSIONS = 512
FACE_DIMENSIONS = 512  # InsightFace ArcFace produces 512-dim L2-normalized vectors

SCHEMA_VERSION = 44

# v34 search indexes, as (name, "<table>(<columns>) [WHERE ...]"). See
# PhotoDB._create_search_indexes and docs/plans/search-indexes.md.
_SEARCH_INDEXES: list[tuple[str, str]] = [
    # camera alone and camera + date range (the 2026-10-03 >120 s search).
    # camera_make makes it covering for /api/cameras, which otherwise looked
    # up every photo row for MAX(camera_make): 154 s on the NAS, 2026-11-02.
    ("idx_photos_camera_date_make",
     "photos(camera_model, date_taken, camera_make)"),
    # ingest dedup looked up file_hash with a full scan per incoming file
    ("idx_photos_file_hash", "photos(file_hash)"),
    # JSON tag filters stay a Python membership test, but scan a covering
    # index instead of the table. Queries add `+date_taken` so the planner
    # keeps these rather than switching to idx_photos_date.
    ("idx_photos_visual_tags", "photos(visual_tags, date_taken)"),
    ("idx_photos_categories", "photos(categories, date_taken)"),
    ("idx_photos_keywords", "photos(keywords, date_taken)"),
    # structured location; queries compare `col = ? COLLATE NOCASE`
    ("idx_photos_country_nc", "photos(country COLLATE NOCASE)"),
    ("idx_photos_admin1_nc", "photos(admin1 COLLATE NOCASE)"),
    ("idx_photos_admin2_nc", "photos(admin2 COLLATE NOCASE)"),
    ("idx_photos_locality_nc", "photos(locality COLLATE NOCASE)"),
    # /api/photos/geojson selects exactly these columns
    ("idx_photos_gps_cover",
     "photos(gps_lat, gps_lon, location_source, date_taken, place_name) "
     "WHERE gps_lat IS NOT NULL"),
    # min_quality floor and the subject-aesthetic sort
    ("idx_photos_raw_quality", "photos(COALESCE(aes_overall, aesthetic_score))"),
    ("idx_photos_subject_aes",
     "photos(COALESCE(aes_subject_overall_pct, aes_overall_pct))"),
    # worker "work remaining" counts, polled by /admin/maintenance and the
    # fleet; near-empty once a library is drained
    ("idx_photos_need_describe", "photos(id) WHERE description IS NULL"),
    ("idx_photos_need_verify",
     "photos(id) WHERE description IS NOT NULL AND verified_at IS NULL"),
    ("idx_photos_need_quality",
     "photos(id) WHERE aesthetic_score IS NULL OR aesthetic_concepts IS NULL"),
    # "is person P in photo X" (search's EXISTS) and "P's photos"
    ("idx_faces_photo_person", "faces(photo_id, person_id)"),
    ("idx_faces_person_photo", "faces(person_id, photo_id)"),
    # v41 (docs/plans/description-names.md): the people-bind claim/count
    # predicate and the "which photos can show a name" scope. The predicate
    # text in PEOPLE_BIND_TRUSTED_FACE_SQL must stay verbatim.
    ("idx_faces_trusted_photo",
     "faces(photo_id) WHERE person_id IS NOT NULL "
     "AND match_source IN ('manual','strict','merge_review')"),
    # v35 (docs/plans/video-support.md): the video rows, a few thousand out of
    # ~160k. Partial, so every still-only predicate (`media_type IS NULL`) is
    # free and the video passes' claim/count drive from this tiny index.
    ("idx_photos_media_video", "photos(id) WHERE media_type IS NOT NULL"),
    # video-support step 7: the `steadiest` / `least_noisy` search sorts read
    # video_meta.shake / .noise ascending (search._VIDEO_QUALITY_SORTS). video_meta
    # is tiny (one row per video), but the partial index lets SQLite serve the
    # ORDER BY directly instead of a scan + sort, and skips unmeasured rows.
    ("idx_video_meta_shake", "video_meta(shake) WHERE shake IS NOT NULL"),
    ("idx_video_meta_noise", "video_meta(noise) WHERE noise IS NOT NULL"),
]

# ---------------------------------------------------------------------------
# Media isolation (schema v35, docs/plans/video-support.md)
# ---------------------------------------------------------------------------
# A video is a `photos` row with media_type = 'video'; NULL means a still, so
# no existing row was rewritten by the migration. Which passes may see which
# media is ONE shared fact, the MATCHABLE_SQL pattern: every branch of
# get_unprocessed_photos / count_unprocessed_photos appends
# `media_clause(pass_type)`, and batch_state derives its per-pass totals from
# the same map. A pass missing from PASS_MEDIA raises — tests/test_pass_media.py
# iterates every WORKER_PASSES entry so a new pass cannot forget it.
#
# The fragments are unqualified on purpose: `photos` is the only table with a
# media_type column in every query they are spliced into (aliased `p` or not).
STILL_SQL = "media_type IS NULL"
VIDEO_SQL = "media_type = 'video'"
MEDIA_SQL = {"still": STILL_SQL, "video": VIDEO_SQL, "any": None}

PASS_MEDIA: dict[str, str] = {
    # image passes — a video row is never offered to them
    "clip": "still",
    "faces": "still",
    "quality": "still",
    "aesthetics": "still",
    "describe": "still",
    # verify checks a description against the PIXELS of one image; it would
    # otherwise claim a video the moment a video description lands.
    "verify": "still",
    "category-visual": "still",
    # text-only passes over photos.description — any row that HAS one. A
    # video gets its description from video-describe (step 5), whose submit
    # re-queues these two (invalidate_description_dependents). batch_state
    # drops videos that can never be described (Live, unreadable, scan
    # error) from their total, and makes them wait on video-describe too.
    "category-content": "any",
    "keywords": "any",
    # legacy pre-v23 pass, still accepted by the claim path for cleanup
    "tags": "still",
    # video passes: video-probe (step 2b), video-scan (step 3),
    # video-subjects (step 3b), video-describe (step 5).
    "video-probe": "video",
    # video-proxy: an H.264 playable copy of a video the browser cannot play
    # (photosearch/video_proxy.py, D12 fallback).
    "video-proxy": "video",
    "video-scan": "video",
    "video-subjects": "video",
    "video-describe": "video",
    # people-bind (docs/plans/description-names.md): binds phrases of the
    # description to face boxes of ONE image.
    "people-bind": "still",
    # bodies (schema v43, docs/plans/people-context-describe.md): person boxes
    # + keypoints for ONE image. GPU, --native; the NAS never runs it.
    "bodies": "still",
}

# Worker passes that are NOT batch steps: batch_state.WORKER_PASSES (and so
# the batch UI, `ready` and the fleet launcher) never see them, but the
# claim API, rerun and the CLI accept them. people-bind is here because
# labels keep arriving after a batch is done, so a gating step would flip
# between waiting and blocked. rerun.ALL_PASSES and worker_api._ALL_PASSES
# are WORKER_PASSES + NON_BATCH_PASSES (tests/test_description_invalidation.py).
# bodies is here for now (no legacy-batch cutover yet); the people-context plan
# moves it into the batch flow. Order matters: people-bind waits for bodies.
NON_BATCH_PASSES = ("bodies", "people-bind")


def media_sql(pass_type: str, alias: str = "") -> str | None:
    """The media predicate for `pass_type` ("media_type IS NULL", ...), or
    None for an "any" pass. `alias` qualifies the column ("p" -> p.media_type).
    Raises KeyError for a pass with no PASS_MEDIA entry — deliberately loud."""
    frag = MEDIA_SQL[PASS_MEDIA[pass_type]]
    if frag is None:
        return None
    return f"{alias}.{frag}" if alias else frag


def is_video_row(row) -> bool:
    """True for a `photos` row (dict or sqlite3.Row) that is a video. Pixel
    readers (upscale, split export, book/print export...) refuse these: the
    file is a clip, not an image PIL can open."""
    try:
        return row["media_type"] == "video"
    except (KeyError, IndexError, TypeError):
        return False


def media_clause(pass_type: str, alias: str = "") -> str:
    """`media_sql` as an `AND ...` suffix ('' for an "any" pass)."""
    frag = media_sql(pass_type, alias)
    return f" AND {frag}" if frag else ""


# ---------------------------------------------------------------------------
# The search-side Media filter (video-support step 2, D2/D3/D9)
# ---------------------------------------------------------------------------
# Videos are visible in default search (D9), but a paired Live Photo clip (it
# is shown behind its still) and a video ffprobe could not read (nothing can
# play it; listed on /admin/maintenance instead) never are. Every form is
# keyed on the ROWID only, so a still is tested with one probe of a tiny
# ephemeral set (a few thousand video ids) and a covering index scan stays
# covering — no join, no read of the wide photos row for the predicate.
HIDDEN_VIDEO_IDS_SQL = ("SELECT photo_id FROM video_meta "
                        "WHERE kind = 'live' OR probe_error IS NOT NULL")
VIDEO_IDS_SQL = "SELECT id FROM photos WHERE media_type IS NOT NULL"

# 'all' = photos + playable videos (the default), 'photo' = stills only,
# 'video' = playable videos only, 'any' = no filter at all (the worker scope
# resolver: the claim predicates already isolate media per pass).
MEDIA_FILTERS = ("all", "photo", "video", "any")
_MEDIA_ALIASES = {None: "all", "": "all", "all": "all", "photo": "photo",
                  "photos": "photo", "still": "photo", "stills": "photo",
                  "video": "video", "videos": "video", "any": "any"}


def normalize_media(media) -> str:
    """'all' | 'photo' | 'video' | 'any' for a user-facing media value.
    Raises ValueError for anything else (a typo must not silently mean all)."""
    key = media.strip().lower() if isinstance(media, str) else media
    try:
        return _MEDIA_ALIASES[key]
    except (KeyError, TypeError):
        raise ValueError(f"unknown media filter {media!r} "
                         f"(expected one of: all, photo, video)")


def media_filter_sql(media, id_col: str = "id") -> str | None:
    """The WHERE fragment for a Media filter over `id_col` (a photos rowid
    expression, e.g. "p.id" or "photos.id"), or None for 'any'."""
    m = normalize_media(media)
    if m == "any":
        return None
    if m == "photo":
        return f"{id_col} NOT IN ({VIDEO_IDS_SQL})"
    hidden = f"{id_col} NOT IN ({HIDDEN_VIDEO_IDS_SQL})"
    if m == "video":
        return f"{id_col} IN ({VIDEO_IDS_SQL}) AND {hidden}"
    return hidden


# Dropped in v34: replaced by a composite/NOCASE index above, or an exact
# duplicate of a PRIMARY KEY / UNIQUE autoindex.
_SUPERSEDED_INDEXES = (
    "idx_faces_photo", "idx_faces_person",
    "idx_photos_country", "idx_photos_admin1", "idx_photos_admin2",
    "idx_photos_locality",
    "idx_stack_members_photo", "idx_stack_members_stack",
    "idx_collection_photos_coll",
    "idx_photos_camera_date",  # → idx_photos_camera_date_make
)


# The marker resolve-duplicate-persons / dedupe-person-faces leave on the
# LOSING face of a (photo, person) duplicate. Deliberately still matchable —
# see faces.REJECTED_MATCH_SOURCE for why filtering it wholesale was rejected.
DEDUPE_UNMATCHED_SOURCE = "dedupe_unmatched"

# match_source values written by the two automatic matchers. An assignment
# carrying anything else (manual, merge_review, a bare None from an explicit
# API write) is a human decision and CLEARS a face/person exclusion; a
# matcher's own write must never clear the memory that is meant to stop it.
AUTO_MATCH_SOURCES = ("strict", "temporal")

# Maximum times a worker will attempt a pass on a single photo before giving
# up. The worker_processed table tracks attempts; the claim path filters
# `attempts >= MAX_PROCESS_ATTEMPTS`. Old failures (HEIC pre-decoder, runner
# OOM blips) auto-heal on the next pass instead of needing a manual
# retry-failed-* CLI.
MAX_PROCESS_ATTEMPTS = 3

# Attempts-cap clauses for the two passes whose output columns alone used to
# decide claimability (see get_unprocessed_photos / count_unprocessed_photos).
# `photos` is the unaliased table in both queries.
_QUALITY_NOT_EXHAUSTED = (
    "NOT EXISTS (SELECT 1 FROM worker_processed wp "
    "WHERE wp.photo_id = photos.id AND wp.pass_type = 'quality' "
    f"AND wp.attempts >= {MAX_PROCESS_ATTEMPTS})"
)
# clip's predicates alias photos as `p`. clip keeps its own output test (an
# embedding row) and, like every other pass, stops being offered a photo once
# the worker has failed on it MAX_PROCESS_ATTEMPTS times — see CLAUDE.md
# "Non-image rows & the clip-claim infinite re-claim".
_CLIP_NOT_EXHAUSTED = (
    "NOT EXISTS (SELECT 1 FROM worker_processed wp "
    "WHERE wp.photo_id = p.id AND wp.pass_type = 'clip' "
    f"AND wp.attempts >= {MAX_PROCESS_ATTEMPTS})"
)
# Scoped queue counts (`count_unprocessed_photos(photo_ids=...)`) above this
# many ids write the id test as `+id IN (...)`. The unary `+` stops SQLite
# looking each id up by rowid — which reads one leaf of the wide photos table
# per id, ~1 s per 16k ids cold even on NVMe and far worse on the NAS's HDD —
# so it drives from the pass's small "needs work" partial index (or a narrow
# covering index) and checks membership instead. Measured on a replica copy,
# cold: 16k-photo collection, describe/verify/quality 1.1 s -> 0.00 s,
# clip/faces 1.2 s -> 0.17 s. Below the threshold the rowid lookups win (a
# 50-photo directory is 50 reads vs a whole index scan).
_SCOPE_DRIVE_FROM_INDEX_AT = 2000


def _scope_col(col: str, photo_ids) -> str:
    return f"+{col}" if len(photo_ids) > _SCOPE_DRIVE_FROM_INDEX_AT else col


_VERIFY_NOT_EXHAUSTED = (
    "NOT EXISTS (SELECT 1 FROM worker_processed wp "
    "WHERE wp.photo_id = photos.id AND wp.pass_type = 'verify' "
    f"AND wp.attempts >= {MAX_PROCESS_ATTEMPTS})"
)


# Person attributes (schema v42, docs/plans/description-names.md Revision 2 C):
# what description_render's rule 7 checks a "girl" / "baby" phrase against.
# Local only: never in Google/Shutterfly captions or MCP/Ask output.
PERSON_GENDERS = ("female", "male", "other")
PERSON_ATTRIBUTE_FIELDS = ("gender", "birth_year", "birth_year_approx")
PERSON_BIRTH_YEAR_MIN = 1900


def validate_person_attributes(fields: dict) -> dict:
    """Normalise a partial attribute update. Keys absent from ``fields`` stay
    unchanged; a key present with ``None`` clears it (``birth_year_approx``
    clears to 0). Clearing ``birth_year`` without an explicit approx also
    resets approx. Raises ``ValueError`` with a human message."""
    import datetime as _dt
    out: dict = {}
    unknown = set(fields) - set(PERSON_ATTRIBUTE_FIELDS)
    if unknown:
        raise ValueError(f"unknown attribute(s): {', '.join(sorted(unknown))}")
    if "gender" in fields:
        g = fields["gender"]
        if g is not None and g not in PERSON_GENDERS:
            raise ValueError(f"gender must be one of {', '.join(PERSON_GENDERS)} or null")
        out["gender"] = g
    if "birth_year" in fields:
        y = fields["birth_year"]
        if y is not None:
            if isinstance(y, bool) or not isinstance(y, int):
                raise ValueError("birth_year must be an integer year or null")
            this_year = _dt.date.today().year
            if not PERSON_BIRTH_YEAR_MIN <= y <= this_year:
                raise ValueError(f"birth_year must be between {PERSON_BIRTH_YEAR_MIN} "
                                 f"and {this_year}")
        out["birth_year"] = y
        if y is None and "birth_year_approx" not in fields:
            out["birth_year_approx"] = 0
    if "birth_year_approx" in fields:
        a = fields["birth_year_approx"]
        if a is None:
            a = 0
        if isinstance(a, float) or a not in (0, 1):
            raise ValueError("birth_year_approx must be true/false (or 0/1)")
        out["birth_year_approx"] = int(a)
    return out


# people-bind (docs/plans/description-names.md). A face "can show a name" when
# a human or the strict matcher labelled it: the same set as
# face_verify.TRUSTED_LABEL_SOURCES (pinned by a test, db cannot import it).
# `temporal` is ~4% accurate on event shoots and never names anyone.
DISPLAY_NAME_SOURCES = ("manual", "strict", "merge_review")
_NAME_SOURCES_SQL = ",".join(f"'{s}'" for s in DISPLAY_NAME_SOURCES)
# Verbatim the idx_faces_trusted_photo predicate (partial index, search.md).
PEOPLE_BIND_TRUSTED_FACE_SQL = (
    "f.person_id IS NOT NULL AND f.match_source IN ('manual','strict','merge_review')"
)
# The faces the pass would DRAW as numbered boxes: the clustering quality
# floor (faces.CLUSTER_MIN_DET_SCORE / CLUSTER_MIN_BBOX_EDGE, pinned by a
# test), labelled or not. det_score IS NULL is grandfathered.
PEOPLE_BIND_MIN_DET_SCORE = 0.65
PEOPLE_BIND_MIN_BBOX_EDGE = 60
PEOPLE_BIND_MAX_FACES = 6
_PEOPLE_BIND_OFFERED_FACE_SQL = (
    f"(f2.det_score IS NULL OR f2.det_score >= {PEOPLE_BIND_MIN_DET_SCORE}) "
    f"AND MIN(f2.bbox_bottom - f2.bbox_top, f2.bbox_right - f2.bbox_left) "
    f">= {PEOPLE_BIND_MIN_BBOX_EDGE}"
)
# Crowd cap, one shared fragment (the MATCHABLE_SQL pattern): photos with
# more offered faces are never claimed, so no row is written from a claim.
PEOPLE_BIND_SCOPE_SQL = (
    f"(SELECT COUNT(*) FROM faces f2 WHERE f2.photo_id = p.id AND "
    f"{_PEOPLE_BIND_OFFERED_FACE_SQL}) <= {PEOPLE_BIND_MAX_FACES}"
)
_PEOPLE_BIND_NOT_EXHAUSTED = (
    "NOT EXISTS (SELECT 1 FROM worker_processed wp "
    "WHERE wp.photo_id = p.id AND wp.pass_type = 'people-bind' "
    f"AND wp.attempts >= {MAX_PROCESS_ATTEMPTS})"
)
# The trusted-face test is an IN (not a correlated EXISTS) so the planner
# enumerates the ~40k photos from the partial index and probes `photos` by
# rowid; the EXISTS form scanned the whole photos table.
# Claimable: a description that verify has finished with (or given up on — a
# scoped or partial run must not bind spans to text verify then rewrites),
# at least one trusted-label face, within the crowd cap, no row yet.
# Alias `p`; `photos` columns are qualified.
PEOPLE_BIND_MISSING_SQL = (
    "p.description IS NOT NULL "
    "AND (p.verified_at IS NOT NULL OR EXISTS (SELECT 1 FROM worker_processed vw "
    "WHERE vw.photo_id = p.id AND vw.pass_type = 'verify' "
    f"AND vw.attempts >= {MAX_PROCESS_ATTEMPTS})) "
    f"AND p.id IN (SELECT f.photo_id FROM faces f WHERE {PEOPLE_BIND_TRUSTED_FACE_SQL}) "
    f"AND {PEOPLE_BIND_SCOPE_SQL} "
    # bodies settled (rows, or the bodies pass is done with it), so the bind
    # runs in body mode; a pass order does not protect scoped runs
    "AND (EXISTS (SELECT 1 FROM person_boxes pb WHERE pb.photo_id = p.id) "
    "OR EXISTS (SELECT 1 FROM worker_processed bw WHERE bw.photo_id = p.id "
    f"AND bw.pass_type = 'bodies' AND bw.attempts >= {MAX_PROCESS_ATTEMPTS})) "
    "AND NOT EXISTS (SELECT 1 FROM description_subjects ds WHERE ds.photo_id = p.id)"
)

# bodies (schema v43): claimable while the photo has no person_boxes row. A
# clean empty detection is terminal (the attempts cap), like faces; a
# detection exception is a failure row (one attempt). Alias `p`.
BODIES_MISSING_SQL = (
    "NOT EXISTS (SELECT 1 FROM person_boxes pb WHERE pb.photo_id = p.id)"
)
_BODIES_NOT_EXHAUSTED = (
    "NOT EXISTS (SELECT 1 FROM worker_processed wp "
    "WHERE wp.photo_id = p.id AND wp.pass_type = 'bodies' "
    f"AND wp.attempts >= {MAX_PROCESS_ATTEMPTS})"
)


# video-probe (docs/plans/video-support.md step 2b). The output is the
# video_meta row's probe_version — a probe ERROR is stored too (probe_error +
# probe_version), so an unreadable file is never re-probed until
# video_probe.PROBE_VERSION is bumped. NOT EXISTS rather than a join, so a
# video row whose video_meta row is somehow missing is still offered (the
# submit upserts it). Alias `p`.
def video_probe_missing_sql(alias: str = "p") -> str:
    from .video_probe import PROBE_VERSION
    return (f"NOT EXISTS (SELECT 1 FROM video_meta vm WHERE vm.photo_id = {alias}.id "
            f"AND vm.probe_version >= {int(PROBE_VERSION)})")


_VIDEO_PROBE_NOT_EXHAUSTED = (
    "NOT EXISTS (SELECT 1 FROM worker_processed wp "
    "WHERE wp.photo_id = p.id AND wp.pass_type = 'video-probe' "
    f"AND wp.attempts >= {MAX_PROCESS_ATTEMPTS})"
)


# video-scan (docs/plans/video-support.md step 3). Claimable once the CURRENT
# probe has run and said the file is a playable clip — or a ZIP-wrapped one,
# which the scan unwraps — and not a paired Live clip (D3: never analysed).
# A stored scan ERROR sets scan_version, so a file cv2 cannot open is never
# re-downloaded until SCAN_VERSION bumps. The predicate is shared with
# batch_state (video_scan_store.claimable_sql) so the two cannot drift.
def video_scan_missing_sql(alias: str = "p") -> str:
    from .video_scan_store import claimable_sql
    return claimable_sql(alias)


_VIDEO_SCAN_NOT_EXHAUSTED = (
    "NOT EXISTS (SELECT 1 FROM worker_processed wp "
    "WHERE wp.photo_id = p.id AND wp.pass_type = 'video-scan' "
    f"AND wp.attempts >= {MAX_PROCESS_ATTEMPTS})"
)


# video-subjects (docs/plans/video-support.md step 3b). Claimable once the
# CURRENT scan landed without an error on a non-Live clip and no current
# subjects result exists (video_subjects_store.claimable_sql, shared with
# batch_state).
def video_subjects_missing_sql(alias: str = "p") -> str:
    from .video_subjects_store import claimable_sql
    return claimable_sql(alias)


_VIDEO_SUBJECTS_NOT_EXHAUSTED = (
    "NOT EXISTS (SELECT 1 FROM worker_processed wp "
    "WHERE wp.photo_id = p.id AND wp.pass_type = 'video-subjects' "
    f"AND wp.attempts >= {MAX_PROCESS_ATTEMPTS})"
)

# video-describe (step 5). Claimable once the CURRENT scan landed cleanly on
# a non-Live clip (its K keyframes exist) and the video has no description
# (video_describe_store.claimable_sql, shared with batch_state). Does NOT wait
# for video-subjects: its timeline is used when present.
def video_describe_missing_sql(alias: str = "p") -> str:
    from .video_describe_store import claimable_sql
    return claimable_sql(alias)


_VIDEO_DESCRIBE_NOT_EXHAUSTED = (
    "NOT EXISTS (SELECT 1 FROM worker_processed wp "
    "WHERE wp.photo_id = p.id AND wp.pass_type = 'video-describe' "
    f"AND wp.attempts >= {MAX_PROCESS_ATTEMPTS})"
)

_VIDEO_CLAIM_SQL = {
    "video-scan": (video_scan_missing_sql, _VIDEO_SCAN_NOT_EXHAUSTED),
    "video-subjects": (video_subjects_missing_sql, _VIDEO_SUBJECTS_NOT_EXHAUSTED),
    "video-describe": (video_describe_missing_sql, _VIDEO_DESCRIBE_NOT_EXHAUSTED),
}


def _backfill_proxy_needed(cur) -> int:
    """Set video_meta.proxy_needed for probed, readable rows that predate it
    (schema v39). Pure Python over the stored probe — no file access."""
    from .video_proxy import needs_proxy
    rows = cur.execute(
        "SELECT photo_id, codec, container, width, height, probe_json FROM video_meta "
        "WHERE proxy_needed IS NULL AND probe_version IS NOT NULL "
        "AND probe_error IS NULL").fetchall()
    for r in rows:
        meta = {"codec": r[1], "container": r[2], "width": r[3], "height": r[4],
                "probe_json": r[5]}
        cur.execute("UPDATE video_meta SET proxy_needed = ? WHERE photo_id = ?",
                    (1 if needs_proxy(meta) else 0, r[0]))
    return len(rows)


# video-proxy (photosearch/video_proxy.py). Probed readable non-Live videos
# whose original the browser cannot play and whose proxy is missing/stale.
def video_proxy_missing_sql(alias: str = "p") -> str:
    from .video_proxy import claimable_sql
    return claimable_sql(alias)


_VIDEO_PROXY_NOT_EXHAUSTED = (
    "NOT EXISTS (SELECT 1 FROM worker_processed wp "
    "WHERE wp.photo_id = p.id AND wp.pass_type = 'video-proxy' "
    f"AND wp.attempts >= {MAX_PROCESS_ATTEMPTS})"
)
_VIDEO_CLAIM_SQL["video-proxy"] = (video_proxy_missing_sql, _VIDEO_PROXY_NOT_EXHAUSTED)
# Not a video pass, but it has the same shape (an aliased-`p` missing predicate
# + an attempts cap) and rides the same branch of the two claim functions.
_VIDEO_CLAIM_SQL["people-bind"] = (lambda alias="p": PEOPLE_BIND_MISSING_SQL,
                                   _PEOPLE_BIND_NOT_EXHAUSTED)
_VIDEO_CLAIM_SQL["bodies"] = (lambda alias="p": BODIES_MISSING_SQL, _BODIES_NOT_EXHAUSTED)


def _serialize_float_list(vec: list[float]) -> bytes:
    """Serialize a list of floats to a compact binary format for sqlite-vec."""
    return struct.pack(f"{len(vec)}f", *vec)


def _deserialize_float_list(data: bytes, dim: int) -> list[float]:
    """Deserialize binary float vector back to a list."""
    return list(struct.unpack(f"{dim}f", data))


# ---------------------------------------------------------------------------
# Face/person exclusions — "this face lost a duplicate to THAT person"
# ---------------------------------------------------------------------------
#
# Everything that unmatches a face as a duplicate goes through
# `unmatch_faces_as_duplicates`, and everything that matches consults
# `load_face_person_exclusions`. Both live here rather than in faces.py so the
# CLI and the maintenance sweep can use them without importing InsightFace.


def record_face_person_exclusions(conn, pairs, reason: str = "resolve_dups") -> int:
    """Remember that each (face_id, person_id) pair must not be re-matched.

    Idempotent: the PK makes a repeat a no-op. Returns the number of NEW rows.
    """
    pairs = [(int(f), int(p)) for f, p in pairs if f is not None and p is not None]
    if not pairs:
        return 0
    before = conn.execute("SELECT COUNT(*) FROM face_person_exclusions").fetchone()[0]
    conn.executemany(
        "INSERT OR IGNORE INTO face_person_exclusions (face_id, person_id, reason) "
        "VALUES (?, ?, ?)",
        [(f, p, reason) for f, p in pairs],
    )
    after = conn.execute("SELECT COUNT(*) FROM face_person_exclusions").fetchone()[0]
    return after - before


def clear_face_person_exclusion(conn, face_id: int, person_id: int) -> int:
    """A human said this face IS that person — the exclusion is overruled."""
    cur = conn.execute(
        "DELETE FROM face_person_exclusions WHERE face_id = ? AND person_id = ?",
        (int(face_id), int(person_id)),
    )
    return cur.rowcount or 0


def load_face_person_exclusions(conn) -> dict[int, set[int]]:
    """Every exclusion as {face_id: {person_id, ...}}, loaded ONCE per run.

    The matchers walk ~213k unmatched faces on a 4-core N100, so this must be
    a dict lookup per face, never a query per face. The table holds a few
    thousand rows, so the whole thing is a few hundred KB.
    """
    out: dict[int, set[int]] = {}
    for face_id, person_id in conn.execute(
        "SELECT face_id, person_id FROM face_person_exclusions"
    ):
        out.setdefault(face_id, set()).add(person_id)
    return out


_VISUAL_CARRY_DDL = (
    "CREATE TABLE IF NOT EXISTS visual_frozen_carry ("
    "photo_id INTEGER PRIMARY KEY REFERENCES photos(id) ON DELETE CASCADE, "
    "tags TEXT NOT NULL, stashed_at TEXT DEFAULT (datetime('now')))")


def stash_frozen_visual_tags(conn, photo_ids) -> int:
    """Keep each photo's FROZEN visual tags (`sharp` / `blurry`) across a
    clear of `visual_tags`.

    A re-tag carries frozen terms over from the photo's CURRENT
    `visual_tags`, but a re-tag is queued by setting that column to NULL
    (`clear-pass category-visual`, which M28's "Queue for fleet" also uses).
    So the carry read an empty column and the re-tag silently deleted the
    frozen tags, which nothing is allowed to delete until a labelled eval
    decides them. The 59 collapsed folders alone held 41 `sharp` and 142 `blurry`.

    Call BEFORE nulling. The rows for `photo_ids` are refreshed (deleted, then
    re-inserted where frozen terms exist), so a stale carry can never bring
    back a tag a human removed between clears. They are read only while
    `visual_tags` IS NULL (`carried_frozen_visual_tags`), so leaving them in
    place after the re-tag is harmless. On-demand table, like
    `face_dedupe_undo`: no schema bump. Does NOT commit. Returns photos
    stashed.
    """
    from .visual_tags_derive import FROZEN_TAGS

    ids = [int(i) for i in photo_ids]
    if not ids:
        return 0
    conn.execute(_VISUAL_CARRY_DDL)
    stashed = 0
    for i in range(0, len(ids), 900):
        chunk = ids[i:i + 900]
        ph = ",".join("?" * len(chunk))
        conn.execute(f"DELETE FROM visual_frozen_carry WHERE photo_id IN ({ph})", chunk)
        for pid, raw in conn.execute(
                f"SELECT id, visual_tags FROM photos WHERE id IN ({ph}) "
                f"AND visual_tags IS NOT NULL", chunk).fetchall():
            try:
                tags = json.loads(raw)
            except (TypeError, ValueError):
                continue
            frozen = sorted({t for t in tags if isinstance(t, str)} & FROZEN_TAGS) \
                if isinstance(tags, list) else []
            if frozen:
                conn.execute("INSERT INTO visual_frozen_carry (photo_id, tags) VALUES (?, ?)",
                             (pid, json.dumps(frozen)))
                stashed += 1
    return stashed


def carried_frozen_visual_tags(conn, photo_id: int) -> list:
    """The frozen tags stashed for `photo_id` by the last clear, or []."""
    try:
        row = conn.execute("SELECT tags FROM visual_frozen_carry WHERE photo_id = ?",
                           (photo_id,)).fetchone()
    except sqlite3.OperationalError as e:
        if "no such table" in str(e):
            return []
        raise
    return json.loads(row[0]) if row else []


def unmatch_faces_as_duplicates(conn, face_ids, reason: str = "resolve_dups") -> int:
    """THE shared write for "this face lost a (photo, person) duplicate".

    Three things, in one place because they must never diverge:
      1. snapshot (face_id, person_id, match_source) into the on-demand
         `face_dedupe_undo` table, so the sweep stays reversible via
         `restore-unmatched-faces`;
      2. record the (face, person) exclusion, so the next matcher run does not
         simply re-apply the label that is about to be removed;
      3. null the person and stamp `dedupe_unmatched`.

    cli.py's resolve-duplicate-persons / dedupe-person-faces and
    maintenance._stage_resolve_dups each had their own copy of (1) + (3); a
    fix applied to one would have left the other churning. Does NOT commit —
    the caller owns the transaction. Returns the number of faces unmatched.
    """
    face_ids = [int(f) for f in face_ids]
    if not face_ids:
        return 0
    conn.execute("CREATE TABLE IF NOT EXISTS face_dedupe_undo ("
                 "face_id INTEGER PRIMARY KEY, person_id INTEGER, match_source TEXT, "
                 "unmatched_at TEXT DEFAULT (datetime('now')))")
    pairs = []
    for fid in face_ids:
        row = conn.execute(
            "SELECT person_id, match_source FROM faces WHERE id = ?", (fid,)).fetchone()
        if not row or row["person_id"] is None:
            continue
        pairs.append((fid, row["person_id"]))
        conn.execute("INSERT OR REPLACE INTO face_dedupe_undo"
                     "(face_id, person_id, match_source) VALUES (?, ?, ?)",
                     (fid, row["person_id"], row["match_source"]))
    record_face_person_exclusions(conn, pairs, reason=reason)
    # Only the faces that actually HAD a person. Stamping every id passed in
    # would overwrite a 'rejected' marker — a human "no" — with
    # 'dedupe_unmatched', which is matchable again, and would over-count the
    # return value (the sweep reports it as "applied").
    events = []
    for fid, pid in pairs:
        row = conn.execute("SELECT photo_id, match_source FROM faces WHERE id = ?",
                           (fid,)).fetchone()
        events += audit.face_label_events(
            conn, [(fid, row["photo_id"], pid, row["match_source"])],
            None, DEDUPE_UNMATCHED_SOURCE)
        conn.execute("UPDATE faces SET person_id = NULL, match_source = ? WHERE id = ?",
                     (DEDUPE_UNMATCHED_SOURCE, fid))
    audit.record_many(conn, events)
    return len(pairs)


def backfill_exclusions_from_dedupe_undo(conn, apply: bool = False) -> int:
    """Create an exclusion for every historically de-duplicated face.

    `face_dedupe_undo` already holds (face_id, person_id) for the faces the
    resolver has unmatched over the years; the ones still sitting at
    `match_source='dedupe_unmatched'` and unmatched are precisely the set that
    keeps flapping. Idempotent (INSERT OR IGNORE against the PK) and cheap, so
    it also runs inside the v31 migration — the table may not exist at all,
    since it is created on demand, in which case this does nothing.

    Returns the number of exclusions that would be / were created.
    """
    if not conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' "
                        "AND name = 'face_dedupe_undo'").fetchone():
        return 0
    # JOIN persons as well as faces: `INSERT OR IGNORE` does NOT suppress a
    # FOREIGN KEY violation, and these snapshot rows go stale on both sides
    # (a live snapshot had 2,940 of 8,919 face_ids already orphaned). One
    # dangling person_id would otherwise raise inside _init_schema and stop
    # the process from starting at all.
    rows = conn.execute(
        "SELECT u.face_id, u.person_id FROM face_dedupe_undo u "
        "JOIN faces f ON f.id = u.face_id "
        "JOIN persons p ON p.id = u.person_id "
        "WHERE u.person_id IS NOT NULL AND f.person_id IS NULL "
        "AND IFNULL(f.match_source, '') = ? "
        "AND NOT EXISTS (SELECT 1 FROM face_person_exclusions e "
        "                WHERE e.face_id = u.face_id AND e.person_id = u.person_id)",
        (DEDUPE_UNMATCHED_SOURCE,),
    ).fetchall()
    if not apply:
        return len(rows)
    return record_face_person_exclusions(
        conn, [(r["face_id"], r["person_id"]) for r in rows], reason="backfill")


class _FaceEncodingCache:
    """Process-wide LRU of face encodings, keyed by (database file, face id).

    "More of this kid" (face_suggest) fetched ~10k trusted-label encodings
    from the vec0 table on EVERY call (1.7 s warm, ~8 s cold on the NAS), and
    verify-labels re-read the same scope's encodings on every open. The set
    they ask for changes as people label faces; the encoding behind a face id
    never does.

    That is what makes caching safe without any invalidation: encodings are
    only ever INSERTed (add_face) or DELETEd, never updated in place, and
    faces.id is AUTOINCREMENT so an id is never reused. A relabel changes
    which ids a caller asks for, not what an id's encoding is; a deleted face
    is never asked for again. Keyed by the DB's real path so two databases
    (tests, a restored copy) never share entries.

    Stored as float32 numpy (2 KB a face); bounded at MAX_FACES (~80 MB).
    """

    MAX_FACES = 40_000

    def __init__(self):
        from collections import OrderedDict
        self._lock = threading.Lock()
        self._entries: "OrderedDict[tuple[str, int], np.ndarray]" = OrderedDict()

    def get(self, db: "PhotoDB", face_ids: list[int]) -> dict:
        import numpy as np
        key = os.path.realpath(db.db_path)
        out: dict = {}
        missing: list[int] = []
        with self._lock:
            for fid in face_ids:
                v = self._entries.get((key, fid))
                if v is None:
                    missing.append(fid)
                else:
                    self._entries.move_to_end((key, fid))
                    out[fid] = v
        if missing and HAS_SQLITE_VEC:
            fetched = {}
            for i in range(0, len(missing), 500):
                batch = missing[i:i + 500]
                ph = ",".join("?" * len(batch))
                for r in db.conn.execute(
                        f"SELECT face_id, encoding FROM face_encodings "
                        f"WHERE face_id IN ({ph})", batch):
                    fetched[r[0]] = np.frombuffer(r[1], dtype=np.float32).copy()
            with self._lock:
                for fid, v in fetched.items():
                    self._entries[(key, fid)] = v
                while len(self._entries) > self.MAX_FACES:
                    self._entries.popitem(last=False)
            out.update(fetched)
        return out

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


_FACE_ENCODING_CACHE = _FaceEncodingCache()


class PhotoDB:
    """Manages the SQLite database for photo metadata and embeddings.

    Photo file paths are stored relative to a configurable ``photo_root``.
    At runtime the root is resolved via (in priority order):
      1. The ``photo_root`` constructor argument.
      2. The ``PHOTO_ROOT`` environment variable.
      3. The ``photo_root`` value stored in the ``schema_info`` table.

    Use :meth:`resolve_filepath` to turn a stored relative path into an
    absolute path that can be opened, and :meth:`relative_filepath` to
    convert an absolute path for storage.  The helpers are no-ops when
    the stored path is already absolute and no root is configured (i.e.
    backwards-compatible).
    """

    def __init__(self, db_path: str = "photo_index.db", photo_root: Optional[str] = None):
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path, timeout=60.0)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA busy_timeout=60000")   # 60s retry at SQLite level
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.execute("PRAGMA synchronous=NORMAL")  # Faster writes with WAL
        self.conn.execute("PRAGMA cache_size=-64000")    # 64 MB page cache
        self.conn.execute("PRAGMA wal_autocheckpoint=1000")  # Checkpoint every 1000 pages

        if HAS_SQLITE_VEC:
            self.conn.enable_load_extension(True)
            sqlite_vec.load(self.conn)
            self.conn.enable_load_extension(False)

        # Scalar fn so SQL can fall back to the folder-name date when EXIF
        # date_taken is NULL. COALESCE(date_taken, folder_date(filepath))
        # gives a usable ordering key for old imports that never had EXIF.
        self.conn.create_function(
            "folder_date", 1, _folder_date_from_path, deterministic=True,
        )

        self._batch_mode = False
        self._batch_count = 0
        self._batch_size = 50  # Commit every N operations in batch mode

        self._init_schema()

        # Resolve photo_root: constructor arg > env var > DB setting > None
        import os as _os
        if photo_root:
            self.photo_root = str(Path(photo_root).resolve())
        elif _os.environ.get("PHOTO_ROOT"):
            self.photo_root = str(Path(_os.environ["PHOTO_ROOT"]).resolve())
        else:
            row = self.conn.execute(
                "SELECT value FROM schema_info WHERE key = 'photo_root'"
            ).fetchone()
            self.photo_root = row["value"] if row else None

    def begin_batch(self, batch_size: int = 50):
        """Enter batch mode: defer commits until flush_batch() or every batch_size ops."""
        self._batch_mode = True
        self._batch_size = batch_size
        self._batch_count = 0

    def flush_batch(self):
        """Force a commit of any pending batch operations."""
        if self._batch_count > 0:
            self.conn.commit()
            self._batch_count = 0

    def end_batch(self):
        """Exit batch mode and commit any remaining operations."""
        self.flush_batch()
        self._batch_mode = False

    def abort_batch(self):
        """Roll back any pending batch and exit batch mode.

        For error paths that cannot commit — e.g. a write that raised
        'database is locked' mid-batch under heavy concurrent write load.
        Leaves the connection usable rather than stuck in batch mode with an
        open transaction. Best-effort: a failed rollback is swallowed.
        """
        try:
            self.conn.rollback()
        except Exception:
            pass
        self._batch_count = 0
        self._batch_mode = False

    def _maybe_commit(self):
        """Commit immediately, or defer if in batch mode."""
        if self._batch_mode:
            self._batch_count += 1
            if self._batch_count >= self._batch_size:
                self.conn.commit()
                self._batch_count = 0
        else:
            self.conn.commit()

    # ------------------------------------------------------------------
    # Path helpers
    # ------------------------------------------------------------------

    def set_photo_root(self, root: str):
        """Persist the photo root directory in the database."""
        self.photo_root = str(Path(root).resolve())
        self.conn.execute(
            "INSERT OR REPLACE INTO schema_info (key, value) VALUES (?, ?)",
            ("photo_root", self.photo_root),
        )
        self.conn.commit()

    def relative_filepath(self, absolute_path: str) -> str:
        """Convert an absolute path to a path relative to photo_root.

        If no photo_root is set, returns the absolute path unchanged.
        """
        if not self.photo_root:
            return absolute_path
        try:
            return str(Path(absolute_path).relative_to(self.photo_root))
        except ValueError:
            # Path is not under photo_root — store as-is
            return absolute_path

    def resolve_filepath(self, stored_path: str) -> str:
        """Convert a stored (possibly relative) path to an absolute path.

        If photo_root is set and the path is relative, prepend the root.
        Otherwise returns the path unchanged.
        """
        if not stored_path:
            return stored_path
        p = Path(stored_path)
        if p.is_absolute():
            return stored_path
        if self.photo_root:
            return str(Path(self.photo_root) / p)
        return stored_path

    def remap_paths(self, old_prefix: str, new_prefix: str) -> int:
        """Bulk-replace a path prefix in all photo filepaths.

        Useful when moving photos between machines / mount points.
        Returns the number of rows updated.

        Example:
            db.remap_paths("/Users/matt/Photos", "/Photos")
        """
        rows = self.conn.execute(
            "SELECT id, filepath, raw_filepath FROM photos WHERE filepath LIKE ?",
            (old_prefix + "%",),
        ).fetchall()
        count = 0
        for row in rows:
            new_path = new_prefix + row["filepath"][len(old_prefix):]
            raw = _KEEP
            if row["raw_filepath"] and row["raw_filepath"].startswith(old_prefix):
                raw = new_prefix + row["raw_filepath"][len(old_prefix):]
            # Through the shared primitive so photos.folder follows the path.
            set_photo_filepath(self.conn, row["id"], new_path, raw_filepath=raw)
            count += 1
        self.conn.commit()
        return count

    def _init_schema(self):
        """Create tables if they don't exist.

        If the schema is already at the current version, this is a no-op
        (no writes attempted), which allows read-only access even when
        another process holds a write lock on the database.
        """
        cur = self.conn.cursor()

        # Schema version tracking
        cur.execute("""
            CREATE TABLE IF NOT EXISTS schema_info (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
        """)

        # Fast path: if schema is already at the current version, skip all DDL/writes.
        try:
            row = cur.execute(
                "SELECT value FROM schema_info WHERE key = 'version'"
            ).fetchone()
            if row and int(row[0]) >= SCHEMA_VERSION:
                return
        except Exception:
            pass  # table might be empty or missing — proceed with full init

        # Core photos table
        cur.execute("""
            CREATE TABLE IF NOT EXISTS photos (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filepath TEXT UNIQUE NOT NULL,
                filename TEXT NOT NULL,
                file_hash TEXT,
                date_taken TEXT,
                gps_lat REAL,
                gps_lon REAL,
                place_name TEXT,
                camera_make TEXT,
                camera_model TEXT,
                focal_length TEXT,
                exposure_time TEXT,
                f_number TEXT,
                iso INTEGER,
                image_width INTEGER,
                image_height INTEGER,
                description TEXT,
                dominant_colors TEXT,
                aesthetic_score REAL,
                aesthetic_concepts TEXT,
                aesthetic_critique TEXT,
                tags TEXT,
                indexed_at TEXT DEFAULT (datetime('now')),
                raw_filepath TEXT,
                folder TEXT
            )
        """)

        # Persons table — named people (from clustering or pre-seeded)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS persons (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                created_at TEXT DEFAULT (datetime('now'))
            )
        """)

        # Faces detected in photos
        cur.execute("""
            CREATE TABLE IF NOT EXISTS faces (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                photo_id INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
                person_id INTEGER REFERENCES persons(id),
                bbox_top INTEGER,
                bbox_right INTEGER,
                bbox_bottom INTEGER,
                bbox_left INTEGER,
                cluster_id INTEGER,
                match_source TEXT,
                det_score REAL,
                FOREIGN KEY (photo_id) REFERENCES photos(id),
                FOREIGN KEY (person_id) REFERENCES persons(id)
            )
        """)

        # Reference face encodings for pre-seeded known people
        cur.execute("""
            CREATE TABLE IF NOT EXISTS face_references (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                person_id INTEGER NOT NULL REFERENCES persons(id) ON DELETE CASCADE,
                source_path TEXT,
                FOREIGN KEY (person_id) REFERENCES persons(id)
            )
        """)

        # Migration: add aesthetic_score column if upgrading from schema v2
        try:
            cur.execute("SELECT aesthetic_score FROM photos LIMIT 1")
        except sqlite3.OperationalError:
            cur.execute("ALTER TABLE photos ADD COLUMN aesthetic_score REAL")

        # Migration: add aesthetic explanation columns if upgrading from schema v3
        try:
            cur.execute("SELECT aesthetic_concepts FROM photos LIMIT 1")
        except sqlite3.OperationalError:
            cur.execute("ALTER TABLE photos ADD COLUMN aesthetic_concepts TEXT")
        try:
            cur.execute("SELECT aesthetic_critique FROM photos LIMIT 1")
        except sqlite3.OperationalError:
            cur.execute("ALTER TABLE photos ADD COLUMN aesthetic_critique TEXT")

        # Migration: add tags column if upgrading from schema v4
        try:
            cur.execute("SELECT tags FROM photos LIMIT 1")
        except sqlite3.OperationalError:
            cur.execute("ALTER TABLE photos ADD COLUMN tags TEXT")

        # Migration: add match_source column to faces if upgrading from schema v6
        try:
            cur.execute("SELECT match_source FROM faces LIMIT 1")
        except sqlite3.OperationalError:
            cur.execute("ALTER TABLE faces ADD COLUMN match_source TEXT")

        # Migration: unique constraint on persons.name (schema v7)
        cur.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_persons_name_unique ON persons(LOWER(name))")

        # Migration: hallucination verification columns (schema v9)
        try:
            cur.execute("SELECT verified_at FROM photos LIMIT 1")
        except sqlite3.OperationalError:
            cur.execute("ALTER TABLE photos ADD COLUMN verified_at TEXT")
            cur.execute("ALTER TABLE photos ADD COLUMN verification_status TEXT")  # 'pass', 'fail', 'regenerated'
            cur.execute("ALTER TABLE photos ADD COLUMN hallucination_flags TEXT")  # JSON: what was flagged

        # Migration: date_created fallback column (schema v16).
        # Populated from file mtime at index time so photos whose EXIF has
        # no capture date still have a usable ordering key. Run
        # `photosearch backfill-dates` once after upgrading to fill this in
        # for already-indexed photos.
        try:
            cur.execute("SELECT date_created FROM photos LIMIT 1")
        except sqlite3.OperationalError:
            cur.execute("ALTER TABLE photos ADD COLUMN date_created TEXT")

        # Migration: location_source + location_confidence columns (schema v17).
        # Stamps provenance on gps_lat/gps_lon so inferred writes (M19) can be
        # filtered, audited, or bulk-reverted. Existing GPS-bearing rows are
        # backfilled as 'exif' since that was the only prior source.
        try:
            cur.execute("SELECT location_source FROM photos LIMIT 1")
        except sqlite3.OperationalError:
            cur.execute("ALTER TABLE photos ADD COLUMN location_source TEXT")
            cur.execute("ALTER TABLE photos ADD COLUMN location_confidence REAL")
            cur.execute(
                "UPDATE photos SET location_source='exif' "
                "WHERE gps_lat IS NOT NULL AND gps_lon IS NOT NULL"
            )

        # Migration: geocode_cache table (schema v18). Small persistent cache
        # for Nominatim forward-geocoding results keyed by lowercased query.
        # TTL managed at the proxy layer; the table itself is append-or-replace.
        cur.execute("""
            CREATE TABLE IF NOT EXISTS geocode_cache (
                query TEXT PRIMARY KEY,
                results_json TEXT NOT NULL,
                fetched_at TEXT NOT NULL DEFAULT (datetime('now'))
            )
        """)

        # Migration: structured location columns (schema v19). Flattens
        # the place_name string ("Locality, Admin1, CC") into indexed
        # columns so queries like "Marin County" (admin2) or "California"
        # (admin1) become direct filters instead of substring fishing.
        # reverse_geocoder already returns all four values; we just
        # weren't storing them. Backfill via `photosearch normalize-places`.
        try:
            cur.execute("SELECT country FROM photos LIMIT 1")
        except sqlite3.OperationalError:
            cur.execute("ALTER TABLE photos ADD COLUMN country TEXT")
            cur.execute("ALTER TABLE photos ADD COLUMN admin1 TEXT")
            cur.execute("ALTER TABLE photos ADD COLUMN admin2 TEXT")
            cur.execute("ALTER TABLE photos ADD COLUMN locality TEXT")
            # Indexed (COLLATE NOCASE) by the v34 block below.

        # Migration: faces.det_score column (schema v20). InsightFace already
        # returns a detection confidence [0, 1] per face; we just weren't
        # storing it. Read by recluster-faces / split-cluster to filter out
        # low-confidence detections that otherwise form junk-region attractor
        # clusters. Existing rows stay NULL (grandfathered — the filter
        # treats NULL as pass so old data keeps clustering as before until
        # re-indexed).
        try:
            cur.execute("SELECT det_score FROM faces LIMIT 1")
        except sqlite3.OperationalError:
            cur.execute("ALTER TABLE faces ADD COLUMN det_score REAL")

        # Migration: folder column (schema v25). Dirname of filepath, indexed,
        # so the /review and /geotag folder pickers GROUP BY an indexed column
        # instead of loading every photo row and computing Path().parent in
        # Python (M27). Populated in add_photo going forward; existing rows are
        # backfilled here in one SQL pass. filename is always the basename
        # (verified across the 163k-row library), so the substr strip exactly
        # mirrors _folder_of(); the ELSE '' covers the no-directory edge case.
        # (Note: some deployed DBs were stamped version=24 with no v24 column
        # change, so the folder migration is v25 — the try/except below adds the
        # column for both v23 and that v24 state since neither has it.)
        try:
            cur.execute("SELECT folder FROM photos LIMIT 1")
        except sqlite3.OperationalError:
            cur.execute("ALTER TABLE photos ADD COLUMN folder TEXT")
            cur.execute(
                "UPDATE photos SET folder = CASE "
                "WHEN filepath LIKE '%/' || filename "
                "THEN substr(filepath, 1, length(filepath) - length(filename) - 1) "
                "ELSE '' END "
                "WHERE filepath IS NOT NULL"
            )
            cur.execute("CREATE INDEX IF NOT EXISTS idx_photos_folder ON photos(folder)")

        # Migration: VLM aesthetics columns (schema v26). The new "aesthetics"
        # worker pass writes a rich, per-attribute evaluation that replaces the
        # compressed LAION `aesthetic_score` as the primary quality signal (which
        # is kept as a cheap prior). aes_overall is a weighted mean of the three
        # dimension scores; aes_overall_pct is its library-relative percentile
        # (0-100), backfilled by `normalize-aesthetics`. The dimension + overall
        # columns are indexed (common sort/filter axes); the 11 sub-attributes
        # are plain REAL (filter scans are sub-second). aes_style / aes_style_tags
        # hold the searchable style critique (JSON) and controlled tags (JSON
        # array). aes_*_iqa are optional objective-IQA anchors (populated only if
        # the bakeoff keeps the hybrid MUSIQ/VisualQuality-R1 path). See
        # photosearch/aesthetics.py and the approved plan.
        try:
            cur.execute("SELECT aes_overall FROM photos LIMIT 1")
        except sqlite3.OperationalError:
            for col in (
                "aes_overall", "aes_overall_pct",
                "aes_technical", "aes_composition", "aes_impact",
                "aes_sharpness", "aes_exposure", "aes_depth_of_field",
                "aes_white_balance", "aes_framing", "aes_leading_lines",
                "aes_rule_of_thirds", "aes_balance",
                "aes_emotion", "aes_originality", "aes_wow",
                "aes_technical_iqa", "aes_overall_iqa",
            ):
                cur.execute(f"ALTER TABLE photos ADD COLUMN {col} REAL")
            cur.execute("ALTER TABLE photos ADD COLUMN aes_style TEXT")
            cur.execute("ALTER TABLE photos ADD COLUMN aes_style_tags TEXT")
            cur.execute("ALTER TABLE photos ADD COLUMN aes_model TEXT")
            cur.execute("ALTER TABLE photos ADD COLUMN aes_scored_at TEXT")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_photos_aes_overall ON photos(aes_overall)")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_photos_aes_overall_pct ON photos(aes_overall_pct)")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_photos_aes_technical ON photos(aes_technical)")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_photos_aes_composition ON photos(aes_composition)")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_photos_aes_impact ON photos(aes_impact)")

        # v27: subject-aware quality. subject_boxes is a JSON array of
        # {label, bbox:[x1,y1,x2,y2] normalized 0-1, area_frac} for the main
        # subject(s) (grounded by the same VLM); [] = no clear subject
        # (landscape), NULL = not yet grounded. aes_subject_overall (+ _pct
        # percentile) is the aesthetic score of the PRIMARY subject's crop —
        # judges the subject, not the background — indexed for sort/filter.
        # aes_subject holds the full parsed crop breakdown (dim/sub scores,
        # style) as JSON. NULL subject scores mean no subject or the subject
        # fills the frame (search falls back to aes_overall). See
        # photosearch/subjects.py + docs/plans/subject-aware-quality.md.
        try:
            cur.execute("SELECT subject_boxes FROM photos LIMIT 1")
        except sqlite3.OperationalError:
            cur.execute("ALTER TABLE photos ADD COLUMN subject_boxes TEXT")
            cur.execute("ALTER TABLE photos ADD COLUMN aes_subject_overall REAL")
            cur.execute("ALTER TABLE photos ADD COLUMN aes_subject_overall_pct REAL")
            cur.execute("ALTER TABLE photos ADD COLUMN aes_subject TEXT")
            cur.execute("ALTER TABLE photos ADD COLUMN aes_subject_model TEXT")
            cur.execute("ALTER TABLE photos ADD COLUMN aes_subject_scored_at TEXT")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_photos_aes_subject_overall ON photos(aes_subject_overall)")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_photos_aes_subject_overall_pct ON photos(aes_subject_overall_pct)")

        # v28: per-day aesthetic percentiles. Same score, normalized within the
        # photo's capture DAY instead of the whole library, so "best of the day"
        # is comparable across days (a great-light day doesn't crowd out an
        # ordinary one) — the natural ranking for date-scoped review/culling.
        # aes_overall_day_pct / aes_subject_overall_day_pct mirror the library-
        # wide *_pct columns; NULL when the photo has no determinable day.
        try:
            cur.execute("SELECT aes_overall_day_pct FROM photos LIMIT 1")
        except sqlite3.OperationalError:
            cur.execute("ALTER TABLE photos ADD COLUMN aes_overall_day_pct REAL")
            cur.execute("ALTER TABLE photos ADD COLUMN aes_subject_overall_day_pct REAL")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_photos_aes_overall_day_pct ON photos(aes_overall_day_pct)")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_photos_aes_subject_overall_day_pct ON photos(aes_subject_overall_day_pct)")

        # v33: measured sharpness from the ORIGINAL pixels (photosearch/
        # sharpness.py; docs/plans/sharpness-measurement.md). sharpness is the
        # headline score (NULL when unmeasurable), sharpness_json every
        # candidate feature or {"error": ...}, sharpness_version the
        # SHARPNESS_VERSION that produced the row (set even on a decode error,
        # so a bad file is never retried forever), sharpness_scored_at when.
        # Written only by photosearch/sharpness_backfill.py.
        try:
            cur.execute("SELECT sharpness_version FROM photos LIMIT 1")
        except sqlite3.OperationalError:
            cur.execute("ALTER TABLE photos ADD COLUMN sharpness REAL")
            cur.execute("ALTER TABLE photos ADD COLUMN sharpness_json TEXT")
            cur.execute("ALTER TABLE photos ADD COLUMN sharpness_version INTEGER")
            cur.execute("ALTER TABLE photos ADD COLUMN sharpness_scored_at TEXT")
            # Serves the backfill's missing-only predicate
            # (`sharpness_version IS NULL OR sharpness_version < ?`) as a
            # MULTI-INDEX OR. Measured on a 161k-row replica copy with 2% of
            # rows missing: the candidate query drops from a 0.21 s full table
            # scan to 0.002 s, and the "nothing left" nightly check from 0.17 s
            # to ~0 — the scan reads the whole (wide) photos table, which is
            # exactly the disk traffic a starved N100 cannot afford.
            cur.execute("CREATE INDEX IF NOT EXISTS idx_photos_sharpness_version "
                        "ON photos(sharpness_version)")

        # v35: video rows (docs/plans/video-support.md). NULL = still, so no
        # backfill UPDATE — a full-table rewrite under the NAS write lock is
        # the percentile-refresh incident's shape. idx_photos_media_video is
        # built by _create_search_indexes (_SEARCH_INDEXES).
        try:
            cur.execute("SELECT media_type FROM photos LIMIT 1")
        except sqlite3.OperationalError:
            cur.execute("ALTER TABLE photos ADD COLUMN media_type TEXT")

        # Upload ledger — tracks which photos have already been uploaded to which album.
        # Keyed by (album_id, filepath) so re-uploads are skipped without any API calls.
        cur.execute("""
            CREATE TABLE IF NOT EXISTS google_photos_uploads (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                album_id TEXT NOT NULL,
                photo_id INTEGER REFERENCES photos(id) ON DELETE CASCADE,
                filepath TEXT NOT NULL,
                media_item_id TEXT,
                uploaded_at TEXT DEFAULT (datetime('now')),
                UNIQUE(album_id, filepath)
            )
        """)

        # Ignored clusters — hide unknown faces the user doesn't care about
        cur.execute("""
            CREATE TABLE IF NOT EXISTS ignored_clusters (
                cluster_id INTEGER PRIMARY KEY,
                ignored_at TEXT DEFAULT (datetime('now'))
            )
        """)

        # Review selections — persists shoot review picks
        cur.execute("""
            CREATE TABLE IF NOT EXISTS review_selections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                photo_id INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
                directory TEXT NOT NULL,
                selected INTEGER NOT NULL DEFAULT 0,
                cluster_id INTEGER,
                rank_in_cluster INTEGER,
                created_at TEXT DEFAULT (datetime('now')),
                UNIQUE(photo_id, directory)
            )
        """)

        # M-sync: per-stage watermark for the maintenance sweep. Lives in the
        # main DB on BOTH machines. A replica re-sync overwrites the replica's
        # copy with the NAS's, which is correct: after a successful push both
        # sides already agree, and after a failed push the sync wipes the local
        # results AND the record of them together, so they stay consistent.
        cur.execute("""
            CREATE TABLE IF NOT EXISTS maintenance_runs (
                stage            TEXT PRIMARY KEY,
                last_run_at      TEXT NOT NULL,
                photo_count      INTEGER,
                photo_max_id     INTEGER,
                applied          INTEGER,
                source           TEXT
            )
        """)

        # Ingest batches (schema v30) — one row per dated ingest folder
        # (ingest_batches), the sweep that produced it (ingest_sweeps), and
        # per-step job intent (ingest_batch_jobs). A batch's photo membership
        # is never materialized here: it's derived live as
        # `SELECT id FROM photos WHERE folder = ?` (see photosearch/ingest_batches.py),
        # so a batch row is identity + lifecycle + progress only.
        cur.execute("""
            CREATE TABLE IF NOT EXISTS ingest_sweeps (
              run_id TEXT PRIMARY KEY, status TEXT NOT NULL,
              started_at TEXT NOT NULL DEFAULT (datetime('now')), finished_at TEXT,
              heartbeat_at TEXT NOT NULL DEFAULT (datetime('now')),
              files_seen INTEGER NOT NULL DEFAULT 0, files_moved INTEGER NOT NULL DEFAULT 0,
              error TEXT)
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS ingest_batches (
              id INTEGER PRIMARY KEY AUTOINCREMENT, directory TEXT NOT NULL UNIQUE,
              source TEXT, run_id TEXT,
              created_at TEXT NOT NULL DEFAULT (datetime('now')),
              updated_at TEXT NOT NULL DEFAULT (datetime('now')),
              photo_count INTEGER NOT NULL DEFAULT 0, ready_at TEXT, dismissed_at TEXT)
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS ingest_batch_jobs (
              batch_id INTEGER NOT NULL, step TEXT NOT NULL, job_kind TEXT NOT NULL,
              opened_at TEXT NOT NULL DEFAULT (datetime('now')), expires_at TEXT NOT NULL,
              closed_at TEXT, PRIMARY KEY (batch_id, step))
        """)
        cur.execute("CREATE INDEX IF NOT EXISTS idx_ingest_batches_created ON ingest_batches(created_at)")

        # Batch catch-up (schema v44) — one run marker per "process every
        # unfinished batch" launch, and a single-row cache of the last
        # catch-up status check. See photosearch/ingest_batches.py.
        cur.execute("""
            CREATE TABLE IF NOT EXISTS batch_catchup_runs (
              run_id TEXT PRIMARY KEY,
              started_at TEXT NOT NULL DEFAULT (datetime('now')),
              heartbeat_at TEXT NOT NULL DEFAULT (datetime('now')),
              ended_at TEXT, end_reason TEXT,
              passes TEXT NOT NULL, launched_from TEXT)
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS batch_catchup_status (
              id INTEGER PRIMARY KEY CHECK (id = 1),
              checked_at TEXT NOT NULL, body TEXT NOT NULL)
        """)

        # Face/person exclusions (schema v31) — "this face is not THAT person",
        # written whenever the duplicate resolver unmatches the loser of a
        # (photo, person) pair. Without it the nightly sweep re-applied the
        # same label the resolver had just stripped, every night, forever
        # (202k -> 213k unmatched over eight runs at ~6,000 flapping labels a
        # night). Per (face, person) on purpose: the loser may legitimately be
        # a DIFFERENT person, so the face stays matchable to everyone else —
        # which is exactly why 'dedupe_unmatched' could not simply be filtered
        # out of MATCHABLE_SQL.
        cur.execute("""
            CREATE TABLE IF NOT EXISTS face_person_exclusions (
                face_id    INTEGER NOT NULL REFERENCES faces(id) ON DELETE CASCADE,
                person_id  INTEGER NOT NULL REFERENCES persons(id) ON DELETE CASCADE,
                reason     TEXT,
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                PRIMARY KEY (face_id, person_id)
            )
        """)
        # Backfill the faces already stuck in the loop. face_dedupe_undo is an
        # on-demand table (it may never have been created), the insert is
        # INSERT OR IGNORE against a PK, and the whole thing is one indexed
        # join — so the fix takes effect on deploy with no operator step.
        #
        # Guarded because this runs inside the CONSTRUCTOR: anything that
        # escapes here stops the web server and every CLI container from
        # starting, leaves the schema at 30, and is retried forever. A missed
        # backfill only means some faces keep churning, which is the bug we
        # already had — strictly better than a total outage. Logged, never
        # silent; `photosearch backfill-face-exclusions --apply` is the retry.
        try:
            backfill_exclusions_from_dedupe_undo(self.conn, apply=True)
        except Exception:
            logger.warning(
                "face-exclusion backfill failed during the v31 migration; "
                "schema upgrade continues. Retry with "
                "`photosearch backfill-face-exclusions --apply`.",
                exc_info=True,
            )

        # Photo stacks — burst/bracket groups of near-identical shots
        cur.execute("""
            CREATE TABLE IF NOT EXISTS photo_stacks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT DEFAULT (datetime('now'))
            )
        """)

        cur.execute("""
            CREATE TABLE IF NOT EXISTS stack_members (
                stack_id INTEGER NOT NULL REFERENCES photo_stacks(id) ON DELETE CASCADE,
                photo_id INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
                is_top INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (stack_id, photo_id),
                UNIQUE(photo_id)
            )
        """)

        # Stacking ledger (schema v32) — which photos stack detection has
        # already considered, and at which date_taken. The nightly
        # maintenance sweep used to re-detect the WHOLE library and rewrite
        # every stack (27,165 of them) every night on an unchanged library;
        # with this it re-detects only the burst sessions around photos that
        # are new, re-timed, or whose stack lost a member. See
        # stacking.run_incremental_stacking.
        cur.execute("""
            CREATE TABLE IF NOT EXISTS stacking_seen (
                photo_id   INTEGER PRIMARY KEY REFERENCES photos(id) ON DELETE CASCADE,
                date_taken TEXT,
                seen_at    TEXT NOT NULL DEFAULT (datetime('now'))
            )
        """)

        # Video side tables (schema v35, docs/plans/video-support.md step 1).
        # video_meta: one row per video photo, created EMPTY at registration
        # (probe_version IS NULL is the video-probe queue); the probe, scan and
        # quality columns are filled by the desktop worker passes.
        cur.execute("""
            CREATE TABLE IF NOT EXISTS video_meta (
                photo_id          INTEGER PRIMARY KEY
                                  REFERENCES photos(id) ON DELETE CASCADE,
                duration_s        REAL,
                fps               REAL,
                codec             TEXT,
                container         TEXT,
                width             INTEGER,
                height            INTEGER,
                rotation          INTEGER,
                bitrate           INTEGER,
                has_audio         INTEGER,
                probe_json        TEXT,
                probe_version     INTEGER,
                probe_error       TEXT,
                kind              TEXT,
                live_of_photo_id  INTEGER REFERENCES photos(id) ON DELETE SET NULL,
                poster_t          REAL,
                scan_version      INTEGER,
                scan_error        TEXT,
                scanned_at        TEXT,
                shake             REAL,
                noise             REAL,
                focus_consistency REAL,
                quality_json      TEXT,
                poster_version    INTEGER,
                subjects_version  INTEGER,
                subjects_at       TEXT,
                subjects_json     TEXT,
                scan_generation   TEXT,
                proxy_needed      INTEGER,
                proxy_version     INTEGER,
                proxy_bytes       INTEGER,
                proxy_w           INTEGER,
                proxy_h           INTEGER,
                proxy_at          TEXT
            )
        """)
        # v36: video_meta.poster_version — the counter that names a video's
        # poster for the replica's cache. The probe pass uploads the first
        # frame; video-scan (step 3) REPLACES it with the most salient
        # keyframe, so the name can no longer be the probe_version alone.
        # Bumped by every poster upload that lands (video_probe_store /
        # video_scan_store). Existing probed posters keep their old name
        # (= probe_version), so no replica cache entry is invalidated.
        try:
            cur.execute("SELECT poster_version FROM video_meta LIMIT 1")
        except sqlite3.OperationalError:
            cur.execute("ALTER TABLE video_meta ADD COLUMN poster_version INTEGER")
            cur.execute("UPDATE video_meta SET poster_version = probe_version "
                        "WHERE poster_version IS NULL AND probe_version IS NOT NULL "
                        "AND probe_error IS NULL AND poster_t IS NOT NULL")
        # v37: the video-subjects pass (docs/plans/video-support.md step 3b).
        # subjects_version is its marker (NULL / stale = claimable; the scan
        # store NULLs it on every re-scan, because the subjects reference the
        # scan's identities and keyframes). subjects_json holds the
        # per-segment groundings + primaries timeline the shares came from,
        # so a re-score (S1 vs S2, new linking) needs no VLM call.
        for col, typ in (("subjects_version", "INTEGER"), ("subjects_at", "TEXT"),
                         ("subjects_json", "TEXT")):
            try:
                cur.execute(f"SELECT {col} FROM video_meta LIMIT 1")
            except sqlite3.OperationalError:
                cur.execute(f"ALTER TABLE video_meta ADD COLUMN {col} {typ}")
        # v38: video_meta.scan_generation — the staging dir
        # (video_frames/{id}/v{scan_version}/g{generation}/) the current scan's
        # keyframes and crops were uploaded into. A re-scan uploads into a NEW
        # generation and only the committed submit points here, so a failed or
        # deferred re-scan never overwrites the files the live faces/subjects
        # reference. NULL = a pre-v38 scan, whose files sit in v{scan_version}/.
        try:
            cur.execute("SELECT scan_generation FROM video_meta LIMIT 1")
        except sqlite3.OperationalError:
            cur.execute("ALTER TABLE video_meta ADD COLUMN scan_generation TEXT")
        # v39: the video-proxy pass (photosearch/video_proxy.py, D12
        # fallback). proxy_needed is decided from the stored probe when it
        # lands (video_probe_store) — 1 when the browser cannot play the
        # original (HEVC, 10-bit, avi/mts, > 4K); proxy_version / bytes / w /
        # h / at describe the playable H.264 copy the desktop uploaded to
        # <DB dir>/video_proxies/{id}.v{N}.mp4.
        added_proxy = False
        for col, typ in (("proxy_needed", "INTEGER"), ("proxy_version", "INTEGER"),
                         ("proxy_bytes", "INTEGER"), ("proxy_w", "INTEGER"),
                         ("proxy_h", "INTEGER"), ("proxy_at", "TEXT")):
            try:
                cur.execute(f"SELECT {col} FROM video_meta LIMIT 1")
            except sqlite3.OperationalError:
                cur.execute(f"ALTER TABLE video_meta ADD COLUMN {col} {typ}")
                added_proxy = True
        if added_proxy:
            # Rows probed before v39: decide from their stored probe_json.
            # Logged, never raised — this runs inside the constructor, and a
            # failure here only leaves those videos without a proxy queue.
            try:
                _backfill_proxy_needed(cur)
            except Exception as e:  # noqa: BLE001
                logger.warning("v39 proxy_needed backfill failed: %s", e)
        # Main subject per video (person, animal, scenery), joined to a face
        # track for identity when it is a person.
        cur.execute("""
            CREATE TABLE IF NOT EXISTS video_subjects (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                photo_id        INTEGER NOT NULL
                                REFERENCES photos(id) ON DELETE CASCADE,
                subject_ix      INTEGER,
                label           TEXT,
                category        TEXT,
                face_id         INTEGER REFERENCES faces(id) ON DELETE SET NULL,
                focus_s         REAL,
                focus_intervals TEXT,
                rep_t           REAL,
                rep_frame       INTEGER,
                rep_bbox        TEXT,
                n_segments      INTEGER,
                share           REAL,
                rep_seg         INTEGER
            )
        """)
        # v37: share (focus_s / whole-clip duration, D10) and the segment
        # index of the representative box (rep_frame is the sampled-frame
        # index of that segment's keyframe).
        for col, typ in (("share", "REAL"), ("rep_seg", "INTEGER")):
            try:
                cur.execute(f"SELECT {col} FROM video_subjects LIMIT 1")
            except sqlite3.OperationalError:
                cur.execute(f"ALTER TABLE video_subjects ADD COLUMN {col} {typ}")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_video_subjects_photo ON video_subjects(photo_id)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_video_subjects_face ON video_subjects(face_id)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_video_subjects_label ON video_subjects(label)")
        # One row per within-video face identity (its `faces` row is the
        # identity's representative, so /faces tooling applies unchanged).
        cur.execute("""
            CREATE TABLE IF NOT EXISTS video_tracks (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                photo_id        INTEGER NOT NULL
                                REFERENCES photos(id) ON DELETE CASCADE,
                face_id         INTEGER REFERENCES faces(id) ON DELETE SET NULL,
                ident_ix        INTEGER,
                t_start         REAL,
                t_end           REAL,
                n_det           INTEGER,
                presence_s      REAL,
                focus_s         REAL,
                focus_intervals TEXT,
                rep_t           REAL,
                rep_frame       INTEGER,
                mean_salience   REAL,
                presence_intervals TEXT
            )
        """)
        # v36: the dense presence intervals beside focus_intervals (video-scan
        # stores both; the modal timeline and the eval read presence).
        try:
            cur.execute("SELECT presence_intervals FROM video_tracks LIMIT 1")
        except sqlite3.OperationalError:
            cur.execute("ALTER TABLE video_tracks ADD COLUMN presence_intervals TEXT")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_video_tracks_photo ON video_tracks(photo_id)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_video_tracks_face ON video_tracks(face_id)")

        # Collections — named groups of photos (albums)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS collections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE,
                description TEXT,
                cover_photo_id INTEGER REFERENCES photos(id) ON DELETE SET NULL,
                created_at TEXT DEFAULT (datetime('now')),
                updated_at TEXT DEFAULT (datetime('now'))
            )
        """)

        cur.execute("""
            CREATE TABLE IF NOT EXISTS collection_photos (
                collection_id INTEGER NOT NULL REFERENCES collections(id) ON DELETE CASCADE,
                photo_id INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
                added_at TEXT DEFAULT (datetime('now')),
                sort_order INTEGER DEFAULT 0,
                PRIMARY KEY (collection_id, photo_id)
            )
        """)

        # Migration: Google Photos album link on collections (must run after collections table exists)
        try:
            cur.execute("SELECT google_photos_album_id FROM collections LIMIT 1")
        except sqlite3.OperationalError:
            cur.execute("ALTER TABLE collections ADD COLUMN google_photos_album_id TEXT")
            cur.execute("ALTER TABLE collections ADD COLUMN google_photos_album_title TEXT")

        # Worker claims — distributed indexing coordination
        cur.execute("""
            CREATE TABLE IF NOT EXISTS worker_claims (
                batch_id TEXT PRIMARY KEY,
                worker_id TEXT NOT NULL,
                pass_type TEXT NOT NULL,
                photo_ids TEXT NOT NULL,
                claimed_at TEXT DEFAULT (datetime('now')),
                expires_at TEXT NOT NULL
            )
        """)

        # Worker processed — tracks which (photo, pass) combos are done.
        # Needed because some passes (e.g. faces) produce no rows for photos
        # with no results, so we can't use "has rows in X" as a processed check.
        cur.execute("""
            CREATE TABLE IF NOT EXISTS worker_processed (
                photo_id INTEGER NOT NULL,
                pass_type TEXT NOT NULL,
                processed_at TEXT DEFAULT (datetime('now')),
                attempts INTEGER NOT NULL DEFAULT 1,
                PRIMARY KEY (photo_id, pass_type)
            )
        """)
        # Schema v22: add `attempts` column for the retry-counter pattern.
        # Existing rows represent at least one prior attempt, so default 1 is
        # accurate. The claim path filters `attempts >= MAX_PROCESS_ATTEMPTS`
        # (db.py module constant) so historical single-attempt failures get
        # one more shot under the new system before being permanently skipped.
        try:
            cur.execute("SELECT attempts FROM worker_processed LIMIT 1")
        except sqlite3.OperationalError:
            cur.execute("ALTER TABLE worker_processed ADD COLUMN attempts INTEGER NOT NULL DEFAULT 1")

        # Schema v23: categories / visual_tags / keywords / tags_v22_backup.
        # The old 78-word `tags` content is incompatible with the new vocab,
        # so we snapshot it into tags_v22_backup, null `tags`, and re-tag
        # historical `generations` rows as 'category-content-legacy' so the
        # provenance log keeps a clean lineage. See
        # docs/plans/categories-keywords-redesign.md for full rationale.
        # NOTE: the generations relabel runs after the CREATE TABLE IF NOT EXISTS
        # generations block below, so the UPDATE is safe on both fresh and
        # migrating DBs. We use a flag to defer it.
        _needs_generations_relabel = False
        try:
            cur.execute("SELECT categories FROM photos LIMIT 1")
        except sqlite3.OperationalError:
            # All four ADDs + the data moves run inside the connection's
            # implicit transaction that wraps _init_schema; partial failure
            # rolls back cleanly.
            cur.execute("ALTER TABLE photos ADD COLUMN categories TEXT")
            cur.execute("ALTER TABLE photos ADD COLUMN visual_tags TEXT")
            cur.execute("ALTER TABLE photos ADD COLUMN keywords TEXT")
            cur.execute("ALTER TABLE photos ADD COLUMN tags_v22_backup TEXT")
            cur.execute(
                "UPDATE photos SET tags_v22_backup = tags "
                "WHERE tags IS NOT NULL AND tags != ''"
            )
            cur.execute("UPDATE photos SET tags = NULL")
            _needs_generations_relabel = True

        # Index activity audit log — tracks indexing events over time
        cur.execute("""
            CREATE TABLE IF NOT EXISTS index_activity (
                id INTEGER PRIMARY KEY,
                pass_type TEXT NOT NULL,
                action TEXT NOT NULL,
                count INTEGER NOT NULL,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            )
        """)
        cur.execute("CREATE INDEX IF NOT EXISTS idx_index_activity_created ON index_activity(created_at)")

        # Index errors audit log — tracks indexing failures
        cur.execute("""
            CREATE TABLE IF NOT EXISTS index_errors (
                id INTEGER PRIMARY KEY,
                pass_type TEXT NOT NULL,
                filepath TEXT,
                message TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            )
        """)
        cur.execute("CREATE INDEX IF NOT EXISTS idx_index_errors_created ON index_errors(created_at)")

        # Generation provenance log (schema v21) — one row per text artifact
        # produced by a vision model. Lets describe/tags/verify outputs from
        # different models coexist with full history; the photos table still
        # holds the current "promoted" description/tags. text_type is
        # 'describe' | 'tags' | 'verify'; generated_text is the raw string
        # (a JSON array for tags). model_used / model_version are NULL for
        # backfilled rows where the producing model is unknown.
        cur.execute("""
            CREATE TABLE IF NOT EXISTS generations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                photo_id INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
                text_type TEXT NOT NULL,
                generated_text TEXT NOT NULL,
                model_used TEXT,
                model_version TEXT,
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                FOREIGN KEY (photo_id) REFERENCES photos(id)
            )
        """)
        cur.execute("CREATE INDEX IF NOT EXISTS idx_generations_photo ON generations(photo_id)")
        # idx_generations_type (text_type) was DROPPED — 20.8 MB of index, and
        # one extra index write per LLM artifact forever (847k rows so far), to
        # serve nothing on a hot path. Every real consumer filters
        # `photo_id = ? AND text_type = ?`, which the planner satisfies with
        # idx_generations_photo (verified with EXPLAIN QUERY PLAN: "SEARCH g
        # USING INDEX idx_generations_photo"). Only type-ALONE predicates could
        # use it, and those live in one-off backfills (backfill-generations, the
        # v23 'tags' relabel below), which can afford the scan — measured 6.3 s
        # over 847k rows on the desktop, so plan for ~20-30 s on the N100.
        # DROP unconditionally rather than behind a SCHEMA_VERSION gate: it is
        # idempotent, and it keeps v30 free for the photo_scores migration.
        cur.execute("DROP INDEX IF EXISTS idx_generations_type")

        # Schema v23 deferred step: relabel legacy 'tags' generations rows now
        # that the table is guaranteed to exist (CREATE TABLE IF NOT EXISTS above).
        if _needs_generations_relabel:
            cur.execute(
                "UPDATE generations SET text_type = 'category-content-legacy' "
                "WHERE text_type = 'tags'"
            )

        # Indexes for common queries
        cur.execute("CREATE INDEX IF NOT EXISTS idx_worker_claims_expire ON worker_claims(expires_at)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_photos_date ON photos(date_taken)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_photos_folder ON photos(folder)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_photos_place ON photos(place_name)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_photos_location_source ON photos(location_source)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_photos_aesthetic ON photos(aesthetic_score)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_faces_cluster ON faces(cluster_id)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_review_dir ON review_selections(directory)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_review_photo ON review_selections(photo_id)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_collection_photos_photo ON collection_photos(photo_id)")

        # v41: which phrases of the RAW description are which face boxes
        # (docs/plans/description-names.md). Label-free: names are joined at
        # read time, so a relabel never touches this table. '[]' = "looked,
        # nothing bindable" (a result). The sha pins the text the spans index.
        cur.execute("""
            CREATE TABLE IF NOT EXISTS description_subjects (
                photo_id INTEGER PRIMARY KEY REFERENCES photos(id) ON DELETE CASCADE,
                description_sha TEXT NOT NULL,
                slots_json TEXT NOT NULL,
                method TEXT NOT NULL,
                bind_version INTEGER NOT NULL,
                model TEXT,
                model_version TEXT,
                created_at TEXT DEFAULT (datetime('now'))
            )
        """)

        # v42 (docs/plans/description-names.md, Revision 2 C): person
        # attributes the render checks a gendered / age phrase against. NULL =
        # not set; nothing is backfilled. Never sent off the machine.
        try:
            cur.execute("SELECT gender FROM persons LIMIT 1")
        except sqlite3.OperationalError:
            cur.execute("ALTER TABLE persons ADD COLUMN gender TEXT "
                        "CHECK (gender IN ('female', 'male', 'other'))")
            cur.execute("ALTER TABLE persons ADD COLUMN birth_year INTEGER")
            cur.execute("ALTER TABLE persons ADD COLUMN birth_year_approx "
                        "INTEGER NOT NULL DEFAULT 0")

        # v43 (docs/plans/people-context-describe.md): person (body) boxes from
        # the `bodies` worker pass, in the EXIF-oriented frame of faces.bbox_*.
        # keypoints_json: the matched Keypoint R-CNN detection's 17 COCO
        # keypoints [[x, y, logit], ...] or NULL (none matched); facing:
        # person_boxes.facing_of. The face-to-body link is computed, never stored.
        cur.execute("""
            CREATE TABLE IF NOT EXISTS person_boxes (
                id               INTEGER PRIMARY KEY AUTOINCREMENT,
                photo_id         INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
                bbox_top         INTEGER NOT NULL,
                bbox_right       INTEGER NOT NULL,
                bbox_bottom      INTEGER NOT NULL,
                bbox_left        INTEGER NOT NULL,
                score            REAL    NOT NULL,
                detector_version INTEGER NOT NULL,
                keypoints_json   TEXT,
                facing           TEXT
            )
        """)
        cur.execute("CREATE INDEX IF NOT EXISTS idx_person_boxes_photo "
                    "ON person_boxes(photo_id)")

        # v34: search indexes (docs/plans/search-indexes.md).
        self._create_search_indexes(cur)

        # sqlite-vec virtual tables for vector search
        if HAS_SQLITE_VEC:
            cur.execute(f"""
                CREATE VIRTUAL TABLE IF NOT EXISTS clip_embeddings
                USING vec0(
                    photo_id INTEGER PRIMARY KEY,
                    embedding float[{CLIP_DIMENSIONS}]
                )
            """)

            cur.execute(f"""
                CREATE VIRTUAL TABLE IF NOT EXISTS face_encodings
                USING vec0(
                    face_id INTEGER PRIMARY KEY,
                    encoding float[{FACE_DIMENSIONS}]
                )
            """)

            cur.execute(f"""
                CREATE VIRTUAL TABLE IF NOT EXISTS face_ref_encodings
                USING vec0(
                    ref_id INTEGER PRIMARY KEY,
                    encoding float[{FACE_DIMENSIONS}]
                )
            """)

        # Per-photo audit log (schema v40, docs/notes/audit.md). Append-only, no
        # FK to photos/collections on purpose: the history of a deleted
        # collection or photo is exactly what someone will ask about later.
        # Written only through photosearch/audit.py inside the writer's own
        # transaction. Starts empty at deploy; nothing is backfilled.
        cur.execute("""
            CREATE TABLE IF NOT EXISTS photo_audit (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                ts              TEXT NOT NULL DEFAULT (datetime('now')),
                photo_id        INTEGER NOT NULL,
                action          TEXT NOT NULL,
                field           TEXT,
                old_value       TEXT,
                new_value       TEXT,
                collection_id   INTEGER,
                collection_name TEXT,
                face_id         INTEGER,
                detail          TEXT,
                source          TEXT,
                intent          TEXT
            )
        """)
        # Deleting a photo cascades its collection_photos rows away without
        # going through remove_photos_from_collection, and six CLI commands plus
        # the dedup sweep DELETE photos directly. A trigger is the one place all
        # of them pass, so a photo that vanished from a collection is explained
        # even when the delete was a raw statement. It cannot see the audit
        # context (who/why), so those rows say source='db-trigger'.
        cur.execute("""
            CREATE TRIGGER IF NOT EXISTS trg_photo_audit_delete
            BEFORE DELETE ON photos
            BEGIN
                INSERT INTO photo_audit (photo_id, action, field, collection_id,
                                         collection_name, detail, source)
                SELECT OLD.id, 'collection_removed', 'photo_deleted', cp.collection_id,
                       c.name, 'photo row deleted', 'db-trigger'
                FROM collection_photos cp JOIN collections c ON c.id = cp.collection_id
                WHERE cp.photo_id = OLD.id;
                INSERT INTO photo_audit (photo_id, action, field, old_value, detail, source)
                VALUES (OLD.id, 'photo_deleted', 'filepath', OLD.filepath,
                        'photo row deleted', 'db-trigger');
            END
        """)
        cur.execute("CREATE INDEX IF NOT EXISTS idx_photo_audit_photo "
                    "ON photo_audit(photo_id, id)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_photo_audit_collection "
                    "ON photo_audit(collection_id, id) WHERE collection_id IS NOT NULL")

        # Set schema version
        cur.execute(
            "INSERT OR REPLACE INTO schema_info (key, value) VALUES (?, ?)",
            ("version", str(SCHEMA_VERSION)),
        )

        self.conn.commit()  # Schema init always commits immediately

    def _create_search_indexes(self, cur) -> None:
        """Schema v34 search indexes (docs/plans/search-indexes.md).

        On the NAS the cost is bytes read from a spinning disk with a cold
        cache, and every un-indexed filter was a ~545 MB scan of `photos`.

        Each build commits on its own, so the write lock is held for one
        index at a time and fleet submits can land in between, and the
        table is read once up front by a plain SELECT (a WAL reader blocks
        no writer) so the cold read happens outside the lock.

        Expression and partial indexes match TEXTUALLY: the queries that use
        them (search.py, tools.py, db.py claim predicates) must keep exactly
        these expressions. tests/test_search_indexes.py pins every plan.
        """
        existing = {r[0] for r in cur.execute(
            "SELECT name FROM sqlite_master WHERE type = 'index'")}
        todo = [(name, target) for name, target in _SEARCH_INDEXES
                if name not in existing]
        if any(target.startswith("photos(") for _, target in todo):
            # Warm the page cache: one sequential read of the table, no lock.
            cur.execute("SELECT count(*), sum(length(filepath)) FROM photos").fetchone()
        for name, target in todo:
            self.conn.commit()
            try:
                cur.execute(f"CREATE INDEX IF NOT EXISTS {name} ON {target}")
            except sqlite3.OperationalError as e:
                # Only a hand-built minimal table (tests) lacks a column;
                # every real DB has them all by this point in the migration.
                if "no such column" not in str(e):
                    raise
                logger.warning("skipping index %s: %s", name, e)
            self.conn.commit()
        for name in _SUPERSEDED_INDEXES:
            if name in existing:
                cur.execute(f"DROP INDEX IF EXISTS {name}")
        self.conn.commit()

    # ------------------------------------------------------------------
    # Photo CRUD
    # ------------------------------------------------------------------

    def add_photo(self, **kwargs) -> int:
        """Insert a photo record. Returns the photo id."""
        # Stamp provenance on rows whose caller provided GPS but didn't set
        # location_source. The v16->v17 migration backfills existing rows, but
        # only runs on the ALTER TABLE path — fresh DBs and every post-migration
        # insert would otherwise leave this NULL, breaking the precision of M19
        # rollback SQL (`WHERE location_source='inferred'`) and status filters.
        if (
            kwargs.get("gps_lat") is not None
            and kwargs.get("gps_lon") is not None
            and "location_source" not in kwargs
        ):
            kwargs["location_source"] = "exif"
        # Derive the indexed folder column from filepath so the /review and
        # /geotag folder pickers can GROUP BY it (schema v25, M27). Callers
        # may override by passing folder= explicitly.
        if "folder" not in kwargs and kwargs.get("filepath"):
            kwargs["folder"] = _folder_of(kwargs["filepath"], kwargs.get("filename"))
        columns = ", ".join(kwargs.keys())
        placeholders = ", ".join(["?"] * len(kwargs))
        cur = self.conn.execute(
            f"INSERT OR IGNORE INTO photos ({columns}) VALUES ({placeholders})",
            list(kwargs.values()),
        )
        if cur.rowcount > 0:
            audit.record(self.conn, cur.lastrowid, audit.PHOTO_ADDED,
                         field="filepath", new=kwargs.get("filepath"))
        self._maybe_commit()
        # rowcount, not lastrowid: an IGNORED insert leaves lastrowid at the
        # connection's PREVIOUS insert (non-zero once anything was inserted),
        # which returned another row's id for an existing filepath.
        if cur.rowcount == 0:
            # Photo already existed — fetch its id
            row = self.conn.execute(
                "SELECT id FROM photos WHERE filepath = ?", (kwargs["filepath"],)
            ).fetchone()
            return row["id"]
        return cur.lastrowid

    def get_photo(self, photo_id: int) -> Optional[dict]:
        """Fetch a photo by id."""
        row = self.conn.execute("SELECT * FROM photos WHERE id = ?", (photo_id,)).fetchone()
        return dict(row) if row else None

    def get_photo_by_path(self, filepath: str) -> Optional[dict]:
        """Fetch a photo by filepath."""
        row = self.conn.execute(
            "SELECT * FROM photos WHERE filepath = ?", (filepath,)
        ).fetchone()
        return dict(row) if row else None

    def update_photo(self, photo_id: int, **kwargs):
        """Update fields on a photo record.

        A ``filepath`` change also re-derives ``folder`` (unless the caller
        passes one), mirroring ``add_photo`` — see ``set_photo_filepath``.
        Changes to ``audit.AUDITED_PHOTO_COLUMNS`` are logged to ``photo_audit``.
        """
        if "filepath" in kwargs and "folder" not in kwargs:
            kwargs["folder"] = folder_for_path(kwargs["filepath"])
        watched = [c for c in audit.AUDITED_PHOTO_COLUMNS if c in kwargs]
        old = None
        if watched and audit.enabled():
            old = self.conn.execute(
                f"SELECT {', '.join(watched)} FROM photos WHERE id = ?",
                (photo_id,)).fetchone()
        set_clause = ", ".join(f"{k} = ?" for k in kwargs.keys())
        self.conn.execute(
            f"UPDATE photos SET {set_clause} WHERE id = ?",
            list(kwargs.values()) + [photo_id],
        )
        if old is not None:
            audit.record_many(self.conn, [
                dict(photo_id=photo_id,
                     action=(audit.FILEPATH_CHANGED if c == "filepath"
                             else audit.FIELD_CHANGED),
                     field=c, old=old[c], new=kwargs[c])
                for c in watched if old[c] != kwargs[c]])
        self._maybe_commit()

    def invalidate_description_dependents(self, photo_id: int, *,
                                          include_verify: bool = True) -> None:
        """A photo's description just changed: re-queue what was derived from it.

        category-content and keywords are extracted FROM the description, and
        verify checks it. Writing a new description and leaving them alone
        leaves categories/keywords describing text that is gone — measured
        2026-10-04: 13,637 photos whose categories predate a verify rewrite,
        i.e. were extracted from a description verify had judged hallucinated.
        NULLing the columns and dropping their ledger rows is what clear-pass
        does; the claim predicates then offer the photo again.

        ``include_verify=False`` is for verify's OWN rewrite — the result being
        written is the verification of this description.
        """
        cols = ["categories = NULL", "keywords = NULL"]
        passes = ["category-content", "keywords", "people-bind"]
        # The spans index into the old text — ALWAYS dropped, even for verify's
        # own rewrite (include_verify=False): that rewrite changes the text.
        try:
            dropped = self.conn.execute(
                "DELETE FROM description_subjects WHERE photo_id = ?", (photo_id,)).rowcount
            if dropped:
                from . import description_audit
                description_audit.record(self.conn, photo_id, description_audit.UNBOUND,
                                         {"reason": "description changed"})
        except sqlite3.OperationalError:
            pass  # a DB that predates v41 (read-only replica copy)
        if include_verify:
            cols += ["verified_at = NULL", "verification_status = NULL",
                     "hallucination_flags = NULL"]
            passes.append("verify")
        self.conn.execute(
            f"UPDATE photos SET {', '.join(cols)} WHERE id = ?", (photo_id,))
        self.conn.execute(
            f"DELETE FROM worker_processed WHERE photo_id = ? AND pass_type IN "
            f"({','.join('?' * len(passes))})", [photo_id, *passes])
        self._maybe_commit()

    def photo_count(self) -> int:
        """Return total number of indexed photos."""
        row = self.conn.execute("SELECT COUNT(*) as cnt FROM photos").fetchone()
        return row["cnt"]

    # ------------------------------------------------------------------
    # CLIP embeddings
    # ------------------------------------------------------------------

    def add_clip_embedding(self, photo_id: int, embedding: list[float]):
        """Store a CLIP embedding for a photo."""
        if not HAS_SQLITE_VEC:
            return
        # sqlite-vec vec0 doesn't honor `INSERT OR REPLACE` — the PK conflict
        # fires first and raises UNIQUE. Explicit DELETE+INSERT keeps the write
        # idempotent across worker claim-TTL races (late submit after another
        # worker already inserted).
        self.conn.execute("DELETE FROM clip_embeddings WHERE photo_id = ?", (photo_id,))
        self.conn.execute(
            "INSERT INTO clip_embeddings (photo_id, embedding) VALUES (?, ?)",
            (photo_id, _serialize_float_list(embedding)),
        )
        self._maybe_commit()

    def search_clip(self, query_embedding: list[float], limit: int = 10) -> list[dict]:
        """Find photos most similar to a query embedding. Returns list of {photo_id, distance}."""
        if not HAS_SQLITE_VEC:
            return []
        # sqlite-vec's vec0 KNN hard-caps k at 4096; a larger LIMIT raises
        # "k value in knn query too large". Callers that combine CLIP with
        # another filter pass a very large prefetch limit (so the intersection
        # doesn't collapse) — clamp it here since one KNN can't return more
        # than 4096 rows regardless. Without this, any person+free-text search
        # (web or MCP) 500s.
        limit = min(limit, 4096)
        blob = _serialize_float_list(query_embedding)
        try:
            rows = self.conn.execute(
                """
                SELECT photo_id, distance
                FROM clip_embeddings
                WHERE embedding MATCH ?
                ORDER BY distance
                LIMIT ?
                """,
                (blob, limit),
            ).fetchall()
        except sqlite3.OperationalError:
            # Older sqlite-vec versions require 'k = ?' instead of LIMIT
            rows = self.conn.execute(
                """
                SELECT photo_id, distance
                FROM clip_embeddings
                WHERE embedding MATCH ?
                AND k = ?
                ORDER BY distance
                """,
                (blob, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def similar_by_photo(self, photo_id: int, limit: int = 100,
                         media: str = "any") -> list[dict]:
        """CLIP nearest-neighbors of an existing photo, by its own embedding.
        Returns [{photo_id, distance}] sorted nearest-first (the query photo
        itself is included at distance ~0). Empty if the photo has no embedding.

        ``media``: 'any' (default), 'still' or 'video'. Videos have a CLIP
        embedding too (video-scan's keyframe mean), so a caller that needs an
        IMAGE (book print alternatives) must ask for 'still'. The KNN is
        over-fetched and filtered, so fewer than ``limit`` may come back."""
        if not HAS_SQLITE_VEC:
            return []
        row = self.conn.execute(
            "SELECT embedding FROM clip_embeddings WHERE photo_id = ?",
            (photo_id,)).fetchone()
        if not row:
            return []
        blob = row["embedding"]
        limit = min(limit, 4096)
        try:
            rows = self.conn.execute(
                "SELECT photo_id, distance FROM clip_embeddings "
                "WHERE embedding MATCH ? ORDER BY distance LIMIT ?",
                (blob, limit)).fetchall()
        except sqlite3.OperationalError:
            rows = self.conn.execute(
                "SELECT photo_id, distance FROM clip_embeddings "
                "WHERE embedding MATCH ? AND k = ? ORDER BY distance",
                (blob, limit)).fetchall()
        out = [dict(r) for r in rows]
        if media in ("still", "video") and out:
            frag = STILL_SQL if media == "still" else VIDEO_SQL
            ids = [r["photo_id"] for r in out]
            keep = set()
            for i in range(0, len(ids), 900):
                chunk = ids[i:i + 900]
                keep.update(x[0] for x in self.conn.execute(
                    f"SELECT id FROM photos WHERE id IN ({','.join('?' * len(chunk))}) "
                    f"AND {frag}", chunk))
            out = [r for r in out if r["photo_id"] in keep]
        elif media != "any":
            raise ValueError(f"media must be any|still|video, not {media!r}")
        return out

    # ------------------------------------------------------------------
    # Vec0 orphan cleanup
    # ------------------------------------------------------------------

    def cleanup_vec_orphans(self, dry_run: bool = False) -> dict:
        """Remove rows in vec0 virtual tables whose parent row no longer exists.

        SQLite virtual tables can't participate in foreign-key constraints, so
        ON DELETE CASCADE on photos/faces doesn't reach clip_embeddings or
        face_encodings. Over time these accumulate stale rows whenever photos
        or faces are deleted. AUTOINCREMENT on photos.id / faces.id guarantees
        the orphan IDs can never be reissued, so deletion is safe.

        Returns {'clip_orphans', 'face_orphans', 'clip_deleted', 'face_deleted'}.
        """
        if not HAS_SQLITE_VEC:
            return {"clip_orphans": 0, "face_orphans": 0, "clip_deleted": 0, "face_deleted": 0}

        clip_orphans = self.conn.execute(
            "SELECT COUNT(*) FROM clip_embeddings WHERE photo_id NOT IN (SELECT id FROM photos)"
        ).fetchone()[0]
        face_orphans = self.conn.execute(
            "SELECT COUNT(*) FROM face_encodings WHERE face_id NOT IN (SELECT id FROM faces)"
        ).fetchone()[0]

        clip_deleted = face_deleted = 0
        if not dry_run and (clip_orphans or face_orphans):
            if clip_orphans:
                self.conn.execute(
                    "DELETE FROM clip_embeddings WHERE photo_id NOT IN (SELECT id FROM photos)"
                )
                clip_deleted = clip_orphans
            if face_orphans:
                self.conn.execute(
                    "DELETE FROM face_encodings WHERE face_id NOT IN (SELECT id FROM faces)"
                )
                face_deleted = face_orphans
            self.conn.commit()

        return {
            "clip_orphans": clip_orphans,
            "face_orphans": face_orphans,
            "clip_deleted": clip_deleted,
            "face_deleted": face_deleted,
        }

    # ------------------------------------------------------------------
    # Face encodings
    # ------------------------------------------------------------------

    def add_face(self, photo_id: int, bbox: tuple, encoding: list[float],
                 person_id: Optional[int] = None, cluster_id: Optional[int] = None,
                 det_score: Optional[float] = None) -> int:
        """Store a detected face with its encoding."""
        cur = self.conn.execute(
            """INSERT INTO faces (photo_id, person_id, bbox_top, bbox_right, bbox_bottom, bbox_left, cluster_id, det_score)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (photo_id, person_id, bbox[0], bbox[1], bbox[2], bbox[3], cluster_id, det_score),
        )
        face_id = cur.lastrowid

        if HAS_SQLITE_VEC and encoding:
            self.conn.execute(
                "INSERT INTO face_encodings (face_id, encoding) VALUES (?, ?)",
                (face_id, _serialize_float_list(encoding)),
            )
        self._maybe_commit()
        return face_id

    def delete_face(self, face_id: int) -> bool:
        """Delete a single face row and its vec0 encoding. Returns True if a
        face row was removed. The face_encodings virtual table can't cascade
        (FKs don't reach vec0), so delete it explicitly — same reason
        cleanup-orphans exists."""
        cur = self.conn.execute("DELETE FROM faces WHERE id = ?", (face_id,))
        self.conn.execute("DELETE FROM face_encodings WHERE face_id = ?", (face_id,))
        self._maybe_commit()
        return cur.rowcount > 0

    def search_faces(self, query_encoding: list[float], limit: int = 10) -> list[dict]:
        """Find faces most similar to a query encoding."""
        if not HAS_SQLITE_VEC:
            return []
        blob = _serialize_float_list(query_encoding)
        try:
            rows = self.conn.execute(
                """
                SELECT face_id, distance
                FROM face_encodings
                WHERE encoding MATCH ?
                ORDER BY distance
                LIMIT ?
                """,
                (blob, limit),
            ).fetchall()
        except sqlite3.OperationalError:
            # Older sqlite-vec versions require 'k = ?' instead of LIMIT
            rows = self.conn.execute(
                """
                SELECT face_id, distance
                FROM face_encodings
                WHERE encoding MATCH ?
                AND k = ?
                ORDER BY distance
                """,
                (blob, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_face_encoding(self, face_id: int) -> list[float] | None:
        """Retrieve the raw encoding vector for a face."""
        if not HAS_SQLITE_VEC:
            return None
        row = self.conn.execute(
            "SELECT encoding FROM face_encodings WHERE face_id = ?", (face_id,)
        ).fetchone()
        if row is None:
            return None
        return _deserialize_float_list(row["encoding"], FACE_DIMENSIONS)

    def get_face_encodings_bulk(self, face_ids: list[int]) -> dict[int, list[float]]:
        """Retrieve encodings for multiple faces at once. Returns {face_id: encoding}.

        Batches queries in chunks of 500 to stay within SQLite parameter limits
        and work well with sqlite-vec virtual tables.
        """
        if not HAS_SQLITE_VEC or not face_ids:
            return {}
        result = {}
        batch_size = 500
        for i in range(0, len(face_ids), batch_size):
            batch = face_ids[i : i + batch_size]
            placeholders = ",".join("?" * len(batch))
            rows = self.conn.execute(
                f"SELECT face_id, encoding FROM face_encodings WHERE face_id IN ({placeholders})",
                batch,
            ).fetchall()
            for r in rows:
                result[r["face_id"]] = _deserialize_float_list(r["encoding"], FACE_DIMENSIONS)
        return result

    def get_face_encodings_cached(self, face_ids: list[int]) -> dict[int, "np.ndarray"]:
        """Like get_face_encodings_bulk, but float32 arrays served from a
        process-wide cache. See _FaceEncodingCache."""
        return _FACE_ENCODING_CACHE.get(self, face_ids)

    # ------------------------------------------------------------------
    # Persons
    # ------------------------------------------------------------------

    def delete_empty_person(self, person_id: int) -> dict:
        """Delete a person that NO face is labelled as — the stray names left by
        pressing Enter too soon ('Asa', 'cars'). Refuses (ValueError) while any
        face still carries the name: that is a real label, and dropping it would
        leave those faces pointing at nothing.

        Takes the reference faces and match exclusions with it (both cascade),
        and the person's rows in the on-demand face_dedupe_undo snapshot, so a
        later restore can never re-attach a deleted name. Commits."""
        row = self.conn.execute("SELECT id, name FROM persons WHERE id = ?",
                                (person_id,)).fetchone()
        if row is None:
            raise KeyError(person_id)
        n = self.conn.execute("SELECT COUNT(*) FROM faces WHERE person_id = ?",
                              (person_id,)).fetchone()[0]
        if n:
            raise ValueError(f"{n} face(s) are still labelled {row['name']!r}; "
                             "reassign or clear them first")
        refs = self.conn.execute("SELECT COUNT(*) FROM face_references WHERE person_id = ?",
                                 (person_id,)).fetchone()[0]
        has_undo = self.conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='face_dedupe_undo'"
        ).fetchone()
        if has_undo:
            self.conn.execute("DELETE FROM face_dedupe_undo WHERE person_id = ?", (person_id,))
        self.conn.execute("DELETE FROM face_references WHERE person_id = ?", (person_id,))
        self.conn.execute("DELETE FROM persons WHERE id = ?", (person_id,))
        self.conn.commit()
        return {"id": person_id, "name": row["name"], "references_removed": refs}

    def get_person_attributes(self, person_ids) -> dict:
        """``{person_id: {id, name, gender, birth_year, birth_year_approx}}``
        for the ids that exist."""
        ids = [int(i) for i in person_ids]
        out: dict = {}
        for i in range(0, len(ids), 500):
            batch = ids[i:i + 500]
            ph = ",".join("?" * len(batch))
            for r in self.conn.execute(
                    f"SELECT id, name, gender, birth_year, birth_year_approx "
                    f"FROM persons WHERE id IN ({ph})", batch):
                out[r["id"]] = {"id": r["id"], "name": r["name"], "gender": r["gender"],
                                "birth_year": r["birth_year"],
                                "birth_year_approx": bool(r["birth_year_approx"])}
        return out

    def set_person_attributes(self, person_ids, fields: dict) -> dict:
        """Apply a partial attribute update (``validate_person_attributes``:
        absent = unchanged, ``None`` = clear) to the persons that exist. Unknown
        ids are skipped and returned. Returns ``{updated, unknown, persons}``,
        ``persons`` holding the new values of the updated rows."""
        changes = validate_person_attributes(fields)
        ids = sorted({int(i) for i in person_ids})
        existing = self.get_person_attributes(ids)
        unknown = [i for i in ids if i not in existing]
        known = [i for i in ids if i in existing]
        if changes and known:
            cols = ", ".join(f"{k} = ?" for k in changes)
            vals = list(changes.values())
            for i in range(0, len(known), 500):
                batch = known[i:i + 500]
                ph = ",".join("?" * len(batch))
                self.conn.execute(f"UPDATE persons SET {cols} WHERE id IN ({ph})",
                                  [*vals, *batch])
            self._maybe_commit()
        after = self.get_person_attributes(known)
        return {"updated": len(known), "unknown": unknown,
                "persons": [after[i] for i in known]}

    def add_person(self, name: str) -> int:
        """Create a named person, or return the existing id if the name exists (case-insensitive)."""
        existing = self.get_person_by_name(name)
        if existing:
            return existing["id"]
        cur = self.conn.execute("INSERT INTO persons (name) VALUES (?)", (name,))
        self._maybe_commit()
        return cur.lastrowid

    def get_person_by_name(self, name: str) -> Optional[dict]:
        """Look up a person by name (case-insensitive)."""
        row = self.conn.execute(
            "SELECT * FROM persons WHERE LOWER(name) = LOWER(?)", (name,)
        ).fetchone()
        return dict(row) if row else None

    def assign_face_to_person(self, face_id: int, person_id: int, match_source: str | None = None):
        """Link a face to a named person.

        match_source: 'strict', 'temporal', or 'manual'.  Stored for filtering.

        A NON-automatic source (manual, merge_review, an explicit None from an
        API write) is a human overruling the duplicate resolver, so it also
        clears any face/person exclusion for this pairing. This is the shared
        primitive every manual-assign path goes through — /api/faces/{id}/assign,
        bulk-assign, correct-face and the manual-assignment import — so the
        clear lives here rather than being re-implemented at each call site.
        """
        self.set_face_labels([face_id], person_id, match_source)

    def set_face_labels(self, face_ids, person_id: Optional[int],
                        match_source: Optional[str]) -> int:
        """Write (person_id, match_source) on many faces — THE face-label write.

        Logs each change to ``photo_audit`` (assigned / cleared when
        ``match_source='rejected'`` / unmatched otherwise) in the same
        transaction, and does what ``assign_face_to_person`` documents about
        exclusions. Commits like any other writer (deferred in batch mode).
        Returns the number of faces that existed.
        """
        face_ids = [int(f) for f in face_ids]
        updated = 0
        for i in range(0, len(face_ids), 500):
            batch = face_ids[i:i + 500]
            ph = ",".join("?" * len(batch))
            old = self.conn.execute(
                f"SELECT id, photo_id, person_id, match_source FROM faces "
                f"WHERE id IN ({ph})", batch).fetchall()
            events = audit.face_label_events(self.conn, old, person_id, match_source)
            self.conn.execute(
                f"UPDATE faces SET person_id = ?, match_source = ? WHERE id IN ({ph})",
                [person_id, match_source, *batch])
            if person_id is not None and match_source not in AUTO_MATCH_SOURCES:
                for fid in batch:
                    clear_face_person_exclusion(self.conn, fid, person_id)
            audit.record_many(self.conn, events)
            updated += len(old)
        self._maybe_commit()
        return updated

    # ------------------------------------------------------------------
    # Color search
    # ------------------------------------------------------------------

    def search_by_color(self, color_hex: str, tolerance: int = 60, limit: int = 10) -> list[dict]:
        """Find photos whose dominant colors are near the given hex color.

        Colors are stored as a JSON list of hex strings in photos.dominant_colors.
        This does an in-Python distance check — fast enough for <10k photos.
        """
        target_rgb = _hex_to_rgb(color_hex)
        results = []
        rows = self.conn.execute(
            "SELECT id, filepath, filename, dominant_colors FROM photos WHERE dominant_colors IS NOT NULL"
        ).fetchall()
        for row in rows:
            colors = json.loads(row["dominant_colors"])
            min_dist = min(_color_distance(target_rgb, _hex_to_rgb(c)) for c in colors)
            if min_dist <= tolerance:
                results.append({"photo_id": row["id"], "filepath": row["filepath"],
                                "filename": row["filename"], "distance": min_dist})
        results.sort(key=lambda x: x["distance"])
        return results[:limit]

    # ------------------------------------------------------------------
    # Full-text search on descriptions and places
    # ------------------------------------------------------------------

    def search_text(self, query: str, limit: int = 10) -> list[dict]:
        """Simple LIKE search across description and place_name."""
        pattern = f"%{query}%"
        rows = self.conn.execute(
            """SELECT id, filepath, filename, description, place_name
               FROM photos
               WHERE description LIKE ? OR place_name LIKE ?
               ORDER BY date_taken
               LIMIT ?""",
            (pattern, pattern, limit),
        ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Collections
    # ------------------------------------------------------------------

    def create_collection(self, name: str, description: str = None) -> int:
        """Create a new collection. Returns the collection id."""
        cur = self.conn.execute(
            "INSERT INTO collections (name, description) VALUES (?, ?)",
            (name, description),
        )
        self.conn.commit()
        return cur.lastrowid

    def ensure_collection(self, collection_id: int, name: str,
                          description: str = None) -> int:
        """Idempotently ensure a collection with the EXACT given id+name exists.

        Used by the M26b replica mirror so a collection created on the NAS lands
        locally under the same id the NAS assigned (and therefore survives the
        nightly sync as a no-op). No-op when a row with that id is already
        present. Returns the collection id."""
        existing = self.conn.execute(
            "SELECT id FROM collections WHERE id = ?", (collection_id,)).fetchone()
        if existing:
            return collection_id
        self.conn.execute(
            "INSERT INTO collections (id, name, description) VALUES (?, ?, ?)",
            (collection_id, name, description))
        self.conn.commit()
        return collection_id

    def get_collection(self, collection_id: int) -> dict | None:
        """Get a single collection by id."""
        row = self.conn.execute(
            "SELECT * FROM collections WHERE id = ?", (collection_id,)
        ).fetchone()
        return dict(row) if row else None

    def get_collection_by_name(self, name: str) -> dict | None:
        """Get a collection by name."""
        row = self.conn.execute(
            "SELECT * FROM collections WHERE name = ?", (name,)
        ).fetchone()
        return dict(row) if row else None

    def list_collections(self) -> list[dict]:
        """List all collections with photo counts."""
        rows = self.conn.execute("""
            SELECT c.*,
                   COUNT(cp.photo_id) AS photo_count,
                   COALESCE(c.cover_photo_id, (
                       SELECT cp2.photo_id FROM collection_photos cp2
                       WHERE cp2.collection_id = c.id
                       ORDER BY cp2.sort_order, cp2.added_at
                       LIMIT 1
                   )) AS effective_cover_photo_id
            FROM collections c
            LEFT JOIN collection_photos cp ON cp.collection_id = c.id
            GROUP BY c.id
            ORDER BY c.updated_at DESC
        """).fetchall()
        return [dict(r) for r in rows]

    def rename_collection(self, collection_id: int, name: str) -> None:
        """Rename a collection."""
        self.conn.execute(
            "UPDATE collections SET name = ?, updated_at = datetime('now') WHERE id = ?",
            (name, collection_id),
        )
        self.conn.commit()

    def update_collection_description(self, collection_id: int, description: str) -> None:
        """Update a collection's description."""
        self.conn.execute(
            "UPDATE collections SET description = ?, updated_at = datetime('now') WHERE id = ?",
            (description, collection_id),
        )
        self.conn.commit()

    def set_collection_google_album(self, collection_id: int, album_id: str, album_title: str) -> None:
        """Store the linked Google Photos album ID and title on a collection."""
        self.conn.execute(
            "UPDATE collections SET google_photos_album_id = ?, google_photos_album_title = ?, updated_at = datetime('now') WHERE id = ?",
            (album_id, album_title, collection_id),
        )
        self.conn.commit()

    def get_uploaded_filepaths(self, album_id: str) -> set:
        """Return the set of filepaths already uploaded to the given album."""
        rows = self.conn.execute(
            "SELECT filepath FROM google_photos_uploads WHERE album_id = ?", (album_id,)
        ).fetchall()
        return {row[0] for row in rows}

    def record_upload(self, album_id: str, photo_id: int, filepath: str, media_item_id: str) -> None:
        """Record a successful upload in the ledger."""
        self.conn.execute(
            """INSERT OR REPLACE INTO google_photos_uploads
               (album_id, photo_id, filepath, media_item_id, uploaded_at)
               VALUES (?, ?, ?, ?, datetime('now'))""",
            (album_id, photo_id, filepath, media_item_id),
        )
        self.conn.commit()

    def clear_upload_ledger(self, album_id: str) -> int:
        """Delete all ledger entries for an album (forces full re-upload). Returns count deleted."""
        cur = self.conn.execute(
            "DELETE FROM google_photos_uploads WHERE album_id = ?", (album_id,)
        )
        self.conn.commit()
        return cur.rowcount

    def set_collection_cover(self, collection_id: int, photo_id: int) -> None:
        """Set the cover photo for a collection."""
        self.conn.execute(
            "UPDATE collections SET cover_photo_id = ?, updated_at = datetime('now') WHERE id = ?",
            (photo_id, collection_id),
        )
        self.conn.commit()

    def delete_collection(self, collection_id: int) -> None:
        """Delete a collection (cascade removes collection_photos rows).

        Every member is logged as removed (``field='collection_deleted'``) so
        "what was in it" outlives the collection."""
        coll = self.get_collection(collection_id)
        if coll is not None and audit.enabled():
            members = self.get_collection_photo_ids(collection_id)
            audit.record_many(self.conn, [
                dict(photo_id=pid, action=audit.COLLECTION_REMOVED,
                     field="collection_deleted", collection_id=collection_id,
                     collection_name=coll["name"]) for pid in members])
        self.conn.execute("DELETE FROM collections WHERE id = ?", (collection_id,))
        self.conn.commit()

    def add_photos_to_collection(self, collection_id: int, photo_ids: list[int]) -> int:
        """Add photos to a collection. Returns count of newly added photos."""
        added = 0
        added_ids: list[int] = []
        # Get current max sort_order
        row = self.conn.execute(
            "SELECT COALESCE(MAX(sort_order), -1) FROM collection_photos WHERE collection_id = ?",
            (collection_id,),
        ).fetchone()
        next_order = row[0] + 1

        for pid in photo_ids:
            try:
                self.conn.execute(
                    "INSERT INTO collection_photos (collection_id, photo_id, sort_order) VALUES (?, ?, ?)",
                    (collection_id, pid, next_order),
                )
                added += 1
                added_ids.append(pid)
                next_order += 1
            except Exception:
                # Already in collection (PRIMARY KEY conflict) — skip
                pass
        self.conn.execute(
            "UPDATE collections SET updated_at = datetime('now') WHERE id = ?",
            (collection_id,),
        )
        if added_ids and audit.enabled():
            coll = self.get_collection(collection_id)
            audit.record_many(self.conn, [
                dict(photo_id=pid, action=audit.COLLECTION_ADDED,
                     collection_id=collection_id,
                     collection_name=coll["name"] if coll else None)
                for pid in added_ids])
        self.conn.commit()
        return added

    def remove_photos_from_collection(self, collection_id: int, photo_ids: list[int]) -> int:
        """Remove photos from a collection. Returns count removed."""
        placeholders = ",".join("?" * len(photo_ids))
        # Which of them are actually members: only those get a log row.
        members = set(self.get_collection_photo_ids(collection_id)) if audit.enabled() else set()
        gone = [p for p in dict.fromkeys(photo_ids) if p in members]
        cur = self.conn.execute(
            f"DELETE FROM collection_photos WHERE collection_id = ? AND photo_id IN ({placeholders})",
            [collection_id] + photo_ids,
        )
        self.conn.execute(
            "UPDATE collections SET updated_at = datetime('now') WHERE id = ?",
            (collection_id,),
        )
        if gone:
            coll = self.get_collection(collection_id)
            audit.record_many(self.conn, [
                dict(photo_id=pid, action=audit.COLLECTION_REMOVED,
                     collection_id=collection_id,
                     collection_name=coll["name"] if coll else None)
                for pid in gone])
        self.conn.commit()
        return cur.rowcount

    def get_collection_photos(self, collection_id: int) -> list[dict]:
        """Get all photos in a collection with full photo metadata."""
        rows = self.conn.execute("""
            SELECT p.*, cp.sort_order, cp.added_at AS added_to_collection
            FROM collection_photos cp
            JOIN photos p ON p.id = cp.photo_id
            WHERE cp.collection_id = ?
            ORDER BY cp.sort_order, cp.added_at
        """, (collection_id,)).fetchall()
        return [dict(r) for r in rows]

    def get_collection_photo_ids(self, collection_id: int) -> list[int]:
        """Get just the photo IDs in a collection (lightweight)."""
        rows = self.conn.execute(
            "SELECT photo_id FROM collection_photos WHERE collection_id = ? ORDER BY sort_order",
            (collection_id,),
        ).fetchall()
        return [row[0] for row in rows]

    def get_directory_photo_ids(self, directory: str) -> list[int]:
        """Get photo IDs whose filepath starts with the given directory prefix.

        Accepts either an absolute path under photo_root (e.g. '/photos/2026')
        or a path already relative to photo_root ('2026'). Paths in the DB are
        stored relative to photo_root, so absolute inputs get re-rooted first.
        Ensures a trailing '/' so '2026' doesn't match '2026-extra'.

        This is on the worker fleet's PER-CLAIM path (`worker -d`), so it ranges
        over the indexed `folder` column instead of `filepath LIKE 'dir/%'`,
        which SQLite cannot index — that was a full scan of `photos` on the N100
        for every batch claimed. A miss retries the LIKE, which is ASCII
        case-insensitive where the range is not.
        """
        sql, params = self._directory_scope_sql(directory)
        rows = self.conn.execute(sql, params).fetchall()
        if not rows:
            rows = self.conn.execute(
                "SELECT id FROM photos WHERE filepath LIKE ?",
                (params[0] + "/%",),
            ).fetchall()
        return [row[0] for row in rows]

    def normalize_directory(self, directory: str) -> str:
        """Normalize a directory to the form stored in `photos.folder`.

        Strips whitespace, drops a leading './', re-roots an absolute path
        under `photo_root` (when one is set), and strips leading/trailing
        '/'. Shared by `_directory_scope_sql` (worker-fleet directory
        scoping) and `ingest_batches.register_batch` (M "ingest batch"
        identity), so both agree on what "the same directory" means.
        """
        prefix = directory.strip()
        while prefix.startswith("./"):
            prefix = prefix[2:]
        if self.photo_root and prefix.startswith("/"):
            try:
                prefix = str(Path(prefix).resolve().relative_to(self.photo_root))
            except ValueError:
                pass
        return prefix.strip("/")

    def _directory_scope_sql(self, directory: str) -> tuple[str, tuple]:
        """(sql, params) selecting photo ids in `directory` or any subfolder.

        `folder` is dirname(filepath), so "in dir or below" is exactly
        folder == dir, or folder starts with dir + '/'. The second half is
        written as a half-open range — '0' is the character after '/' — because
        a range uses idx_photos_folder and a LIKE does not.
        """
        prefix = self.normalize_directory(directory)
        return (
            "SELECT id FROM photos WHERE folder = ? OR (folder >= ? AND folder < ?)",
            (prefix, prefix + "/", prefix + "0"),
        )

    def get_collection_photo_pairs(self, collection_id: int) -> list[tuple[int, str]]:
        """Get (photo_id, absolute_path) pairs for photos in a collection.

        Used by indexing commands to scope work to a specific collection.
        Returns resolved absolute paths using photo_root.
        """
        rows = self.conn.execute("""
            SELECT p.id, p.filepath
            FROM collection_photos cp
            JOIN photos p ON p.id = cp.photo_id
            WHERE cp.collection_id = ?
            ORDER BY cp.sort_order
        """, (collection_id,)).fetchall()
        return [(row["id"], self.resolve_filepath(row["filepath"])) for row in rows]

    def expand_to_stacks(self, photo_ids: list[int]) -> list[int]:
        """Given a list of photo IDs, expand to include all stack members.

        Returns a deduplicated list of photo IDs that includes:
        - All original photo_ids
        - Any other photos that share a stack with any of the originals
        """
        if not photo_ids:
            return []
        result = set(photo_ids)
        # Find stacks containing any of the given photos
        for i in range(0, len(photo_ids), 500):
            chunk = photo_ids[i:i + 500]
            placeholders = ",".join("?" * len(chunk))
            stack_rows = self.conn.execute(
                f"SELECT DISTINCT stack_id FROM stack_members WHERE photo_id IN ({placeholders})",
                chunk,
            ).fetchall()
            stack_ids = [r[0] for r in stack_rows]
            if stack_ids:
                sp = ",".join("?" * len(stack_ids))
                member_rows = self.conn.execute(
                    f"SELECT photo_id FROM stack_members WHERE stack_id IN ({sp})",
                    stack_ids,
                ).fetchall()
                result.update(r[0] for r in member_rows)
        return list(result)

    def get_photo_collections(self, photo_id: int) -> list[dict]:
        """Get all collections a photo belongs to."""
        rows = self.conn.execute("""
            SELECT c.id, c.name
            FROM collections c
            JOIN collection_photos cp ON cp.collection_id = c.id
            WHERE cp.photo_id = ?
            ORDER BY c.name
        """, (photo_id,)).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Photo stacks (burst/bracket groups)
    # ------------------------------------------------------------------

    def create_stack(self, photo_ids: list[int], top_photo_id: int | None = None) -> int:
        """Create a new stack from a list of photo IDs.

        Args:
            photo_ids: At least 2 photo IDs to group.
            top_photo_id: Which photo is the stack's "best" pick.
                If None, the first ID in the list is used.

        Returns:
            The new stack ID.
        """
        if len(photo_ids) < 2:
            raise ValueError("A stack requires at least 2 photos")
        if top_photo_id is None:
            top_photo_id = photo_ids[0]

        # Remove these photos from any existing stacks first
        placeholders = ",".join("?" * len(photo_ids))
        self.conn.execute(
            f"DELETE FROM stack_members WHERE photo_id IN ({placeholders})",
            photo_ids,
        )
        # Clean up orphaned stacks (stacks with no remaining members)
        self.conn.execute("""
            DELETE FROM photo_stacks
            WHERE id NOT IN (SELECT DISTINCT stack_id FROM stack_members)
        """)

        cur = self.conn.execute("INSERT INTO photo_stacks DEFAULT VALUES")
        stack_id = cur.lastrowid

        for pid in photo_ids:
            self.conn.execute(
                "INSERT INTO stack_members (stack_id, photo_id, is_top) VALUES (?, ?, ?)",
                (stack_id, pid, 1 if pid == top_photo_id else 0),
            )
        self._maybe_commit()
        return stack_id

    def get_stack(self, stack_id: int) -> dict | None:
        """Fetch a stack with its member photos."""
        row = self.conn.execute(
            "SELECT * FROM photo_stacks WHERE id = ?", (stack_id,)
        ).fetchone()
        if not row:
            return None
        members = self.conn.execute("""
            SELECT p.*, sm.is_top
            FROM stack_members sm
            JOIN photos p ON p.id = sm.photo_id
            WHERE sm.stack_id = ?
            ORDER BY sm.is_top DESC, p.aesthetic_score DESC
        """, (stack_id,)).fetchall()
        return {
            "id": row["id"],
            "created_at": row["created_at"],
            "members": [dict(m) for m in members],
        }

    def get_photo_stack(self, photo_id: int) -> dict | None:
        """Get stack info for a photo, if it belongs to one.

        Returns {stack_id, is_top, member_count} or None.
        """
        row = self.conn.execute(
            "SELECT stack_id, is_top FROM stack_members WHERE photo_id = ?",
            (photo_id,),
        ).fetchone()
        if not row:
            return None
        count = self.conn.execute(
            "SELECT COUNT(*) AS cnt FROM stack_members WHERE stack_id = ?",
            (row["stack_id"],),
        ).fetchone()["cnt"]
        return {
            "stack_id": row["stack_id"],
            "is_top": bool(row["is_top"]),
            "member_count": count,
        }

    def set_stack_top(self, stack_id: int, photo_id: int):
        """Promote a photo to be the top of its stack."""
        self.conn.execute(
            "UPDATE stack_members SET is_top = 0 WHERE stack_id = ?",
            (stack_id,),
        )
        self.conn.execute(
            "UPDATE stack_members SET is_top = 1 WHERE stack_id = ? AND photo_id = ?",
            (stack_id, photo_id),
        )
        self.conn.commit()

    def add_to_stack(self, stack_id: int, photo_id: int):
        """Add a photo to an existing stack.

        If the photo is already in another stack, it is removed from that
        stack first (and that stack is dissolved if it drops to 1 member).
        """
        # Remove from any existing stack first
        self.unstack_photo(photo_id)
        # Verify the target stack exists
        row = self.conn.execute(
            "SELECT id FROM photo_stacks WHERE id = ?", (stack_id,)
        ).fetchone()
        if not row:
            raise ValueError(f"Stack {stack_id} does not exist")
        self.conn.execute(
            "INSERT OR IGNORE INTO stack_members (stack_id, photo_id, is_top) VALUES (?, ?, 0)",
            (stack_id, photo_id),
        )
        self.conn.commit()

    def delete_stack(self, stack_id: int):
        """Dissolve a stack — members become unstacked individual photos."""
        self.conn.execute("DELETE FROM photo_stacks WHERE id = ?", (stack_id,))
        self.conn.commit()

    def unstack_photo(self, photo_id: int):
        """Remove a single photo from its stack.

        If the stack drops to 1 member, the stack is dissolved.
        If the removed photo was the top, the highest-scored remaining
        member becomes the new top.
        """
        row = self.conn.execute(
            "SELECT stack_id, is_top FROM stack_members WHERE photo_id = ?",
            (photo_id,),
        ).fetchone()
        if not row:
            return
        stack_id = row["stack_id"]
        was_top = row["is_top"]

        self.conn.execute(
            "DELETE FROM stack_members WHERE photo_id = ?", (photo_id,)
        )

        remaining = self.conn.execute(
            "SELECT COUNT(*) AS cnt FROM stack_members WHERE stack_id = ?",
            (stack_id,),
        ).fetchone()["cnt"]

        if remaining <= 1:
            # Dissolve — a stack of 1 is not a stack
            self.conn.execute("DELETE FROM photo_stacks WHERE id = ?", (stack_id,))
        elif was_top:
            # Promote the highest-scored remaining member
            best = self.conn.execute("""
                SELECT sm.photo_id FROM stack_members sm
                JOIN photos p ON p.id = sm.photo_id
                WHERE sm.stack_id = ?
                ORDER BY p.aesthetic_score DESC
                LIMIT 1
            """, (stack_id,)).fetchone()
            if best:
                self.conn.execute(
                    "UPDATE stack_members SET is_top = 1 WHERE stack_id = ? AND photo_id = ?",
                    (stack_id, best["photo_id"]),
                )
        self.conn.commit()

    def get_all_stacks(self) -> list[dict]:
        """List all stacks with member count and top photo info."""
        rows = self.conn.execute("""
            SELECT ps.id AS stack_id,
                   COUNT(sm.photo_id) AS member_count,
                   MAX(CASE WHEN sm.is_top = 1 THEN sm.photo_id END) AS top_photo_id
            FROM photo_stacks ps
            JOIN stack_members sm ON sm.stack_id = ps.id
            GROUP BY ps.id
            ORDER BY ps.id
        """).fetchall()
        return [dict(r) for r in rows]

    def clear_stacks(self):
        """Remove all stacks (useful before re-running FULL-library detection)."""
        self.conn.execute("DELETE FROM stack_members")
        self.conn.execute("DELETE FROM photo_stacks")
        self.conn.commit()

    def clear_stacks_for_photos(self, photo_ids: list[int]) -> int:
        """Remove only stacks that contain any of `photo_ids` (and all their
        members). Used by SCOPED re-detection (e.g. an ingest indexing a single
        folder) so it replaces just that scope's stacks instead of wiping the
        whole library. Returns the number of stacks removed."""
        if not photo_ids:
            return 0
        placeholders = ",".join("?" for _ in photo_ids)
        rows = self.conn.execute(
            f"SELECT DISTINCT stack_id FROM stack_members WHERE photo_id IN ({placeholders})",
            photo_ids,
        ).fetchall()
        stack_ids = [r["stack_id"] for r in rows]
        if not stack_ids:
            return 0
        sp = ",".join("?" for _ in stack_ids)
        self.conn.execute(f"DELETE FROM stack_members WHERE stack_id IN ({sp})", stack_ids)
        self.conn.execute(f"DELETE FROM photo_stacks WHERE id IN ({sp})", stack_ids)
        self.conn.commit()
        return len(stack_ids)

    # ------------------------------------------------------------------
    # Worker claims (distributed indexing)
    # ------------------------------------------------------------------

    def expire_worker_claims(self, force: bool = False, commit: bool = True) -> int:
        """Delete expired claims, returning them to the queue. Returns count expired.

        Throttled to once per ~5s process-wide. The read path
        (get_claimed_photo_ids) fires this on every worker claim — at 40
        workers polling, that's 40 pointless writer-lock-acquiring DELETEs/sec
        with nothing to expire. force=True bypasses the throttle for callers
        that genuinely need a fresh sweep.

        commit=False lets a caller that already holds a writer transaction
        (e.g. claim-batch's BEGIN IMMEDIATE) run the cleanup inside the same
        transaction without committing prematurely.
        """
        global _LAST_EXPIRE_SWEEP_MONO
        now = time.monotonic()
        if not force and now - _LAST_EXPIRE_SWEEP_MONO < _EXPIRE_SWEEP_INTERVAL_SEC:
            return 0
        cur = self.conn.execute(
            "DELETE FROM worker_claims WHERE expires_at < datetime('now')"
        )
        if commit:
            self.conn.commit()
        _LAST_EXPIRE_SWEEP_MONO = now
        return cur.rowcount

    def claim_photos(self, worker_id: str, pass_type: str, photo_ids: list[int],
                     ttl_minutes: int = 30, commit: bool = True) -> str:
        """Claim a batch of photos for processing. Returns batch_id.

        commit=False lets a caller that already holds a writer transaction
        (e.g. claim-batch's BEGIN IMMEDIATE) finalize the commit themselves.
        """
        import uuid
        batch_id = str(uuid.uuid4())
        self.conn.execute(
            """INSERT INTO worker_claims (batch_id, worker_id, pass_type, photo_ids, expires_at)
               VALUES (?, ?, ?, ?, datetime('now', ?))""",
            (batch_id, worker_id, pass_type, json.dumps(photo_ids),
             f"+{ttl_minutes} minutes"),
        )
        if commit:
            self.conn.commit()
        return batch_id

    def renew_claim(self, batch_id: str, ttl_minutes: int = 30) -> bool:
        """Extend a claim's expiry. Returns True if the claim existed."""
        cur = self.conn.execute(
            "UPDATE worker_claims SET expires_at = datetime('now', ?) WHERE batch_id = ?",
            (f"+{ttl_minutes} minutes", batch_id),
        )
        self.conn.commit()
        return cur.rowcount > 0

    def release_claim(self, batch_id: str):
        """Release a claim (after results submitted or on failure)."""
        self.conn.execute("DELETE FROM worker_claims WHERE batch_id = ?", (batch_id,))
        self.conn.commit()

    def log_activity(self, pass_type: str, action: str, count: int):
        """Log an indexing activity event for the activity chart."""
        if count <= 0:
            return
        self.conn.execute(
            "INSERT INTO index_activity (pass_type, action, count) VALUES (?, ?, ?)",
            (pass_type, action, count),
        )
        self.conn.commit()

    def log_error(self, pass_type: str, filepath: str, message: str):
        """Log an indexing error for the status page."""
        self.conn.execute(
            "INSERT INTO index_errors (pass_type, filepath, message) VALUES (?, ?, ?)",
            (pass_type, filepath, str(message)[:500]),
        )
        self.conn.commit()

    def log_generation(
        self,
        photo_id: int,
        text_type: str,
        generated_text: str,
        model_used: Optional[str] = None,
        model_version: Optional[str] = None,
        created_at: Optional[str] = None,
    ):
        """Record a vision-model text artifact in the generations provenance log.

        text_type is 'describe' | 'tags' | 'verify'. generated_text is the raw
        string (a JSON array for tags). model_used/model_version may be None for
        backfilled rows. created_at defaults to now; pass an explicit value when
        backfilling so the row reflects when the artifact was originally made.
        Honors the active batch (no per-call commit when batching).
        """
        if not generated_text:
            return
        if created_at is not None:
            self.conn.execute(
                """INSERT INTO generations
                   (photo_id, text_type, generated_text, model_used, model_version, created_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (photo_id, text_type, generated_text, model_used, model_version, created_at),
            )
        else:
            self.conn.execute(
                """INSERT INTO generations
                   (photo_id, text_type, generated_text, model_used, model_version)
                   VALUES (?, ?, ?, ?, ?)""",
                (photo_id, text_type, generated_text, model_used, model_version),
            )
        self._maybe_commit()

    def record_maintenance_run(self, stage: str, last_run_at: str,
                               photo_count: Optional[int] = None,
                               photo_max_id: Optional[int] = None,
                               applied: Optional[int] = None,
                               source: str = "nas",
                               commit: bool = True) -> None:
        """Stamp a stage's watermark. Upserts — one row per stage.

        ``commit=False`` leaves the write in the caller's open transaction —
        needed by /api/admin/maintenance-apply, which stamps inside the same
        BEGIN IMMEDIATE that replaces the stacks, so a failure can't leave the
        watermark claiming work that was rolled back.

        Deliberately uses ``conn.commit()`` rather than the ``_maybe_commit()``
        that the other writers here share: ``_maybe_commit`` DEFERS while a
        ``start_batch()`` is open, which would make a parameter literally named
        ``commit=True`` sometimes not commit. A watermark's whole job is
        durability — the caller decides via ``commit``, and that decision is
        honored exactly. Reviewed 2026-07-17; not an oversight.
        """
        self.conn.execute(
            "INSERT INTO maintenance_runs "
            "  (stage, last_run_at, photo_count, photo_max_id, applied, source) "
            "VALUES (?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(stage) DO UPDATE SET "
            "  last_run_at=excluded.last_run_at, "
            "  photo_count=excluded.photo_count, "
            "  photo_max_id=excluded.photo_max_id, "
            "  applied=excluded.applied, "
            "  source=excluded.source",
            (stage, last_run_at, photo_count, photo_max_id, applied, source),
        )
        if commit:
            self.conn.commit()

    def get_maintenance_runs(self) -> dict:
        """Every stage watermark, keyed by stage name."""
        rows = self.conn.execute(
            "SELECT stage, last_run_at, photo_count, photo_max_id, applied, source "
            "FROM maintenance_runs"
        ).fetchall()
        return {
            r["stage"]: {
                "last_run_at": r["last_run_at"],
                "photo_count": r["photo_count"],
                "photo_max_id": r["photo_max_id"],
                "applied": r["applied"],
                "source": r["source"],
            }
            for r in rows
        }

    # ------------------------------------------------------------------
    # Manual/agent metadata writes (M26b) — one impl shared by the web
    # endpoints and the agent write tools' NAS-direct path.
    # ------------------------------------------------------------------

    def set_photo_location(self, photo_id: int, lat: float, lon: float,
                           place_name: Optional[str] = None,
                           *, overwrite: bool = False) -> bool:
        """Set GPS + place on one photo with location_source='manual'. With
        overwrite=False (default) a row that already has gps_lat is left
        untouched. Returns True iff a row was written. Honors the active batch.
        Logged to ``photo_audit`` with the before/after location."""
        _cols = ("gps_lat", "gps_lon", "place_name", "location_source")
        old = (self.conn.execute(f"SELECT {', '.join(_cols)} FROM photos WHERE id=?",
                                 (photo_id,)).fetchone() if audit.enabled() else None)
        if overwrite:
            cur = self.conn.execute(
                "UPDATE photos SET gps_lat=?, gps_lon=?, place_name=?, "
                "location_source='manual', location_confidence=NULL WHERE id=?",
                (lat, lon, place_name, photo_id))
        else:
            cur = self.conn.execute(
                "UPDATE photos SET gps_lat=?, gps_lon=?, place_name=?, "
                "location_source='manual', location_confidence=NULL "
                "WHERE id=? AND gps_lat IS NULL",
                (lat, lon, place_name, photo_id))
        if cur.rowcount > 0 and old is not None:
            audit.record(self.conn, photo_id, audit.LOCATION_SET,
                         field="location", old={c: old[c] for c in _cols},
                         new=dict(zip(_cols, (lat, lon, place_name, "manual"))))
        self._maybe_commit()
        return cur.rowcount > 0

    _TAG_COLUMNS = {"categories": "category-content",
                    "visual_tags": "category-visual",
                    "keywords": "keywords"}

    def set_photo_tags(self, photo_id: int, *, categories: Optional[list] = None,
                       visual_tags: Optional[list] = None,
                       keywords: Optional[list] = None, mode: str = "add",
                       log_model: Optional[str] = None) -> Optional[dict]:
        """Merge/replace tag columns on one photo. Only the columns passed (not
        None) are touched. mode 'add' unions with the existing values (order
        preserved, de-duped), 'replace' overwrites. When log_model is given, each
        touched column is recorded in the generations provenance log. Returns the
        photo's full {categories, visual_tags, keywords} after the write, or None
        if the photo doesn't exist. Honors the active batch."""
        row = self.conn.execute(
            "SELECT categories, visual_tags, keywords FROM photos WHERE id=?",
            (photo_id,)).fetchone()
        if row is None:
            return None

        def _load(raw):
            if not raw:
                return []
            try:
                v = json.loads(raw)
                return [str(x) for x in v] if isinstance(v, list) else []
            except (ValueError, TypeError):
                return []

        incoming = {"categories": categories, "visual_tags": visual_tags,
                    "keywords": keywords}
        final = {}
        for col in ("categories", "visual_tags", "keywords"):
            current = _load(row[col])
            new = incoming[col]
            if new is None:
                final[col] = current
                continue
            new = [str(x) for x in new]
            if mode == "replace":
                merged = list(dict.fromkeys(new))
            else:  # add — union, existing order first
                merged = list(dict.fromkeys(current + new))
            final[col] = merged
            self.conn.execute(f"UPDATE photos SET {col}=? WHERE id=?",
                              (json.dumps(merged), photo_id))
            if merged != current:
                audit.record(self.conn, photo_id, audit.TAGS_SET, field=col,
                             old=current, new=merged, detail=f"mode {mode}")
            if log_model is not None:
                self.log_generation(photo_id, self._TAG_COLUMNS[col],
                                    json.dumps(merged), model_used=log_model,
                                    model_version="manual")
        self._maybe_commit()
        return final

    def mark_processed(self, photo_ids: list[int], pass_type: str,
                       terminal: bool = False):
        """Record an attempt at processing these photos for the given pass.

        Used for passes (faces, describe, tags) where a no-result outcome produces
        no rows in the result table, so we need an explicit attempts log. UPSERT-
        increments `attempts` so the claim path can skip after MAX_PROCESS_ATTEMPTS
        — transient failures (HEIC pre-decoder, runner-OOM blips) auto-retry on
        the next pass; truly broken files stop being claimed after N tries.

        ``terminal=True`` records a FINISHED outcome that leaves no output row —
        today only a clean faces run that found nobody. It sets `attempts`
        straight to MAX_PROCESS_ATTEMPTS (never lowers a higher count), so the
        claim path stops at once instead of re-detecting the same empty photo
        MAX_PROCESS_ATTEMPTS times. A detection *error* must NOT use this: it
        spends one ordinary attempt so a transient failure still gets retried.
        No schema change — it is the same column the cap already reads.
        """
        if terminal:
            sql = f"""INSERT INTO worker_processed (photo_id, pass_type, attempts)
                      VALUES (?, ?, {MAX_PROCESS_ATTEMPTS})
                      ON CONFLICT(photo_id, pass_type) DO UPDATE SET
                        attempts = MAX(attempts, {MAX_PROCESS_ATTEMPTS}),
                        processed_at = datetime('now')"""
        else:
            sql = """INSERT INTO worker_processed (photo_id, pass_type, attempts)
                     VALUES (?, ?, 1)
                     ON CONFLICT(photo_id, pass_type) DO UPDATE SET
                       attempts = attempts + 1,
                       processed_at = datetime('now')"""
        for pid in photo_ids:
            self.conn.execute(sql, (pid, pass_type))
        self.conn.commit()

    def get_claimed_photo_ids(self, pass_type: str, commit_cleanup: bool = True) -> set[int]:
        """Return the set of photo IDs currently claimed for a pass type.

        commit_cleanup=False forwards to expire_worker_claims so the internal
        sweep doesn't commit an outer transaction held by the caller.
        """
        self.expire_worker_claims(commit=commit_cleanup)
        rows = self.conn.execute(
            "SELECT photo_ids FROM worker_claims WHERE pass_type = ? AND expires_at > datetime('now')",
            (pass_type,),
        ).fetchall()
        result = set()
        for row in rows:
            result.update(json.loads(row["photo_ids"]))
        return result

    def get_unprocessed_photos(self, pass_type: str, photo_ids: list[int] | None = None,
                               limit: int = 16, commit_cleanup: bool = True) -> list[dict]:
        """Find photos missing data for a given pass type, excluding claimed ones.

        pass_type: 'clip', 'faces', 'quality', 'describe', 'tags'
        photo_ids: optional scope (e.g. collection photos)
        commit_cleanup: when False, the internal expired-claim sweep runs
            inside the caller's open writer transaction (used by claim-batch
            under BEGIN IMMEDIATE so the entire read-then-insert is atomic).
        Returns list of {id, filepath} dicts.
        """
        claimed = self.get_claimed_photo_ids(pass_type, commit_cleanup=commit_cleanup)
        # Media isolation (schema v35): a still pass never sees a video row.
        # Unknown passes fall through to the ValueError below.
        m = media_clause(pass_type) if pass_type in PASS_MEDIA else ""

        # Build the "missing" condition per pass type.
        # For faces, we check worker_processed because photos with no faces
        # produce no rows in the faces table (can't distinguish unprocessed
        # from processed-with-no-results). Other passes store NULL → value
        # in photos columns, so we can check IS NULL directly.
        if pass_type == "clip":
            # Photos with no CLIP embedding whose attempts aren't exhausted.
            # Without the cap an unloadable file (a ZIP-wrapped Live Photo
            # saved as .JPG) sat at the front of every claim forever.
            if photo_ids:
                placeholders = ",".join("?" * len(photo_ids))
                rows = self.conn.execute(
                    f"""SELECT p.id, p.filepath FROM photos p
                        WHERE p.id IN ({placeholders})
                        AND p.id NOT IN (SELECT photo_id FROM clip_embeddings)
                        AND {_CLIP_NOT_EXHAUSTED}
                        {m} LIMIT ?""",
                    list(photo_ids) + [limit + len(claimed)],
                ).fetchall()
            else:
                rows = self.conn.execute(
                    f"""SELECT p.id, p.filepath FROM photos p
                       WHERE p.id NOT IN (SELECT photo_id FROM clip_embeddings)
                       AND {_CLIP_NOT_EXHAUSTED}
                       {m} LIMIT ?""",
                    (limit + len(claimed),),
                ).fetchall()
        elif pass_type == "faces":
            # Use worker_processed to track which photos have been attempted
            if photo_ids:
                placeholders = ",".join("?" * len(photo_ids))
                rows = self.conn.execute(
                    f"""SELECT p.id, p.filepath FROM photos p
                        WHERE p.id IN ({placeholders})
                        AND NOT EXISTS (SELECT 1 FROM faces f WHERE f.photo_id = p.id)
                        AND NOT EXISTS (SELECT 1 FROM worker_processed wp
                                        WHERE wp.photo_id = p.id AND wp.pass_type = 'faces'
                                          AND wp.attempts >= {MAX_PROCESS_ATTEMPTS})
                        {m} LIMIT ?""",
                    list(photo_ids) + [limit + len(claimed)],
                ).fetchall()
            else:
                rows = self.conn.execute(
                    f"""SELECT p.id, p.filepath FROM photos p
                       WHERE NOT EXISTS (SELECT 1 FROM faces f WHERE f.photo_id = p.id)
                       AND NOT EXISTS (SELECT 1 FROM worker_processed wp
                                       WHERE wp.photo_id = p.id AND wp.pass_type = 'faces'
                                         AND wp.attempts >= {MAX_PROCESS_ATTEMPTS})
                       {m} LIMIT ?""",
                    (limit + len(claimed),),
                ).fetchall()
        elif pass_type == "quality":
            # Either column missing is enough to claim — worker re-runs both
            # phases and submit-results writes both. Heals interrupted runs
            # where scoring committed but concept analysis didn't.
            #
            # Capped by the attempts ledger like every other pass except clip:
            # without it a photo whose concept analysis fails every time (score
            # written, concepts NULL) or that cannot be decoded was re-claimed
            # forever. submit_results marks quality photos processed.
            if photo_ids:
                placeholders = ",".join("?" * len(photo_ids))
                rows = self.conn.execute(
                    f"SELECT id, filepath FROM photos WHERE id IN ({placeholders}) "
                    f"AND (aesthetic_score IS NULL OR aesthetic_concepts IS NULL) "
                    f"AND {_QUALITY_NOT_EXHAUSTED} {m} LIMIT ?",
                    list(photo_ids) + [limit + len(claimed)],
                ).fetchall()
            else:
                rows = self.conn.execute(
                    "SELECT id, filepath FROM photos "
                    "WHERE (aesthetic_score IS NULL OR aesthetic_concepts IS NULL) "
                    f"AND {_QUALITY_NOT_EXHAUSTED} {m} LIMIT ?",
                    (limit + len(claimed),),
                ).fetchall()
        elif pass_type in ("describe", "tags", "category-content", "keywords"):
            # Like faces, use worker_processed to track attempts — photos that
            # produce no description/tags/categories/keywords would otherwise
            # stay NULL forever. The legacy "tags" case stays for historical
            # claim cleanup; new code targets the three v23 columns.
            col = {
                "describe": "description",
                "tags": "tags",
                "category-content": "categories",
                "keywords": "keywords",
            }[pass_type]
            # category-content and keywords require a non-null description.
            extra = ""
            if pass_type in ("category-content", "keywords"):
                extra = " AND description IS NOT NULL"
            if photo_ids:
                placeholders = ",".join("?" * len(photo_ids))
                rows = self.conn.execute(
                    f"""SELECT id, filepath FROM photos
                        WHERE id IN ({placeholders})
                        AND {col} IS NULL{extra}
                        AND NOT EXISTS (SELECT 1 FROM worker_processed wp
                                        WHERE wp.photo_id = photos.id AND wp.pass_type = ?
                                          AND wp.attempts >= {MAX_PROCESS_ATTEMPTS})
                        {m} LIMIT ?""",
                    list(photo_ids) + [pass_type, limit + len(claimed)],
                ).fetchall()
            else:
                rows = self.conn.execute(
                    f"""SELECT id, filepath FROM photos
                        WHERE {col} IS NULL{extra}
                        AND NOT EXISTS (SELECT 1 FROM worker_processed wp
                                        WHERE wp.photo_id = photos.id AND wp.pass_type = ?
                                          AND wp.attempts >= {MAX_PROCESS_ATTEMPTS})
                        {m} LIMIT ?""",
                    (pass_type, limit + len(claimed)),
                ).fetchall()
        elif pass_type == "category-visual":
            # Visual pass has no description dependency.
            if photo_ids:
                placeholders = ",".join("?" * len(photo_ids))
                rows = self.conn.execute(
                    f"""SELECT id, filepath FROM photos
                        WHERE id IN ({placeholders})
                        AND visual_tags IS NULL
                        AND NOT EXISTS (SELECT 1 FROM worker_processed wp
                                        WHERE wp.photo_id = photos.id AND wp.pass_type = 'category-visual'
                                          AND wp.attempts >= {MAX_PROCESS_ATTEMPTS})
                        {m} LIMIT ?""",
                    list(photo_ids) + [limit + len(claimed)],
                ).fetchall()
            else:
                rows = self.conn.execute(
                    f"""SELECT id, filepath FROM photos
                        WHERE visual_tags IS NULL
                        AND NOT EXISTS (SELECT 1 FROM worker_processed wp
                                        WHERE wp.photo_id = photos.id AND wp.pass_type = 'category-visual'
                                          AND wp.attempts >= {MAX_PROCESS_ATTEMPTS})
                        {m} LIMIT ?""",
                    (limit + len(claimed),),
                ).fetchall()
        elif pass_type == "verify":
            # Photos that have a description but haven't been verified yet,
            # capped by the attempts ledger (a photo whose verification raises
            # every time is retired after MAX_PROCESS_ATTEMPTS, not re-claimed
            # forever).
            if photo_ids:
                placeholders = ",".join("?" * len(photo_ids))
                rows = self.conn.execute(
                    f"""SELECT id, filepath FROM photos
                        WHERE id IN ({placeholders})
                        AND description IS NOT NULL
                        AND verified_at IS NULL
                        AND {_VERIFY_NOT_EXHAUSTED}
                        {m} LIMIT ?""",
                    list(photo_ids) + [limit + len(claimed)],
                ).fetchall()
            else:
                rows = self.conn.execute(
                    f"""SELECT id, filepath FROM photos
                       WHERE description IS NOT NULL
                       AND verified_at IS NULL
                       AND {_VERIFY_NOT_EXHAUSTED}
                       {m} LIMIT ?""",
                    (limit + len(claimed),),
                ).fetchall()
        elif pass_type == "aesthetics":
            # VLM aesthetic scoring — no description dependency (scores the image
            # directly). Unscored = aes_overall IS NULL. attempts cap so a photo
            # the model can't parse stops being claimed after MAX_PROCESS_ATTEMPTS.
            if photo_ids:
                placeholders = ",".join("?" * len(photo_ids))
                rows = self.conn.execute(
                    f"""SELECT id, filepath FROM photos
                        WHERE id IN ({placeholders})
                        AND aes_overall IS NULL
                        AND NOT EXISTS (SELECT 1 FROM worker_processed wp
                                        WHERE wp.photo_id = photos.id AND wp.pass_type = 'aesthetics'
                                          AND wp.attempts >= {MAX_PROCESS_ATTEMPTS})
                        {m} LIMIT ?""",
                    list(photo_ids) + [limit + len(claimed)],
                ).fetchall()
            else:
                rows = self.conn.execute(
                    f"""SELECT id, filepath FROM photos
                        WHERE aes_overall IS NULL
                        AND NOT EXISTS (SELECT 1 FROM worker_processed wp
                                        WHERE wp.photo_id = photos.id AND wp.pass_type = 'aesthetics'
                                          AND wp.attempts >= {MAX_PROCESS_ATTEMPTS})
                        {m} LIMIT ?""",
                    (limit + len(claimed),),
                ).fetchall()
        elif pass_type == "video-probe":
            # Videos with no current probe (a stored probe ERROR counts as
            # probed), capped by the attempts ledger like every other pass.
            # `m` restricts to media_type='video' (idx_photos_media_video).
            if photo_ids:
                placeholders = ",".join("?" * len(photo_ids))
                rows = self.conn.execute(
                    f"""SELECT p.id, p.filepath FROM photos p
                        WHERE p.id IN ({placeholders})
                        AND {video_probe_missing_sql('p')}
                        AND {_VIDEO_PROBE_NOT_EXHAUSTED}
                        {media_clause(pass_type, 'p')} LIMIT ?""",
                    list(photo_ids) + [limit + len(claimed)],
                ).fetchall()
            else:
                rows = self.conn.execute(
                    f"""SELECT p.id, p.filepath FROM photos p
                        WHERE {video_probe_missing_sql('p')}
                        AND {_VIDEO_PROBE_NOT_EXHAUSTED}
                        {media_clause(pass_type, 'p')} LIMIT ?""",
                    (limit + len(claimed),),
                ).fetchall()
        elif pass_type in _VIDEO_CLAIM_SQL:
            # video-scan: probed, playable (or ZIP-wrapped), not Live, scan
            # missing or stale. video-subjects: scanned cleanly, not Live,
            # subjects missing or stale. video-describe: scanned cleanly, not
            # Live, no description. All capped by the attempts ledger.
            missing_fn, not_exhausted = _VIDEO_CLAIM_SQL[pass_type]
            if photo_ids:
                placeholders = ",".join("?" * len(photo_ids))
                rows = self.conn.execute(
                    f"""SELECT p.id, p.filepath FROM photos p
                        WHERE p.id IN ({placeholders})
                        AND {missing_fn('p')}
                        AND {not_exhausted}
                        {media_clause(pass_type, 'p')} LIMIT ?""",
                    list(photo_ids) + [limit + len(claimed)],
                ).fetchall()
            else:
                rows = self.conn.execute(
                    f"""SELECT p.id, p.filepath FROM photos p
                        WHERE {missing_fn('p')}
                        AND {not_exhausted}
                        {media_clause(pass_type, 'p')} LIMIT ?""",
                    (limit + len(claimed),),
                ).fetchall()
        else:
            raise ValueError(f"Unknown pass type: {pass_type}")

        # Filter out claimed photos and apply limit
        result = [dict(r) for r in rows if r["id"] not in claimed]
        return result[:limit]

    def count_unprocessed_photos(self, pass_type: str,
                                 photo_ids: list[int] | None = None) -> int:
        """Count photos missing data for a given pass type (fast, no filepath fetch)."""
        m = media_clause(pass_type) if pass_type in PASS_MEDIA else ""
        if pass_type == "clip":
            if photo_ids:
                placeholders = ",".join("?" * len(photo_ids))
                row = self.conn.execute(
                    f"""SELECT COUNT(*) FROM photos p
                        WHERE {_scope_col('p.id', photo_ids)} IN ({placeholders})
                        AND p.id NOT IN (SELECT photo_id FROM clip_embeddings)
                        AND {_CLIP_NOT_EXHAUSTED}{m}""",
                    list(photo_ids),
                ).fetchone()
            else:
                row = self.conn.execute(
                    "SELECT COUNT(*) FROM photos p "
                    "WHERE p.id NOT IN (SELECT photo_id FROM clip_embeddings) "
                    f"AND {_CLIP_NOT_EXHAUSTED}{m}"
                ).fetchone()
        elif pass_type == "faces":
            if photo_ids:
                placeholders = ",".join("?" * len(photo_ids))
                row = self.conn.execute(
                    f"""SELECT COUNT(*) FROM photos p
                        WHERE {_scope_col('p.id', photo_ids)} IN ({placeholders})
                        AND NOT EXISTS (SELECT 1 FROM faces f WHERE f.photo_id = p.id)
                        AND NOT EXISTS (SELECT 1 FROM worker_processed wp
                                        WHERE wp.photo_id = p.id AND wp.pass_type = 'faces'
                                          AND wp.attempts >= {MAX_PROCESS_ATTEMPTS}){m}""",
                    list(photo_ids),
                ).fetchone()
            else:
                row = self.conn.execute(
                    f"""SELECT COUNT(*) FROM photos p
                       WHERE NOT EXISTS (SELECT 1 FROM faces f WHERE f.photo_id = p.id)
                       AND NOT EXISTS (SELECT 1 FROM worker_processed wp
                                       WHERE wp.photo_id = p.id AND wp.pass_type = 'faces'
                                         AND wp.attempts >= {MAX_PROCESS_ATTEMPTS}){m}"""
                ).fetchone()
        elif pass_type == "quality":
            if photo_ids:
                placeholders = ",".join("?" * len(photo_ids))
                row = self.conn.execute(
                    f"SELECT COUNT(*) FROM photos WHERE {_scope_col('id', photo_ids)} IN ({placeholders}) "
                    f"AND (aesthetic_score IS NULL OR aesthetic_concepts IS NULL) "
                    f"AND {_QUALITY_NOT_EXHAUSTED}{m}",
                    list(photo_ids),
                ).fetchone()
            else:
                row = self.conn.execute(
                    "SELECT COUNT(*) FROM photos "
                    "WHERE (aesthetic_score IS NULL OR aesthetic_concepts IS NULL) "
                    f"AND {_QUALITY_NOT_EXHAUSTED}{m}"
                ).fetchone()
        elif pass_type in ("describe", "tags", "category-content", "keywords"):
            # All four passes gate on the same condition: photos.<col> IS NULL
            # AND no exhausted worker_processed row exists. The legacy "tags"
            # case stays for historical claim cleanup; new code targets the
            # three v23 columns.
            col = {
                "describe": "description",
                "tags": "tags",
                "category-content": "categories",
                "keywords": "keywords",
            }[pass_type]
            # category-content and keywords require a non-null description.
            extra = ""
            if pass_type in ("category-content", "keywords"):
                extra = " AND description IS NOT NULL"
            if photo_ids:
                placeholders = ",".join("?" * len(photo_ids))
                row = self.conn.execute(
                    f"""SELECT COUNT(*) FROM photos
                        WHERE {_scope_col('id', photo_ids)} IN ({placeholders})
                        AND {col} IS NULL{extra}
                        AND NOT EXISTS (SELECT 1 FROM worker_processed wp
                                        WHERE wp.photo_id = photos.id AND wp.pass_type = ?
                                          AND wp.attempts >= {MAX_PROCESS_ATTEMPTS}){m}""",
                    list(photo_ids) + [pass_type],
                ).fetchone()
            else:
                row = self.conn.execute(
                    f"""SELECT COUNT(*) FROM photos
                        WHERE {col} IS NULL{extra}
                        AND NOT EXISTS (SELECT 1 FROM worker_processed wp
                                        WHERE wp.photo_id = photos.id AND wp.pass_type = ?
                                          AND wp.attempts >= {MAX_PROCESS_ATTEMPTS}){m}""",
                    (pass_type,),
                ).fetchone()
        elif pass_type == "category-visual":
            # Visual pass has no description dependency.
            if photo_ids:
                placeholders = ",".join("?" * len(photo_ids))
                row = self.conn.execute(
                    f"""SELECT COUNT(*) FROM photos
                        WHERE {_scope_col('id', photo_ids)} IN ({placeholders})
                        AND visual_tags IS NULL
                        AND NOT EXISTS (SELECT 1 FROM worker_processed wp
                                        WHERE wp.photo_id = photos.id AND wp.pass_type = 'category-visual'
                                          AND wp.attempts >= {MAX_PROCESS_ATTEMPTS}){m}""",
                    list(photo_ids),
                ).fetchone()
            else:
                row = self.conn.execute(
                    f"""SELECT COUNT(*) FROM photos
                        WHERE visual_tags IS NULL
                        AND NOT EXISTS (SELECT 1 FROM worker_processed wp
                                        WHERE wp.photo_id = photos.id AND wp.pass_type = 'category-visual'
                                          AND wp.attempts >= {MAX_PROCESS_ATTEMPTS}){m}"""
                ).fetchone()
        elif pass_type == "verify":
            if photo_ids:
                placeholders = ",".join("?" * len(photo_ids))
                row = self.conn.execute(
                    f"""SELECT COUNT(*) FROM photos
                        WHERE {_scope_col('id', photo_ids)} IN ({placeholders})
                        AND description IS NOT NULL
                        AND verified_at IS NULL
                        AND {_VERIFY_NOT_EXHAUSTED}{m}""",
                    list(photo_ids),
                ).fetchone()
            else:
                row = self.conn.execute(
                    f"""SELECT COUNT(*) FROM photos
                       WHERE description IS NOT NULL
                       AND verified_at IS NULL
                       AND {_VERIFY_NOT_EXHAUSTED}{m}"""
                ).fetchone()
        elif pass_type == "aesthetics":
            if photo_ids:
                placeholders = ",".join("?" * len(photo_ids))
                row = self.conn.execute(
                    f"""SELECT COUNT(*) FROM photos
                        WHERE {_scope_col('id', photo_ids)} IN ({placeholders})
                        AND aes_overall IS NULL
                        AND NOT EXISTS (SELECT 1 FROM worker_processed wp
                                        WHERE wp.photo_id = photos.id AND wp.pass_type = 'aesthetics'
                                          AND wp.attempts >= {MAX_PROCESS_ATTEMPTS}){m}""",
                    list(photo_ids),
                ).fetchone()
            else:
                row = self.conn.execute(
                    f"""SELECT COUNT(*) FROM photos
                        WHERE aes_overall IS NULL
                        AND NOT EXISTS (SELECT 1 FROM worker_processed wp
                                        WHERE wp.photo_id = photos.id AND wp.pass_type = 'aesthetics'
                                          AND wp.attempts >= {MAX_PROCESS_ATTEMPTS}){m}"""
                ).fetchone()
        elif pass_type == "video-probe":
            if photo_ids:
                placeholders = ",".join("?" * len(photo_ids))
                row = self.conn.execute(
                    f"""SELECT COUNT(*) FROM photos p
                        WHERE {_scope_col('p.id', photo_ids)} IN ({placeholders})
                        AND {video_probe_missing_sql('p')}
                        AND {_VIDEO_PROBE_NOT_EXHAUSTED}{media_clause(pass_type, 'p')}""",
                    list(photo_ids),
                ).fetchone()
            else:
                row = self.conn.execute(
                    f"""SELECT COUNT(*) FROM photos p
                        WHERE {video_probe_missing_sql('p')}
                        AND {_VIDEO_PROBE_NOT_EXHAUSTED}{media_clause(pass_type, 'p')}"""
                ).fetchone()
        elif pass_type in _VIDEO_CLAIM_SQL:
            missing_fn, not_exhausted = _VIDEO_CLAIM_SQL[pass_type]
            if photo_ids:
                placeholders = ",".join("?" * len(photo_ids))
                row = self.conn.execute(
                    f"""SELECT COUNT(*) FROM photos p
                        WHERE {_scope_col('p.id', photo_ids)} IN ({placeholders})
                        AND {missing_fn('p')}
                        AND {not_exhausted}{media_clause(pass_type, 'p')}""",
                    list(photo_ids),
                ).fetchone()
            else:
                row = self.conn.execute(
                    f"""SELECT COUNT(*) FROM photos p
                        WHERE {missing_fn('p')}
                        AND {not_exhausted}{media_clause(pass_type, 'p')}"""
                ).fetchone()
        else:
            raise ValueError(f"Unknown pass type: {pass_type}")
        return row[0]

    def close(self):
        # Flush any pending batch writes before closing
        if self._batch_mode:
            self.end_batch()
        self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


# ------------------------------------------------------------------
# Color helpers
# ------------------------------------------------------------------

def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    """Convert '#RRGGBB' or 'RRGGBB' to (R, G, B)."""
    h = hex_color.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def _color_distance(c1: tuple[int, int, int], c2: tuple[int, int, int]) -> float:
    """Euclidean distance between two RGB colors."""
    return ((c1[0] - c2[0]) ** 2 + (c1[1] - c2[1]) ** 2 + (c1[2] - c2[2]) ** 2) ** 0.5
