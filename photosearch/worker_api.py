"""Worker API — endpoints for distributed indexing.

Remote workers (e.g. a fast laptop) call these endpoints on the NAS to:
  1. Claim a batch of unprocessed photos
  2. Download photo bytes for local processing
  3. Submit results back per-batch

The NAS remains the single source of truth (SQLite DB).
"""

import json
import logging
import os
import sqlite3
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from .db import PhotoDB, _serialize_float_list, _deserialize_float_list, CLIP_DIMENSIONS

logger = logging.getLogger("photosearch.worker_api")

router = APIRouter(prefix="/api/worker", tags=["worker"])

# These are set by web.py at startup
_db_path: str = ""
_photo_root: Optional[str] = None

# Flipped True by web.py's shutdown handler when uvicorn starts draining.
# Worker traffic (claim/submit/renew/photo-bytes) returns 503 + Retry-After
# while this is set so workers back off instead of piling new requests onto
# the draining process. Without this, the drain window can exceed
# stop_grace_period and the container gets SIGKILL'd mid-transfer (exit 137).
_shutting_down: bool = False


def begin_shutdown():
    """Called from web.py's FastAPI shutdown event."""
    global _shutting_down
    _shutting_down = True
    logger.info("worker_api: shutdown signaled — returning 503 to worker traffic")


def is_shutting_down() -> bool:
    return _shutting_down


def configure(db_path: str, photo_root: Optional[str] = None):
    """Called by web.py to pass DB config to the worker router."""
    global _db_path, _photo_root
    _db_path = db_path
    _photo_root = photo_root
    _extend_claims_on_startup()


def _get_db() -> PhotoDB:
    return PhotoDB(_db_path, photo_root=_photo_root)


_STARTUP_GRACE_MINUTES = 10


def _extend_claims_on_startup():
    """Extend all existing claims on service restart.

    While the server was down, workers couldn't renew their claims via heartbeat.
    Rather than letting those claims expire (and wasting the worker's in-progress
    compute), give them a grace period so the next heartbeat can reach us.
    """
    if not _db_path:
        return
    try:
        with PhotoDB(_db_path) as db:
            cur = db.conn.execute(
                "UPDATE worker_claims SET expires_at = datetime('now', ?)",
                (f"+{_STARTUP_GRACE_MINUTES} minutes",),
            )
            db.conn.commit()
            if cur.rowcount:
                logger.info(
                    f"Service restart: extended {cur.rowcount} active claim(s) "
                    f"by {_STARTUP_GRACE_MINUTES} minutes"
                )
    except Exception as e:
        logger.warning(f"Could not extend claims on startup: {e}")


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------

class ClaimRequest(BaseModel):
    worker_id: str
    pass_type: str  # 'clip', 'faces', 'quality', 'describe', 'tags', 'verify'
    limit: int = 16
    collection_id: Optional[int] = None
    directory: Optional[str] = None  # e.g. "/photos/2026/2026-04-09"
    # Structured filter set (the same vocabulary _build_filter_sql / search_photos
    # accept: date_from/date_to, people, location, min_quality, min_aesthetic,
    # camera, category, visual_tag, keyword, style_tag). Resolved server-side to a
    # photo-id scope — a third way to produce scope_ids alongside collection/dir.
    filters: Optional[dict] = None
    ttl_minutes: int = 30


class ClaimResponse(BaseModel):
    batch_id: str
    pass_type: str
    photos: list[dict]  # [{id, filepath, filename, description}]
    remaining: int = 0  # unclaimed photos left in queue after this claim


class ClipResult(BaseModel):
    photo_id: int
    embedding: list[float]


class FaceResult(BaseModel):
    photo_id: int
    faces: list[dict]  # [{bbox: [t,r,b,l], encoding: [...]}]


class QualityResult(BaseModel):
    photo_id: int
    aesthetic_score: float
    aesthetic_concepts: Optional[str] = None  # JSON string


class DescribeResult(BaseModel):
    photo_id: int
    description: Optional[str] = None


class TagsResult(BaseModel):
    photo_id: int
    tags: list[str]


class VerifyResult(BaseModel):
    photo_id: int
    status: str  # 'pass', 'regenerated'
    verified_at: str
    hallucination_flags: Optional[str] = None  # JSON string
    description: Optional[str] = None  # regenerated description
    tags: Optional[list[str]] = None  # regenerated tags


class CategoryContentResult(BaseModel):
    photo_id: int
    categories: list[str]
    model: Optional[str] = None
    model_version: Optional[str] = None
    # The model's answer BEFORE grounding, sent only when grounding changed it.
    # The server grounds this (not the worker's list) and logs it as the
    # `category-content-raw` generation. Older workers omit it.
    raw_categories: Optional[list[str]] = None


class CategoryVisualResult(BaseModel):
    photo_id: int
    # `[]` is a real result — the model looked and found nothing — and is
    # persisted as '[]'. `None` is "no usable answer" (unparseable response,
    # regurgitation, image error): the column stays NULL so the photo is
    # re-claimed, but the attempt is still spent so a repeatable failure is
    # bounded. Older workers always send a list, so None never arrives from one.
    visual_tags: Optional[list[str]] = None
    model: Optional[str] = None
    model_version: Optional[str] = None


class KeywordsResult(BaseModel):
    photo_id: int
    keywords: list[str]
    model: Optional[str] = None
    model_version: Optional[str] = None


class AestheticsResult(BaseModel):
    photo_id: int
    # Flat aes_* scalar columns (aes_overall, aes_technical, aes_sharpness, ...).
    # Passed through by name to update_photo, so the worker and server stay
    # decoupled from the exact sub-attribute set.
    scores: dict[str, float] = {}
    aes_style: Optional[str] = None       # JSON: {facets, critiques}
    aes_style_tags: Optional[str] = None  # JSON array of style tags
    # Subject-aware quality (schema v27). subject_boxes: JSON array of the main
    # subject box(es); aes_subject_overall + aes_subject (JSON breakdown): the
    # primary subject's crop aesthetic score. All optional so older workers /
    # non-subject runs submit cleanly.
    subject_boxes: Optional[str] = None
    aes_subject_overall: Optional[float] = None
    aes_subject: Optional[str] = None
    model: Optional[str] = None
    model_version: Optional[str] = None


class VideoProbeResult(BaseModel):
    """One video's `video-probe` result (docs/plans/video-support.md step 2b).

    `probe_error` set (`zip_wrapped` / `unreadable: <reason>`) IS the result
    for a file ffprobe read and could not play — it is stored, never retried
    until PROBE_VERSION bumps. Otherwise the probe columns; width/height are
    DISPLAY dims (after rotation); `date_taken` is local wall time from the
    per-camera-family date policy, or None to keep the provisional mtime.
    """
    photo_id: int
    probe_version: int
    probe_error: Optional[str] = None
    duration_s: Optional[float] = None
    fps: Optional[float] = None
    codec: Optional[str] = None
    container: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    rotation: Optional[int] = None
    bitrate: Optional[int] = None
    has_audio: Optional[bool] = None
    poster_t: Optional[float] = None
    camera_make: Optional[str] = None
    camera_model: Optional[str] = None
    date_taken: Optional[str] = None
    date_source: Optional[str] = None
    gps_lat: Optional[float] = None
    gps_lon: Optional[float] = None
    probe_json: Optional[dict] = None


class VideoProxyResult(BaseModel):
    """One video's ``video-proxy`` result (photosearch/video_proxy.py). The
    proxy FILE was already streamed to ``PUT /api/videos/{id}/proxy``, which
    installed it and recorded ``video_meta.proxy_version``; this only closes
    the claim. A proxy the server does not have on record is a failure (one
    attempt), never a silent success."""
    photo_id: int
    proxy_version: int
    bytes: Optional[int] = None
    width: Optional[int] = None
    height: Optional[int] = None
    seconds: Optional[float] = None


class VideoScanIdentity(BaseModel):
    """One within-video person: ONE `video_tracks` row, plus one `faces` row
    when it passes the gate (`face_row`). `bbox` is (top, right, bottom, left) in the coordinates of its
    representative frame (`keyframe_rep_f{rep_frame:05d}.jpg`)."""
    ident_ix: int
    bbox: list[int]
    det_score: Optional[float] = None
    encoding: Optional[list[float]] = None
    rep_t: Optional[float] = None
    rep_frame: Optional[int] = None
    t_start: Optional[float] = None
    t_end: Optional[float] = None
    n_det: Optional[int] = None
    presence_s: Optional[float] = None
    focus_s: Optional[float] = None
    presence_intervals: Optional[list] = None
    focus_intervals: Optional[list] = None
    mean_salience: Optional[float] = None
    # The worker's faces-row gate verdict (video_analysis.face_row_eligible
    # with its AnalysisParams). None = an older worker: the server applies
    # the default gate. False = a video_tracks row with face_id NULL.
    face_row: Optional[bool] = None


class VideoScanResult(BaseModel):
    """One video's `video-scan` result (docs/plans/video-support.md step 3).

    `scan_error` set IS the result for a complete file cv2 could not open
    (or a ZIP that is not one safe video) — stored, never re-claimed until
    SCAN_VERSION bumps. Otherwise the identities, CLIP mean embedding and
    quality numbers; the assets were uploaded through /api/videos/{id}/assets
    BEFORE this submit. `probe` is the ZIP-wrapped file's INNER probe (a
    VideoProbeResult minus photo_id), which clears `probe_error`.
    `file_hash` is the SHA-256 of the file as stored on the NAS, computed
    while it streamed; the server fills `photos.file_hash` when NULL.
    """
    photo_id: int
    scan_version: int
    scan_error: Optional[str] = None
    file_hash: Optional[str] = None
    file_size: Optional[int] = None
    shake: Optional[float] = None
    noise: Optional[float] = None
    focus_consistency: Optional[float] = None
    quality_json: Optional[dict] = None
    clip_embedding: Optional[list[float]] = None
    identities: list[VideoScanIdentity] = []
    poster_uploaded: bool = False
    poster_t: Optional[float] = None
    probe: Optional[dict] = None
    # The staging generation the assets were uploaded into (v38); the submit
    # promotes it. None = an older worker that wrote straight into v{ver}/.
    generation: Optional[str] = None


class VideoSubjectSpec(BaseModel):
    """One linked subject of a video (``video_subjects.Subject.to_json`` plus
    ``rep_frame``). ``face_ix`` is the WITHIN-VIDEO identity index; the server
    maps it to that identity's ``faces`` row (video_tracks.ident_ix)."""
    ix: int
    label: Optional[str] = None
    category: Optional[str] = None
    face_ix: Optional[int] = None
    focus_s: Optional[float] = None
    share: Optional[float] = None
    focus_intervals: Optional[list] = None
    n_segments: Optional[int] = None
    rep_t: Optional[float] = None
    rep_seg: Optional[int] = None
    rep_frame: Optional[int] = None
    rep_bbox: Optional[list] = None


class VideoSubjectsResult(BaseModel):
    """One video's ``video-subjects`` result (docs/plans/video-support.md
    step 3b). ``scan_version`` is the scan whose keyframes and identities it
    was computed from — a result for a replaced scan is deferred, never
    written. ``analysis`` is the per-segment groundings + primaries timeline
    (stored as video_meta.subjects_json and the `generations` row)."""
    photo_id: int
    scan_version: int
    # schema v38 staged generation; None from an older worker
    scan_generation: Optional[str] = None
    subjects_version: int = 1
    subjects: list[VideoSubjectSpec] = []
    analysis: Optional[dict] = None
    model: Optional[str] = None
    model_version: Optional[str] = None


class VideoDescribeResult(BaseModel):
    """One video's ``video-describe`` result (docs/plans/video-support.md
    step 5): the description of what happens over the clip, from the K
    keyframes of scan ``scan_version``. Provenance per result (the effective
    `video`-role model)."""
    photo_id: int
    description: str
    scan_version: Optional[int] = None
    scan_generation: Optional[str] = None
    model: Optional[str] = None
    model_version: Optional[str] = None


class PeopleBindResult(BaseModel):
    """One photo's ``people-bind`` result (docs/plans/description-names.md):
    which spans of the RAW description are which face boxes. Label-free.
    ``description_sha`` pins the text the worker read; the server re-validates
    every slot against the CURRENT description and faces. ``slots == []`` is a
    result ("looked, nothing bindable"). ``method`` is ``rule`` (no model ran,
    ``model`` is "rule") or ``vlm``."""
    photo_id: int
    description_sha: str
    slots: list[dict] = []
    method: str = "vlm"
    model: Optional[str] = None
    model_version: Optional[str] = None


class BodiesResult(BaseModel):
    """One photo's ``bodies`` result (schema v43, docs/plans/people-context-describe.md):
    every person box with its matched keypoints and facing. ``bodies == []`` is a
    clean "nobody detected" (terminal, like faces); a detection error comes as a
    failure, never as ``[]``."""
    photo_id: int
    bodies: list[dict] = []
    detector_version: int = 1


class FailedResult(BaseModel):
    """A photo the WORKER tried and could not process — an unloadable image, a
    detection or verification that raised. Spends one attempt on the server
    (so the MAX_PROCESS_ATTEMPTS cap retires a poison photo) and writes no
    output column. Worker-side TIMEOUTS are not failures: the worker omits
    those from the payload entirely so they are retried at no cost.
    """
    photo_id: int
    error: Optional[str] = None


class SubmitRequest(BaseModel):
    batch_id: str
    pass_type: str
    clip_results: Optional[list[ClipResult]] = None
    face_results: Optional[list[FaceResult]] = None
    quality_results: Optional[list[QualityResult]] = None
    describe_results: Optional[list[DescribeResult]] = None
    tags_results: Optional[list[TagsResult]] = None
    verify_results: Optional[list[VerifyResult]] = None
    category_content_results: Optional[list[CategoryContentResult]] = None
    category_visual_results: Optional[list[CategoryVisualResult]] = None
    keywords_results: Optional[list[KeywordsResult]] = None
    aesthetics_results: Optional[list[AestheticsResult]] = None
    # video-probe (schema v35). Optional, so older workers are unaffected.
    video_probe_results: Optional[list[VideoProbeResult]] = None
    # video-proxy (schema v39). Optional, so older workers are unaffected.
    video_proxy_results: Optional[list[VideoProxyResult]] = None
    # video-scan (schema v35/v36). Optional, so older workers are unaffected.
    video_scan_results: Optional[list[VideoScanResult]] = None
    # video-subjects (schema v37). Optional, so older workers are unaffected.
    video_subjects_results: Optional[list[VideoSubjectsResult]] = None
    # video-describe (step 5). Optional, so older workers are unaffected.
    video_describe_results: Optional[list[VideoDescribeResult]] = None
    # people-bind (schema v41). Optional, so older workers are unaffected.
    people_bind_results: Optional[list[PeopleBindResult]] = None
    # bodies (schema v43). Optional, so older workers are unaffected.
    bodies_results: Optional[list[BodiesResult]] = None
    # Genuine per-photo failures, separate from the per-pass result lists so
    # the payload stays backward compatible in BOTH directions: an older
    # server ignores the unknown field (pydantic's default) and behaves as it
    # always did, and an older worker simply never sends it. Folding failures
    # into the result rows instead (aesthetic_score=None, a verify
    # status="error") would 422 against an old QualityResult, or be written as
    # a real verification by an old verify branch.
    failures: Optional[list[FailedResult]] = None
    # Model provenance for describe/tags/verify — logged to the generations
    # table. Optional so older workers still submit cleanly.
    model: Optional[str] = None
    model_version: Optional[str] = None


# ---------------------------------------------------------------------------
# Scope resolution
# ---------------------------------------------------------------------------

# A scope resolved from a broad filter (a whole camera model, a frequent
# person) can be tens of thousands of ids. get_unprocessed_photos binds each
# scope id as a SQL parameter, so a large scope would blow past
# SQLITE_MAX_VARIABLE_NUMBER (32766 on a default-compiled libsqlite3). Chunk the
# scope below that so queue reads stay valid regardless of scope size. Normal
# directory/collection/date-range scopes are far smaller and never chunk.
_SCOPE_CHUNK = 20000


def _unprocessed_scoped(db, pass_type, scope_ids, limit, commit_cleanup):
    """get_unprocessed_photos with large-scope chunking. Chunks are disjoint id
    ranges, each excluding already-claimed photos, so we accumulate up to `limit`
    fresh rows across chunks."""
    if not scope_ids or len(scope_ids) <= _SCOPE_CHUNK:
        return db.get_unprocessed_photos(
            pass_type=pass_type, photo_ids=scope_ids, limit=limit,
            commit_cleanup=commit_cleanup)
    out: list = []
    for i in range(0, len(scope_ids), _SCOPE_CHUNK):
        chunk = scope_ids[i:i + _SCOPE_CHUNK]
        out.extend(db.get_unprocessed_photos(
            pass_type=pass_type, photo_ids=chunk, limit=limit - len(out),
            commit_cleanup=commit_cleanup))
        if len(out) >= limit:
            break
    return out[:limit]


def _count_scoped(db, pass_type, scope_ids):
    """count_unprocessed_photos with the same large-scope chunking."""
    if not scope_ids or len(scope_ids) <= _SCOPE_CHUNK:
        return db.count_unprocessed_photos(pass_type, photo_ids=scope_ids)
    return sum(
        db.count_unprocessed_photos(pass_type, photo_ids=scope_ids[i:i + _SCOPE_CHUNK])
        for i in range(0, len(scope_ids), _SCOPE_CHUNK))


def _resolve_scope_ids(db, collection_id, directory, filters):
    """Collapse the mutually-exclusive scoping inputs into a flat photo-id list
    (or None = whole library). Precedence: collection > directory > filters.

    `filters` is the structured filter set (_build_filter_sql vocabulary). An
    empty dict, or one whose keys don't build any clause, is treated as
    "no scope" (whole library) rather than an all-rows IN list. Raises 404 when
    a scope is requested but matches zero photos.

    `filters={"catchup": true}` is NOT part of the search vocabulary: it means
    "every photo in an unfinished ingest batch" (ingest_batches.catchup_photo_ids)
    and never reaches _build_filter_sql. Combined with a collection, a directory
    or any other truthy filter key it is a 400 — never silently widened/narrowed.
    A falsy `catchup` key is dropped and the rest resolves as before.
    """
    if isinstance(filters, dict) and "catchup" in filters:
        if filters.get("catchup"):
            others = [k for k, v in filters.items() if k != "catchup" and v]
            if collection_id is not None or directory is not None or others:
                raise HTTPException(
                    400, "catchup cannot be combined with collection_id, "
                         "directory or other filters")
            from .ingest_batches import catchup_photo_ids
            ids = catchup_photo_ids(db)
            if not ids:
                raise HTTPException(404, "No unfinished batches to catch up")
            return ids
        filters = {k: v for k, v in filters.items() if k != "catchup"}
    if collection_id is not None:
        ids = db.get_collection_photo_ids(collection_id)
        if not ids:
            raise HTTPException(404, f"Collection {collection_id} has no photos")
        return ids
    if directory is not None:
        ids = db.get_directory_photo_ids(directory)
        if not ids:
            raise HTTPException(404, f"No photos found in directory {directory}")
        return ids
    if filters:
        from .tools import _build_filter_sql  # local import: keeps CLIP/torch out of import path
        where, params = _build_filter_sql(db, filters, default_media="any")
        if where == "1":
            return None  # no recognized filter key → whole library
        ids = [r[0] for r in db.conn.execute(
            f"SELECT id FROM photos WHERE {where}", params).fetchall()]
        if not ids:
            raise HTTPException(404, "No photos match the given filters")
        return ids
    return None


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

# How many times claim-batch re-looks when another worker took the candidates
# between the unlocked scan and the locked claim. Bounded so a pathological
# fleet can't spin here; exceeding it reports contended=True, never "empty".
_CLAIM_RACE_RETRIES = 3


def _is_catchup(filters) -> bool:
    return isinstance(filters, dict) and bool(filters.get("catchup"))


@router.post("/claim-batch")
def claim_batch(req: ClaimRequest):
    """Claim a batch of unprocessed photos for a given pass type.

    Returns photo metadata + download URLs. The claim expires after ttl_minutes.
    """
    with _get_db() as db:
        # Scope to collection, directory, or a structured filter set if requested
        scope_ids = _resolve_scope_ids(
            db, req.collection_id, req.directory, req.filters)
        scope_key = {"scope": "catchup"} if _is_catchup(req.filters) else {}

        # Two phases, so the SQLite WRITER LOCK is never held across the scan.
        #
        # This used to be one BEGIN IMMEDIATE wrapped around the whole thing:
        # take the writer lock, run the (slow, NOT-IN) unprocessed scan, claim,
        # commit. That serialized every other writer on the box behind a scan
        # — and a fleet polling an EMPTY queue paid the full price for nothing.
        # Measured consequences on 2026-09-13: POST /api/faces/{id}/assign
        # returning 500 "database is locked", 250 collection inserts taking
        # ~30 minutes, and an overnight ingest moving 2,040 files while writing
        # ZERO rows.
        #
        # Phase 1 (NO LOCK) finds candidates. The common case — nothing to do —
        # now returns without ever acquiring the writer lock.
        # Phase 2 takes the lock only when there is work, and re-checks just
        # those few ids (an indexed lookup on <= limit rows, not a scan) before
        # inserting the claim. That re-check is what preserves the invariant the
        # original BEGIN IMMEDIATE existed for: two workers must never claim the
        # same photo and both download it.
        photos = None
        batch_id = None
        for _attempt in range(_CLAIM_RACE_RETRIES):
            candidates = _unprocessed_scoped(
                db, req.pass_type, scope_ids, req.limit, commit_cleanup=True)
            if not candidates:
                # Genuinely empty. This is the ONLY path that reports no work,
                # which matters: the worker retires a pass on an empty queue,
                # so a lost race must never look like one.
                return JSONResponse({"batch_id": None, "pass_type": req.pass_type,
                                     "photos": [], **scope_key})

            cand_ids = [p["id"] for p in candidates]
            db.conn.execute("BEGIN IMMEDIATE")
            try:
                # Re-verify inside the lock, scoped to the candidates only.
                confirmed = db.get_unprocessed_photos(
                    pass_type=req.pass_type, photo_ids=cand_ids,
                    limit=req.limit, commit_cleanup=False)
                if not confirmed:
                    # Another worker took them between the phases. NOT an empty
                    # queue — loop and look again rather than reporting no work.
                    db.conn.commit()
                    continue
                photos = confirmed
                batch_id = db.claim_photos(
                    worker_id=req.worker_id,
                    pass_type=req.pass_type,
                    photo_ids=[p["id"] for p in confirmed],
                    ttl_minutes=req.ttl_minutes,
                    commit=False,
                )
                db.conn.commit()
                break
            except Exception:
                db.conn.rollback()
                raise
        if photos is None:
            # Lost the race every attempt — heavy contention, not an empty
            # queue. Report "no batch" without the empty-queue semantics by
            # telling the worker explicitly that it was contended.
            return JSONResponse({"batch_id": None, "pass_type": req.pass_type,
                                 "photos": [], "contended": True, **scope_key})

        # Count how many remain unclaimed after this batch. Uses a COUNT(*)
        # rather than materializing every unprocessed row — with N concurrent
        # workers a full-queue scan per claim turned into ReadTimeout cascades
        # on large libraries. The count doesn't subtract active claims, so the
        # value is slightly inflated, but it's purely informational (worker
        # logs it; no decision is made on it).
        remaining = _count_scoped(db, req.pass_type, scope_ids)

        # Fetch description for every claimed photo in one query so text-only
        # passes (category-content, keywords) can run without downloading image bytes.
        photo_id_list = [p["id"] for p in photos]
        placeholders = ",".join("?" * len(photo_id_list))
        desc_rows = db.conn.execute(
            f"SELECT p.id, p.description, p.media_type, vm.duration_s "
            f"FROM photos p LEFT JOIN video_meta vm ON vm.photo_id = p.id "
            f"WHERE p.id IN ({placeholders})",
            photo_id_list,
        ).fetchall()
        desc_by_id = {row["id"]: row for row in desc_rows}

        result_photos = []
        for p in photos:
            d = desc_by_id.get(p["id"])
            result_photos.append({
                "id": p["id"],
                "filepath": p["filepath"],
                "filename": Path(p["filepath"]).name,
                "description": d["description"] if d else None,
                # video-support step 3: the video passes size their work by
                # the probe's duration (sampling rate, segment schedule).
                "media_type": d["media_type"] if d else None,
                "duration_s": d["duration_s"] if d else None,
            })
            if req.pass_type == "video-subjects":
                # Step 3b: the segment manifest (keyframe names, times,
                # per-segment face boxes) and the face tracks the worker
                # joins the VLM boxes to — so it never needs a second call.
                from .video_subjects_store import subjects_input
                result_photos[-1]["subjects_input"] = subjects_input(db.conn, p["id"])
            elif req.pass_type == "video-proxy":
                # The stored probe, so the worker builds the transcode
                # (rotation, HDR transfer, interlacing, audio) without a
                # second ffprobe over the network.
                vm = db.conn.execute(
                    "SELECT codec, container, width, height, has_audio, duration_s, "
                    "probe_json FROM video_meta WHERE photo_id = ?", (p["id"],)).fetchone()
                result_photos[-1]["proxy_input"] = dict(vm) if vm else None
            elif req.pass_type == "people-bind":
                # Label-free input: description + the faces that would be
                # drawn (ids, boxes, scores) + subject boxes. NO names.
                from .people_bind_store import claim_input
                result_photos[-1]["people_bind_input"] = claim_input(db.conn, p["id"])
            elif req.pass_type == "video-describe":
                # Step 5: the K keyframes of the current scan + the subjects
                # timeline with person names resolved NOW (a /faces relabel
                # must reach the next description, so names are never cached).
                from .video_describe_store import describe_input
                result_photos[-1]["describe_input"] = describe_input(db.conn, p["id"])

        return {**ClaimResponse(
            batch_id=batch_id,
            pass_type=req.pass_type,
            photos=result_photos,
            remaining=remaining,
        ).model_dump(), **scope_key}


# ---------------------------------------------------------------------------
# Submit bookkeeping — an attempt is only spent when the result was PERSISTED
# ---------------------------------------------------------------------------

class _SubmitOutcome:
    """Separates "this photo is done" from "the SERVER could not write it".

    `mark_processed` UPSERT-increments `worker_processed.attempts`, and the
    claim path stops claiming a photo at MAX_PROCESS_ATTEMPTS. So counting a
    server-side write failure as an attempt punishes the PHOTO for the
    server's problem: a handful of unlucky lock collisions permanently
    abandons a perfectly good photo and throws away the GPU work each time.
    Observed 2026-09-20 — two sharp, ordinary photos reached attempts=5 for
    'category-visual' with `visual_tags` still NULL, while the errors table
    logged `database is locked` for their batch-mates at the same second
    (the nightly maintenance sweep held the write lock past the 60 s
    busy_timeout).

    An attempt is spent only when the result was actually persisted, or when
    the WORKER reported a genuine per-photo outcome (no description, no
    faces, an empty tag list). A DB write that raised defers instead: the
    photo keeps its attempt count and is reclaimed on a later pass.
    """

    def __init__(self):
        self.written = 0
        self.processed: list[int] = []
        self.deferred: list[int] = []
        # Subset of `processed` whose outcome is FINAL on the first try — a
        # clean faces run that found nobody. Marked straight to the attempts
        # cap instead of +1 (see db.mark_processed(terminal=True)).
        self.terminal: set[int] = set()

    def persisted(self, photo_id: int):
        """This photo's outcome is final — spend an attempt on it."""
        if photo_id not in self.deferred and photo_id not in self.processed:
            self.processed.append(photo_id)

    def finished_empty(self, photo_id: int):
        """A clean run with nothing to record — retire it in ONE submit."""
        self.persisted(photo_id)
        if photo_id in self.processed:
            self.terminal.add(photo_id)

    def defer(self, photo_id: int):
        """A transient lock — do NOT spend an attempt; it comes back around."""
        if photo_id in self.processed:
            self.processed.remove(photo_id)
        if photo_id not in self.deferred:
            self.deferred.append(photo_id)

    def failed(self, photo_id: int):
        """A repeatable failure — spend the attempt so the cap bounds it.

        Beats a deferral for the same photo (a photo whose payload is broken
        will break again, and only the attempt cap can stop the loop).
        """
        if photo_id in self.deferred:
            self.deferred.remove(photo_id)
        self.terminal.discard(photo_id)
        if photo_id not in self.processed:
            self.processed.append(photo_id)

    def commit_failed(self, transient: bool):
        """The batch COMMIT raised, so the final flush did not land.

        A transient lock defers everything — the work is intact and comes
        back. Anything else (disk full, read-only FS, corruption) is not
        going to fix itself batch-over-batch, so the attempt is still spent:
        the 3-attempt cap is the only thing that stops the fleet re-claiming
        the same photos forever.
        """
        self.written = 0
        if transient:
            for pid in self.processed:
                if pid not in self.deferred:
                    self.deferred.append(pid)
            self.processed = []

    def status(self) -> str:
        if not self.deferred:
            return "ok"
        return "partial" if self.processed or self.written else "deferred"


# Only a TRANSIENT lock earns a free retry. Deferring anything else would
# uncap the pass: a deterministically-failing photo would never reach
# MAX_PROCESS_ATTEMPTS, be re-claimed every TTL forever, and pay for a model
# run each cycle — exactly the pathology CLAUDE.md documents for the formerly
# un-capped `clip` pass ("workers churn at ~290% CPU and queue_depth.clip never reaches
# 0"). `faces` is the worst case: its claim predicate is NOT EXISTS(faces) AND
# attempts < MAX with no column to heal it, and a malformed payload (a short
# bbox, a missing 'encoding', a non-512 vector) raises BEFORE any INSERT, so
# nothing is written AND nothing is marked. DO NOT widen this back to a bare
# `except Exception` defer.
_TRANSIENT_DB_MARKERS = ("locked", "busy")


def _is_transient_db_error(exc: BaseException) -> bool:
    """True only for SQLite contention — a lock we should simply wait out.

    Shared by the per-row, batch-commit and mark_processed paths so their
    classifications cannot drift apart.
    """
    if not isinstance(exc, sqlite3.OperationalError):
        return False
    msg = str(exc).lower()
    return any(marker in msg for marker in _TRANSIENT_DB_MARKERS)


def _read_derive_row(db, photo_id: int):
    """The EXIF columns `visual_tags_derive` needs, plus the photo's CURRENT
    `visual_tags` — a re-tag has to carry its frozen terms across."""
    from .visual_tags_derive import DERIVE_COLUMNS

    return db.conn.execute(
        f"SELECT {', '.join(DERIVE_COLUMNS)}, visual_tags FROM photos WHERE id=?",
        (photo_id,),
    ).fetchone()


def _merge_visual_tags(db, photo_id: int, perceived) -> list:
    """Apply the derived capture-fact merge to one category-visual answer.

    Reads the photo's EXIF here, on the authoritative writer, because that is
    the only place it exists — the worker has the pixels and nothing else.

    A TRANSIENT lock on that read is re-raised so `_record_write_failure`
    defers the photo. Swallowing it would write the row strip-only — derived
    tags silently absent — spend the attempt and mark the photo processed,
    leaving it permanently under-derived with no trace. That is exactly the
    failure 50003c2 fixed for writes; reads need the same rule.

    A row that has vanished, or a genuinely broken read, degrades to
    strip-only: the bogus capture facts still go and nothing is invented.
    """
    from .visual_tags_derive import merge_tags, merge_vlm_answer

    try:
        row = _read_derive_row(db, photo_id)
    except sqlite3.Error as e:
        if _is_transient_db_error(e):
            raise
        logger.error("Could not read EXIF for photo %s — writing visual_tags "
                     "WITHOUT its derived capture facts: %s", photo_id, e)
        row = None
    if row is None:
        return merge_tags(perceived, [])
    existing = row["visual_tags"]
    if existing is None:
        # Queued by a clear: the frozen terms were stashed before the column
        # was nulled (db.stash_frozen_visual_tags). A transient lock here is
        # re-raised by the caller's handler, like the EXIF read above.
        from .db import carried_frozen_visual_tags
        existing = carried_frozen_visual_tags(db.conn, photo_id)
    return merge_vlm_answer(perceived, row, existing=existing)


def _perceived_only(tags) -> list:
    """The half of a merged array that the VLM actually produced."""
    from .visual_tags_derive import PERCEIVED_VOCABULARY

    perceived = set(PERCEIVED_VOCABULARY)
    return [t for t in (tags or []) if t in perceived]


def _record_write_failure(db, outcome: _SubmitOutcome, pass_type: str,
                          photo_id: int, exc: Exception):
    """Handle one photo whose DB write raised, and never lose the reason.

    A transient lock defers (no attempt spent). Any other error counts the
    attempt, exactly as before this file learned to defer at all, so the
    3-attempt cap still bounds a repeatable failure.
    """
    if _is_transient_db_error(exc):
        logger.warning("Failed to store %s for photo %s — deferring for retry: %s",
                       pass_type, photo_id, exc)
        outcome.defer(photo_id)
    else:
        logger.warning("Failed to store %s for photo %s — counting the attempt "
                       "(not a lock, so retrying would not help): %s",
                       pass_type, photo_id, exc)
        outcome.failed(photo_id)
    try:
        db.log_error(pass_type, str(photo_id), str(exc))
    except Exception as log_exc:
        # The conditions that break the write (a locked DB) are exactly the
        # ones that break logging it, so a bare `except: pass` here made the
        # reason vanish precisely when it mattered.
        logger.warning("Could not log the %s error for photo %s (%s); "
                       "original error was: %s", pass_type, photo_id, log_exc, exc)


def _commit_batch(db, outcome: _SubmitOutcome, pass_type: str) -> bool:
    """Commit the pending batch; return True when the caller may mark its
    processed set.

    begin_batch defers the commit, so under write contention SQLITE_BUSY
    usually surfaces at COMMIT rather than at the UPDATE. What is knowable
    then is only that the FINAL flush did not land: rows written before an
    intermediate flush — or before a `db.log_error` call, which commits
    unconditionally — may well be on disk. That is harmless either way, since
    a landed-but-unmarked row is simply not re-claimed by a column-guarded
    predicate.

    A transient lock defers the whole batch (nothing marked — the work is
    intact and comes back). Any OTHER commit failure (disk full, read-only
    FS, corruption) is not going to resolve batch-over-batch, so the attempt
    is still counted: re-claiming is unavoidable for a column-guarded pass,
    but the 3-attempt cap is the only thing that bounds the loop.
    """
    try:
        db.end_batch()
        return True
    except Exception as e:
        # Leaves the connection usable rather than stuck in batch mode with an
        # open transaction (and stops close() re-raising the same error).
        db.abort_batch()
        transient = _is_transient_db_error(e)
        n = len(outcome.processed) + len(outcome.deferred)
        if transient:
            logger.warning("Batch commit failed for pass %s under contention — "
                           "nothing marked processed, %d result(s) deferred: %s",
                           pass_type, n, e)
        else:
            logger.error("Batch commit failed for pass %s and it is NOT a lock — "
                         "the final flush did not land for %d result(s); counting "
                         "the attempt so the fleet cannot loop on it: %s",
                         pass_type, n, e)
        try:
            db.log_error(pass_type, "batch", f"batch commit failed: {e}")
        except Exception as log_exc:
            logger.warning("Could not log the %s batch-commit failure (%s); "
                           "original error was: %s", pass_type, log_exc, e)
        outcome.commit_failed(transient)
        return not transient


def _mark_processed(db, outcome: _SubmitOutcome, pass_type: str,
                    skip: set[int] | None = None):
    """Spend one attempt per finished photo.

    `skip` names finished photos whose output row is its own marker and so
    need no ledger write (clip's stored embeddings). They still count as
    processed in the response.

    If this write itself fails the attempt cannot be recorded at all — the
    one case that really can loop, since the photo comes back unmarked every
    TTL. Nothing here can fix an unwritable DB, so say so loudly.
    """
    skip = skip or set()
    marks = [p for p in outcome.processed if p not in skip]
    if not marks:
        return
    terminal = [p for p in marks if p in outcome.terminal]
    counted = [p for p in marks if p not in outcome.terminal]
    try:
        if counted:
            db.mark_processed(counted, pass_type)
        if terminal:
            db.mark_processed(terminal, pass_type, terminal=True)
    except Exception as e:
        log = logger.warning if _is_transient_db_error(e) else logger.error
        log("Could not mark %d photo(s) processed for pass %s — their attempt "
            "was NOT recorded and they will be reclaimed; if this is not a "
            "lock the DB is unwritable and the fleet will keep retrying: %s",
            len(marks), pass_type, e)
        for pid in marks:
            outcome.defer(pid)


def _record_worker_failures(db, outcome: _SubmitOutcome, pass_type: str,
                            failures: list[FailedResult], origin: str = "worker"):
    """Spend one attempt per photo the WORKER could not process.

    This is a real per-photo outcome, not a server-side write failure, so it
    is never deferred — deferring would uncap the pass (see
    `_TRANSIENT_DB_MARKERS`). Runs BEFORE `begin_batch`, because `log_error`
    commits unconditionally.

    `origin` prefixes the `index_errors` message. The server's own verdict on
    an answer (category grounding) is the same kind of outcome — the ANSWER is
    unusable — and goes through here as "server".
    """
    for f in failures:
        logger.warning("%s reported %s failure for photo %s: %s",
                       origin.capitalize(), pass_type, f.photo_id, f.error)
        outcome.failed(f.photo_id)
        try:
            db.log_error(pass_type, str(f.photo_id),
                         f"{origin}: {f.error or 'failed'}")
        except Exception as log_exc:
            logger.warning("Could not log the worker-reported %s failure for "
                           "photo %s (%s)", pass_type, f.photo_id, log_exc)


_GROUND_READ_CHUNK = 500


def _raw_category_answer(r: CategoryContentResult) -> list[str]:
    """The list as the model answered it: the worker's pre-grounding
    `raw_categories` when sent, else the list it submitted."""
    return list(r.raw_categories or r.categories or [])


def _ground_category_results(db, outcome: _SubmitOutcome,
                             results: list[CategoryContentResult]) -> dict[int, list[str]]:
    """Re-ground category-content answers against the CURRENT description.

    The worker grounds its own answer (`describe.extract_categories_from_
    description`), but the server repeats it with the one shared rule
    (`category_grounding.ground`) because it holds state the worker cannot
    guarantee: an older worker that predates grounding, a description
    rewritten by verify / re-describe between claim and submit, an M28 re-run.
    Same precedent as `_merge_visual_tags`. Idempotent, so a grounded answer
    passes through unchanged.

    Returns {photo_id: categories to write}. A photo whose answer is a
    vocabulary recitation, or whose non-empty answer grounding would empty, is
    absent from the map and recorded as a failure (one attempt, an
    `index_errors` row, the column stays NULL) — the server never retries.

    Runs BEFORE `begin_batch`: `db.log_error` commits unconditionally and
    would otherwise flush a half-written batch.

    When the worker sent `raw_categories` (its answer before grounding), that
    is what gets grounded here, so the server's current rules decide; the
    caller logs the pre-grounding list as `category-content-raw` whenever
    grounding changed it (`_raw_category_answer`).

    A NULL description stores the list unchanged (nothing to judge against).
    A transient lock on the read defers every result in the batch (no attempt
    spent); any other read error degrades to storing the lists as submitted,
    since a current worker has already grounded them.
    """
    from .category_grounding import ground, recitation_stats

    ids = sorted({r.photo_id for r in results})
    descriptions: dict[int, Optional[str]] = {}
    try:
        for i in range(0, len(ids), _GROUND_READ_CHUNK):
            part = ids[i:i + _GROUND_READ_CHUNK]
            ph = ",".join("?" * len(part))
            for row in db.conn.execute(
                    f"SELECT id, description FROM photos WHERE id IN ({ph})", part):
                descriptions[row[0]] = row[1]
    except sqlite3.Error as e:
        if _is_transient_db_error(e):
            logger.warning("Could not read descriptions to ground %d category-content "
                           "result(s) — deferring them: %s", len(results), e)
            for r in results:
                outcome.defer(r.photo_id)
            return {}
        logger.error("Could not read descriptions to ground category-content — "
                     "storing the submitted lists UNGROUNDED: %s", e)
        return {r.photo_id: list(r.categories or []) for r in results}

    keep: dict[int, list[str]] = {}
    rejected: list[FailedResult] = []
    for r in results:
        cats = list(r.categories or [])
        desc = descriptions.get(r.photo_id)
        if not cats or not desc:
            keep[r.photo_id] = cats
            continue
        cats = _raw_category_answer(r)
        g = ground(desc, cats)
        if g.recitation:
            st = recitation_stats(desc, cats)
            rejected.append(FailedResult(
                photo_id=r.photo_id,
                error=(f"category-content: vocabulary recitation ({len(cats)} "
                       f"categories, {st['unsupported_obj']} unsupported)")))
        elif not g.kept:
            rejected.append(FailedResult(
                photo_id=r.photo_id,
                error=(f"category-content: no grounded categories "
                       f"(dropped {', '.join(g.dropped)})")))
        else:
            if g.dropped:
                logger.info("Grounded category-content for photo %s: kept %d, "
                            "dropped %d (%s)", r.photo_id, len(g.kept),
                            len(g.dropped), "; ".join(
                                f"{t}: {why}" for t, why in g.dropped.items()))
            keep[r.photo_id] = g.kept
    if rejected:
        _record_worker_failures(db, outcome, "category-content", rejected,
                                origin="server")
    return keep


@router.post("/submit-results")
def submit_results(req: SubmitRequest):
    """Submit processing results for a claimed batch.

    Results are written directly to the main DB.
    The claim is released after successful write.

    A photo is only marked processed (which spends one of its
    MAX_PROCESS_ATTEMPTS) when its result was persisted or the worker
    reported a genuine per-photo outcome. Server-side write failures come
    back in `deferred` / `deferred_photo_ids` and the photo stays claimable.
    """
    with _get_db() as db:
        # Check if the claim exists — accept results even if expired, since the
        # worker already did the work and discarding it wastes compute.
        active_row = db.conn.execute(
            "SELECT * FROM worker_claims WHERE batch_id = ? AND expires_at > datetime('now')",
            (req.batch_id,),
        ).fetchone()
        if not active_row:
            # Check if the row exists but expired (vs. already cleaned up)
            any_row = db.conn.execute(
                "SELECT * FROM worker_claims WHERE batch_id = ?",
                (req.batch_id,),
            ).fetchone()
            if any_row:
                logger.warning(f"Claim {req.batch_id} expired but accepting results (work already done)")
            else:
                logger.warning(f"Claim {req.batch_id} expired and was cleaned up, but accepting results anyway")

        outcome = _SubmitOutcome()
        video_scan_details = None

        if req.failures:
            _record_worker_failures(db, outcome, req.pass_type, req.failures)

        if req.pass_type == "clip":
            embedded: set[int] = set()
            db.begin_batch(batch_size=100)
            for r in req.clip_results or []:
                try:
                    db.add_clip_embedding(r.photo_id, r.embedding)
                    outcome.written += 1
                    outcome.persisted(r.photo_id)
                    embedded.add(r.photo_id)
                except Exception as e:
                    _record_write_failure(db, outcome, "clip", r.photo_id, e)
            committed = _commit_batch(db, outcome, "clip")
            # A stored embedding is its own marker, so success is NOT written
            # to the ledger (clip is the highest-volume pass; that would be a
            # row per photo on the N100 for nothing). Only a FAILURE spends an
            # attempt — a worker-reported one (unloadable image) or a
            # non-lock write error — so an unloadable file is retired by
            # MAX_PROCESS_ATTEMPTS instead of heading every claim forever.
            # clear-pass deletes clip ledger rows, so a re-embed starts clean.
            if committed:
                _mark_processed(db, outcome, "clip", skip=embedded)

        elif req.pass_type == "faces":
            face_results = req.face_results or []
            db.begin_batch(batch_size=50)
            for r in face_results:
                failed = False
                if not r.faces:
                    # A clean detection run that found nobody. There is no
                    # output row to prove it, so it is marked straight to the
                    # attempts cap: re-detecting the same empty photo twice
                    # more wasted ~136k InsightFace runs library-wide. The
                    # worker reports a detection ERROR via `failures`, never as
                    # an empty list (see worker._process_faces).
                    outcome.finished_empty(r.photo_id)
                    continue
                for face in r.faces:
                    try:
                        db.add_face(
                            photo_id=r.photo_id,
                            bbox=tuple(face["bbox"]),
                            encoding=face["encoding"],
                            det_score=face.get("det_score"),
                        )
                        outcome.written += 1
                    except Exception as e:
                        failed = True
                        _record_write_failure(db, outcome, "faces", r.photo_id, e)
                if not failed:
                    outcome.persisted(r.photo_id)
            committed = _commit_batch(db, outcome, "faces")

            # New faces land with cluster_id=NULL. Global clustering is a
            # separate, on-demand step via `photosearch recluster-faces` —
            # per-batch clustering would collide IDs across batches and
            # fragment the same person across many pseudo-clusters.

            # Mark every photo whose faces landed; photos with none go
            # straight to the cap (terminal), worker failures spend one.
            if committed:
                _mark_processed(db, outcome, "faces")

        elif req.pass_type == "quality":
            db.begin_batch(batch_size=100)
            for r in req.quality_results or []:
                try:
                    updates = {"aesthetic_score": r.aesthetic_score}
                    if r.aesthetic_concepts:
                        updates["aesthetic_concepts"] = r.aesthetic_concepts
                    db.update_photo(r.photo_id, **updates)
                    outcome.written += 1
                    outcome.persisted(r.photo_id)
                except Exception as e:
                    _record_write_failure(db, outcome, "quality", r.photo_id, e)
            committed = _commit_batch(db, outcome, "quality")
            # Every persisted row spends an attempt. A full success leaves
            # both columns set, so the column test retires it regardless; the
            # attempt only matters for a concepts-only failure (score written,
            # aesthetic_concepts still NULL), which used to re-claim forever.
            if committed:
                _mark_processed(db, outcome, "quality")

        elif req.pass_type == "describe":
            describe_results = req.describe_results or []
            db.begin_batch(batch_size=100)
            for r in describe_results:
                if not r.description:
                    # The model returned nothing — a completed attempt. The
                    # worker omits true deferrals (timeouts) from the payload.
                    outcome.persisted(r.photo_id)
                    continue
                try:
                    db.update_photo(r.photo_id, description=r.description)
                    # A re-describe (M28, clear-pass) leaves categories /
                    # keywords / verification about the OLD text. A first
                    # describe has none, so this is a no-op there.
                    db.invalidate_description_dependents(r.photo_id)
                    db.log_generation(r.photo_id, "describe", r.description,
                                      req.model, req.model_version)
                    outcome.written += 1
                    outcome.persisted(r.photo_id)
                except Exception as e:
                    _record_write_failure(db, outcome, "describe", r.photo_id, e)
            committed = _commit_batch(db, outcome, "describe")
            # Mark all submitted photos as processed (including those with no description)
            if committed:
                _mark_processed(db, outcome, "describe")

        elif req.pass_type == "tags":
            tags_results = req.tags_results or []
            db.begin_batch(batch_size=100)
            for r in tags_results:
                if not r.tags:
                    outcome.persisted(r.photo_id)
                    continue
                try:
                    tags_json = json.dumps(r.tags)
                    db.update_photo(r.photo_id, tags=tags_json)
                    db.log_generation(r.photo_id, "tags", tags_json,
                                      req.model, req.model_version)
                    outcome.written += 1
                    outcome.persisted(r.photo_id)
                except Exception as e:
                    _record_write_failure(db, outcome, "tags", r.photo_id, e)
            committed = _commit_batch(db, outcome, "tags")
            # Mark all submitted photos as processed (including those with no tags)
            if committed:
                _mark_processed(db, outcome, "tags")

        elif req.pass_type == "verify":
            db.begin_batch(batch_size=100)
            for r in req.verify_results or []:
                try:
                    updates = {
                        "verified_at": r.verified_at,
                        "verification_status": r.status,
                        "hallucination_flags": r.hallucination_flags,
                    }
                    # If hallucinations were found and descriptions regenerated
                    if r.description:
                        updates["description"] = r.description
                    # r.tags (an older worker's re-tag) is deliberately
                    # dropped: it targeted the legacy `tags` column, NULL
                    # since the v23 split and read by nothing current.
                    db.update_photo(r.photo_id, **updates)
                    if r.description:
                        # categories/keywords came from the hallucinated text.
                        db.invalidate_description_dependents(
                            r.photo_id, include_verify=False)
                    # Log the regenerated description as a 'verify' generation —
                    # marks it as produced by the verify/regen pass, distinct
                    # from a first-pass describe.
                    if r.description:
                        db.log_generation(r.photo_id, "verify", r.description,
                                          req.model, req.model_version)
                    outcome.written += 1
                    outcome.persisted(r.photo_id)
                except Exception as e:
                    _record_write_failure(db, outcome, "verify", r.photo_id, e)
            committed = _commit_batch(db, outcome, "verify")
            if committed:
                _mark_processed(db, outcome, "verify")

        elif req.pass_type == "category-content":
            category_content_results = req.category_content_results or []
            # Before begin_batch: a rejected answer is logged via log_error,
            # which commits. Photos absent from `grounded` were recorded as a
            # failure or deferred there and are not written.
            grounded = _ground_category_results(db, outcome, category_content_results)
            db.begin_batch(batch_size=100)
            for r in category_content_results:
                if r.photo_id not in grounded:
                    continue
                cats = grounded[r.photo_id]
                try:
                    # Always persist the column. A successful-but-empty result
                    # writes '[]' so the photo is marked done in ONE pass (column
                    # is NOT NULL). Only a timeout/error defers, and the worker
                    # omits those from results. Provenance logged for non-empty
                    # only, and it is the GROUNDED list, so the stored column
                    # still equals its latest generation.
                    cats_json = json.dumps(cats)
                    db.update_photo(r.photo_id, categories=cats_json)
                    raw = _raw_category_answer(r)
                    if raw and raw != cats:
                        # What grounding removed stays measurable on data
                        # written after it shipped (evals/category_grounding_
                        # eval.py reads these). Absent = nothing was dropped.
                        db.log_generation(r.photo_id, "category-content-raw",
                                          json.dumps(raw), r.model, r.model_version)
                    if cats:
                        db.log_generation(r.photo_id, "category-content", cats_json,
                                          r.model, r.model_version)
                    outcome.written += 1
                    outcome.persisted(r.photo_id)
                except Exception as e:
                    _record_write_failure(db, outcome, "category-content", r.photo_id, e)
            committed = _commit_batch(db, outcome, "category-content")
            # Mark all submitted photos as processed (including those with no categories)
            if committed:
                _mark_processed(db, outcome, "category-content")

        elif req.pass_type == "category-visual":
            category_visual_results = req.category_visual_results or []
            db.begin_batch(batch_size=100)
            for r in category_visual_results:
                if r.visual_tags is None:
                    # No usable answer. Leave the column NULL so the photo is
                    # re-claimed, but spend the attempt so a REPEATABLE failure
                    # is retired by MAX_PROCESS_ATTEMPTS rather than looping
                    # forever (the CLIP-style infinite re-claim). Mirrors the
                    # aesthetics pass's empty-scores row.
                    outcome.persisted(r.photo_id)
                    continue
                try:
                    # The worker only ever saw the pixels, so its answer is the
                    # PERCEIVED half. The capture facts (long-exposure /
                    # low-light / panoramic / sharp / blurry) are decided HERE,
                    # from the photo's EXIF, and override whatever the model
                    # said — see photosearch/visual_tags_derive.py. The merge
                    # lives server-side because this is where the EXIF is.
                    merged = _merge_visual_tags(db, r.photo_id, r.visual_tags)
                    # Always persist the column ('[]' for empty) so a successful
                    # empty result marks done in one pass; only timeouts defer.
                    # An empty merge IS a legitimate result.
                    vtags_json = json.dumps(merged)
                    db.update_photo(r.photo_id, visual_tags=vtags_json)
                    # Provenance covers LLM artifacts only, so it records the
                    # PERCEIVED tags — what this model actually produced — not
                    # the merged array. Logging the merge would attribute
                    # `long-exposure` to llava when EXIF decided it.
                    perceived = _perceived_only(merged)
                    if perceived:
                        db.log_generation(r.photo_id, "category-visual",
                                          json.dumps(perceived),
                                          r.model, r.model_version)
                    outcome.written += 1
                    outcome.persisted(r.photo_id)
                except Exception as e:
                    _record_write_failure(db, outcome, "category-visual", r.photo_id, e)
            committed = _commit_batch(db, outcome, "category-visual")
            # Mark all submitted photos as processed (including those with no visual tags)
            if committed:
                _mark_processed(db, outcome, "category-visual")

        elif req.pass_type == "keywords":
            keywords_results = req.keywords_results or []
            db.begin_batch(batch_size=100)
            for r in keywords_results:
                try:
                    # Always persist the column ('[]' for empty) so a successful
                    # empty result marks done in one pass; only timeouts defer.
                    kw_json = json.dumps(r.keywords or [])
                    db.update_photo(r.photo_id, keywords=kw_json)
                    if r.keywords:
                        db.log_generation(r.photo_id, "keywords", kw_json,
                                          r.model, r.model_version)
                    outcome.written += 1
                    outcome.persisted(r.photo_id)
                except Exception as e:
                    _record_write_failure(db, outcome, "keywords", r.photo_id, e)
            committed = _commit_batch(db, outcome, "keywords")
            # Mark all submitted photos as processed (including those with no keywords)
            if committed:
                _mark_processed(db, outcome, "keywords")

        elif req.pass_type == "aesthetics":
            from .aesthetics import ALL_SUBATTRS, DIMENSIONS
            # Allowlist the aes_* scalar columns a client may set — update_photo
            # interpolates keys into SQL, so never trust arbitrary column names.
            allowed_score_cols = (
                {"aes_overall", "aes_technical_iqa", "aes_overall_iqa"}
                | {f"aes_{s}" for s in ALL_SUBATTRS}
                | {f"aes_{d}" for d in DIMENSIONS}
            )
            aesthetics_results = req.aesthetics_results or []
            now = db.conn.execute("SELECT datetime('now')").fetchone()[0]
            db.begin_batch(batch_size=100)
            for r in aesthetics_results:
                try:
                    fields = {k: v for k, v in (r.scores or {}).items()
                              if k in allowed_score_cols and v is not None}
                    if not fields or "aes_overall" not in fields:
                        # Nothing usable — a completed attempt, not a write
                        # failure (worker already omits deferrals, so this is a
                        # defensive guard, not the normal path).
                        outcome.persisted(r.photo_id)
                        continue
                    fields["aes_style"] = r.aes_style
                    fields["aes_style_tags"] = r.aes_style_tags
                    fields["aes_model"] = r.model
                    fields["aes_scored_at"] = now
                    # Subject-aware quality (v27) — additive; subject_boxes may be
                    # [] (no subject) with a NULL subject score.
                    if r.subject_boxes is not None:
                        fields["subject_boxes"] = r.subject_boxes
                        if r.aes_subject_overall is not None:
                            fields["aes_subject_overall"] = r.aes_subject_overall
                            fields["aes_subject"] = r.aes_subject
                            fields["aes_subject_model"] = r.model
                            fields["aes_subject_scored_at"] = now
                    db.update_photo(r.photo_id, **fields)
                    db.log_generation(
                        r.photo_id, "aesthetics",
                        json.dumps({"scores": fields.get("aes_overall"),
                                    "style": r.aes_style,
                                    "tags": r.aes_style_tags}),
                        r.model, r.model_version)
                    outcome.written += 1
                    outcome.persisted(r.photo_id)
                except Exception as e:
                    _record_write_failure(db, outcome, "aesthetics", r.photo_id, e)
            committed = _commit_batch(db, outcome, "aesthetics")
            if committed:
                _mark_processed(db, outcome, "aesthetics")

        elif req.pass_type == "video-probe":
            # One transaction PER VIDEO, not begin_batch: a result touches
            # video_meta, photos and the Live pairing, and a half-applied one
            # (meta written, date not) must never land. A probe ERROR is a
            # result like any other — stored, so the file is not re-probed.
            # A successful probe is its own marker (probe_version), so only
            # failures write the ledger (as clip).
            from .video_probe_store import apply_probe_result
            probed: set[int] = set()
            for r in req.video_probe_results or []:
                try:
                    apply_probe_result(db.conn, r.model_dump())
                    db.conn.commit()
                    outcome.written += 1
                    outcome.persisted(r.photo_id)
                    probed.add(r.photo_id)
                except Exception as e:
                    try:
                        db.conn.rollback()
                    except Exception:
                        pass
                    _record_write_failure(db, outcome, "video-probe", r.photo_id, e)
            _mark_processed(db, outcome, "video-probe", skip=probed)

        elif req.pass_type == "video-proxy":
            # The upload (PUT /api/videos/{id}/proxy) already installed the
            # file and recorded proxy_version — that column IS the marker, so
            # a confirmed result writes no ledger row (as video-probe). A
            # result the row does not confirm (the PUT never landed, or
            # landed an older version) spends the attempt: the cap must
            # bound a worker that keeps claiming and not uploading.
            proxied: set[int] = set()
            for r in req.video_proxy_results or []:
                try:
                    row = db.conn.execute(
                        "SELECT proxy_version FROM video_meta WHERE photo_id = ?",
                        (r.photo_id,)).fetchone()
                    if row is None or row[0] is None or int(row[0]) < int(r.proxy_version):
                        raise ValueError(f"no proxy v{r.proxy_version} on record for "
                                         f"video {r.photo_id} (upload missing?)")
                    outcome.written += 1
                    outcome.persisted(r.photo_id)
                    proxied.add(r.photo_id)
                except Exception as e:
                    _record_write_failure(db, outcome, "video-proxy", r.photo_id, e)
            _mark_processed(db, outcome, "video-proxy", skip=proxied)

        elif req.pass_type == "video-scan":
            # One transaction PER VIDEO (faces, encodings, tracks, CLIP,
            # video_meta, the hash and a ZIP's inner probe land together or
            # not at all). A stored scan_error is a result. Success is its own
            # marker (scan_version), so only failures write the ledger.
            from .video_api import frames_root
            from .video_scan_store import apply_scan_result, install_crops
            from .face_crop import face_crop_cache_dir
            scanned: set[int] = set()
            details = []
            for r in req.video_scan_results or []:
                try:
                    info = apply_scan_result(
                        db.conn, r.model_dump(),
                        crop_cache_dir=face_crop_cache_dir(db.db_path),
                        frames_root=frames_root(db.db_path))
                    db.conn.commit()
                    # Only now — the generation is promoted — do the staged
                    # posters and crops become visible.
                    posters = info.pop("_posters", None)
                    if posters:
                        from .video_api import install_posters
                        from . import web as _web
                        try:
                            install_posters(db.db_path, r.photo_id, posters[0], posters[1],
                                            thumb_dir=_web._ensure_thumb_dir(),
                                            preview_dir=_web._ensure_preview_dir())
                        except OSError as e:
                            logger.warning("video-scan %s: poster install failed: %s",
                                           r.photo_id, e)
                    install_crops(info.pop("_install", []))
                    outcome.written += 1
                    outcome.persisted(r.photo_id)
                    scanned.add(r.photo_id)
                    details.append(info)
                    if info.get("duplicate_of"):
                        logger.warning("video-scan %s: same SHA-256 as photo %s "
                                       "(left alone)", r.photo_id, info["duplicate_of"])
                except Exception as e:
                    try:
                        db.conn.rollback()
                    except Exception:
                        pass
                    _record_write_failure(db, outcome, "video-scan", r.photo_id, e)
            _mark_processed(db, outcome, "video-scan", skip=scanned)
            video_scan_details = details

        elif req.pass_type == "video-subjects":
            # One transaction PER VIDEO: the subject rows, the marker, the
            # analysis JSON and the generations row land together or not at
            # all. A result computed from a scan that has since been replaced
            # is DEFERRED (no attempt) — the predicate re-offers the video
            # against the current scan. Success is its own marker
            # (subjects_version), so only failures write the ledger.
            from .video_subjects_store import StaleSubjects, apply_subjects_result
            done_subj: set[int] = set()
            for r in req.video_subjects_results or []:
                try:
                    info = apply_subjects_result(db.conn, r.model_dump())
                    db.conn.commit()
                    outcome.written += 1
                    outcome.persisted(r.photo_id)
                    done_subj.add(r.photo_id)
                    if info.get("unmapped_face_ix"):
                        logger.warning("video-subjects %s: identity index(es) %s have no "
                                       "video_tracks row — stored without a face link",
                                       r.photo_id, info["unmapped_face_ix"])
                except StaleSubjects as e:
                    try:
                        db.conn.rollback()
                    except Exception:
                        pass
                    logger.warning("video-subjects: %s — deferring", e)
                    outcome.defer(r.photo_id)
                except Exception as e:
                    try:
                        db.conn.rollback()
                    except Exception:
                        pass
                    _record_write_failure(db, outcome, "video-subjects", r.photo_id, e)
            _mark_processed(db, outcome, "video-subjects", skip=done_subj)

        elif req.pass_type == "video-describe":
            # The description is its own marker (the claim predicate is
            # `description IS NULL`), so only failures write the ledger. A
            # new description re-queues what was derived from the old one —
            # categories / keywords; verify never runs on a video (D18), so
            # its columns are left alone.
            from .video_describe_store import is_stale
            db.begin_batch(batch_size=100)
            done_vd: set[int] = set()
            for r in req.video_describe_results or []:
                if is_stale(db.conn, r.photo_id, r.scan_version, r.scan_generation):
                    # Described from keyframes of a scan replaced since the
                    # claim: deferred (no attempt), re-offered if the column
                    # is still empty. Consistent with video-subjects.
                    logger.warning("video-describe %s: re-scanned since the claim — "
                                   "deferring", r.photo_id)
                    outcome.defer(r.photo_id)
                    continue
                try:
                    row = db.conn.execute("SELECT media_type FROM photos WHERE id = ?",
                                          (r.photo_id,)).fetchone()
                    if row is None or row[0] != "video":
                        raise ValueError(f"photo {r.photo_id} is not a video")
                    db.update_photo(r.photo_id, description=r.description)
                    db.invalidate_description_dependents(r.photo_id, include_verify=False)
                    db.log_generation(r.photo_id, "describe", r.description,
                                      r.model, r.model_version)
                    outcome.written += 1
                    outcome.persisted(r.photo_id)
                    done_vd.add(r.photo_id)
                except Exception as e:
                    _record_write_failure(db, outcome, "video-describe", r.photo_id, e)
            committed = _commit_batch(db, outcome, "video-describe")
            if committed:
                _mark_processed(db, outcome, "video-describe", skip=done_vd)

        elif req.pass_type == "people-bind":
            # Re-validated against NOW before anything is written: the text or
            # the faces may have changed since the claim. A stale sha DEFERS
            # (no attempt; it terminates because a description only changes
            # through describe / verify regen / video-describe, each capped by
            # its own attempts, and each change re-queues this pass). An
            # invalid binding is the worker's bad answer: one attempt +
            # index_errors, nothing written. Runs BEFORE begin_batch because
            # log_error commits.
            from .people_bind import InvalidBinding, validate_slots
            from .people_bind_store import current_state, store_row
            good: list = []
            bad: list[FailedResult] = []
            for r in req.people_bind_results or []:
                state = current_state(db.conn, r.photo_id)
                if state is None or not state[0]:
                    bad.append(FailedResult(photo_id=r.photo_id,
                                            error="photo gone or has no description"))
                    continue
                desc, face_ids = state
                from .people_bind import sha_of
                if sha_of(desc) != r.description_sha:
                    logger.warning("people-bind %s: description changed since the "
                                   "claim — deferring", r.photo_id)
                    outcome.defer(r.photo_id)
                    continue
                try:
                    validate_slots(desc, r.slots, face_ids)
                except InvalidBinding as e:
                    bad.append(FailedResult(photo_id=r.photo_id,
                                            error=f"invalid binding: {e}"))
                    continue
                good.append(r)
            if bad:
                _record_worker_failures(db, outcome, "people-bind", bad, origin="server")
            db.begin_batch(batch_size=100)
            done_pb: set[int] = set()
            for r in good:
                try:
                    slots_json = store_row(db.conn, r.photo_id, r.description_sha,
                                           r.slots, r.method, r.model, r.model_version)
                    # the row is its own marker; provenance of the model that RAN
                    if r.method == "vlm":
                        db.log_generation(r.photo_id, "people-bind", slots_json,
                                          r.model, r.model_version)
                    from . import description_audit
                    description_audit.record(
                        db.conn, r.photo_id, description_audit.BOUND,
                        {"method": r.method, "slots": len(r.slots), "model": r.model})
                    outcome.written += 1
                    outcome.persisted(r.photo_id)
                    done_pb.add(r.photo_id)
                except Exception as e:
                    _record_write_failure(db, outcome, "people-bind", r.photo_id, e)
            committed = _commit_batch(db, outcome, "people-bind")
            if committed:
                _mark_processed(db, outcome, "people-bind", skip=done_pb)

        elif req.pass_type == "bodies":
            # The rows are the marker. An empty list is a clean "nobody
            # detected": terminal, straight to the attempts cap (as faces).
            from .people_bind_store import store_bodies
            db.begin_batch(batch_size=100)
            done_b: set[int] = set()
            for r in req.bodies_results or []:
                if not r.bodies:
                    outcome.finished_empty(r.photo_id)
                    continue
                try:
                    outcome.written += store_bodies(db.conn, r.photo_id, r.bodies,
                                                    r.detector_version)
                    outcome.persisted(r.photo_id)
                    done_b.add(r.photo_id)
                except Exception as e:
                    _record_write_failure(db, outcome, "bodies", r.photo_id, e)
            committed = _commit_batch(db, outcome, "bodies")
            if committed:
                _mark_processed(db, outcome, "bodies", skip=done_b)

        # Log activity for the chart
        if outcome.written > 0:
            try:
                db.log_activity(req.pass_type, "index", outcome.written)
            except Exception as e:
                # Telemetry must never fail a submit that already landed.
                logger.warning("Could not log %s activity: %s", req.pass_type, e)

        # Release the claim — deferred photos must become claimable again.
        db.release_claim(req.batch_id)

        resp = {
            # `status` / `written` / `processed` / `batch_id` are what older
            # workers read; `deferred*` is additive.
            "status": outcome.status(),
            "written": outcome.written,
            "processed": len(outcome.processed),
            "batch_id": req.batch_id,
            "deferred": len(outcome.deferred),
            "deferred_photo_ids": outcome.deferred,
        }
        if video_scan_details is not None:
            # D13: carried labels and the ones that found no identity, plus
            # any duplicate SHA-256 — reported, never silently dropped.
            resp["video_scan"] = video_scan_details
        return resp


class RenewClaimRequest(BaseModel):
    batch_id: str
    ttl_minutes: int = 30


@router.post("/renew-claim")
def renew_claim(req: RenewClaimRequest):
    """Extend the TTL of an active claim (heartbeat)."""
    with _get_db() as db:
        if not db.renew_claim(req.batch_id, req.ttl_minutes):
            raise HTTPException(410, f"Claim {req.batch_id} expired or does not exist")
        return {"status": "ok", "batch_id": req.batch_id}


@router.post("/clear-claims")
def clear_claims():
    """Release every active worker claim immediately.

    Used when a worker fleet has crashed or hung and the photos it claimed
    should be reclaimable now rather than after the TTL expires. Live
    workers that submit afterward still have their results accepted —
    submit-results already tolerates expired/missing claims.
    """
    with _get_db() as db:
        cur = db.conn.execute("DELETE FROM worker_claims")
        cleared = cur.rowcount
        db.conn.commit()
        return {"status": "ok", "cleared": cleared}


class ClearPassRequest(BaseModel):
    pass_type: str
    collection_id: Optional[int] = None
    directory: Optional[str] = None
    filters: Optional[dict] = None  # structured filter set (_build_filter_sql)
    photo_ids: Optional[list[int]] = None


@router.post("/clear-pass")
def clear_pass(req: ClearPassRequest):
    """Clear processing state for a pass type, allowing re-processing.

    For faces: deletes face rows + worker_processed entries.
    For clip: deletes clip_embeddings rows.
    For quality/describe/tags: NULLs the relevant column.

    If collection_id is set, only affects photos in that collection.
    """
    if _is_catchup(req.filters):
        raise HTTPException(400, "clear-pass cannot target the catch-up scope")
    with _get_db() as db:
        photo_ids = _resolve_scope_ids(
            db, req.collection_id, req.directory, req.filters)
        if photo_ids is None:
            if req.photo_ids is not None:
                photo_ids = req.photo_ids
                if not photo_ids:
                    raise HTTPException(400, "photo_ids list is empty")
            else:
                raise HTTPException(400, "collection_id, directory, filters, or photo_ids is required for clear-pass (safety)")

        # A pass only ever clears rows of its own media (db.PASS_MEDIA): a
        # `faces` / `clip` clear over a folder must not delete a video's
        # scan-made faces or CLIP mean, and a video pass touches no still.
        from .db import PASS_MEDIA, media_sql
        if req.pass_type in PASS_MEDIA:
            frag = media_sql(req.pass_type)
            if frag is not None:
                kept = []
                for i in range(0, len(photo_ids), 900):
                    chunk = list(photo_ids[i:i + 900])
                    ph = ",".join("?" * len(chunk))
                    kept += [r[0] for r in db.conn.execute(
                        f"SELECT id FROM photos WHERE id IN ({ph}) AND {frag}", chunk)]
                photo_ids = kept
                if not photo_ids:
                    return {"status": "ok", "pass_type": req.pass_type, "cleared": 0,
                            "photo_count": 0}

        placeholders = ",".join("?" * len(photo_ids))
        cleared = 0

        if req.pass_type == "faces":
            # Delete face encodings first (vec table)
            face_ids = [r[0] for r in db.conn.execute(
                f"SELECT id FROM faces WHERE photo_id IN ({placeholders})", photo_ids
            ).fetchall()]
            if face_ids:
                fp = ",".join("?" * len(face_ids))
                db.conn.execute(f"DELETE FROM face_encodings WHERE face_id IN ({fp})", face_ids)
            cur = db.conn.execute(
                f"DELETE FROM faces WHERE photo_id IN ({placeholders})", photo_ids
            )
            cleared = cur.rowcount
            # Also clear worker_processed entries
            db.conn.execute(
                f"DELETE FROM worker_processed WHERE pass_type = 'faces' AND photo_id IN ({placeholders})",
                photo_ids,
            )
        elif req.pass_type == "clip":
            cur = db.conn.execute(
                f"DELETE FROM clip_embeddings WHERE photo_id IN ({placeholders})", photo_ids
            )
            cleared = cur.rowcount
            db.conn.execute(
                f"DELETE FROM worker_processed WHERE pass_type = 'clip' AND photo_id IN ({placeholders})",
                photo_ids,
            )
        elif req.pass_type == "quality":
            cur = db.conn.execute(
                f"UPDATE photos SET aesthetic_score = NULL, aesthetic_concepts = NULL, aesthetic_critique = NULL "
                f"WHERE id IN ({placeholders})", photo_ids
            )
            cleared = cur.rowcount
            db.conn.execute(
                f"DELETE FROM worker_processed WHERE pass_type = 'quality' AND photo_id IN ({placeholders})",
                photo_ids,
            )
        elif req.pass_type == "describe":
            cur = db.conn.execute(
                f"UPDATE photos SET description = NULL WHERE id IN ({placeholders})", photo_ids
            )
            cleared = cur.rowcount
            # Also clear worker_processed entries
            db.conn.execute(
                f"DELETE FROM worker_processed WHERE pass_type = 'describe' AND photo_id IN ({placeholders})",
                photo_ids,
            )
        elif req.pass_type == "tags":
            cur = db.conn.execute(
                f"UPDATE photos SET tags = NULL WHERE id IN ({placeholders})", photo_ids
            )
            cleared = cur.rowcount
            # Also clear worker_processed entries
            db.conn.execute(
                f"DELETE FROM worker_processed WHERE pass_type = 'tags' AND photo_id IN ({placeholders})",
                photo_ids,
            )
        elif req.pass_type == "verify":
            cur = db.conn.execute(
                f"UPDATE photos SET verified_at = NULL, verification_status = NULL, "
                f"hallucination_flags = NULL WHERE id IN ({placeholders})", photo_ids
            )
            cleared = cur.rowcount
            db.conn.execute(
                f"DELETE FROM worker_processed WHERE pass_type = 'verify' AND photo_id IN ({placeholders})",
                photo_ids,
            )
        elif req.pass_type == "category-content":
            cur = db.conn.execute(
                f"UPDATE photos SET categories = NULL WHERE id IN ({placeholders})", photo_ids
            )
            cleared = cur.rowcount
            db.conn.execute(
                f"DELETE FROM worker_processed WHERE pass_type = 'category-content' AND photo_id IN ({placeholders})",
                photo_ids,
            )
        elif req.pass_type == "category-visual":
            # Frozen `sharp` / `blurry` must survive the re-tag this queues.
            from .db import stash_frozen_visual_tags
            stash_frozen_visual_tags(db.conn, photo_ids)
            cur = db.conn.execute(
                f"UPDATE photos SET visual_tags = NULL WHERE id IN ({placeholders})", photo_ids
            )
            cleared = cur.rowcount
            db.conn.execute(
                f"DELETE FROM worker_processed WHERE pass_type = 'category-visual' AND photo_id IN ({placeholders})",
                photo_ids,
            )
        elif req.pass_type == "keywords":
            cur = db.conn.execute(
                f"UPDATE photos SET keywords = NULL WHERE id IN ({placeholders})", photo_ids
            )
            cleared = cur.rowcount
            db.conn.execute(
                f"DELETE FROM worker_processed WHERE pass_type = 'keywords' AND photo_id IN ({placeholders})",
                photo_ids,
            )
        elif req.pass_type == "aesthetics":
            from .aesthetics import ALL_SUBATTRS, DIMENSIONS
            aes_cols = (
                ["aes_overall", "aes_overall_pct", "aes_technical_iqa",
                 "aes_overall_iqa", "aes_style", "aes_style_tags",
                 "aes_model", "aes_scored_at",
                 # Subject-aware quality (v27) — reset so a re-score doesn't
                 # leave stale subject data on a now-subjectless photo.
                 "subject_boxes", "aes_subject_overall", "aes_subject_overall_pct",
                 "aes_subject", "aes_subject_model", "aes_subject_scored_at"]
                + [f"aes_{s}" for s in ALL_SUBATTRS]
                + [f"aes_{d}" for d in DIMENSIONS]
            )
            set_clause = ", ".join(f"{c} = NULL" for c in aes_cols)
            cur = db.conn.execute(
                f"UPDATE photos SET {set_clause} WHERE id IN ({placeholders})", photo_ids
            )
            cleared = cur.rowcount
            db.conn.execute(
                f"DELETE FROM worker_processed WHERE pass_type = 'aesthetics' AND photo_id IN ({placeholders})",
                photo_ids,
            )
        elif req.pass_type == "video-probe":
            # Re-queue the probe: forget every probe column (and the Live
            # pairing derived from it). Uploaded posters stay on disk and are
            # simply overwritten by the next probe's upload.
            cur = db.conn.execute(
                f"UPDATE video_meta SET probe_version = NULL, probe_error = NULL, "
                f"probe_json = NULL, kind = NULL, live_of_photo_id = NULL, "
                f"duration_s = NULL, fps = NULL, codec = NULL, container = NULL, "
                f"width = NULL, height = NULL, rotation = NULL, bitrate = NULL, "
                f"has_audio = NULL, poster_t = NULL, proxy_needed = NULL "
                f"WHERE photo_id IN ({placeholders})", photo_ids
            )
            cleared = cur.rowcount
            db.conn.execute(
                f"DELETE FROM worker_processed WHERE pass_type = 'video-probe' AND photo_id IN ({placeholders})",
                photo_ids,
            )
        elif req.pass_type == "video-proxy":
            # Re-queue the proxy. The file stays until the next upload
            # replaces it (same version) or `cleanup-orphans` removes it (a
            # file whose version the row no longer names is stale).
            cur = db.conn.execute(
                f"UPDATE video_meta SET proxy_version = NULL, proxy_bytes = NULL, "
                f"proxy_w = NULL, proxy_h = NULL, proxy_at = NULL "
                f"WHERE photo_id IN ({placeholders})", photo_ids)
            cleared = cur.rowcount
            db.conn.execute(
                f"DELETE FROM worker_processed WHERE pass_type = 'video-proxy' AND photo_id IN ({placeholders})",
                photo_ids,
            )
        elif req.pass_type == "video-scan":
            # Re-queue the scan. The faces / tracks / CLIP mean stay until the
            # re-scan REPLACES them, which is also what carries the human
            # labels across (D13) — deleting them here would lose those.
            from .video_scan_store import requeue_scan
            cleared = requeue_scan(db.conn, photo_ids)
        elif req.pass_type == "video-describe":
            # Re-queue: drop the description (and what was derived from it).
            # (photo_ids is already narrowed to videos via PASS_MEDIA above.)
            from .video_describe_store import requeue_describe
            cleared = requeue_describe(db.conn, photo_ids)
        elif req.pass_type == "people-bind":
            # Re-queue: the row is the marker; the ledger holds failed attempts.
            cur = db.conn.execute(
                f"DELETE FROM description_subjects WHERE photo_id IN ({placeholders})",
                photo_ids)
            cleared = cur.rowcount
            db.conn.execute(
                f"DELETE FROM worker_processed WHERE pass_type = 'people-bind' AND photo_id IN ({placeholders})",
                photo_ids,
            )
        elif req.pass_type == "bodies":
            # Re-queue: the rows are the marker; the ledger holds empty /
            # failed outcomes.
            cur = db.conn.execute(
                f"DELETE FROM person_boxes WHERE photo_id IN ({placeholders})", photo_ids)
            cleared = cur.rowcount
            db.conn.execute(
                f"DELETE FROM worker_processed WHERE pass_type = 'bodies' AND photo_id IN ({placeholders})",
                photo_ids,
            )
        elif req.pass_type == "video-subjects":
            # Re-queue: drop the subject rows and the marker (they are
            # derived from the scan, carry no human input, and a name comes
            # from faces.person_id at read time anyway).
            db.conn.execute(
                f"DELETE FROM video_subjects WHERE photo_id IN ({placeholders})", photo_ids)
            cur = db.conn.execute(
                f"UPDATE video_meta SET subjects_version = NULL, subjects_at = NULL, "
                f"subjects_json = NULL WHERE photo_id IN ({placeholders})", photo_ids)
            cleared = cur.rowcount
            db.conn.execute(
                f"DELETE FROM worker_processed WHERE pass_type = 'video-subjects' AND photo_id IN ({placeholders})",
                photo_ids,
            )
        else:
            raise HTTPException(400, f"Unknown pass type: {req.pass_type}")

        db.conn.commit()

        # Log the clear operation for the activity chart
        if cleared > 0:
            db.log_activity(req.pass_type, "clear", cleared)

        return {"status": "ok", "pass_type": req.pass_type, "cleared": cleared, "photo_count": len(photo_ids)}


@router.get("/photo-detail/{photo_id}")
def photo_detail(photo_id: int):
    """Get photo metadata + CLIP embedding for verify pass.

    Returns description, tags, and CLIP embedding so the worker can
    run hallucination verification without needing the full DB.
    """
    with _get_db() as db:
        photo = db.get_photo(photo_id)
        if not photo:
            raise HTTPException(404, f"Photo {photo_id} not found")

        # Fetch CLIP embedding if available
        clip_embedding = None
        try:
            row = db.conn.execute(
                "SELECT embedding FROM clip_embeddings WHERE photo_id = ?",
                (photo_id,),
            ).fetchone()
            if row:
                clip_embedding = list(_deserialize_float_list(row["embedding"], CLIP_DIMENSIONS))
        except Exception:
            pass  # sqlite-vec not loaded or no embedding

        return {
            "id": photo["id"],
            "description": photo.get("description"),
            "tags": photo.get("tags"),
            "clip_embedding": clip_embedding,
            "verified_at": photo.get("verified_at"),
            "verification_status": photo.get("verification_status"),
        }


# Note: the legacy "tags" pass (pre-v23 78-word vocab) is intentionally excluded.
# It was replaced by category-content (categories) / category-visual (visual_tags)
# / keywords, and no worker processes it anymore — its column was nulled at the
# v23 migration, so count_unprocessed("tags") is pinned at the full library size
# forever. Including it in queue_depth just showed a confusing dead counter.
_ALL_PASSES = ("clip", "faces", "quality", "video-probe", "video-proxy", "video-scan",
               "aesthetics", "video-subjects", "describe", "video-describe",
               "verify", "category-content", "keywords", "category-visual",
               "bodies", "people-bind")


@router.get("/status")
def worker_status(
    collection_id: Optional[int] = None,
    directory: Optional[str] = None,
    passes: Optional[str] = None,
    filters: Optional[str] = None,  # JSON-encoded structured filter set
):
    """Show queue depth and active claims for the worker system.

    `passes` is an optional comma-separated list limiting which pass-type
    counts to compute — each count is a library-wide scan, so restricting
    to the passes the caller cares about is a significant speedup when
    many workers poll this endpoint concurrently.

    Expired claims are NOT swept here; claim-batch calls `get_claimed_photo_ids`
    which already sweeps. Keeping status read-only avoids a write lock that
    serializes concurrent status polls.
    """
    if passes:
        requested = tuple(p.strip() for p in passes.split(",") if p.strip() in _ALL_PASSES)
        if not requested:
            requested = _ALL_PASSES
    else:
        requested = _ALL_PASSES

    filters_obj = None
    if filters:
        try:
            filters_obj = json.loads(filters)
        except (ValueError, TypeError):
            raise HTTPException(400, "filters must be a JSON object")

    with _get_db() as db:
        # Active claims (read-only; no expire sweep)
        claims = db.conn.execute(
            "SELECT pass_type, worker_id, batch_id, photo_ids, claimed_at, expires_at "
            "FROM worker_claims WHERE expires_at > datetime('now')"
        ).fetchall()

        active = []
        for c in claims:
            ids = json.loads(c["photo_ids"])
            active.append({
                "batch_id": c["batch_id"],
                "worker_id": c["worker_id"],
                "pass_type": c["pass_type"],
                "photo_count": len(ids),
                "claimed_at": c["claimed_at"],
                "expires_at": c["expires_at"],
            })

        # Queue depth per requested pass type — count of photos missing each pass
        scope_ids = _resolve_scope_ids(db, collection_id, directory, filters_obj)

        queue = {}
        for pass_type in requested:
            queue[pass_type] = _count_scoped(db, pass_type, scope_ids)

        out = {
            "active_claims": active,
            "queue_depth": queue,
            "collection_id": collection_id,
            "directory": directory,
            "filters": filters_obj,
        }
        if _is_catchup(filters_obj):
            out["scope"] = "catchup"
        return out
