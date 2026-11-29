"""Cheap, cached status API for ingest batches (M "ingest batch" Task 4).

Backs the ``/batches`` page's poll. Two GETs do the work:

  ``GET /api/batches``       — pure SQL, no derivation: the active sweep (if
                                any) plus the batch list.
  ``GET /api/batches/{id}``  — the derived readiness state from
                                ``batch_state.batch_state``, memoized.

**The cache is the point of this module.** On 2026-09-19 stacked status
polls filled all 40 of the app's sync request threads and wedged the server
for 30+ minutes. ``batch_state`` costs a fixed handful of indexed COUNT
queries per call — cheap once, but not when every open browser tab polls it
every few seconds and each poll blocks on the same in-flight derivation.

So a ``GET`` never waits on another request's derivation:

- Within ``_TTL_SECONDS`` of the last computation for that batch, return the
  memoized value as-is (``stale: False``).
- Past the TTL, try to acquire the single module-level lock **without
  blocking**. On success: recompute, refresh the memo, release in
  ``finally``. On failure — someone else is already recomputing (for *any*
  batch; this is one lock for the whole module, not one per batch, on
  purpose: it mirrors the incident's "all 40 threads" shape, where the fix
  is that no request ever waits, not that different batches get their own
  queue) — return the existing memo immediately with ``stale: True``, or,
  if there is no memo yet for this batch, a minimal placeholder
  (``computing: True``).

Every write endpoint below (dismiss / ready / jobs / register) invalidates
that batch's memo entry, and ``POST /{id}/invalidate`` does only that, for
writes that land elsewhere (a re-run through ``worker_api``) — so the next
poll recomputes instead of serving a stale ``ready``/``next_action``.

**Two correctness details, both added in review (fix round 1):**

- **The memo is keyed on ``(db_path, batch_id)``, not ``batch_id`` alone.**
  ``batch_id`` is only unique within one DB file — every fresh test DB mints
  batch_id 1, and in production ``sync-replica.sh`` swaps the replica's DB
  file atomically, so a bare ``batch_id`` key could serve one DB's memoized
  state against another DB entirely for up to ``_TTL_SECONDS``. The key uses
  ``web._db_path`` — the exact path ``_get_db()`` opens — so it always
  matches the DB the handler is actually about to read.
- **A generation counter guards against a write's invalidation being
  clobbered by an in-flight recompute that started before it.** Without
  this: thread A holds the lock recomputing batch 5's state; thread B runs
  ``POST /5/ready``, commits, and calls ``_invalidate`` — which finds
  nothing to pop, because A hasn't stored anything yet. A then finishes and
  stores its *pre-write* snapshot under a *fresh* timestamp, so the stale
  ``ready``/``next_action`` gets served for a full TTL window and nothing
  re-invalidates it (the write's invalidation already happened, in the
  past, before there was anything to invalidate). The fix: ``_invalidate``
  also bumps a per-key generation counter; the compute path snapshots the
  generation before calling ``batch_state`` and only stores its result if
  the generation is still unchanged afterward. If it changed, the freshly
  computed response is still returned to the caller that triggered it (it
  is not wrong, just possibly no longer the latest), but it is not cached —
  so the very next GET (lock now free) recomputes instead of serving it for
  another ``_TTL_SECONDS``.
"""

from __future__ import annotations

import threading
import time
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from . import ingest_batches
from .batch_state import batch_state as _batch_state

router = APIRouter(prefix="/api/batches", tags=["batches"])

_TTL_SECONDS = 30

# (db_path, batch_id) -> (computed_at_monotonic, response_dict).
#
# One lock for the WHOLE module, not one per batch — see module docstring.
_memo: dict[tuple[str, int], tuple[float, dict]] = {}
_lock = threading.Lock()

# (db_path, batch_id) -> generation counter, bumped by every _invalidate().
# Lets an in-flight recompute detect that its result was invalidated out
# from under it before it had a chance to store anything (see module
# docstring, "A generation counter guards against...").
_generation: dict[tuple[str, int], int] = {}


def _reset_cache() -> None:
    """Test hook: drop all memoized state.

    Two different DB paths in one test process must never serve each
    other's cached batch state, so tests call this between runs.
    """
    _memo.clear()
    _generation.clear()
    _live_memo.clear()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _get_db():
    # Deferred import: web.py imports this module's router, so importing
    # web at module load time would be circular. Mirrors admin_api.py's
    # `from . import web; web._get_db()` pattern.
    from . import web
    return web._get_db()


def _current_db_path() -> str:
    """The exact path `_get_db()` is about to open — used as half the memo
    key so the cache can never serve one DB's state for another's."""
    from . import web
    return web._db_path


def _key(batch_id: int) -> tuple[str, int]:
    return (_current_db_path(), batch_id)


def _invalidate(key: tuple[str, int]) -> None:
    _memo.pop(key, None)
    _generation[key] = _generation.get(key, 0) + 1


# ---------------------------------------------------------------------------
# Replica mode — EVERY route here proxies to the NAS
# ---------------------------------------------------------------------------
#
# Batches, sweeps and job rows are written on the NAS, which is the sole
# writer; the desktop replica's DB is a periodically-synced COPY. Serving
# these routes from that copy gets four things wrong at once: batches
# registered since the last sync are missing entirely, sweep progress is
# frozen, the job rows a fleet launch just POSTed to the NAS are invisible —
# so the page keeps saying `next_action == "launch_fleet"` and a second click
# makes run-workers.sh kill and restart a running fleet.
#
# So: when PHOTOSEARCH_NAS_URL is set, every route below forwards to the NAS
# and **never falls back to local data**. A wrong batch view is worse than an
# error — the page renders errors, and an operator who sees "could not reach
# the NAS" knows what to do, where one shown a stale pipeline does not. Same
# proxy shape as admin_api's `_incoming_status` / `_workers_queue_status`.

_PROXY_TIMEOUT = 15


def _nas_url() -> str:
    import os
    return (os.environ.get("PHOTOSEARCH_NAS_URL") or "").rstrip("/")


def _proxy(method: str, path: str, *, params=None, json_body=None):
    """Forward one request to the NAS and return its JSON body.

    Status codes the NAS meant (404 on an unknown batch, 400 on a bad step)
    are re-raised as themselves so the caller sees the real answer; anything
    that stops us reaching it at all becomes a 502 naming the host we tried.
    """
    import requests
    nas = _nas_url()
    url = f"{nas}{path}"
    try:
        from .request_intent import outbound_headers
        resp = requests.request(
            method, url, params=params, json=json_body, timeout=_PROXY_TIMEOUT,
            headers=outbound_headers(f"Forward {method} {path} to the NAS"))
    except requests.RequestException as exc:
        raise HTTPException(
            502, f"could not reach the authoritative server at {nas}: {exc}")
    if resp.status_code >= 400:
        detail = resp.text[:300]
        try:
            detail = resp.json().get("detail", detail)
        except ValueError:
            pass
        raise HTTPException(resp.status_code, detail)
    try:
        return resp.json()
    except ValueError:
        raise HTTPException(
            502, f"authoritative server returned a non-JSON body from {path}")


class RegisterRequest(BaseModel):
    directory: str
    source: Optional[str] = None


class OpenJobsRequest(BaseModel):
    """Steps to record as launched for a batch.

    Exists for the replica: the fleet launches on the desktop but the NAS is
    the sole writer, so the desktop has to record the job intent *there* or
    the NAS's own /batches page would keep showing those passes as
    `needs_queue` while a fleet is already draining them.
    """
    steps: list[str]
    job_kind: str = "fleet"


# ---------------------------------------------------------------------------
# GET /api/batches — pure SQL, no derivation
# ---------------------------------------------------------------------------

@router.get("")
def list_batches_endpoint(include_dismissed: bool = Query(False)):
    if _nas_url():
        return _proxy("GET", "/api/batches",
                      params={"include_dismissed": int(bool(include_dismissed))})
    with _get_db() as db:
        return {
            "sweep": ingest_batches.get_active_sweep(db),
            "batches": ingest_batches.list_batches(
                db, include_dismissed=include_dismissed
            ),
        }


# ---------------------------------------------------------------------------
# Catch-up summary + run marker. Declared BEFORE "/{batch_id}" so "catchup"
# is never parsed as an int id. NAS-authoritative like every route here.
# ---------------------------------------------------------------------------

_CATCHUP_LIST_LIMIT = 50


class CatchupRunRequest(BaseModel):
    passes: list[str]
    launched_from: Optional[str] = None


class CatchupEndRequest(BaseModel):
    reason: str


@router.get("/catchup")
def catchup_summary_endpoint():
    if _nas_url():
        return _proxy("GET", "/api/batches/catchup")
    with _get_db() as db:
        status = ingest_batches.read_catchup_status(db)
        if status is not None:
            # The bulky per-batch maps are for the catch-up worker, not the page.
            status = {k: v for k, v in status.items()
                      if k not in ("settled", "failures")}
        return {
            "candidates": len(ingest_batches.catchup_candidates(db)),
            "status": status,
            # True: the click must launch every worker pass, not passes_needed.
            "status_stale": ingest_batches.catchup_status_stale(db, status),
            "run": ingest_batches.live_catchup_run(db),
            "list_limit": _CATCHUP_LIST_LIMIT,
        }


@router.get("/catchup/blocked")
def catchup_blocked_endpoint(step: str = Query(...)):
    """`GET /{id}/blocked` across every catch-up candidate batch: the photos
    behind a blocked box on the Catch-up card. Operator-opened, not polled,
    so not memoized. Must stay registered before `/{batch_id}/blocked`."""
    if _nas_url():
        return _proxy("GET", "/api/batches/catchup/blocked", params={"step": step})
    from .batch_state import WORKER_PASSES, catchup_blocked_photo_detail
    if step not in WORKER_PASSES:
        raise HTTPException(400, f"not a worker pass: {step}")
    with _get_db() as db:
        return catchup_blocked_photo_detail(db, step)


# ---------------------------------------------------------------------------
# GET /api/batches/catchup/live — the Catch-up card's live worker overlay
# ---------------------------------------------------------------------------
#
# The cron's per-step totals are up to 30 minutes old; while a catch-up fleet
# drains, the card overlays its worker-pass nodes with these counts. Its own
# non-blocking `_live_lock` (never wait: a stale memo or `{computing: true}`),
# so a per-batch derivation never starves it, memoized for
# `_LIVE_TTL_SECONDS` per (db, run); an older run's entry is evicted.

_LIVE_TTL_SECONDS = 45

# (db_path, run_id) -> (computed_at_monotonic, response_dict)
_live_memo: dict[tuple[str, str], tuple[float, dict]] = {}
_live_lock = threading.Lock()


def _live_counts(db, passes: list[str]) -> dict:
    """``{pass: {total, eligible, remaining, failed, done, stuck, running}}``
    over every candidate batch's photos, counted by
    ``batch_state.worker_pass_counts`` — the same helper a batch card's
    worker step uses (eligibility gates, PASS_MEDIA, failed/exhausted, the
    faces empty-output rule) — so the overlay never reads `completed` where
    the batch cards read `blocked` or `waiting`."""
    from . import batch_state

    ids = ingest_batches.catchup_photo_ids(db)
    running = batch_state._running_passes(db, set(ids)) if ids else set()
    cache: dict = {}
    out = {}
    for pass_type in passes:
        if pass_type not in batch_state.WORKER_PASSES:
            continue
        # worker_pass_counts guards an empty id list (never the whole library).
        counts = batch_state.worker_pass_counts(db, pass_type, ids, cache)
        out[pass_type] = {**counts, "running": pass_type in running}
    return out


@router.get("/catchup/live")
def catchup_live_endpoint():
    if _nas_url():
        return _proxy("GET", "/api/batches/catchup/live")
    with _get_db() as db:
        run = ingest_batches.live_catchup_run(db)
    if run is None:
        return {"live": False}

    db_path = _current_db_path()
    key = (db_path, run["run_id"])
    # Evict this DB's entries for any other (older) run.
    for k in [k for k in list(_live_memo) if k[0] == db_path and k != key]:
        _live_memo.pop(k, None)
    cached = _live_memo.get(key)
    if cached is not None and (time.monotonic() - cached[0]) < _LIVE_TTL_SECONDS:
        return cached[1]
    if not _live_lock.acquire(blocking=False):
        if cached is not None:
            return {**cached[1], "stale": True}
        return {"computing": True}
    try:
        with _get_db() as db:
            passes = _live_counts(db, list(run.get("passes") or []))
        response = {"live": True, "computed_at": _now_iso(), "passes": passes}
        _live_memo[key] = (time.monotonic(), response)
        return response
    finally:
        _live_lock.release()


@router.post("/catchup/run")
def catchup_run_endpoint(body: CatchupRunRequest):
    if _nas_url():
        return _proxy("POST", "/api/batches/catchup/run",
                      json_body={"passes": body.passes,
                                 "launched_from": body.launched_from})
    from .batch_state import WORKER_PASSES
    if not body.passes:
        raise HTTPException(400, "passes must not be empty")
    bad = [p for p in body.passes if p not in WORKER_PASSES]
    if bad:
        raise HTTPException(400, f"unknown pass(es): {', '.join(bad)}")
    with _get_db() as db:
        try:
            run = ingest_batches.start_catchup_run(
                db, body.passes, body.launched_from)
        except ingest_batches.CatchupRunning as exc:
            raise HTTPException(409, str(exc))
    return {"run": run}


@router.post("/catchup/end")
def catchup_end_endpoint(body: CatchupEndRequest):
    if _nas_url():
        return _proxy("POST", "/api/batches/catchup/end",
                      json_body={"reason": body.reason})
    with _get_db() as db:
        return {"run": ingest_batches.end_live_catchup_run(db, body.reason)}


# ---------------------------------------------------------------------------
# GET /api/batches/{id} — cached derived state
# ---------------------------------------------------------------------------

@router.get("/{batch_id}")
def get_batch_status(batch_id: int):
    if _nas_url():
        # No local memo on this path: the NAS runs the same non-blocking
        # cache one hop away, so memoizing its answer here would only add a
        # second TTL to every change.
        return _proxy("GET", f"/api/batches/{batch_id}")
    key = _key(batch_id)
    now = time.monotonic()
    cached = _memo.get(key)
    if cached is not None and (now - cached[0]) < _TTL_SECONDS:
        return cached[1]

    acquired = _lock.acquire(blocking=False)
    if not acquired:
        # Someone else is mid-recompute (for this batch or any other) —
        # never wait. Serve what we have.
        if cached is not None:
            stale = dict(cached[1])
            stale["stale"] = True
            return stale
        with _get_db() as db:
            batch = ingest_batches.get_batch(db, batch_id)
        if batch is None:
            raise HTTPException(404, f"no such batch: {batch_id}")
        return {"batch": batch, "steps": [], "stale": True, "computing": True}

    try:
        generation_before = _generation.get(key, 0)
        with _get_db() as db:
            try:
                state = _batch_state(db, batch_id)
            except ValueError:
                raise HTTPException(404, f"no such batch: {batch_id}")
        response = dict(state)
        response["computed_at"] = _now_iso()
        response["stale"] = False
        # Only cache if nothing invalidated this key while we were
        # computing — otherwise we'd resurrect a pre-write snapshot under a
        # fresh timestamp and the invalidation that already fired would
        # have nothing left to do (see module docstring).
        if _generation.get(key, 0) == generation_before:
            _memo[key] = (time.monotonic(), response)
        return response
    finally:
        _lock.release()


# ---------------------------------------------------------------------------
# GET /api/batches/{id}/blocked — the photos behind a `blocked` step box
# ---------------------------------------------------------------------------

@router.get("/{batch_id}/blocked")
def get_blocked_photos(batch_id: int, step: str = Query(...)):
    """Which photos a worker step's `failed` count is made of, with their
    attempts and newest worker-failure message
    (docs/plans/batch-blocked-rerun.md).

    Not memoized: it is opened by an operator clicking "Show blocked", not
    polled, and it costs one ids query plus two over at most `limit` photos.
    Proxied in replica mode like every route here — the NAS's ledger is the
    authoritative one, and the replica's copy lags by up to a full sync.
    """
    if _nas_url():
        return _proxy("GET", f"/api/batches/{batch_id}/blocked",
                      params={"step": step})
    from .batch_state import WORKER_PASSES, blocked_photo_detail
    if step not in WORKER_PASSES:
        raise HTTPException(400, f"not a worker pass: {step}")
    with _get_db() as db:
        if ingest_batches.get_batch(db, batch_id) is None:
            raise HTTPException(404, f"no such batch: {batch_id}")
        return blocked_photo_detail(db, batch_id, step)


# ---------------------------------------------------------------------------
# Writes — each invalidates the batch's memo entry
# ---------------------------------------------------------------------------

@router.post("/{batch_id}/dismiss")
def dismiss_batch_endpoint(batch_id: int):
    if _nas_url():
        return _proxy("POST", f"/api/batches/{batch_id}/dismiss")
    with _get_db() as db:
        if ingest_batches.get_batch(db, batch_id) is None:
            raise HTTPException(404, f"no such batch: {batch_id}")
        ingest_batches.dismiss_batch(db, batch_id)
        batch = ingest_batches.get_batch(db, batch_id)
    _invalidate(_key(batch_id))
    return {"batch": batch}


@router.post("/{batch_id}/ready")
def mark_ready_endpoint(batch_id: int):
    if _nas_url():
        return _proxy("POST", f"/api/batches/{batch_id}/ready")
    with _get_db() as db:
        if ingest_batches.get_batch(db, batch_id) is None:
            raise HTTPException(404, f"no such batch: {batch_id}")
        ingest_batches.mark_ready(db, batch_id)
        batch = ingest_batches.get_batch(db, batch_id)
    _invalidate(_key(batch_id))
    return {"batch": batch}


@router.post("/{batch_id}/invalidate")
def invalidate_batch_endpoint(batch_id: int):
    """Drop this batch's memo so the next GET recomputes.

    For the page to call after a re-run or a queue from the blocked panel.
    Those writes land through ``worker_api`` (submit-results / clear-pass),
    which does not know this module's memo exists, so without this the box
    would keep reading `blocked` for up to ``_TTL_SECONDS``. Proxied in
    replica mode: the memo that matters is the NAS's, one hop away.
    """
    if _nas_url():
        return _proxy("POST", f"/api/batches/{batch_id}/invalidate")
    with _get_db() as db:
        if ingest_batches.get_batch(db, batch_id) is None:
            raise HTTPException(404, f"no such batch: {batch_id}")
    _invalidate(_key(batch_id))
    return {"batch_id": batch_id, "invalidated": True}


@router.post("/{batch_id}/jobs")
def open_jobs_endpoint(batch_id: int, body: OpenJobsRequest):
    """Open a job row per step — the authoritative write behind a remote
    fleet launch.

    Steps are validated against ``STEP_ORDER`` **before anything is written**
    (``batch_advance.open_step_job``): ``ingest_batch_jobs.step`` is bare TEXT
    that nothing downstream checks, so a typo'd name would never match a
    derived step and the real one would read `needs_queue` forever.
    """
    from . import batch_advance
    if _nas_url():
        return _proxy("POST", f"/api/batches/{batch_id}/jobs",
                      json_body={"steps": body.steps, "job_kind": body.job_kind})
    with _get_db() as db:
        if ingest_batches.get_batch(db, batch_id) is None:
            raise HTTPException(404, f"no such batch: {batch_id}")
        # Validate the whole list up front so a bad name in position 3 can't
        # leave the first two half-applied.
        from .batch_state import STEP_ORDER
        bad = [s for s in body.steps if s not in STEP_ORDER]
        if bad:
            raise HTTPException(400, f"unknown step(s): {', '.join(bad)}")
        for step in body.steps:
            batch_advance.open_step_job(db, batch_id, step, body.job_kind)
    _invalidate(_key(batch_id))
    return {"batch_id": batch_id, "steps": body.steps, "job_kind": body.job_kind}


@router.post("/register")
def register_batch_endpoint(body: RegisterRequest):
    if _nas_url():
        return _proxy("POST", "/api/batches/register",
                      json_body={"directory": body.directory, "source": body.source})
    with _get_db() as db:
        try:
            batch_id = ingest_batches.register_batch(
                db, body.directory, source=body.source
            )
        except ValueError as e:
            raise HTTPException(400, str(e))
        batch = ingest_batches.get_batch(db, batch_id)
    _invalidate(_key(batch_id))
    return {"batch_id": batch_id, "batch": batch}
