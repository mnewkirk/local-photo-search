"""`batch-catchup` — advance every unfinished ingest batch in one loop.

A 30-minute NAS cron runs ``batch-catchup --apply``. One worker fleet drains
every unfinished batch (``run-workers.sh --catchup``); this command is the
NAS half: as worker passes finish, it runs each batch's now-runnable NAS
steps through ``batch_advance.advance_nas_steps`` — the ONLY way it touches
stacking, so the batch-scoped ``photo_ids`` guard always applies.

Rules this module keeps:

- **Dry run writes nothing** — no status row, no marker heartbeat, no job
  row — and takes no lock. The CLI opens the DB read-only for it.
- **Heartbeat the live run marker FIRST**, before the sweep-lock and flock
  early returns, so a run whose workers are still claiming photos never goes
  stale just because ingest or another catch-up got there first. Heartbeat
  again between batches.
- **Yield to ingest per batch** (``ingest.sweep_lock_held``), like the
  sharpness backfill, and run at ``lower_priority``.
- **One failing batch never stops the loop.** Failures are counted per batch
  and a batch gives up after ``CATCHUP_MAX_FAILURES`` until it grows.
- **A settled batch is not re-derived** every 30 minutes: ready, unchanged
  ``photo_count``/``updated_at``, checked within
  ``CATCHUP_FULL_RECHECK_SECONDS``, and no live run marker.
"""

from __future__ import annotations

import os
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterator, Optional

from . import batch_advance, batch_state, ingest, ingest_batches, sharpness_backfill
from .ingest_batches import (
    CATCHUP_FULL_RECHECK_SECONDS,
    CATCHUP_MAX_FAILURES,
    CATCHUP_STALE_SECONDS,
)

# SQLite's datetime('now') format (UTC, no fractional seconds) — the one
# every catch-up timestamp is stamped and compared in.
_TS = "%Y-%m-%d %H:%M:%S"

try:
    import fcntl
except ImportError:  # pragma: no cover - not on the NAS or the dev boxes
    fcntl = None

LOCKFILE_NAME = ".batch-catchup.lock"

SKIP_SWEEP = "ingest sweep running"
SKIP_LOCK = "another batch-catchup is running"
SKIP_YIELD = "yielded to ingest"


# ---------------------------------------------------------------------------
# the lock
# ---------------------------------------------------------------------------

def catchup_lock_path(db_path: str) -> Path:
    return Path(db_path).resolve().parent / LOCKFILE_NAME


class CatchupLockHeld(Exception):
    """Another process holds the catch-up lock."""


@contextmanager
def catchup_lock(db_path: str) -> Iterator[None]:
    """Exclusive, non-blocking ``flock`` on ``.batch-catchup.lock`` beside the
    DB. Held by ``batch-catchup --apply`` for its whole loop and by
    ``batch-advance --apply``, so a manual advance never races the cron on one
    batch. Kernel-released on exit, so a crash leaves no stale lock.

    Without ``fcntl`` (or with an uncreatable lockfile) it runs unguarded —
    the same rule as ingest's ``_sweep_lock``.
    """
    if fcntl is None:
        yield
        return
    try:
        fd = os.open(str(catchup_lock_path(db_path)), os.O_RDWR | os.O_CREAT, 0o664)
    except OSError:
        yield
        return
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise CatchupLockHeld(str(catchup_lock_path(db_path))) from exc
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


# ---------------------------------------------------------------------------
# read-only DB for the dry run
# ---------------------------------------------------------------------------

def open_readonly(db_path: str):
    """A ``mode=ro`` ``PhotoDB`` for a dry run, with every read method.

    ``sharpness_backfill.open_readonly`` returns refile's slim stand-in, which
    lacks the ``PhotoDB`` read methods ``batch_state`` calls
    (``count_unprocessed_photos`` and friends). This builds a real
    ``PhotoDB`` WITHOUT its ``__init__`` (which migrates, i.e. writes, and
    creates a stub on a mistyped path) over a read-only connection, so any
    write raises ``attempt to write a readonly database``.
    """
    import sqlite3
    from . import db as dbmod

    if not os.path.exists(db_path):
        raise FileNotFoundError(db_path)
    ro = dbmod.PhotoDB.__new__(dbmod.PhotoDB)
    ro.db_path = db_path
    ro.conn = sqlite3.connect(f"file:{Path(db_path).resolve()}?mode=ro", uri=True,
                              timeout=60.0)
    ro.conn.row_factory = sqlite3.Row
    if dbmod.HAS_SQLITE_VEC:
        ro.conn.enable_load_extension(True)
        dbmod.sqlite_vec.load(ro.conn)
        ro.conn.enable_load_extension(False)
    ro.conn.create_function("folder_date", 1, dbmod._folder_date_from_path,
                            deterministic=True)
    ro._batch_mode, ro._batch_count, ro._batch_size = False, 0, 50
    if os.environ.get("PHOTO_ROOT"):
        ro.photo_root = str(Path(os.environ["PHOTO_ROOT"]).resolve())
    else:
        row = ro.conn.execute(
            "SELECT value FROM schema_info WHERE key = 'photo_root'").fetchone()
        ro.photo_root = row["value"] if row else None
    return ro


# ---------------------------------------------------------------------------
# the loop
# ---------------------------------------------------------------------------

def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _empty_body() -> dict:
    return {"candidates": 0, "checked": 0, "settled_skipped": 0, "ready": 0,
            "needs_fleet": 0, "waiting": 0, "advanced": 0, "blocked": 0,
            "errors": 0, "failed_out": 0, "passes_needed": [],
            "error_batches": [], "settled": {}, "failures": {},
            "steps": [], "blocked_batches": [],
            "partial": False, "duration_s": 0.0}


def _say(on_line, text: str) -> None:
    if on_line:
        try:
            on_line(text)
        except Exception:  # an output sink must never kill the loop
            pass


def run_catchup(db, *, db_path: str, apply: bool,
                on_line: Optional[Callable[[str], None]] = None,
                runners: Optional[dict] = None,
                now: Optional[datetime] = None) -> dict:
    """One catch-up pass over every candidate batch, oldest first.

    Returns the status body (see the module docstring) plus ``skipped``
    (None, or why the run stopped early) and ``run`` (the live run marker
    row, or None). ``apply=False`` writes nothing and takes no lock; pass it
    a read-only DB.
    """
    t0 = time.monotonic()
    now = now or _utcnow()
    body = _empty_body()

    def out(skipped: Optional[str], run) -> dict:
        body["duration_s"] = round(time.monotonic() - t0, 3)
        return {**body, "skipped": skipped, "run": run}

    run = ingest_batches.live_catchup_run(db, now=now)
    scope_ids: list[int] = []
    if apply and run is not None:
        scope_ids = ingest_batches.catchup_photo_ids(db)
        if ingest_batches.any_live_claims(db, scope_ids):
            # FIRST, before anything below can return early.
            ingest_batches.heartbeat_catchup_run(db, run["run_id"])
        elif _age_s(now, run.get("heartbeat_at")) > CATCHUP_STALE_SECONDS:
            # Kept "live" only by a claim OUTSIDE the catch-up scope (any
            # worker claim anywhere satisfies live_catchup_run): the fleet
            # it described is gone. End it so it stops blocking launches.
            ingest_batches.end_catchup_run(db, run["run_id"], "stale")
            run = None

    if ingest.sweep_lock_held(db_path):
        return out(SKIP_SWEEP, run)

    if not apply:
        return _loop(db, db_path=db_path, apply=False, body=body, run=run,
                     scope_ids=scope_ids, on_line=on_line, runners=runners,
                     now=now, out=out)
    try:
        with catchup_lock(db_path):
            return _loop(db, db_path=db_path, apply=True, body=body, run=run,
                         scope_ids=scope_ids, on_line=on_line, runners=runners,
                         now=now, out=out)
    except CatchupLockHeld:
        return out(SKIP_LOCK, run)


def _loop(db, *, db_path, apply, body, run, scope_ids, on_line, runners, now,
          out) -> dict:
    sharpness_backfill.lower_priority()

    prev = ingest_batches.read_catchup_status(db) or {}
    settled: dict = dict(prev.get("settled") or {})
    failures: dict = dict(prev.get("failures") or {})
    candidates = ingest_batches.catchup_candidates(db)
    live_ids = {str(c["id"]) for c in candidates}
    # Forget batches that left the candidate set (reviewed, dismissed).
    settled = {k: v for k, v in settled.items() if k in live_ids}
    failures = {k: v for k, v in failures.items() if k in live_ids}
    body["candidates"] = len(candidates)
    body["settled"], body["failures"] = settled, failures

    needed: set[str] = set()
    checked_at = now.strftime(_TS)
    skipped = None
    # One compact {step: (state, done, eligible, failed, waiting_on)} per
    # batch that contributes to the card's aggregated diagram.
    contrib: list[dict] = []

    for cand in candidates:
        if ingest.sweep_lock_held(db_path):
            skipped = SKIP_YIELD
            break
        key = str(cand["id"])

        prior = settled.get(key)
        if (run is None and prior is not None
                and prior.get("photo_count") == cand["photo_count"]
                and prior.get("updated_at") == cand["updated_at"]
                and _age_s(now, prior.get("checked_at")) < CATCHUP_FULL_RECHECK_SECONDS):
            body["settled_skipped"] += 1
            body["ready"] += 1        # settled means ready: the card reads "N of M ready"
            contrib.append(_settled_contribution(prior))
            continue
        settled.pop(key, None)

        fail = failures.get(key)
        if fail is not None:
            if fail.get("photo_count") != cand["photo_count"]:
                failures.pop(key, None)       # it grew: try again from zero
            elif fail.get("count", 0) >= CATCHUP_MAX_FAILURES:
                body["failed_out"] += 1
                continue

        try:
            _one_batch(db, cand, apply=apply, runners=runners, body=body,
                       needed=needed, settled=settled, failures=failures,
                       checked_at=checked_at, on_line=on_line, contrib=contrib)
        except Exception as exc:  # noqa: BLE001 — one batch never stops the loop
            _record_error(body, failures, cand, str(exc), on_line)

        if apply and run is not None and ingest_batches.any_live_claims(db, scope_ids):
            ingest_batches.heartbeat_catchup_run(db, run["run_id"])

    body["passes_needed"] = [p for p in batch_state.WORKER_PASSES if p in needed]
    body["steps"] = aggregate_steps(contrib, body["candidates"])
    # A yielded run saw only part of the candidates: its passes_needed is a
    # lower bound, so a click must not trust it (GET /catchup status_stale).
    body["partial"] = skipped == SKIP_YIELD

    # A failed-out batch was never re-derived, so its pending passes are not
    # in `needed`: it must hold the marker open too.
    if (apply and run is not None and skipped is None and not needed
            and body["failed_out"] == 0
            and not ingest_batches.any_live_claims(db, ingest_batches.catchup_photo_ids(db))):
        ingest_batches.end_catchup_run(db, run["run_id"], "drained")
        run = ingest_batches.get_catchup_run(db, run["run_id"]) or run

    result = out(skipped, run)
    if apply:
        ingest_batches.write_catchup_status(
            db, {k: v for k, v in result.items() if k not in ("skipped", "run")})
    return result


def _age_s(now: datetime, ts: Optional[str]) -> float:
    if not ts:
        return float("inf")
    try:
        return (now - datetime.strptime(ts, _TS)).total_seconds()
    except ValueError:
        return float("inf")


def _record_error(body, failures, cand, error: str, on_line) -> None:
    key = str(cand["id"])
    count = int((failures.get(key) or {}).get("count", 0)) + 1
    failures[key] = {"count": count, "photo_count": cand["photo_count"]}
    body["errors"] += 1
    body["error_batches"].append({"batch_id": cand["id"], "directory": cand["directory"],
                                  "error": error, "consecutive": count})
    _say(on_line, f"  [{cand['directory']}] error: {error}")


def _one_batch(db, cand, *, apply, runners, body, needed, settled, failures,
               checked_at, on_line, contrib=None) -> None:
    batch_id, key = cand["id"], str(cand["id"])
    state = batch_state.batch_state(db, batch_id)
    body["checked"] += 1

    rows = state["steps"]
    compact = {r["step"]: (r.get("state"), int(r.get("done") or 0),
                           int(r.get("eligible") or 0), int(r.get("failed") or 0),
                           r.get("waiting_on"))
               for r in rows if r["step"] in _DIAGRAM_STEPS}
    if contrib is not None:
        contrib.append(compact)
    blocked_steps = [r["step"] for r in rows
                     if r["step"] in _DIAGRAM_STEPS and r.get("state") == "blocked"]
    if blocked_steps:
        body["blocked_batches"].append({"batch_id": batch_id,
                                        "directory": cand["directory"],
                                        "steps": blocked_steps})
    needed.update(batch_state.fleet_launch_passes(state))
    worker = [r for r in rows if r["step"] in batch_state.WORKER_PASSES]
    if any(r["state"] == "needs_queue" for r in worker):
        body["needs_fleet"] += 1
    if any(r["state"] in ("queued", "running", "waiting") for r in worker):
        body["waiting"] += 1
    if any(r["state"] == "blocked" for r in rows):
        body["blocked"] += 1

    if state["ready"]:
        # Counted before the next_action test: a ready batch with only the
        # optional rank_measure runnable is still ready.
        body["ready"] += 1
    if state["ready"] and state["next_action"] is None:
        settled[key] = {"photo_count": cand["photo_count"],
                        "updated_at": cand["updated_at"], "checked_at": checked_at,
                        # Compact per-step counts, so a later skip of this
                        # settled batch still adds to the card's diagram.
                        "steps": {k: [v[1], v[2], v[3]] for k, v in compact.items()}}
        failures.pop(key, None)
        return

    res = batch_advance.advance_nas_steps(db, batch_id, apply=apply, runners=runners)
    acted = res["ran"] if apply else [s["step"] for s in res["steps"]
                                      if s["status"] == "would_run"]
    deferred = [f"{s['step']} ({s['reason']})" for s in res["steps"]
                if s["status"] == "deferred"]
    if acted:
        body["advanced"] += 1
        _say(on_line, f"  [{cand['directory']}] "
                      f"{'advanced' if apply else 'would run'}: {', '.join(acted)}")
    if deferred and (acted or res["error"]):
        _say(on_line, f"  [{cand['directory']}] deferred: {'; '.join(deferred)}")
    if res["error"]:
        _record_error(body, failures, cand, res["error"], on_line)
    else:
        failures.pop(key, None)


# ---------------------------------------------------------------------------
# the card's aggregated step diagram
# ---------------------------------------------------------------------------

# Every step but `ingest` (a batch exists, so its sweep is over or reported
# on the sweep banner): what the Catch-up card's diagram draws.
_DIAGRAM_STEPS = tuple(s for s in batch_state.STEP_ORDER if s != "ingest")

# Across many batches the card leads with what is moving, then what still
# needs a click; `blocked` outranks `waiting` as in a single batch
# (batch_state._worker_step), so a failure is never buried behind a
# dependency that may itself never finish.
_AGG_PRECEDENCE = ("running", "queued", "needs_queue", "blocked", "waiting")


def _settled_contribution(prior: dict) -> dict:
    """A settled (ready) batch counts as completed on every step, with the
    counts stored when it settled. An entry written before ``steps`` existed
    (``001812f``) counts as completed with zeros until its next recheck."""
    stored = prior.get("steps") or {}
    out = {}
    for step in _DIAGRAM_STEPS:
        done, eligible, failed = (list(stored.get(step) or []) + [0, 0, 0])[:3]
        out[step] = ("completed", int(done), int(eligible), int(failed), None)
    return out


def aggregate_steps(contrib: list[dict], candidates: int) -> list[dict]:
    """One row per ``_DIAGRAM_STEPS`` step, totalled across every batch in
    ``contrib``. Worker steps sum photo counts; NAS steps count batches
    (``unit: "batches"``, ``eligible`` = candidate batches). Empty when no
    batch contributed."""
    from collections import Counter
    if not contrib:
        return []
    out = []
    for step in _DIAGRAM_STEPS:
        is_worker = step in batch_state.WORKER_PASSES
        states: Counter = Counter()
        waiting_on: Counter = Counter()
        done = eligible = failed = 0
        for batch in contrib:
            st, d, el, f, wo = batch.get(step) or ("completed", 0, 0, 0, None)
            states[st] += 1
            if st == "waiting" and wo:
                waiting_on[wo] += 1
            if is_worker:
                done, eligible, failed = done + d, eligible + el, failed + f
            else:
                done += st == "completed"
                failed += st == "blocked"
        if not is_worker:
            eligible = max(candidates, len(contrib))
        if set(states) == {"completed"}:
            agg = "completed"
        else:
            agg = next((s for s in _AGG_PRECEDENCE if states.get(s)),
                       next(s for s in states if s != "completed"))
        row = {"step": step, "kind": "worker" if is_worker else "nas",
               "state": agg, "done": done, "eligible": eligible, "failed": failed,
               "waiting_on": (waiting_on.most_common(1)[0][0]
                              if agg == "waiting" and waiting_on else None),
               "batches": dict(states), "batches_total": len(contrib),
               # The shape the page's Node reads for a single batch's step.
               "total": eligible, "remaining": max(0, eligible - done),
               "detail": None, "warning": None, "warning_detail": None}
        if not is_worker:
            row["unit"] = "batches"
        out.append(row)
    return out


def summary_line(res: dict, apply: bool) -> str:
    if res.get("skipped") and res["skipped"] != SKIP_YIELD:
        return f"Catch-up skipped: {res['skipped']}"
    passes = ", ".join(res["passes_needed"]) or "none"
    line = (f"Catch-up {'applied' if apply else 'dry run'}: "
            f"{res['candidates']} batches · {res['ready']} ready · "
            f"{res.get('settled_skipped', 0)} unchanged · "
            f"{res['needs_fleet']} need a fleet · {res['waiting']} waiting on workers · "
            f"{res['advanced']} advanced · {res['blocked']} blocked · "
            f"{res['errors']} errors · {res['failed_out']} gave up · "
            f"passes needed: {passes}")
    if res.get("skipped") == SKIP_YIELD:
        line += f" (stopped early: {SKIP_YIELD})"
    return line
