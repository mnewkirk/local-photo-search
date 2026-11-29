"""Derived readiness state for one ingest batch (M "ingest batch" Task 3).

Given a batch — one dated folder, membership derived live from
``photos.folder`` — this reports exactly one of six states for every step of
the pipeline. Nothing here is persisted: the whole module is a read-only
projection over ``photos``, ``worker_claims``, ``worker_processed`` and
``ingest_batch_jobs``, recomputed on every call.

**The trap this module exists for.**
``db.count_unprocessed_photos(pass, photo_ids=...)`` is the claim predicate,
not a progress bar. It answers "what would a worker pick up next?", and it
returns **0** in three quite different situations:

1. the pass is genuinely finished;
2. every remaining photo has ``worker_processed.attempts >=
   MAX_PROCESS_ATTEMPTS``, so the claim path skips it forever — *blocked*;
3. the pass is gated on an input that doesn't exist yet — ``category-content``,
   ``keywords`` and ``verify`` all require ``description IS NOT NULL``, so
   before ``describe`` runs they count 0 photos — *waiting*.

Reading `remaining == 0` as "completed" therefore reports a batch ready when
it has not started. So each pass carries four numbers instead of one:

  ``total``      every photo in the batch
  ``eligible``   photos this pass can act on at all (== total, except the
                 three description-gated passes)
  ``remaining``  ``worker_api._count_scoped`` — what a worker would claim
  ``failed``     eligible photos whose attempts are exhausted *and* whose
                 output column is still missing
  ``done``       ``eligible - remaining - failed``, floored at 0. Every
                 pass's ``remaining`` now excludes exhausted photos, so
                 ``failed`` and ``remaining`` are disjoint. See
                 ``_REMAINING_FILTERS_ATTEMPTS``.

and `completed` is ``done == total``, never ``remaining == 0``.

**Worker-pass state precedence: running > completed > blocked > queued >
waiting > needs_queue.** `completed` deliberately outranks an open job row,
because a worker pass's job row is opened by a fleet launch and nothing ever
closes one — completion is provable from the data instead. With `queued`
first, a pass the fleet had finished kept reading `queued` for the row's full
six-hour TTL, so the batch could never read `ready` and the launch button's
"already running" refusal stayed armed after the fleet had exited. `blocked`
outranks `queued` for the mirror-image reason: an open row must not hide a
pass whose every remaining photo has exhausted its attempts. Job-only steps
(``_job_only_step``) and the two computed NAS steps keep their own ordering —
for them a *closed* row is the only evidence of success, so an open one still
means queued.

The per-pass "output missing" predicates in ``_OUTPUT_MISSING`` below are
transcribed from ``db.count_unprocessed_photos`` (photosearch/db.py ~2199)
so that ``done``/``failed``/``remaining`` stay mutually consistent — each
pass has its own column test and ``verify``'s is different again. Change one
and you must change the other.
"""

from __future__ import annotations

import json

from . import ingest_batches
from .db import MAX_PROCESS_ATTEMPTS, PASS_MEDIA, media_sql

# Dependency order, which is also the fleet's drain order: verify runs right
# after describe because a verify rewrite REPLACES the description, and
# category-content / keywords are extracted from it — run them first and they
# describe text that is gone (13,637 photos on 2026-10-04). It also loads each
# model once: qwen3.5 describe -> (+gemma) verify -> gemma text x2 -> minicpm.
#
# The video passes (docs/plans/video-support.md) run over the batch's VIDEOS
# only (db.PASS_MEDIA). `video-probe` (step 2b) depends on nothing;
# `video-proxy` (the D12 fallback: an H.264 playable copy of a video the
# browser cannot play) on the probe only — it sits right after it so a new
# shoot's clips become playable before the long scan / LLM passes;
# `video-scan` (step 3) on the probe; `video-subjects` (step 3b, VLM
# grounding) and `video-describe` (step 5) on the scan.
#
# Where they sit (step 5, "as built"): video-describe writes a description
# that category-content / keywords then read, so it must drain BEFORE them —
# and it needs the scan's keyframes, so probe + scan must come before it too.
# The order also keeps each model loaded once across adjacent passes:
#   faces -> video-probe -> video-scan   (InsightFace + CLIP, no LLM)
#   aesthetics -> video-subjects         (qwen2.5-vl, roles aesthetics/subject)
#   describe -> video-describe -> verify (qwen3.5-9b; verify regens with it)
#   verify -> category-content -> keywords (gemma) -> category-visual (minicpm)
# The cost: a batch's videos are downloaded and scanned before its stills'
# LLM passes begin (videos are a few per batch; the scan is what makes them
# searchable at all, the same reason clip runs first).
WORKER_PASSES = ("clip", "faces", "quality", "video-probe", "video-proxy", "video-scan",
                 "aesthetics", "video-subjects", "describe", "video-describe",
                 "verify", "category-content", "keywords", "category-visual")
# `rank_measure` is a NAS step, not a desktop one. It decodes every photo at
# full native resolution to measure face sharpness, and only the NAS holds the
# originals — the desktop replica has the DB and the thumbnails and no files at
# all. The original plan labelled it "desktop-only" on the theory that it is
# heavy; heavy it is (~10 min for 1,260 photos on the N100), but heavy where
# the pixels are. As a desktop step it had no runner anywhere and read
# "Needs to be queued" forever.
#
# `sharpness` (schema v33, photosearch/sharpness_backfill.py) is NOT a batch
# step any more (removed 2026-10-18). Its only consumer was going to be a
# derived `blurry` tag, and that failed its labelled eval
# (docs/plans/sharpness-measurement.md, CLOSED), so every batch showed a
# "Needs to be queued" box for N100 work nothing reads. The backfill stays
# reachable as `photosearch sharpness` and the opt-in maintenance stage.
NAS_STEPS = ("stacking", "normalize_aesthetics", "match_faces",
             "resolve_dups", "warm_crops", "rank_measure")
# NAS steps that do NOT gate `ready` — optional work the owner can run from
# the same button, but a batch is reviewable without it. Subtracted from
# `ready` explicitly: the rule is "every step in WORKER_PASSES + NAS_STEPS",
# so moving a step into NAS_STEPS would otherwise silently make it a gate.
OPTIONAL_STEPS = ("rank_measure",)
STEP_ORDER = ("ingest",) + WORKER_PASSES + NAS_STEPS
DEPENDS_ON = {"category-content": "describe", "keywords": "describe",
              "verify": "describe", "normalize_aesthetics": "aesthetics",
              "match_faces": "faces", "resolve_dups": "match_faces",
              "warm_crops": "faces", "rank_measure": "faces",
              "video-scan": "video-probe",
              "video-proxy": "video-probe",
              "video-subjects": "video-scan", "video-describe": "video-scan"}
# Second dependencies, for the job-only NAS steps that must also wait on a
# pass DEPENDS_ON cannot name (it holds one). video-scan writes the video
# faces rows, so matching them and warming crops waits on it too. A batch
# with no videos reads video-scan completed, so this never holds it up.
EXTRA_DEPENDS_ON = {"match_faces": ("video-scan",), "warm_crops": ("video-scan",),
                    # a video's description comes from video-describe, not
                    # describe (step 5); a batch with no videos reads it
                    # completed, so stills-only batches are unaffected.
                    "category-content": ("video-describe",),
                    "keywords": ("video-describe",)}
STATES = ("completed", "running", "queued", "needs_queue", "waiting", "blocked")

# Steps whose only completion evidence is a closed ingest_batch_jobs row —
# they write no per-photo column this module could count. Public because
# `ingest_batches.register_batch` has to drop exactly these rows when late
# photos re-open a batch: their closed row would otherwise keep reading
# `completed` for photos that have never been touched.
JOB_ONLY_STEPS = ("match_faces", "resolve_dups", "warm_crops", "rank_measure")

# Passes gated on an existing description. `eligible` is the count of batch
# photos that have one; everything else is `total`.
_DESCRIPTION_GATED = ("category-content", "keywords", "verify")
# The description-gated passes that also read VIDEO descriptions
# (PASS_MEDIA "any", written by video-describe). verify stays still-only (D18).
_VIDEO_DESCRIBED_TOO = ("category-content", "keywords")

# SQLite's variable cap. Mirrors worker_api._SCOPE_CHUNK — a batch is
# typically 1-3k photos but a big card dump can be far larger.
_ID_CHUNK = 20000

# Per-pass "the output is still missing" column test, transcribed from
# db.count_unprocessed_photos. `p` is the photos alias.
#
#   clip             photos.id NOT IN clip_embeddings
#   faces            no faces row for the photo
#   quality          aesthetic_score OR aesthetic_concepts NULL
#   aesthetics       aes_overall IS NULL
#   describe         description IS NULL
#   category-visual  visual_tags IS NULL
#   category-content categories IS NULL  AND description IS NOT NULL
#   keywords         keywords IS NULL    AND description IS NOT NULL
#   verify           verified_at IS NULL AND description IS NOT NULL
#
# The description clause is kept on the three gated passes because a photo
# with no description has not *failed* that pass, it has never been offered
# it. (That makes `failed` a subset of `eligible` in every case but one: a
# photo whose description is the empty string is excluded from `eligible` by
# the `!= ''` rule below while db.py's `IS NOT NULL` still counts it here.
# `done` floors at 0, so the only effect is a conservative under-count.)
_OUTPUT_MISSING = {
    "clip": "p.id NOT IN (SELECT photo_id FROM clip_embeddings)",
    "faces": "NOT EXISTS (SELECT 1 FROM faces f WHERE f.photo_id = p.id)",
    "quality": "(p.aesthetic_score IS NULL OR p.aesthetic_concepts IS NULL)",
    "aesthetics": "p.aes_overall IS NULL",
    "describe": "p.description IS NULL",
    "category-visual": "p.visual_tags IS NULL",
    "category-content": "p.categories IS NULL AND p.description IS NOT NULL",
    "keywords": "p.keywords IS NULL AND p.description IS NOT NULL",
    "verify": "p.verified_at IS NULL AND p.description IS NOT NULL",
    # a stored probe ERROR is a probe — it counts done, named in `detail`
    "video-probe": "NOT EXISTS (SELECT 1 FROM video_meta vm "
                   "WHERE vm.photo_id = p.id AND vm.probe_version >= {probe_version})",
    # probed, playable (or ZIP-wrapped), not Live, scan missing — the claim
    # predicate itself (video_scan_store.claimable_sql). A stored scan error
    # is a scan; unreadable and Live videos are never offered, so they count
    # done once probed (see _worker_step's `eligible`).
    "video-scan": "{video_scan_missing}",
    # probed readable, not Live, needs a proxy, proxy missing/stale — the
    # claim predicate (video_proxy.claimable_sql). A video the browser plays
    # as-is (proxy_needed = 0), an unreadable / ZIP-wrapped one and a Live
    # clip are never offered and count done once probed.
    "video-proxy": "{video_proxy_missing}",
    # cleanly scanned, not Live, subjects missing or stale — the claim
    # predicate (video_subjects_store.claimable_sql). Scan errors, unreadable
    # and Live videos are never offered and count done once the scan is
    # settled (see _worker_step's `eligible`).
    "video-subjects": "{video_subjects_missing}",
    # cleanly scanned, not Live, no description — the claim predicate
    # (video_describe_store.claimable_sql). Scan errors, unreadable and Live
    # videos are never offered and count done once the scan is settled.
    "video-describe": "{video_describe_missing}",
}

# Passes for which "attempts exhausted and still no output" means the work is
# DONE, not failed — because an empty result is a legitimate one.
#
# `faces` is the only one. A photo with nobody facing the camera has no `faces`
# rows after a perfectly successful run. The server now records that as
# TERMINAL — `worker_processed.attempts` set straight to MAX_PROCESS_ATTEMPTS on
# the first clean empty result (db.mark_processed(terminal=True)) — so it is
# detected once, not three times. Either way it ends exhausted with no rows, and
# this rule is what reads it as done. On the first real batch (2026-09-19, 1,373
# photos) 113 photos sat at attempts=3 with no face rows — every one a player
# facing away or a distant shot — while 3,696 faces were found in the other
# 1,260. Counting those as `failed` read the pass as `blocked` and held
# match_faces / warm_crops / rank_measure in `waiting` behind a pass that had
# finished. A genuinely corrupt file (detection raising three times) ends in the
# same place and is indistinguishable here; it is rare, and the step's `detail`
# reports the count so it is not hidden.
_EMPTY_OUTPUT_IS_DONE = {"faces": "no detectable face"}

# Does this pass's *claim* predicate (what `remaining` counts) exclude photos
# whose attempts are exhausted? Every pass does now. `clip`, `quality` and
# `verify` used to carry no attempts filter — a photo that failed them every
# time was re-claimed forever and could never read `blocked` — until they
# joined the ledger. The table stays because the arithmetic below is only
# right for the True shape; a pass added without the cap must say False here.
# That single fact decides two things:
#
#   True  -> `failed` and `remaining` are DISJOINT sets.
#            done    = eligible - remaining - failed
#            blocked = remaining == 0 and failed > 0
#   False -> `failed` is a SUBSET of `remaining` (an exhausted photo is still
#            counted as claimable). Subtracting it as well would under-count
#            `done` by exactly `failed`.
#            done    = eligible - remaining
#            blocked = remaining == failed and failed > 0   (every photo the
#                      fleet would still claim is one it can never finish)
_REMAINING_FILTERS_ATTEMPTS = {
    "clip": True,
    "faces": True,
    "quality": True,
    "aesthetics": True,
    "describe": True,
    "category-visual": True,
    "category-content": True,
    "keywords": True,
    "verify": True,
    "video-probe": True,
    "video-proxy": True,
    "video-scan": True,
    "video-subjects": True,
    "video-describe": True,
}


# ---------------------------------------------------------------------------
# id-list helpers (chunked — never one query per photo)
# ---------------------------------------------------------------------------

def _chunks(ids: list[int]):
    for i in range(0, len(ids), _ID_CHUNK):
        yield ids[i:i + _ID_CHUNK]


def _count_where(db, ids: list[int], where: str, params: tuple = ()) -> int:
    """COUNT of batch photos matching `where` (a fragment over alias `p`)."""
    if not ids:
        return 0
    total = 0
    for chunk in _chunks(ids):
        placeholders = ",".join("?" * len(chunk))
        row = db.conn.execute(
            f"SELECT COUNT(*) FROM photos p "
            f"WHERE p.id IN ({placeholders}) AND ({where})",
            list(chunk) + list(params),
        ).fetchone()
        total += row[0]
    return total


def _running_passes(db, id_set: set[int]) -> set[str]:
    """Pass types with a live claim covering at least one batch photo.

    One query for the whole table — worker_claims holds one row per in-flight
    worker batch, so it is tiny (tens of rows), and the JSON photo_ids column
    can't be joined against in SQL anyway.
    """
    rows = db.conn.execute(
        "SELECT pass_type, photo_ids FROM worker_claims "
        "WHERE expires_at > datetime('now')"
    ).fetchall()
    running = set()
    for row in rows:
        if row["pass_type"] in running:
            continue
        try:
            claimed = json.loads(row["photo_ids"])
        except (TypeError, ValueError):
            continue
        if id_set.intersection(claimed):
            running.add(row["pass_type"])
    return running


def _step_row(step: str, kind: str, state: str, *, total: int, eligible: int,
              done: int, remaining: int, failed: int = 0,
              waiting_on: str | None = None, detail: str | None = None) -> dict:
    # `warning` / `warning_detail`: a finished step that is still wrong in
    # aggregate (category-visual collapse). Null on every other step, so the
    # row shape stays uniform.
    return {"step": step, "kind": kind, "state": state, "total": total,
            "eligible": eligible, "done": done, "remaining": remaining,
            "failed": failed, "waiting_on": waiting_on, "detail": detail,
            "warning": None, "warning_detail": None}


# ---------------------------------------------------------------------------
# ingest
# ---------------------------------------------------------------------------

def _ingest_step(batch: dict, sweep: dict | None, total: int) -> dict:
    """The batch exists, so the move+index sweep either finished, is still
    running, or failed. There is nothing per-photo to count here — the state
    carries the meaning and the numbers just mirror it."""
    state, detail = "completed", None
    if sweep is not None:
        if sweep["status"] in ("moving", "indexing"):
            state = "running"
            detail = "stalled" if sweep.get("stalled") else None
        elif sweep["status"] == "failed":
            state = "blocked"
            detail = sweep.get("error")
    done = total if state == "completed" else 0
    return _step_row("ingest", "ingest", state, total=total, eligible=total,
                     done=done, remaining=total - done, detail=detail)


# ---------------------------------------------------------------------------
# worker passes
# ---------------------------------------------------------------------------

def _failed_sql(pass_type: str) -> tuple[str, tuple]:
    """The photo-level predicate behind a worker step's `failed` count: the
    pass's output is still missing, the photo is of the pass's media, and its
    attempts are exhausted. One fragment over alias `p`, shared by
    `_worker_step` (COUNT) and `blocked_photo_ids` (the ids themselves), so
    the list the page shows can never disagree with the number on the box.

    Does NOT apply `_EMPTY_OUTPUT_IS_DONE` — callers do, because for `faces`
    the count is still wanted (it becomes the step's `detail`)."""
    missing = _OUTPUT_MISSING[pass_type]
    if pass_type == "video-probe":
        from .video_probe import PROBE_VERSION
        missing = missing.format(probe_version=int(PROBE_VERSION))
    elif pass_type == "video-scan":
        from .video_scan_store import claimable_sql
        missing = missing.format(video_scan_missing=claimable_sql("p"))
    elif pass_type == "video-proxy":
        from .video_proxy import claimable_sql as proxy_claimable
        missing = missing.format(video_proxy_missing=proxy_claimable("p"))
    elif pass_type == "video-subjects":
        from .video_subjects_store import claimable_sql as subjects_claimable
        missing = missing.format(video_subjects_missing=subjects_claimable("p"))
    elif pass_type == "video-describe":
        from .video_describe_store import claimable_sql as describe_claimable
        missing = missing.format(video_describe_missing=describe_claimable("p"))
    media = media_sql(pass_type, "p")
    if media:
        missing = f"({missing}) AND {media}"
    return (
        f"({missing}) AND EXISTS (SELECT 1 FROM worker_processed wp "
        f"  WHERE wp.photo_id = p.id AND wp.pass_type = ? "
        f"    AND wp.attempts >= {MAX_PROCESS_ATTEMPTS})",
        (pass_type,),
    )

def _pass_counts(db, pass_type: str, ids: list[int], total: int,
                 described: int) -> dict:
    """One worker pass's numbers over `ids`: ``eligible``, ``remaining``,
    ``failed``, ``done``, ``stuck`` and ``detail``. `total` / `described` are
    already scoped to the pass's media (``_pass_media_counts``).

    The ONE place a pass is counted: a batch card (``_worker_step``) and the
    Catch-up card's live overlay (``worker_pass_counts`` via
    ``batch_api._live_counts``) both call it, so the two never disagree."""
    from . import worker_api  # deferred: pulls in FastAPI

    # The `if ids else 0` guard is load-bearing, not defensive tidiness:
    # every branch of db.count_unprocessed_photos tests `if photo_ids:`, so an
    # EMPTY list falls through to the whole-library query and the batch would
    # report the entire backlog as its own. Membership is derived live from
    # photos.folder, so a batch really can empty out later — a dedup prune,
    # purge-nonimage-photos, or a clock retime that rewrites `folder`.
    remaining = worker_api._count_scoped(db, pass_type, ids) if ids else 0

    failed = _count_where(db, ids, *_failed_sql(pass_type))

    # See _EMPTY_OUTPUT_IS_DONE: for `faces`, exhausted-with-no-rows is a
    # finished photo that had nothing to find, so it counts toward `done`.
    detail = None
    if pass_type in _EMPTY_OUTPUT_IS_DONE and failed:
        detail = f"{failed:,} with {_EMPTY_OUTPUT_IS_DONE[pass_type]}"
        failed = 0

    if pass_type == "video-probe" and ids:
        detail = _probe_error_detail(db, ids)

    eligible = described if pass_type in _DESCRIPTION_GATED else total
    if pass_type == "video-scan":
        # Gated on the probe, like the description-gated passes: an unprobed
        # video is not claimable yet, and must not read as done.
        from .video_scan_store import probed_sql, scan_error_sql
        eligible = _count_where(db, ids, f"{probed_sql('p')} AND {media_sql(pass_type, 'p')}") if ids else 0
        n_err = _count_where(db, ids, scan_error_sql("p")) if ids else 0
        detail = f"{n_err:,} unreadable" if n_err else None
    elif pass_type == "video-proxy":
        # Gated on the probe (it decides proxy_needed). Videos that play as-is
        # are eligible and never claimable, so they count done.
        from .video_proxy import proxied_sql
        from .video_scan_store import probed_sql
        eligible = _count_where(db, ids, f"{probed_sql('p')} AND {media_sql(pass_type, 'p')}") if ids else 0
        if ids:
            n_px = _count_where(db, ids, proxied_sql("p"))
            n_asis = _count_where(
                db, ids, "p.id IN (SELECT photo_id FROM video_meta WHERE proxy_needed = 0)")
            parts = ([f"{n_px:,} proxied"] if n_px else []) + \
                    ([f"{n_asis:,} play as-is"] if n_asis else [])
            detail = ", ".join(parts) or None
    elif pass_type == "video-subjects":
        # Gated on the scan: a video video-scan has not settled (unprobed,
        # unscanned, stale scan) is not claimable yet and must not read done.
        from .video_subjects_store import eligible_sql as subjects_eligible
        eligible = _count_where(
            db, ids, f"{subjects_eligible('p')} AND {media_sql(pass_type, 'p')}") if ids else 0
    elif pass_type == "video-describe":
        from .video_describe_store import eligible_sql as describe_eligible
        eligible = _count_where(
            db, ids, f"{describe_eligible('p')} AND {media_sql(pass_type, 'p')}") if ids else 0

    # See _REMAINING_FILTERS_ATTEMPTS: for the passes whose claim predicate
    # has no attempts filter, `failed` is already counted inside `remaining`,
    # so subtracting it again would under-count `done` by exactly `failed`.
    disjoint = _REMAINING_FILTERS_ATTEMPTS[pass_type]
    done = max(0, eligible - remaining - failed if disjoint else eligible - remaining)
    stuck = (remaining == 0) if disjoint else (remaining == failed)
    return {"eligible": eligible, "remaining": remaining, "failed": failed,
            "done": done, "stuck": stuck, "detail": detail}


def _pass_media_counts(db, pass_type: str, ids: list[int],
                       cache: dict) -> tuple[int, int]:
    """(total, described) of `ids` for `pass_type`'s media (db.PASS_MEDIA):
    the image passes count only stills, the "any" passes everything. `cache`
    (one dict per id list) keeps a batch at most two extra COUNTs per media
    kind."""
    kind = PASS_MEDIA[pass_type]
    if pass_type in _VIDEO_DESCRIBED_TOO:
        # "any" text passes: a video that can never be described (Live,
        # unreadable, scan error) is not work for them — drop it from the
        # total so it cannot hold the step at needs_queue / waiting.
        a_total, a_described = _media_counts_kind(db, kind, pass_type, ids, cache)
        if ("never_described",) not in cache:
            from .video_describe_store import never_described_sql
            cache[("never_described",)] = _count_where(db, ids, never_described_sql("p"))
        return a_total - cache[("never_described",)], a_described
    return _media_counts_kind(db, kind, pass_type, ids, cache)


def _media_counts_kind(db, kind: str, pass_type: str, ids: list[int],
                       cache: dict) -> tuple[int, int]:
    key = ("kind", kind)
    if key not in cache:
        frag = media_sql(pass_type, "p")
        desc = "p.description IS NOT NULL AND p.description != ''"
        if frag is None:
            cache[key] = (len(ids), _count_where(db, ids, desc))
        else:
            cache[key] = (_count_where(db, ids, frag),
                          _count_where(db, ids, f"{desc} AND {frag}"))
    return cache[key]


def worker_pass_counts(db, pass_type: str, ids: list[int],
                       cache: dict | None = None) -> dict:
    """``{total, eligible, remaining, failed, done, stuck}`` for one worker
    pass over any id list, counted exactly as a batch card counts it."""
    cache = {} if cache is None else cache
    total, described = _pass_media_counts(db, pass_type, ids, cache)
    c = _pass_counts(db, pass_type, ids, total, described)
    return {"total": total, "eligible": c["eligible"], "remaining": c["remaining"],
            "failed": c["failed"], "done": c["done"], "stuck": c["stuck"]}


def _worker_step(db, pass_type: str, ids: list[int], total: int,
                 described: int, running: set[str], open_steps: set[str],
                 completed: set[str], batch_total: int | None = None) -> dict:
    """`total` / `described` are already scoped to the pass's media
    (db.PASS_MEDIA — a still pass never counts the batch's videos), so a
    batch holding videos can still read `completed` on its image passes.
    `batch_total` is the whole batch; a pass with nothing of its media in a
    non-empty batch is trivially complete."""
    if batch_total is None:
        batch_total = total

    c = _pass_counts(db, pass_type, ids, total, described)
    remaining, failed, detail = c["remaining"], c["failed"], c["detail"]
    eligible, done, stuck = c["eligible"], c["done"], c["stuck"]

    # Precedence: running > completed > blocked > queued > waiting > needs_queue.
    #
    # **`completed` outranks `queued`, and that is the whole point.** A worker
    # pass's job row is opened by a fleet launch and nothing ever closes it —
    # nothing should have to, because completion is provable from the data
    # (`done == total`). When `queued` won, a pass the fleet had finished kept
    # reading `queued` for the row's full six-hour TTL: the batch could never
    # read `ready`, and `batch-launch-fleet`'s "a fleet is already running"
    # refusal stayed armed long after the fleet had exited.
    #
    # `blocked` outranks `queued` for the same reason in the other direction:
    # an open row must not hide a pass whose every remaining photo has
    # exhausted its attempts. There is nothing queued about work that can
    # never be claimed again.
    #
    # NOTE this also puts `blocked` above `waiting`, so a gated pass that has
    # both un-described photos and exhausted described ones reports the
    # exhaustion. That is deliberate: `waiting` reads as "nothing to do yet",
    # which would bury a real failure behind a dependency that may itself
    # never finish.
    depends_on = DEPENDS_ON.get(pass_type)
    # A gated pass can wait on a second producer (category-content /
    # keywords: describe for stills, video-describe for videos). Report the
    # first one that has not completed.
    deps = [d for d in ((depends_on,) + EXTRA_DEPENDS_ON.get(pass_type, ()))
            if d is not None]
    pending = next((d for d in deps if d not in completed), None)
    if pass_type in running:
        state, waiting_on = "running", None
    elif batch_total > 0 and done == total:
        state, waiting_on = "completed", None
    elif stuck and failed > 0:
        # Every photo the fleet would still claim for this pass is one it has
        # already given up on.
        state, waiting_on = "blocked", None
    elif pass_type in open_steps:
        state, waiting_on = "queued", None
    elif eligible < total and pending is not None:
        # The count-zero trap: this pass hasn't become eligible yet.
        state, waiting_on = "waiting", pending
    else:
        state, waiting_on = "needs_queue", None

    row = _step_row(pass_type, "worker", state, total=total, eligible=eligible,
                    done=done, remaining=remaining, failed=failed,
                    waiting_on=waiting_on, detail=detail)
    if pass_type == "category-visual" and ids:
        # A collapse (one tag set stamped on the whole shoot) is invisible per
        # photo and does not change the step's state — the pass DID finish.
        # It is a flag for a human, carried in additive keys so the state
        # machine and the caption are untouched. See visual_collapse.py.
        from .visual_collapse import batch_warning, stats_for_ids
        stats = stats_for_ids(db.conn, ids)
        row["collapse"] = stats
        row["warning"], row["warning_detail"] = batch_warning(stats)
    return row


def _probe_error_detail(db, ids: list[int]) -> str | None:
    """"N unreadable (M zip-wrapped)" for the batch's videos whose current
    probe stored an error — done, like a stored decode error, because
    the error IS the stored result. ZIP-wrapped files are counted apart:
    video-scan can still recover them (video_probe.classify_probe_error)."""
    from .video_probe import PROBE_VERSION, ZIP_WRAPPED
    cur = ("p.id IN (SELECT vm.photo_id FROM video_meta vm "
           "WHERE vm.probe_error IS NOT NULL AND vm.probe_version >= ?{})")
    n = _count_where(db, ids, cur.format(""), (PROBE_VERSION,))
    if not n:
        return None
    z = _count_where(db, ids, cur.format(" AND vm.probe_error LIKE ?"),
                     (PROBE_VERSION, ZIP_WRAPPED + "%"))
    return f"{n:,} unreadable" + (f" ({z:,} zip-wrapped)" if z else "")


# ---------------------------------------------------------------------------
# NAS / desktop steps
# ---------------------------------------------------------------------------

def _stacking_step(db, ids: list[int], total: int, open_steps: set[str],
                   closed: set[str]) -> dict:
    """Every dated photo should land in a stack — but a shoot with no bursts
    legitimately produces none, so a *closed* job row also counts as done."""
    # Stills only: stacking.detect_stacks never considers a video row, so
    # counting one here would leave the step `remaining` forever.
    eligible = _count_where(db, ids, "p.date_taken IS NOT NULL AND p.media_type IS NULL")
    remaining = _count_where(
        db, ids,
        "p.date_taken IS NOT NULL AND p.media_type IS NULL AND NOT EXISTS "
        "(SELECT 1 FROM stack_members sm WHERE sm.photo_id = p.id)")
    done = max(0, eligible - remaining)

    if remaining == 0 or "stacking" in closed:
        state = "completed"
    elif "stacking" in open_steps:
        state = "queued"
    else:
        state = "needs_queue"
    return _step_row("stacking", "nas", state, total=total, eligible=eligible,
                     done=done, remaining=remaining)


def _normalize_aesthetics_step(db, ids: list[int], total: int,
                               open_steps: set[str], completed: set[str]) -> dict:
    """Percentile refresh for photos the VLM has scored.

    `waiting` is checked BEFORE `completed` here: with no `aes_overall`
    anywhere, there is nothing to normalize and `remaining` is 0 — which
    would read as completed before the aesthetics pass has run at all.
    """
    eligible = _count_where(db, ids, "p.aes_overall IS NOT NULL")
    remaining = _count_where(
        db, ids, "p.aes_overall IS NOT NULL AND p.aes_overall_pct IS NULL")
    done = max(0, eligible - remaining)

    depends_on = DEPENDS_ON["normalize_aesthetics"]
    waiting_on = None
    if depends_on not in completed:
        state, waiting_on = "waiting", depends_on
    elif remaining == 0:
        state = "completed"
    elif "normalize_aesthetics" in open_steps:
        state = "queued"
    else:
        state = "needs_queue"
    return _step_row("normalize_aesthetics", "nas", state, total=total,
                     eligible=eligible, done=done, remaining=remaining,
                     waiting_on=waiting_on)


def _job_only_step(step: str, kind: str, total: int, open_steps: set[str],
                   closed: set[str], completed: set[str]) -> dict:
    """match_faces / resolve_dups / warm_crops / rank_measure — these write no
    per-photo column this module can count, so a closed job row is the only
    completion evidence there is."""
    deps = [d for d in ((DEPENDS_ON.get(step),) + EXTRA_DEPENDS_ON.get(step, ()))
            if d is not None]
    pending = next((d for d in deps if d not in completed), None)
    waiting_on = None
    if step in closed:
        state = "completed"
    elif pending is not None:
        state, waiting_on = "waiting", pending
    elif step in open_steps:
        state = "queued"
    else:
        state = "needs_queue"
    done = total if state == "completed" else 0
    return _step_row(step, kind, state, total=total, eligible=total, done=done,
                     remaining=total - done, waiting_on=waiting_on)


# ---------------------------------------------------------------------------
# next_action
# ---------------------------------------------------------------------------

def _optional_runnable(steps: dict[str, dict]) -> bool:
    """Is an OPTIONAL step sitting there waiting to be run?

    This is what keeps `rank_measure` from being a dead end. It does not gate
    `ready`, so a naive `if ready: return None` left the box reading "Needs to
    be queued" with no action that would ever run it — which is exactly the
    state the live batch was stuck in.
    """
    return any(steps[s]["state"] == "needs_queue"
               for s in OPTIONAL_STEPS if s in steps)


def _next_action(steps: dict[str, dict], ready: bool, total: int) -> str | None:
    if ready and not _optional_runnable(steps):
        return None
    if total == 0:
        # A batch whose photos are gone (deleted, re-foldered, pruned). The
        # frozen `completed` rule is `total > 0 and done == total`, so an
        # empty batch is deliberately never completed and never `ready` — but
        # there is no action either: scoping a fleet run or a NAS stage to an
        # empty directory does nothing (the worker API 404s on it). The steps
        # still read `needs_queue`; this is what stops the UI acting on that.
        return None
    if steps["ingest"]["state"] == "running":
        return "wait_ingest"
    if any(steps[p]["state"] == "needs_queue" for p in WORKER_PASSES):
        return "launch_fleet"
    if any(steps[s]["state"] == "needs_queue"
           for s in NAS_STEPS if s not in OPTIONAL_STEPS):
        return "advance_nas"
    if ready:
        # Every required step is done and an OPTIONAL one is still runnable —
        # so the button offers it while the page already says "Ready to
        # review". The optional step is deliberately offered ONLY from here:
        # a batch that is blocked, or still has a pass in flight, has a more
        # important thing to say than "you could also measure sharpness".
        return "advance_nas"
    if any(s["state"] == "blocked" for s in steps.values()):
        return "review_blocked"
    return "wait"


# ---------------------------------------------------------------------------
# blocked photos — what a `blocked` step box is made of
# ---------------------------------------------------------------------------
#
# docs/plans/batch-blocked-rerun.md. `_worker_step` keeps only the COUNT of
# exhausted photos; these return the photos themselves so the page can name
# them, show why they failed, and offer a re-run. Same predicate
# (`_failed_sql`), so the list always matches the number on the box.

def blocked_photo_ids(db, batch_id: int, step: str) -> list[int]:
    """Ids of the batch's photos that `step`'s `failed` count is made of,
    ascending.

    ``[]`` at once for anything but a worker pass, and for a pass in
    `_EMPTY_OUTPUT_IS_DONE` (`faces`): its exhausted no-face photos are DONE,
    and listing them as blocked would invite re-running a detector that
    already found nobody — `_worker_step` never reports `faces` blocked for
    the same reason. The guard is explicit so a stale or hand-typed step name
    cannot reach them either.

    Raises ValueError for an unknown batch, like `batch_state`.
    """
    if step not in WORKER_PASSES or step in _EMPTY_OUTPUT_IS_DONE:
        return []
    batch = ingest_batches.get_batch(db, batch_id)
    if batch is None:
        raise ValueError(f"no such batch: {batch_id!r}")
    return _blocked_among(db, ingest_batches.batch_photo_ids(db, batch), step)


def catchup_blocked_photo_ids(db, step: str) -> list[int]:
    """`blocked_photo_ids` across every catch-up candidate batch at once
    (`ingest_batches.catchup_photo_ids`): the Catch-up card's one panel."""
    if step not in WORKER_PASSES or step in _EMPTY_OUTPUT_IS_DONE:
        return []
    return _blocked_among(db, ingest_batches.catchup_photo_ids(db), step)


def _blocked_among(db, ids: list[int], step: str) -> list[int]:
    """The ids among `ids` that `step`'s `failed` count is made of, ascending."""
    where, params = _failed_sql(step)
    out: list[int] = []
    for chunk in _chunks(ids):
        placeholders = ",".join("?" * len(chunk))
        out.extend(r[0] for r in db.conn.execute(
            f"SELECT p.id FROM photos p "
            f"WHERE p.id IN ({placeholders}) AND ({where})",
            list(chunk) + list(params),
        ).fetchall())
    return sorted(out)


def blocked_photo_detail(db, batch_id: int, step: str, limit: int = 200) -> dict:
    """``{"total", "truncated", "photos": [{photo_id, filename, attempts,
    last_error}]}`` for `step`'s blocked photos, the first `limit` by id.

    `attempts` comes from `worker_processed`. `last_error` is the message of
    the NEWEST `index_errors` row with ``pass_type = step AND filepath =
    str(photo_id)`` — that column holds the stringified photo id only for the
    worker-failure writers (`worker_api._record_worker_failures`,
    `_record_write_failure`; every other `log_error` caller stores a path or
    basename), so the match is specific to these failures. The message is
    returned verbatim, including the server's ``worker: `` prefix. None when
    no such row exists (e.g. a pre-ledger failure).

    Costs one ids query, one detail query over at most `limit` photos, and one
    `index_errors` read filtered to those ids — never a query per photo.
    """
    return _blocked_detail(db, blocked_photo_ids(db, batch_id, step), step, limit)


def catchup_blocked_photo_detail(db, step: str, limit: int = 200) -> dict:
    """`blocked_photo_detail` across every catch-up candidate batch. Each photo
    also carries `folder` and `batch_id`, so the panel can label a tile with
    its batch and invalidate the batches a re-run touched."""
    out = _blocked_detail(db, catchup_blocked_photo_ids(db, step), step, limit)
    if out["photos"]:
        batch_by_dir = {b["directory"]: b["id"]
                        for b in ingest_batches.catchup_candidates(db)}
        for p in out["photos"]:
            p["batch_id"] = batch_by_dir.get(p.get("folder"))
    return out


def _blocked_detail(db, ids: list[int], step: str, limit: int) -> dict:
    limit = max(0, int(limit))
    shown = ids[:limit]
    photos: list[dict] = []
    if shown:
        placeholders = ",".join("?" * len(shown))
        rows = db.conn.execute(
            f"SELECT p.id, p.filename, p.filepath, p.folder, wp.attempts FROM photos p "
            f"LEFT JOIN worker_processed wp "
            f"  ON wp.photo_id = p.id AND wp.pass_type = ? "
            f"WHERE p.id IN ({placeholders}) ORDER BY p.id",
            [step] + shown,
        ).fetchall()
        # Ascending id order, so the last row seen per photo is the newest.
        last_error: dict[str, str] = {}
        for e in db.conn.execute(
            f"SELECT filepath, message FROM index_errors "
            f"WHERE pass_type = ? AND filepath IN ({placeholders}) ORDER BY id",
            [step] + [str(i) for i in shown],
        ).fetchall():
            last_error[e[0]] = e[1]
        for r in rows:
            filename = r["filename"] or (r["filepath"] or "").rsplit("/", 1)[-1]
            photos.append({
                "photo_id": r["id"],
                "filename": filename,
                "folder": r["folder"],
                "attempts": r["attempts"],
                "last_error": last_error.get(str(r["id"])),
            })
    return {"total": len(ids), "truncated": len(ids) > len(shown),
            "photos": photos}


# ---------------------------------------------------------------------------
# public entry point
# ---------------------------------------------------------------------------

def fleet_launch_passes(state: dict) -> list[str]:
    """The worker passes one fleet launch should cover, in WORKER_PASSES order.

    **Not just the `needs_queue` ones.** The fleet is launched with
    `sequential=True` and WORKER_PASSES is already a valid dependency order,
    so one launch can drain the whole pipeline — and it has to, because the
    three description-gated passes are `waiting` at click time and a second
    launch mid-run is refused (it would kill the running fleet). Leaving them
    out meant `category-content` / `keywords` / `verify` were never queued by
    the button at all.

    So the set is every worker pass that is `needs_queue`, plus every
    `waiting` pass whose dependency is either already underway
    (`completed`/`running`/`queued`) or is itself in this set. One forward
    walk suffices because WORKER_PASSES is a topological order.

    A `blocked` dependency does NOT admit its dependents: `describe` giving up
    on every photo means there will be no descriptions for the text passes to
    read, so queueing them would claim nothing.

    Mirrored in JS as `PS.BatchFlow.fleetLaunchPasses` (frontend/dist/
    batch-flow.js) so the button's "N passes" counts the same set this
    launches. The two are pinned to the same cases — see the note there.
    """
    rows = {s["step"]: s for s in state.get("steps", []) if s.get("step")}
    # States that mean "the dependency is or will be satisfied without another
    # launch". `blocked` and `waiting` are deliberately absent.
    underway = ("completed", "running", "queued")

    chosen: list[str] = []
    chosen_set: set[str] = set()
    for pass_type in WORKER_PASSES:
        row = rows.get(pass_type)
        if row is None:
            continue
        pass_state = row.get("state")
        if pass_state == "needs_queue":
            chosen.append(pass_type)
            chosen_set.add(pass_type)
        elif pass_state == "waiting":
            depends_on = row.get("waiting_on") or DEPENDS_ON.get(pass_type)
            if depends_on is None:
                continue
            if depends_on in chosen_set or rows.get(depends_on, {}).get("state") in underway:
                chosen.append(pass_type)
                chosen_set.add(pass_type)
    return chosen


def batch_state(db, batch_id: int) -> dict:
    """Full derived state for one batch, one dict per step in STEP_ORDER.

    Costs a fixed handful of indexed COUNT queries (two or three per worker
    pass, one claims scan, a few for the NAS steps) — no per-photo queries and
    no filesystem access, so it is safe on a polled status endpoint.
    """
    batch = ingest_batches.get_batch(db, batch_id)
    if batch is None:
        raise ValueError(f"no such batch: {batch_id!r}")

    ids = ingest_batches.batch_photo_ids(db, batch)
    total = len(ids)
    id_set = set(ids)

    sweep = ingest_batches.get_sweep(db, batch["run_id"]) if batch["run_id"] else None
    running = _running_passes(db, id_set)
    open_steps = set(ingest_batches.open_jobs(db, batch_id))
    closed = ingest_batches.closed_jobs(db, batch_id)
    # Per-media totals (db.PASS_MEDIA), cached per media kind so a batch
    # costs at most two extra COUNTs — see _pass_media_counts.
    media_cache: dict = {}

    # STEP_ORDER is a valid topological order for DEPENDS_ON (every
    # dependency appears before its dependent), so one forward pass suffices
    # and `completed` is always populated before it is consulted.
    steps: dict[str, dict] = {}
    completed: set[str] = set()
    for step in STEP_ORDER:
        if step == "ingest":
            row = _ingest_step(batch, sweep, total)
        elif step in WORKER_PASSES:
            p_total, p_described = _pass_media_counts(db, step, ids, media_cache)
            row = _worker_step(db, step, ids, p_total, p_described, running,
                               open_steps, completed, batch_total=total)
        elif step == "stacking":
            row = _stacking_step(db, ids, total, open_steps, closed)
        elif step == "normalize_aesthetics":
            row = _normalize_aesthetics_step(db, ids, total, open_steps, completed)
        else:
            row = _job_only_step(step, "nas", total, open_steps, closed, completed)
        steps[step] = row
        if row["state"] == "completed":
            completed.add(step)

    # OPTIONAL_STEPS (rank_measure) are deliberately NOT part of
    # `ready`: the batch is reviewable without the measurement. `next_action`
    # still offers to run it — see `_optional_runnable`.
    ready = all(steps[s]["state"] == "completed"
                for s in WORKER_PASSES + NAS_STEPS if s not in OPTIONAL_STEPS)

    return {
        "batch": batch,
        "sweep": sweep,
        "ready": ready,
        "next_action": _next_action(steps, ready, total),
        "steps": [steps[s] for s in STEP_ORDER],
    }
