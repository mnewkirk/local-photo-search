# Catch-up card: the full step diagram

**Status:** approved by the owner 2026-11-29. Follows `2026-11-28-batch-catchup-design.md` (shipped `001812f`).

## Intent

The Catch-up card on `/batches` shows two summary lines. The owner wants it "as descriptive as any one batch card": the same step diagram (rows of step nodes with state glyph, caption, progress bar, legend, blocked inspection), but totalled across every unfinished batch.

## Approaches

| | Approach | Trade-off |
|---|---|---|
| **A (chosen)** | Reuse `Flow`/`Node`/`Legend` with an aggregated step list. The cron stores per-step totals with each run; worker-pass nodes get a live overlay every 60 s while a catch-up run is live. | One small NAS route + cron aggregation; no request computes 155 batch states. |
| B | Compute every candidate's `batch_state` on request and sum. | Exactly current, but ~60 s of N100 work per page load — violates the "no request-thread batch_state over all candidates" rule. |
| C | Status record only (30-min freshness). | Cheapest, but worker progress looks frozen while the fleet runs. |

## Design

**1. Cron aggregation (`batch_catchup.run_catchup`).** Add to the status body:
- `steps`: one entry per step in `STEP_ORDER` except `ingest`, each `{"step", "kind": "worker"|"nas", "state", "done", "eligible", "failed", "waiting_on", "batches": {"completed": n, "running": n, ...}, "batches_total": n}`.
  - Worker steps sum photo counts (`done`, `eligible`, `failed`) across batches.
  - NAS steps count batches: `done` = batches where the step is `completed`, `eligible` = candidate batches, `unit: "batches"`.
  - Aggregate state: all completed → `completed`; else first present of `running`, `queued`, `needs_queue`, `blocked`, `waiting` (with the most common `waiting_on`). `blocked` outranks `waiting` as in a single batch, so a failure is never buried (owner ruling 2026-11-29).
- Settled-skipped batches contribute as completed. When a batch settles, store its compact per-step counts in `settled[id]["steps"] = {step: [done, eligible, failed]}` so a skip can add them. A settled entry without `steps` (written by `001812f`) counts as completed with zeros until its next recheck.
- `blocked_batches`: `[{"batch_id", "directory", "steps": [blocked step names]}]`.
- `GET /api/batches/catchup` keeps stripping `settled`/`failures`; `steps` and `blocked_batches` pass through.

**2. Live worker overlay.** `GET /api/batches/catchup/live` (NAS-authoritative, proxied in replica mode via `batch_api._proxy`, intent rule `"Load live catch-up worker progress"`):
- When no catch-up run is live → `{"live": false}`, no counting.
- Otherwise → `{"live": true, "computed_at", "passes": {pass: {"total", "eligible", "remaining", "failed", "done", "stuck", "running": bool}}}` counted by `batch_state.worker_pass_counts`, the helper a batch card's worker step uses (fix round 1) for the passes in the live run's `passes`, using the same scoped counts `/api/worker/status` uses (`worker_api._count_scoped` over `catchup_photo_ids`, pass media via `db.PASS_MEDIA` as `batch_state._worker_step` does) and `worker_claims` for `running`.
- Memoised for 45 s with a non-blocking lock (the `batch_api` pattern: never wait; return the stale memo or `{"computing": true}`).

**3. Card (`frontend/dist/batches.html`).**
- Header: `Catch-up — {candidates} batches · {ready} ready` + state pill (`Catch-up running` / `Nothing to catch up`) + the existing Catch up button and workers select.
- Body: `Flow` with the aggregated steps and the shared `Legend`. Worker-pass nodes use the live overlay when `live: true` (the returned `done`/`eligible`/`failed` as-is; state: `running` if `running` > `completed` when `done == total` > `blocked` when `stuck && failed > 0` > the cron's state, except a stale `completed`/`blocked`/`running` (decided by the live counts) reads `waiting` when gated (`eligible < total`), else `needs_queue`). While a run is live, a worker step in `run.passes` that reads `needs_queue` reads `queued` (the fleet owns it; `BF.markFleetQueued`). Before the first cron run that stores `steps`, the worker boxes are drawn from the live passes alone (`BF.liveOnlySteps`) with the line "NAS steps appear after the next catch-up check." (fix round 2). Fix round 1: was `done = total - remaining`, which counted exhausted photos as done.
- NAS-step captions read `{done} / {eligible} batches`: add optional `step.unit` support to `BF.stepCaption` in `batch-flow.js` (suffix on the `done / eligible` form only; existing captions unchanged; jest-pinned).
- Footer: `Last NAS check {ago} · next check in ~{mins} min`, the last run's `errors`/`failed_out` if non-zero, and `{n} blocked batches ▸` which expands a list of directories + blocked steps; clicking one selects that batch in the page (existing selection handler).
- Keep the existing summary line, card notes and errors. Poll the status every 30 s (as now) and the live overlay every 60 s only while `run` is live, both with `PS.poll` returning their fetch chains.

## Blocked re-run from the card (owner ruling 2026-11-29)

A blocked worker node's "Show blocked (N)" opens the batch card's `BlockedPanel` in catch-up mode: every blocked photo for that step across all candidate batches (`GET /api/batches/catchup/blocked`), each tile labelled with its folder. Run now / Queue for fleet as on a batch card; afterwards the panel invalidates each touched batch and kicks a catch-up check so the card and the unblocked NAS steps (normalize aesthetics) update within about a minute. Chosen over "open each batch's panel from the list" (one panel per step instead of 12 batches).

## Non-goals

No per-batch advance log stream on the card; no change to any batch's own card; no new worker or NAS step behaviour.

## Tests

- Cron aggregation: sums and state precedence over mixed batches; settled-skipped batches counted as completed with their stored counts; legacy settled entry without `steps`; `blocked_batches` lists directories and steps.
- `/catchup/live`: `{"live": false}` without a run; scoped counts with a run; memo hit within 45 s; proxied in replica mode; non-blocking lock returns `computing`.
- `BF.stepCaption` with `unit` (jest) and existing caption tests unchanged.
- Page: static checks for `Flow` inside `CatchupCard`, `/api/batches/catchup/live`, `PS.poll` usage, blocked-batches toggle; `check-frontend-refs.js` clean.
