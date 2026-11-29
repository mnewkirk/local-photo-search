# Batch catch-up — process every unfinished batch together

**Status:** design, awaiting owner approval (2026-11-28).

## Intent

A batch is one dated folder, so a single import fans out into many batches
(the Nicole Google Photos catch-up on 2026-11-28 made ~80, one per day, and
pushed every older batch off the 50-row `/batches` list). Taking each to
"ready to review" today means one fleet launch per batch — each refused while
another is running — plus one "Advance batch" click per batch after its
worker passes finish. ~160 sequential clicks for one import.

The owner wants **one catch-up action for everything not yet done**,
whatever import it came from, with as little manual effort as possible:
one click, then it finishes on its own.

## Goals

- One **Catch up** button on `/batches` that covers every unfinished batch.
- One fleet launch covers all of them (no per-batch fleet restarts).
- NAS steps advance on their own as each batch's worker passes finish,
  without anyone clicking again — for catch-up and for ordinary daily ingests.
- A summary that shows overall progress ("62 of 80 batches ready") and works
  past the 50-row list cap.

## Non-goals

- No change to what a batch *is*: still one dated folder, membership still
  `folder = ?`, never materialized.
- No new pipeline steps; no change to what any step does.
- No unscoped (whole-library) fleet. The library has large unrelated backlogs
  (e.g. people-bind, ~35k) that catch-up must not pull in.
- No temporal face matching, no `recluster-faces` (already forbidden in batches).

## Anti-goals (a failure even if it "works")

- A second fleet launch that kills a running one.
- Any stacking call that is unscoped or `photo_ids=[]` (wipes the library's stacks).
- The scheduled job wedging the NAS web app (the 2026-09-19 incident): it must
  stay off the request path and stay idle when there is nothing to do.
- The replica writing locally (NAS is the only writer).

## Constraints (from the code and CLAUDE.md)

- "Unfinished" is the **derived** state (`batch_state(...)["ready"]` false),
  not `ready_at`; `ready_at` is the owner's manual "reviewed" mark.
  Candidates = batches with `dismissed_at IS NULL AND ready_at IS NULL`.
- `batch_state` is per-batch and not free on the N100; `/batches` reads go
  through `batch_api`'s non-blocking memo. Anything computing many states
  must not run on a request thread.
- Fleet launches happen on the GPU host (the desktop replica) and record job
  intent on the NAS DB; `/api/batches/*` proxies to the NAS in replica mode,
  with no local fallback.
- Worker scope is resolved server-side per claim in
  `worker_api._resolve_scope_ids` (collection > directory > filters).
- `batch-advance` already enforces the scoped-stacking, STRICT-matcher and
  deferred-step rules (`batch_advance.advance_nas_steps`).
- Deploy order: NAS, then replica, then workers.

## Approaches considered

| | Approach | Trade-off |
|---|---|---|
| **A (chosen)** | Catch-up as a **fleet scope** plus a **looping advance**. Batches stay one folder. | New scope plumbing and a cron entry; no change to the batch model. |
| B | A real multi-folder "catch-up batch" row. | Breaks the one-folder invariant that `batch_state`, job rows and tests rely on. Invasive, nothing gained. |
| C | CLI only: loop batches, launch fleet per batch, advance. | Least code, but no button and ~80 fleet restarts. Fails "minimal manual effort". |

Owner picked **A**. For what keeps NAS steps moving, the owner picked
**both**: a scheduled job (every 30 min) **and** a button that kicks it now.

## Design

### 1. `catchup` fleet scope (server)

A new worker scope meaning "the folders of every candidate batch",
resolved fresh on every claim, so a day ingested mid-run joins automatically.

- **A real `--catchup` flag through every layer.** (Builder check: the
  `filters` channel is NOT a pass-through dict — `admin_api._filters_to_worker_flags`
  (`_FILTER_FLAG`), `run-workers.sh` (rebuilds `FILTERS_JSON` from named vars)
  and `cli.py worker` each copy known keys only, so an unknown `catchup` key
  is silently dropped and the fleet launches **unscoped over the whole
  library**.) Add it to `WorkersStartRequest`, `run-workers.sh` (flag, fleet
  metadata, `--status`), `cli.py worker`, and `worker.py`'s claim/status/clear
  payloads, mutually exclusive with `-d`/`--collection`/filters. A test must
  fail if any layer drops it (launch with catch-up → the worker's claim
  payload carries it; a launch that would end up unscoped is refused).
- On the wire it can ride inside `filters` or be its own field (builder's
  call), but `_resolve_scope_ids` handles it **before**
  `tools._build_filter_sql`, so it never enters the search/MCP filter
  vocabulary. Resolution: ids where
  `folder IN (SELECT directory FROM ingest_batches WHERE dismissed_at IS NULL AND ready_at IS NULL)`.
  Empty → 404 like the other scopes.
- Over-inclusion is harmless: batches that are already derived-ready are in
  the scope, but every pass is missing-only, so they cost only the claim query.
  The scope uses the indexed `folder` column; reuse the >2,000-id chunking.

### 2. `batch-catchup` (NAS CLI, the looping advance)

`photosearch batch-catchup [--apply] [--db ...]` with `envvar="PHOTOSEARCH_DB"`.

- For each candidate batch, oldest first: derive state; skip if `ready`
  with nothing optional runnable; if `next_action` is `advance_nas`, call
  `advance_nas_steps(db, batch_id, apply=...)`. Never launches a fleet.
- Dry run by default (opens the DB read-only, writes no job row).
- Holds a lock file (`flock -n` in cron, plus an in-process guard) so two
  runs never overlap; returns immediately while the ingest `_sweep_lock` is
  held (probe `ingest.sweep_lock_held`, never hold it).
- A batch whose advance errors is reported and the loop moves on; one bad
  batch never stops the rest.
- Writes a small status record the summary reads (last run time, batches
  checked/advanced/ready/deferred/blocked). Where it lives is the builder's
  call (a JSON file under `/data` or a table); it must be readable without
  recomputing every batch state.
- Prints one line per batch acted on and a totals line, quiet otherwise.

### 3. Schedule (NAS cron)

`*/30 * * * * cd /volume1/docker/photosearch && flock -n /tmp/batch-catchup.lock docker compose -f docker-compose.nas.yml run --rm --no-deps photosearch batch-catchup --apply >> /var/log/batch-catchup.log 2>&1`
in the same crontab as the 4 AM ingest. Documented in
`reference/nas-operations.md`. This advances **every** unfinished batch on
its own, including normal daily ingests.

### 4. Catch up button (`/batches`)

A summary card above the per-day list:

```
Catch-up                                   [ Catch up ]  workers: [3]
62 of 80 unfinished batches ready · 14 waiting on workers · 4 blocked
Last advance 12 min ago · next in ~18 min
```

Clicking **Catch up**:
1. `POST /api/admin/batch-catchup` on the host serving the page.
2. **Running-fleet guard first (cheap, no `batch_state`).** Refuse with 409
   if a catch-up run marker is live, or any candidate batch has an open,
   unexpired fleet job row (a plain query on `ingest_batch_jobs`). Never
   kill a running fleet.
3. Launches one fleet (`admin_workers_start`, `sequential=True`) scoped
   `--catchup`, with the **pass list from the latest status record** (the
   union of `fleet_launch_passes` across candidates, in `WORKER_PASSES`
   order). Staleness there is harmless: an extra pass claims nothing, and
   the record is refreshed every 30 min. If no record exists yet, launch
   every pass in `WORKER_PASSES` (all missing-only). The click never
   computes 155 batch states on a request thread.
4. Writes a **catch-up run marker** on the NAS (run id, started_at,
   heartbeat_at, passes). It is the proof "a catch-up fleet is running":
   the cron renews `heartbeat_at` while the scope still has live claims
   (the same claim evidence `batch_state` uses for `running`) and clears
   the marker when there are none and nothing in scope is `needs_queue`.
   A marker whose heartbeat is older than ~45 min reads as gone. No per-batch
   fleet job rows are written for catch-up, so the 6-hour job-row TTL does
   not apply to it. Storage is the builder's call (new table → schema bump,
   or a row in an existing table); it must live in the NAS DB.
5. Kicks one `batch-catchup --apply` on the NAS right away (detached sibling
   container like the ingest-incoming card; refused if one is already running).
   The cron keeps it moving afterwards.

**While a catch-up marker is live, every per-batch "Launch fleet" is
refused (409) and its button shows "Catch-up running"** — a per-batch
`run-workers.sh --name ui` would kill the catch-up fleet. This covers days
ingested mid-run (they are already in scope). Per-batch "Advance batch"
stays available (NAS-only, no fleet).

### Scope size at design time

On 2026-11-28 the NAS had 156 batches: 0 dismissed, 1 `ready_at`, so **155
candidates** (all created Sept–Nov 2026): nicole 95 (1,008 photos),
matt 51 (401), ILCE-7RM6 9 (11,749). All are real recent ingests, so
"everything not yet done" = all of them; no age/source bound (owner's
intent: every unfinished batch). Many are likely already derived-ready and
cost only claim queries.

The card reads the status record from step 2 plus cheap counts, never
`batch_state` for every batch on a request. Polls with `PS.poll`. Shared
helpers go on `PS.*`. If the batch list is still capped at 50, the card
says how many unfinished batches exist beyond it.

### Replica / deploy

- `/api/admin/batch-catchup` on the replica launches the fleet locally (GPU)
  and proxies the job-row writes and the NAS kick to the NAS, as
  `batch-launch-fleet` does. Status reads proxy to the NAS.
- Deploy NAS first (scope + CLI + cron), then the replica, then workers.

## Tests the builder must add

- Scope: `catchup` resolves to candidate-batch folders only; excludes dismissed
  and `ready_at` batches; picks up a batch registered after launch; never
  reaches `_build_filter_sql`; plan uses `idx_photos_folder`.
- `batch-catchup`: dry run writes nothing; skips ready batches; continues past
  a batch that raises; never calls stacking unscoped (reuse the
  `test_batch_advance.py` pin); refuses while the sweep lock is held.
- Catch-up flag survives every layer (admin → run-workers.sh → cli worker →
  claim payload); a launch that would be unscoped is refused.
- Launch endpoint: passes from the status record (all passes when absent);
  409 on a live marker or an open fleet job row; marker written.
- Per-batch launch returns 409 while a catch-up marker is live; a stale
  marker (old heartbeat) does not block.
- Cron run renews the heartbeat while claims are live and clears the marker
  when the scope is drained.
- `check-frontend-refs.js` passes; mirrored JS stays pinned if pass-union
  logic is mirrored.

## Left to the builder

Status-record storage, exact card copy and layout, whether the per-day list
gets collapsed under the summary, and the log rotation for the cron log.
