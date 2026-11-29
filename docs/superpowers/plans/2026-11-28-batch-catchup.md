# Batch Catch-up Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One "Catch up" click on `/batches` launches a single worker fleet over every unfinished batch, and a 30-minute NAS cron advances each batch's NAS steps as its worker passes finish.

**Architecture:** Batches stay one dated folder. A new `catchup` worker scope resolves (per claim) to the folders of every batch with `dismissed_at IS NULL AND ready_at IS NULL`. A new `batch-catchup` CLI runs `advance_nas_steps` over those batches, keeps a catch-up run marker alive, skips batches already settled, and writes a status record the page reads. Two small NAS tables (schema v44) hold the marker and the status record.

**Tech Stack:** Python 3.11, FastAPI, SQLite, click, bash (`run-workers.sh`), React UMD (no build step), pytest.

**Spec:** `docs/superpowers/specs/2026-11-28-batch-catchup-design.md`

**Revision 2 (2026-11-28):** revised after a Fable plan review. Main changes: liveness from markers/claims/pids instead of fleet job rows (rows are never closed); advance every unsettled candidate, not only `next_action == advance_nas`; heartbeat before any early return; guards inside `admin_workers_start` and `/workers/stop`; marker written before the launch; worker verifies the server echoes the catch-up scope; `--force` refused with catch-up; settled-batch skip and a failure cap so the cron goes idle.

## Global Constraints

- Candidates = `ingest_batches` rows with `dismissed_at IS NULL AND ready_at IS NULL`; "unfinished" is decided by derived `batch_state`, never by `ready_at` alone.
- Never launch an unscoped fleet. `admin_workers_start` refuses (400) when `filters` is non-empty but yields no worker flags; a worker started with `--catchup` exits before claiming if the server does not echo `"scope": "catchup"`.
- `catchup` never reaches `tools._build_filter_sql`; combined with `collection_id`, `directory` or any other filter key it is a 400; `clear-pass` refuses it (400); `photosearch worker --force --catchup` exits 1.
- Never call `run_stacking`/`detect_stacks` unscoped or with `photo_ids=[]`; only reach NAS steps through `batch_advance.advance_nas_steps`.
- STRICT face matcher only (through `advance_nas_steps`). No temporal matching, no `recluster-faces`.
- Never kill a running fleet. "A fleet is running" = a live catch-up marker, OR live `ui` fleet pids on the launching host (`run-workers.sh --alive`). Fleet job rows are NOT liveness evidence (nothing closes them; 6 h TTL).
- A catch-up marker is live when `ended_at IS NULL` AND (`heartbeat_at` within **2700 s** OR any unexpired `worker_claims` row exists).
- While a marker is live: `/api/admin/workers/start` (maintenance launcher) and every per-batch `/api/admin/batch-launch-fleet` return 409. `/api/admin/workers/stop` ends the marker (`"stopped"`).
- Cron cadence **every 30 min**: `*/30 * * * *`. A batch that is settled (derived ready, nothing runnable) and unchanged (`photo_count`, `updated_at`) is skipped, with a full recheck every **86400 s**, unless a marker is live. A batch whose advance fails **3** runs in a row is skipped and reported (`failed_out`) until its `photo_count` changes.
- Yield to ingest: probe `ingest.sweep_lock_held` before each batch and stop as `skipped="yielded to ingest"`; call `sharpness_backfill.lower_priority()` at start.
- The click never computes `batch_state` for all candidates on a request thread.
- NAS is the only writer: in replica mode (`PHOTOSEARCH_NAS_URL` set) every catch-up read/write proxies to the NAS; no local fallback.
- Every CLI `--db` uses `envvar="PHOTOSEARCH_DB"`. Every new API endpoint gets a `request_intent._RULES` entry.
- Frontend: `React.createElement`, `PS.poll` (never `setInterval`), shared helpers on `PS.*`, run `node scripts/check-frontend-refs.js`.
- Schema change: bump `SCHEMA_VERSION` 43 → 44, additive `CREATE TABLE IF NOT EXISTS` in `_init_schema()`.
- Deploy order: NAS, then replica, then workers. Do not restart the replica until the NAS answers `GET /api/batches/catchup`.
- Known limit (accepted): a sequential worker retires a pass once its queue drains, so a day ingested after that pass drained is not picked up by the running fleet; the card shows it under "need a fleet" and the next click covers it.

## Review Focus

1. **A layer drops the flag, or a new worker meets an old server** → would run over the whole library. Expected: refused at launch or the worker exits before claiming. (Tasks 2, 3, 6.)
2. **Catch-up combined with another scope or with `--force`.** Expected: 400 / exit 1. (Tasks 2, 3.)
3. **Nothing to catch up.** Expected: scope 404; button 400 "nothing to catch up"; card says so. (Tasks 2, 6, 7.)
4. **NAS restart, ingest lock or a long advance loop mid-run.** Expected: the marker stays live while claims exist and the cron heartbeats first; it goes stale only when the fleet is really gone. (Tasks 1, 4.)
5. **Two clicks, or a maintenance-page launch, during catch-up.** Expected: exactly one fleet; the rest 409. (Tasks 1, 6.)

---

### Task 1: Schema v44 and the catch-up store

**Files:**
- Modify: `photosearch/db.py` (`SCHEMA_VERSION = 44`; tables in `_init_schema()` next to `ingest_batch_jobs`)
- Modify: `photosearch/ingest_batches.py` (new functions at the end)
- Modify: `.claude/skills/photo-search/reference/schema.md`
- Test: `tests/test_batch_catchup_store.py`

**Interfaces:**
- Produces (all in `photosearch/ingest_batches.py`):
  - `CATCHUP_STALE_SECONDS = 2700`, `CATCHUP_FULL_RECHECK_SECONDS = 86400`, `CATCHUP_MAX_FAILURES = 3`
  - `class CatchupRunning(Exception)` (carries `.run: dict`)
  - `catchup_candidates(db) -> list[dict]` — `ORDER BY created_at, id`
  - `catchup_photo_ids(db) -> list[int]` — `SELECT id FROM photos WHERE folder IN (SELECT directory FROM ingest_batches WHERE dismissed_at IS NULL AND ready_at IS NULL)`
  - `any_live_claims(db, photo_ids: list[int] | None = None) -> bool` — unexpired `worker_claims` rows; with `photo_ids`, only claims overlapping them (reuse the `worker_claims` read `batch_state` uses, `batch_state.py:~283`)
  - `start_catchup_run(db, passes: list[str], launched_from: str | None) -> dict` — inside `BEGIN IMMEDIATE`: if `live_catchup_run` → rollback, raise `CatchupRunning`; else insert. `run_id = uuid4().hex`
  - `live_catchup_run(db, now: datetime | None = None) -> dict | None` — per the liveness rule in Global Constraints; `passes` decoded to a list
  - `heartbeat_catchup_run(db, run_id: str) -> None`
  - `end_catchup_run(db, run_id: str, reason: str) -> None` and `end_live_catchup_run(db, reason: str) -> dict | None`
  - `write_catchup_status(db, body: dict) -> None`; `read_catchup_status(db) -> dict | None` (`{"checked_at": str, **body}`)

```sql
CREATE TABLE IF NOT EXISTS batch_catchup_runs (
    run_id TEXT PRIMARY KEY,
    started_at TEXT NOT NULL DEFAULT (datetime('now')),
    heartbeat_at TEXT NOT NULL DEFAULT (datetime('now')),
    ended_at TEXT,
    end_reason TEXT,
    passes TEXT NOT NULL,          -- JSON list
    launched_from TEXT
);
CREATE TABLE IF NOT EXISTS batch_catchup_status (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    checked_at TEXT NOT NULL,
    body TEXT NOT NULL             -- JSON (see Task 4 for keys)
);
```

- [ ] **Step 1: Write the failing tests** in `tests/test_batch_catchup_store.py` (temp `PhotoDB`, photos in `2026/2026-11-0{1,2,3}_phone-x`, one batch each):
  - `test_candidates_exclude_dismissed_and_reviewed`: dismiss batch 2, `mark_ready` batch 3 → only batch 1
  - `test_catchup_photo_ids_follow_candidates`: a batch registered afterwards joins with no other call
  - `test_catchup_photo_ids_uses_folder_index`: `EXPLAIN QUERY PLAN` mentions `idx_photos_folder`
  - `test_start_run_refuses_while_live`: second `start_catchup_run` raises `CatchupRunning`
  - `test_start_run_is_atomic`: two connections to the same file; both call `start_catchup_run` → exactly one row inserted, the other raises
  - `test_stale_heartbeat_without_claims_is_not_live`: heartbeat −2701 s, no claims → `None`; `start_catchup_run` succeeds
  - `test_stale_heartbeat_with_live_claim_is_live`: heartbeat −2701 s plus an unexpired `worker_claims` row → still live
  - `test_ended_run_is_not_live`
  - `test_end_live_catchup_run`: returns the ended run with `end_reason == "stopped"`; `None` when none is live
  - `test_any_live_claims_scoped`: a claim on batch 1's photo → `any_live_claims(db, batch2_ids) is False`, `any_live_claims(db) is True`; an expired claim → False
  - `test_status_roundtrip`: single row, last write wins, `checked_at` present
  - `test_schema_version_is_44`
- [ ] **Step 2: Run** `venv/bin/pytest tests/test_batch_catchup_store.py -v` — expect FAIL.
- [ ] **Step 3: Implement** tables and functions.
- [ ] **Step 4: Run** `venv/bin/pytest tests/test_batch_catchup_store.py tests/test_ingest_batches.py tests/test_db.py -v` — expect PASS.
- [ ] **Step 5: Update** `reference/schema.md`; **commit** `feat(batches): schema v44 catch-up run marker and status store`.

---

### Task 2: `catchup` worker scope on the server

**Files:**
- Modify: `photosearch/worker_api.py` (`_resolve_scope_ids` ~466; claim-batch ~516, clear-pass ~1712, status ~2045 responses)
- Test: `tests/test_worker_catchup_scope.py`

**Interfaces:**
- Consumes: `ingest_batches.catchup_photo_ids(db)` (Task 1)
- Produces:
  - `_resolve_scope_ids(db, None, None, {"catchup": True})` → candidate ids
  - claim-batch and status responses include `"scope": "catchup"` when the request carried it (absent otherwise)
  - clear-pass with `filters.catchup` → 400 `"clear-pass cannot target the catch-up scope"`

- [ ] **Step 1: Write the failing tests** (FastAPI `TestClient`, two candidate batches + one dismissed):
  - `test_claim_scoped_to_catchup_folders` (and response `scope == "catchup"`)
  - `test_status_scoped_to_catchup` (remaining = candidate photo count; `scope == "catchup"`)
  - `test_unscoped_responses_have_no_scope_key`
  - `test_catchup_never_builds_search_filter`: `_build_filter_sql` patched to raise → still 200
  - `test_catchup_with_other_filter_keys_is_400`
  - `test_catchup_with_directory_is_400` and `test_catchup_with_collection_is_400`
  - `test_catchup_with_no_candidates_is_404`: `"No unfinished batches to catch up"`
  - `test_clear_pass_refuses_catchup`: 400, no ledger rows deleted
  - `test_dismissed_mid_run_leaves_scope`
- [ ] **Step 2: Run** `venv/bin/pytest tests/test_worker_catchup_scope.py -v` — expect FAIL.
- [ ] **Step 3: Implement.** In `_resolve_scope_ids`, before precedence: if `filters` and `filters.get("catchup")`: 400 if `collection_id is not None` or `directory is not None` or any other truthy filter key; ids from `catchup_photo_ids`; 404 if empty. A falsy `catchup` key is dropped. Clear-pass checks first and 400s.
- [ ] **Step 4: Run** `venv/bin/pytest tests/test_worker_catchup_scope.py tests/test_directory_scope.py tests/test_worker_pass_lifecycle.py -v` — expect PASS.
- [ ] **Step 5: Commit** `feat(workers): catchup scope resolves to unfinished batch folders`.

---

### Task 3: `--catchup` through every fleet layer, plus launch guards

**Files:**
- Modify: `photosearch/admin_api.py` (`_filters_to_worker_flags` ~1364; `admin_workers_start` ~1414)
- Modify: `run-workers.sh` (flag parse ~873, `HAS_FILTER` ~976, `FILTERS_JSON` ~995, `WORKER_CMD` ~1043, banner `_fparts` ~1069, usage ~171; new `--print-scope` and `--alive` modes)
- Modify: `cli.py` (`worker` options ~5399, filter dict ~5485)
- Modify: `photosearch/worker.py` (`run_worker` initial status call ~1877)
- Test: `tests/test_catchup_flag_layers.py`

**Interfaces:**
- Consumes: Task 2 responses (`"scope": "catchup"`).
- Produces:
  - `_filters_to_worker_flags({"catchup": True}) == ["--catchup"]`
  - `admin_workers_start`: 400 `"filters given but none map to a worker flag — refusing an unscoped fleet"` when `req.filters` is truthy and the flags are empty
  - `run-workers.sh --catchup` → `FILTERS_JSON` `{"catchup": true}`, `--catchup` on every worker, persisted in fleet meta (`META_FILTERS`)
  - `run-workers.sh ... --print-scope` → prints `FILTERS_JSON=<json>` and `WORKER_CMD=<args>` and exits 0 without launching
  - `run-workers.sh --native --name NAME --alive` → exit 0 if any of that fleet's pids is alive, 1 otherwise (same pid check `--status` uses, ~791–800)
  - `photosearch worker --catchup` → `filters={"catchup": True}`; `--catchup` with `-d`/`--collection`/any filter flag/`--force` → exit 1
  - `run_worker(..., filters={"catchup": True})`: the initial status call must succeed and return `scope == "catchup"`, else raise `SystemExit("server did not confirm the catch-up scope — refusing to claim")` before any claim

- [ ] **Step 1: Write the failing tests:**
  - `test_admin_flag`: `["--catchup"]`
  - `test_workers_start_refuses_unmapped_filters`: `WorkersStartRequest(passes=["clip"], filters={"bogus": 1})` → 400, `subprocess.run` not called
  - `test_cli_worker_sends_catchup` (CliRunner, patched `run_worker`) and `test_cli_worker_catchup_exclusive` (with `-d`, with `--force`) → exit 1
  - `test_worker_claim_status_payloads_carry_catchup`: drive `run_worker` with a fake `WorkerClient` session recording requests; status echoes `scope: catchup` → every claim-batch and status request has `filters == {"catchup": True}`
  - `test_worker_aborts_without_scope_echo`: status response lacks `scope` → `SystemExit`, no claim request sent
  - `test_run_workers_print_scope`: `bash run-workers.sh -s http://x -p clip --catchup --print-scope` → `FILTERS_JSON={"catchup": true}` and `--catchup` in `WORKER_CMD`
  - `test_run_workers_catchup_exclusive`: `--catchup -d /photos/x --print-scope` → exit 1
  - `test_run_workers_alive_no_fleet`: `--native --name nosuchfleet --alive` → exit 1
- [ ] **Step 2: Run** `venv/bin/pytest tests/test_catchup_flag_layers.py -v` — expect FAIL.
- [ ] **Step 3: Implement** the changes above. `--print-scope` exits after scope validation and `WORKER_CMD` assembly, before any pid/launch work.
- [ ] **Step 4: Run** `venv/bin/pytest tests/test_catchup_flag_layers.py -v` and `bash -n run-workers.sh` — expect PASS / no output.
- [ ] **Step 5: Commit** `feat(workers): --catchup flag through every layer, scope echo and unscoped-launch guard`.

---

### Task 4: `batch-catchup` — the looping advance

**Files:**
- Create: `photosearch/batch_catchup.py`
- Modify: `cli.py` (`batch-catchup` next to `batch-advance` ~2881; `batch-advance --apply` takes the catch-up lock)
- Test: `tests/test_batch_catchup.py`

**Interfaces:**
- Consumes: Task 1 store; `batch_state.batch_state`, `fleet_launch_passes`, `WORKER_PASSES`; `batch_advance.advance_nas_steps(db, batch_id, apply=..., runners=...)`; `ingest.sweep_lock_held(db_path)`; `sharpness_backfill.lower_priority()`, `sharpness_backfill.open_readonly(db_path)`.
- Produces:
  - `catchup_lock_path(db_path: str) -> Path` = `Path(db_path).resolve().parent / ".batch-catchup.lock"`
  - `class CatchupLockHeld(Exception)`; context manager `catchup_lock(db_path: str)` (non-blocking `LOCK_EX`, raises `CatchupLockHeld`)
  - `run_catchup(db, *, db_path: str, apply: bool, on_line: Callable[[str], None] | None = None, runners: dict | None = None, now: datetime | None = None) -> dict`
  - Status body keys (also the return value, plus `skipped` and `run`): `candidates, checked, settled_skipped, ready, needs_fleet, waiting, advanced, blocked, errors, failed_out` (ints), `passes_needed` (list, `WORKER_PASSES` order), `error_batches` (list of `{"batch_id", "directory", "error", "consecutive"}`), `settled` (`{str(batch_id): {"photo_count", "updated_at", "checked_at"}}`), `failures` (`{str(batch_id): {"count", "photo_count"}}`), `duration_s`.

Order of one run:
1. **Apply only:** if a marker is live and `any_live_claims(db, catchup_photo_ids(db))` → heartbeat **first**, before anything can return early.
2. If `sweep_lock_held(db_path)` → return `skipped="ingest sweep running"`.
3. **Apply only:** take `catchup_lock`; held → `skipped="another batch-catchup is running"`. Dry runs take no lock and open the DB with `open_readonly`.
4. `lower_priority()`.
5. Load the previous status (`settled`, `failures`). For each candidate, oldest first:
   - re-probe `sweep_lock_held` → stop, `skipped="yielded to ingest"` (still write status for what was done);
   - skip as `settled_skipped` if no marker is live, its `photo_count`/`updated_at` match `settled[id]`, and `settled[id]["checked_at"]` is younger than `CATCHUP_FULL_RECHECK_SECONDS`; skip as `failed_out` if `failures[id]["count"] >= CATCHUP_MAX_FAILURES` and `photo_count` is unchanged;
   - `state = batch_state(db, id)`; union `fleet_launch_passes(state)` into `passes_needed`; tally `needs_fleet` (any worker pass `needs_queue`), `waiting` (any worker pass `queued`/`running`/`waiting`), `blocked` (any step `blocked`);
   - if `state["ready"] and state["next_action"] is None` → `ready += 1`, record in `settled`, `continue`;
   - otherwise call `advance_nas_steps(db, id, apply=apply, runners=runners)` (it runs only runnable NAS steps and defers the rest); `advanced += 1` if `ran` is non-empty; a raised error or `res["error"]` → `errors += 1`, bump `failures[id]`, append to `error_batches`; success clears `failures[id]`;
   - apply only: heartbeat the live marker between batches when claims are live.
6. Apply only, marker: if live and no live claims in scope and `passes_needed` is empty → `end_catchup_run(..., "drained")`.
7. Apply only: `write_catchup_status`. Dry run writes nothing.

`batch-advance --apply` takes `catchup_lock` (raises a ClickException `"a catch-up advance is running — try again in a few minutes"` when held), so a manual advance never races the cron on one batch.

- [ ] **Step 1: Write the failing tests** (temp DB; fake `runners` as in `tests/test_batch_advance.py`):
  - `test_dry_run_writes_nothing_and_takes_no_lock`: hold the lock from the test → dry run still completes; no status, no job rows
  - `test_advances_every_unsettled_batch`: a batch with `next_action == "launch_fleet"` but runnable NAS steps (e.g. faces done, describe `needs_queue`) → its runnable NAS step runs
  - `test_ready_batch_not_advanced`
  - `test_continues_past_a_failing_batch`
  - `test_failure_cap`: a runner that always raises → after 3 apply runs the batch reads `failed_out` and the runner is not called on run 4; growing its `photo_count` resets it
  - `test_settled_batch_skipped_until_changed`: second run skips (`settled_skipped == 1`, `batch_state` not called for it — patch and count); `register_batch` growth → rechecked; `checked_at` older than 86400 s → rechecked; a live marker → rechecked
  - `test_passes_needed_is_union_in_order`
  - `test_refuses_while_sweep_lock_held` and `test_yields_mid_loop`: the probe flips to True after the first batch → `skipped == "yielded to ingest"`, status written with one batch processed
  - `test_second_concurrent_apply_is_skipped`
  - `test_heartbeat_happens_before_sweep_skip`: live marker + live claim + sweep lock held → `heartbeat_at` advanced, `skipped == "ingest sweep running"`
  - `test_ends_run_when_drained`
  - `test_never_unscoped_stacking`: real runners, patched `run_stacking` → every call has non-empty `photo_ids`
  - `test_batch_advance_respects_catchup_lock`: lock held → `batch-advance --apply` exits non-zero with the message; dry run unaffected
  - `test_cli_output`: `batch-catchup` without `--apply` prints a line starting `Catch-up dry run:`
- [ ] **Step 2: Run** `venv/bin/pytest tests/test_batch_catchup.py -v` — expect FAIL.
- [ ] **Step 3: Implement** module and CLI (`@cli.command("batch-catchup")`, `--db` with `envvar="PHOTOSEARCH_DB"`, `--apply`). Output: one line per batch acted on (`  [<directory>] advanced: <steps>` / `deferred: ...` / `error: ...`), then `Catch-up <applied|dry run>: <candidates> batches · <ready> ready · <settled_skipped> unchanged · <needs_fleet> need a fleet · <waiting> waiting on workers · <advanced> advanced · <blocked> blocked · <errors> errors · <failed_out> gave up · passes needed: <list or none>`; skipped → `Catch-up skipped: <reason>`, exit 0.
- [ ] **Step 4: Run** `venv/bin/pytest tests/test_batch_catchup.py tests/test_batch_advance.py -v` — expect PASS.
- [ ] **Step 5: Commit** `feat(batches): batch-catchup CLI advances every unfinished batch`.

---

### Task 5: Catch-up batch API (NAS-authoritative)

**Files:**
- Modify: `photosearch/batch_api.py` (routes declared **before** `@router.get("/{batch_id}")`)
- Modify: `photosearch/request_intent.py` (`_RULES`)
- Test: `tests/test_batch_api.py` (extend)

**Interfaces:**
- Consumes: Task 1 store.
- Produces:
  - `GET /api/batches/catchup` → `{"candidates": int, "status": dict | None, "run": dict | None, "list_limit": 50}` (`status` without the bulky `settled`/`failures` maps)
  - `POST /api/batches/catchup/run` body `{"passes": list[str], "launched_from": str | None}` → `{"run": dict}`; 409 on `CatchupRunning`; 400 on a pass not in `WORKER_PASSES`
  - `POST /api/batches/catchup/end` body `{"reason": str}` → `{"run": dict | None}`
  - All three proxy through `_proxy` when `_nas_url()` is set.

- [ ] **Step 1: Write the failing tests:** `test_catchup_get_shape` (no `settled`/`failures` keys in `status`), `test_catchup_route_not_shadowed_by_batch_id` (200, not 422), `test_catchup_run_conflict` (409), `test_catchup_run_rejects_unknown_pass` (400), `test_catchup_end` (ends the live run; no run → `{"run": null}`), `test_catchup_proxies_in_replica_mode` (all three call `_proxy`; local DB untouched), `test_request_intent_rules`: GET summary → `"Load the catch-up summary"`, POST run → `"Record a catch-up fleet run"`, POST end → `"End the catch-up fleet run"`.
- [ ] **Step 2: Run** `venv/bin/pytest tests/test_batch_api.py -v` — expect FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `venv/bin/pytest tests/test_batch_api.py -v` — expect PASS.
- [ ] **Step 5: Commit** `feat(batches): catch-up summary and run-marker endpoints`.

---

### Task 6: Catch-up launch, NAS kick, and fleet guards

**Files:**
- Modify: `photosearch/admin_api.py` (new model + two routes after `admin_batch_launch_fleet`; guards in `admin_batch_launch_fleet`, `admin_workers_start`, `admin_workers_stop`)
- Modify: `photosearch/request_intent.py`
- Test: `tests/test_admin_batch_catchup.py`

**Interfaces:**
- Consumes: Task 5 endpoints (via `batch_api._proxy` in replica mode, or Task 1 functions locally); `admin_workers_start`; `run-workers.sh --alive` (Task 3).
- Produces:
  - `class BatchCatchupRequest(BaseModel): count: int = 3`
  - `_catchup_summary() -> dict`, `_catchup_run_live() -> dict | None`, `_ui_fleet_alive() -> bool` (`bash run-workers.sh --native --name ui --alive`, exit 0 → True; script missing → False)
  - `POST /api/admin/batch-catchup` → `{"fleet": dict | None, "run": dict | None, "passes": list[str], "kick": {"started": bool, "reason": str | None}}`
  - `POST /api/admin/batch-catchup-kick` → `{"started": bool, "reason": str | None}`. Docker deploy mode: `docker compose -p COMPOSE_PROJECT -f COMPOSE_FILE run -d --rm --no-deps COMPOSE_SERVICE batch-catchup --apply` (cwd `REPO_DIR`); native mode: `Popen([sys.executable, "cli.py", "batch-catchup", "--apply", "--db", web._db_path], cwd=_native_repo_dir(), start_new_session=True)` — mirror `admin_batch_advance`'s two branches. Replica mode: proxy POST to the NAS's own route. A failure returns `started: False` with the reason; never raises.
  - `admin_workers_start(req, *, _catchup: bool = False)` — internal keyword; when False and `_catchup_run_live()` → 409 `"a catch-up fleet is running — stop it first"`.

`POST /api/admin/batch-catchup` order:
1. `run-workers.sh` missing → 400 with the same message as `admin_batch_launch_fleet` (~1645–1650).
2. `s = _catchup_summary()`: 400 `"nothing to catch up"` if `s["candidates"] == 0`; 409 if `s["run"]`; 409 `"a worker fleet is already running on this machine"` if `_ui_fleet_alive()`.
3. `passes = s["status"]["passes_needed"] if s["status"] else list(WORKER_PASSES)`.
4. If `passes`: write the marker **first** (local `start_catchup_run` or proxy POST `/api/batches/catchup/run`, `launched_from=socket.gethostname()`; 409 passes through). Then `admin_workers_start(WorkersStartRequest(passes=passes, count=req.count, filters={"catchup": True}, sequential=True), _catchup=True)`. If the launch raises → end the marker (`"launch failed"`) and re-raise. Empty `passes` → no marker, no fleet.
5. Kick the NAS advance; report its result.

Other guards:
- `admin_batch_launch_fleet`: first line → 409 `"a catch-up fleet is running — it already covers this batch"` when `_catchup_run_live()`.
- `admin_workers_stop`: after a successful stop, end the live marker with reason `"stopped"` (local or proxied); a failure to end it is logged, not raised.

- [ ] **Step 1: Write the failing tests** (patch `subprocess.run`/`Popen`, `batch_api._proxy`, `_ui_fleet_alive`):
  - `test_launch_uses_catchup_scope` (`filters == {"catchup": True}`, `sequential`, `count == 3`)
  - `test_marker_written_before_launch` (call order recorded) and `test_marker_ended_when_launch_fails`
  - `test_double_click_launches_once`: two sequential calls → second 409, `admin_workers_start` called once
  - `test_passes_from_status_record` / `test_passes_default_to_all_when_no_status` / `test_empty_passes_kicks_only`
  - `test_nothing_to_catch_up_400`, `test_refuses_when_run_live_409`, `test_refuses_when_ui_fleet_alive_409`
  - `test_stale_fleet_job_rows_do_not_block`: an open 6-h fleet job row, no marker, no pids → launch proceeds
  - `test_script_missing_400`
  - `test_kick_docker_and_native_commands` and `test_kick_failure_is_reported_not_raised`
  - `test_per_batch_launch_refused_during_catchup` (stale marker without claims → not refused)
  - `test_workers_start_refused_during_catchup` (maintenance launcher)
  - `test_workers_stop_ends_marker`
  - `test_replica_mode_proxies` (summary, run, end and kick go to the NAS; fleet launched locally)
  - `test_request_intent_rules`: `POST /api/admin/batch-catchup` → `"Launch a catch-up fleet over every unfinished batch"`; kick → `"Run the catch-up advance on the NAS now"`
- [ ] **Step 2: Run** `venv/bin/pytest tests/test_admin_batch_catchup.py -v` — expect FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `venv/bin/pytest tests/test_admin_batch_catchup.py tests/test_batch_api.py tests/test_batch_advance.py tests/test_admin_pages.py -v` — expect PASS.
- [ ] **Step 5: Commit** `feat(batches): Catch up launch, NAS kick, and fleet guards`.

---

### Task 7: Catch-up card on `/batches`

**Files:**
- Modify: `frontend/dist/batches.html` (`CatchupCard` above the list; per-batch launch label)
- Test: `tests/test_batches_page.py` (extend), `node scripts/check-frontend-refs.js`

**Interfaces:**
- Consumes: `GET /api/batches/catchup`, `POST /api/admin/batch-catchup` (body `{"count": n}`).

Card copy (exact), all counts from the status record:

```
Catch-up                                   [ Catch up ]  workers: [3]
{ready} of {candidates} unfinished batches ready · {needs_fleet} need a fleet · {waiting} waiting on workers · {blocked} blocked
Last checked {ago} · next check in ~{mins} min
```

- Append ` · {errors} errors` / ` · {failed_out} gave up` only when non-zero.
- No status record yet → second line `{candidates} unfinished batches · not checked yet`.
- `checked_at` is UTC without a zone: parse as UTC (`checked_at.replace(' ', 'T') + 'Z'`). `next check in` = minutes from **now** to the next `:00`/`:30`.
- Live `run`: button disabled, reads `Catch-up running`; every per-batch "Launch fleet" button disabled, reads `Catch-up running`.
- `candidates == 0`: `Nothing to catch up`, button disabled.
- `candidates > list_limit`: `Showing the newest {list_limit}; catch-up covers all {candidates}.`
- Errors show the server's `detail` inline. Poll with `PS.poll(fn, 30000)`; `fn` returns its fetch chain.

- [ ] **Step 1: Write the failing tests** in `tests/test_batches_page.py` (its static style): page contains `CatchupCard`, `Catch-up running`, `need a fleet`, `/api/batches/catchup`, `/api/admin/batch-catchup`, `PS.poll(`, and no `setInterval` near the catch-up fetch.
- [ ] **Step 2: Run** `venv/bin/pytest tests/test_batches_page.py -v` — expect FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `venv/bin/pytest tests/test_batches_page.py -v` and `node scripts/check-frontend-refs.js` — expect PASS / clean.
- [ ] **Step 5: Commit** `feat(batches): Catch-up card and button on /batches`.

---

### Task 8: Docs, CI run, deploy, cron

**Files:**
- Modify: `.claude/skills/photo-search/reference/nas-operations.md` (cron line, logrotate entry, what it does)
- Modify: `.claude/rules/ingest.md` (one bullet: **Catch-up scope and marker** — candidates = not dismissed/not reviewed; liveness = marker heartbeat or live claims, never fleet job rows; never launch unscoped; launches refused while the marker is live)
- Modify: `.claude/skills/photo-search/reference/api-endpoints.md` (five endpoints)
- Modify: `docs/plans/README.md` (one status line)

- [ ] **Step 1: Write the docs.** Cron line:
  `*/30 * * * * cd /volume1/docker/photosearch && flock -n /tmp/batch-catchup.lock docker compose -f docker-compose.nas.yml run --rm --no-deps photosearch batch-catchup --apply >> /var/log/batch-catchup.log 2>&1`
  Logrotate (`/etc/logrotate.d/batch-catchup`): weekly, rotate 4, compress, missingok, notifempty, copytruncate.
- [ ] **Step 2: Run** `./scripts/test-like-ci.sh` — expect all green (incl. `tests/test_context_budget.py`).
- [ ] **Step 3: Scan the diff** `git diff main... | grep -nE '100\.[0-9]+\.|192\.168|dxp4800'` — expect no output. Commit `docs(batches): catch-up runbook, rule and endpoints`.
- [ ] **Step 4: Deploy the NAS** (after the owner OKs the merge); confirm the new SHA and schema 44; confirm `GET /api/batches/catchup` answers.
- [ ] **Step 5: Measure:** run `batch-catchup` (dry run) and then `batch-catchup --apply` once by hand on the NAS; record both wall times. If the dry run exceeds 10 min, or the apply run's second invocation (now mostly settled) exceeds 5 min, stop and report before adding the cron.
- [ ] **Step 6: Add the cron and logrotate**; confirm the next tick writes a new `checked_at`.
- [ ] **Step 7: Deploy the replica, then the workers.**
- [ ] **Step 8: End-to-end check:** click **Catch up** on the replica's `/batches`; confirm `run-workers.sh --native --name ui --status` shows the `catchup` scope, a per-batch launch and a maintenance-page launch both return 409, and the card shows `Catch-up running`.
