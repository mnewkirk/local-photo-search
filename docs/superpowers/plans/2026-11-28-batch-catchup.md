# Batch Catch-up Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One "Catch up" click on `/batches` launches a single worker fleet over every unfinished batch, and a 30-minute NAS cron advances each batch's NAS steps as its worker passes finish.

**Architecture:** Batches stay one dated folder. A new `catchup` worker scope resolves (per claim) to the folders of every batch with `dismissed_at IS NULL AND ready_at IS NULL`. A new `batch-catchup` CLI loops `advance_nas_steps` over those batches, maintains a catch-up run marker, and writes a status record the page reads. Two small NAS tables (schema v44) hold the marker and the status record.

**Tech Stack:** Python 3.11, FastAPI, SQLite, click, bash (`run-workers.sh`), React UMD (no build step), pytest.

**Spec:** `docs/superpowers/specs/2026-11-28-batch-catchup-design.md`

## Global Constraints

- Candidates = `ingest_batches` rows with `dismissed_at IS NULL AND ready_at IS NULL`; "unfinished" is decided by derived `batch_state`, never by `ready_at` alone.
- Never launch an unscoped fleet: a catch-up launch whose command lacks `--catchup` must be refused.
- `catchup` never reaches `tools._build_filter_sql` (no search/MCP vocabulary change).
- Never call `run_stacking`/`detect_stacks` unscoped or with `photo_ids=[]`; only reach stacking through `batch_advance.advance_nas_steps`.
- STRICT face matcher only (again: only through `advance_nas_steps`). No temporal matching, no `recluster-faces`.
- Never kill a running fleet: refuse (409) a catch-up launch while a live marker or an open unexpired fleet job row exists; refuse every per-batch fleet launch while a live marker exists.
- Marker reads as gone when `heartbeat_at` is older than **2700 s** (45 min).
- Cron cadence **every 30 min**: `*/30 * * * *`.
- The click never computes `batch_state` for all candidates on a request thread.
- NAS is the only writer: in replica mode (`PHOTOSEARCH_NAS_URL` set) every catch-up read/write proxies to the NAS; no local fallback.
- Every CLI `--db` uses `envvar="PHOTOSEARCH_DB"`. Every new API endpoint gets a `request_intent._RULES` entry.
- Frontend: `React.createElement`, `PS.poll` (never `setInterval`), shared helpers on `PS.*`, run `node scripts/check-frontend-refs.js`.
- Schema change: bump `SCHEMA_VERSION` 43 → 44, additive `CREATE TABLE IF NOT EXISTS` in `_init_schema()`.
- Deploy order: NAS, then replica, then workers.

## Review Focus

1. **A layer drops the flag** → the fleet would run over the whole library. Expected: the launch is refused, never unscoped. (Task 3 tests every layer; Task 6 asserts `--catchup` in the command.)
2. **`catchup` combined with another scope** (directory, collection, any filter key). Expected: a clear 400 / exit 1, not a silently widened or narrowed scope. (Tasks 2, 3.)
3. **Nothing to catch up** (zero candidates). Expected: scope 404 like other empty scopes; the button answers 400 "nothing to catch up", and the card says so. (Tasks 2, 6, 7.)
4. **NAS restarts or the fleet dies mid-run.** Expected: the marker goes stale after 45 min and stops blocking launches; nothing needs a manual reset. (Tasks 1, 4.)
5. **A batch is dismissed or marked reviewed mid-run.** Expected: its photos leave the scope at the next claim and the cron stops advancing it. (Tasks 2, 4.)

---

### Task 1: Schema v44 and the catch-up store

**Files:**
- Modify: `photosearch/db.py` (`SCHEMA_VERSION = 44`; tables in `_init_schema()` next to `ingest_batch_jobs`)
- Modify: `photosearch/ingest_batches.py` (new functions at the end)
- Modify: `.claude/skills/photo-search/reference/schema.md` (two table entries)
- Test: `tests/test_batch_catchup_store.py`

**Interfaces:**
- Produces (all in `photosearch/ingest_batches.py`):
  - `CATCHUP_STALE_SECONDS = 2700`
  - `class CatchupRunning(Exception)` (carries `.run: dict`)
  - `catchup_candidates(db) -> list[dict]` — candidate batch rows, `ORDER BY created_at, id`
  - `catchup_photo_ids(db) -> list[int]` — `SELECT id FROM photos WHERE folder IN (SELECT directory FROM ingest_batches WHERE dismissed_at IS NULL AND ready_at IS NULL)`
  - `open_fleet_job_count(db) -> int` — open (`closed_at IS NULL`), unexpired, `job_kind='fleet'` rows on candidate batches
  - `start_catchup_run(db, passes: list[str], launched_from: str | None) -> dict` — raises `CatchupRunning` if `live_catchup_run` is not None; `run_id` = `uuid4().hex`
  - `live_catchup_run(db, now: datetime | None = None) -> dict | None` — newest row with `ended_at IS NULL` and `heartbeat_at` within `CATCHUP_STALE_SECONDS`; `passes` decoded to a list
  - `heartbeat_catchup_run(db, run_id: str) -> None`
  - `end_catchup_run(db, run_id: str, reason: str) -> None`
  - `write_catchup_status(db, body: dict) -> None` — upsert the single row, `checked_at = datetime('now')`
  - `read_catchup_status(db) -> dict | None` — `{"checked_at": str, **body}`

Tables:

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
    body TEXT NOT NULL             -- JSON
);
```

- [ ] **Step 1: Write the failing tests** in `tests/test_batch_catchup_store.py` (build a temp `PhotoDB`, insert photos in folders `2026/2026-11-01_phone-x`, `2026/2026-11-02_phone-x`, `2026/2026-11-03_phone-x`, register a batch for each):
  - `test_candidates_exclude_dismissed_and_reviewed`: dismiss batch 2, `mark_ready` batch 3 → `[b["directory"] for b in catchup_candidates(db)] == ["2026/2026-11-01_phone-x"]`
  - `test_catchup_photo_ids_follow_candidates`: ids equal batch 1's photos only; after `register_batch` for a new folder `2026/2026-11-04_phone-x`, its photo ids are included with no other call
  - `test_catchup_photo_ids_uses_folder_index`: `EXPLAIN QUERY PLAN` of the ids query mentions `idx_photos_folder`
  - `test_start_run_refuses_while_live`: `start_catchup_run(db, ["clip"], "pc")` then a second call raises `CatchupRunning`
  - `test_stale_run_is_not_live`: set `heartbeat_at` to `datetime('now','-2701 seconds')` → `live_catchup_run(db) is None`, and `start_catchup_run` now succeeds
  - `test_ended_run_is_not_live`: `end_catchup_run(db, rid, "drained")` → `None`
  - `test_status_roundtrip`: write `{"candidates": 3, "passes_needed": ["clip"]}` twice with different values → one row, last value wins, `checked_at` present
  - `test_open_fleet_job_count`: open a fleet job on batch 1 (`ingest_batches.open_job(..., "fleet")`) → 1; on the dismissed batch → still 1; an expired one → not counted
  - `test_schema_version_is_44`: `db.SCHEMA_VERSION == 44`

- [ ] **Step 2: Run** `venv/bin/pytest tests/test_batch_catchup_store.py -v` — expect FAIL (names not defined).

- [ ] **Step 3: Implement** the tables (bump `SCHEMA_VERSION` to 44, add the two `CREATE TABLE IF NOT EXISTS` in `_init_schema()`) and the functions above. Use the same expiry column/semantics `ingest_batches.open_jobs` uses for "unexpired".

- [ ] **Step 4: Run** `venv/bin/pytest tests/test_batch_catchup_store.py tests/test_ingest_batches.py tests/test_db.py -v` — expect PASS.

- [ ] **Step 5: Add** the two tables to `reference/schema.md`; **commit** `feat(batches): schema v44 catch-up run marker and status store`.

---

### Task 2: `catchup` worker scope on the server

**Files:**
- Modify: `photosearch/worker_api.py` (`_resolve_scope_ids`, line ~466)
- Test: `tests/test_worker_catchup_scope.py`

**Interfaces:**
- Consumes: `ingest_batches.catchup_photo_ids(db)` (Task 1)
- Produces: `_resolve_scope_ids(db, None, None, {"catchup": True})` → candidate photo ids; used unchanged by claim-batch, status and clear-pass.

- [ ] **Step 1: Write the failing tests** (FastAPI `TestClient`, temp DB with two candidate batches and one dismissed batch):
  - `test_claim_scoped_to_catchup_folders`: `POST /api/worker/claim-batch` with `filters={"catchup": true}`, `pass_type="clip"` → every claimed id is in a candidate folder; none from the dismissed batch
  - `test_status_scoped_to_catchup`: `GET /api/worker/status?filters={"catchup":true}` remaining counts equal the candidate photo count
  - `test_catchup_never_builds_search_filter`: monkeypatch `photosearch.tools._build_filter_sql` to raise → claim with `{"catchup": true}` still succeeds
  - `test_catchup_with_other_filter_keys_is_400`: `filters={"catchup": true, "camera": "x"}` → 400
  - `test_catchup_with_no_candidates_is_404`: dismiss all → 404 "No unfinished batches to catch up"
  - `test_dismissed_mid_run_leaves_scope`: claim once, dismiss batch A, claim again → no id from batch A

- [ ] **Step 2: Run** `venv/bin/pytest tests/test_worker_catchup_scope.py -v` — expect FAIL.

- [ ] **Step 3: Implement** in `_resolve_scope_ids`, before the `if filters:` branch: when `filters` and `filters.get("catchup")`: 400 if any other truthy key is present; else `ids = ingest_batches.catchup_photo_ids(db)`; 404 `"No unfinished batches to catch up"` if empty; return ids. A falsy `catchup` key is dropped before the existing filter path.

- [ ] **Step 4: Run** `venv/bin/pytest tests/test_worker_catchup_scope.py tests/test_directory_scope.py tests/test_worker_pass_lifecycle.py -v` — expect PASS.

- [ ] **Step 5: Commit** `feat(workers): catchup scope resolves to unfinished batch folders`.

---

### Task 3: `--catchup` through every fleet layer

**Files:**
- Modify: `photosearch/admin_api.py` (`_filters_to_worker_flags`, line ~1364)
- Modify: `run-workers.sh` (flag parse ~line 873, `HAS_FILTER` ~976, `FILTERS_JSON` python block ~995, `WORKER_CMD` ~1043, status `_fparts` ~1069, usage text ~171)
- Modify: `cli.py` (`worker` command options ~5399 and filter dict ~5485)
- Test: `tests/test_catchup_flag_layers.py`

**Interfaces:**
- Consumes: server scope from Task 2.
- Produces: `_filters_to_worker_flags({"catchup": True}) == ["--catchup"]`; `run-workers.sh --catchup` emits `"catchup": true` in `FILTERS_JSON` and passes `--catchup` to each worker; `photosearch worker --catchup` sends `filters={"catchup": True}`.

- [ ] **Step 1: Write the failing tests:**
  - `test_admin_flag`: `_filters_to_worker_flags({"catchup": True}) == ["--catchup"]`; `{"catchup": True, "camera": "x"}` → contains both (the server rejects the combination; the client must not hide it)
  - `test_cli_worker_sends_catchup`: invoke `cli.worker` via `CliRunner` with `--catchup` and a monkeypatched `run_worker` capturing kwargs → `filters == {"catchup": True}`
  - `test_cli_worker_catchup_exclusive_with_directory`: `--catchup -d /photos/x` → exit 1, message mentions mutually exclusive
  - `test_run_workers_catchup_filters_json`: run the script's flag parse + `FILTERS_JSON` build in isolation (follow the pattern existing tests use for `run-workers.sh`; if none can execute it, extract the python `-c` block's key table and assert `("catchup", "CATCHUP")` handling and that `HAS_FILTER` tests `$CATCHUP`) → JSON is `{"catchup": true}`
  - `test_run_workers_passes_flag_to_worker`: the script text adds `--catchup` to `WORKER_CMD` when `CATCHUP` is set

- [ ] **Step 2: Run** `venv/bin/pytest tests/test_catchup_flag_layers.py -v` — expect FAIL.

- [ ] **Step 3: Implement:**
  - `admin_api._filters_to_worker_flags`: if `filters.get("catchup")`: append `"--catchup"` (no value).
  - `run-workers.sh`: `CATCHUP=""`; `--catchup) CATCHUP=1; shift ;;`; include `[ -n "$CATCHUP" ]` in `HAS_FILTER`; in the python block `if os.environ.get("CATCHUP"): f["catchup"] = True` (pass `CATCHUP="$CATCHUP"` in the env); `[ -n "$CATCHUP" ] && WORKER_CMD+=(--catchup)`; `_fparts+=("catchup")`; usage line `--catchup  Scope to every unfinished ingest batch`.
  - `cli.py worker`: `@click.option("--catchup", is_flag=True, default=False, help="Scope to every unfinished ingest batch (dismissed/reviewed excluded).")`; `if catchup: filters["catchup"] = True` before `filters = filters or None`.

- [ ] **Step 4: Run** `venv/bin/pytest tests/test_catchup_flag_layers.py -v` and `bash -n run-workers.sh` — expect PASS / no output.

- [ ] **Step 5: Commit** `feat(workers): --catchup flag through admin, run-workers.sh and worker CLI`.

---

### Task 4: `batch-catchup` — the looping advance

**Files:**
- Create: `photosearch/batch_catchup.py`
- Modify: `cli.py` (new `batch-catchup` command next to `batch-advance`, ~2881)
- Test: `tests/test_batch_catchup.py`

**Interfaces:**
- Consumes: Task 1 store; `batch_state.batch_state`, `batch_state.fleet_launch_passes`, `batch_state.WORKER_PASSES`; `batch_advance.advance_nas_steps(db, batch_id, apply=..., runners=...)`; `ingest.sweep_lock_held(db_path)`.
- Produces:
  - `run_catchup(db, *, db_path: str, apply: bool, on_line: Callable[[str], None] | None = None, runners: dict | None = None) -> dict`
  - Return keys: `candidates, ready, advanced, deferred, blocked, errors` (ints), `passes_needed` (list in `WORKER_PASSES` order), `error_batches` (list of `{"batch_id", "directory", "error"}`), `duration_s` (float), `skipped` (str | None), `run` (`"heartbeat" | "ended" | "untouched" | None`).
  - `LOCK_NAME = ".batch-catchup.lock"` (created in `os.path.dirname(db_path)`).

Per run, in order:
1. If `ingest.sweep_lock_held(db_path)` → return with `skipped="ingest sweep running"`.
2. `fcntl.flock(LOCK_EX | LOCK_NB)` on the lock file; held → `skipped="another batch-catchup is running"`.
3. For each candidate (oldest first): `state = batch_state(db, id)`; union `fleet_launch_passes(state)` into `passes_needed`; count `blocked` if any step is `blocked`; if `state["ready"]` and `state["next_action"] is None` → `ready += 1`; elif `next_action == "advance_nas"` → `advance_nas_steps(db, id, apply=apply, runners=runners)`, `advanced += 1` if it ran anything, `deferred += 1` if it deferred steps; any exception → append to `error_batches`, `errors += 1`, continue.
4. Marker (apply only): if `live_catchup_run(db)`: live claims covering any `catchup_photo_ids` (same `worker_claims` query `batch_state` uses) → heartbeat; else if `passes_needed` is empty → `end_catchup_run(..., "drained")`; else leave it (it goes stale on its own).
5. Apply only: `write_catchup_status(db, result_without_run_field)`. Dry run writes nothing.

- [ ] **Step 1: Write the failing tests** (temp DB; pass `runners=` fakes into `advance_nas_steps` as `tests/test_batch_advance.py` does):
  - `test_dry_run_writes_nothing`: `apply=False` → `read_catchup_status(db) is None`, no job rows, marker untouched
  - `test_advances_only_advance_nas_batches`: one batch whose next_action is `advance_nas`, one `launch_fleet`, one ready → `advanced == 1`, `ready == 1`, fake runner called for only the first
  - `test_continues_past_a_failing_batch`: fake runner raises for batch A → `errors == 1`, batch B still advanced, `error_batches[0]["batch_id"] == A`
  - `test_passes_needed_is_union_in_order`: two batches needing `["faces"]` and `["clip","describe"]` → `["clip","faces","describe"]` order per `WORKER_PASSES`
  - `test_refuses_while_sweep_lock_held`: monkeypatch `ingest.sweep_lock_held` → True → `skipped == "ingest sweep running"`, nothing advanced
  - `test_second_concurrent_run_is_skipped`: hold the lock file from the test → `skipped == "another batch-catchup is running"`
  - `test_heartbeat_when_claims_live`: live marker + a `worker_claims` row covering a candidate photo → `heartbeat_at` advances, `run == "heartbeat"`
  - `test_ends_run_when_drained`: live marker, no claims, every batch ready → `end_reason == "drained"`
  - `test_never_unscoped_stacking`: with the real runners map, assert stacking is only reached via `advance_nas_steps` (reuse the stacking pin from `tests/test_batch_advance.py`: patch `run_stacking`, assert every call has non-empty `photo_ids`)
  - `test_cli_dry_run_by_default`: `CliRunner` `batch-catchup` without `--apply` → output starts with `Catch-up dry run:`; status not written

- [ ] **Step 2: Run** `venv/bin/pytest tests/test_batch_catchup.py -v` — expect FAIL.

- [ ] **Step 3: Implement** `photosearch/batch_catchup.py` as above, and the CLI:
  `@cli.command("batch-catchup")`, `--db` with `envvar="PHOTOSEARCH_DB"`, `--apply` flag. Dry run opens the DB read-only (`mode=ro`, as `refile` does). Output: one line per batch acted on (`  [<directory>] advanced: <steps>` / `deferred: ...` / `error: ...`), then one totals line: `Catch-up <applied|dry run>: <candidates> batches · <ready> ready · <advanced> advanced · <deferred> deferred · <blocked> blocked · <errors> errors · passes needed: <list or none>`. Skipped → `Catch-up skipped: <reason>` and exit 0.

- [ ] **Step 4: Run** `venv/bin/pytest tests/test_batch_catchup.py tests/test_batch_advance.py -v` — expect PASS.

- [ ] **Step 5: Commit** `feat(batches): batch-catchup CLI advances every unfinished batch`.

---

### Task 5: Catch-up batch API (NAS-authoritative)

**Files:**
- Modify: `photosearch/batch_api.py` (two routes declared **before** `@router.get("/{batch_id}")`)
- Modify: `photosearch/request_intent.py` (`_RULES`)
- Test: `tests/test_batch_api.py` (extend)

**Interfaces:**
- Consumes: Task 1 store.
- Produces:
  - `GET /api/batches/catchup` → `{"candidates": int, "status": dict | None, "run": dict | None, "open_fleet_jobs": int, "list_limit": 50}`
  - `POST /api/batches/catchup/run` body `{"passes": list[str], "launched_from": str | None}` → `{"run": dict}`; 409 `"a catch-up fleet is already running (run <id>)"` on `CatchupRunning`; 400 on an unknown pass (validate against `batch_state.WORKER_PASSES`)
  - Both proxy through `_proxy` when `_nas_url()` is set (no local fallback).

- [ ] **Step 1: Write the failing tests:**
  - `test_catchup_get_shape`: two candidates, no status → `candidates == 2`, `status is None`, `run is None`, `open_fleet_jobs == 0`, `list_limit == 50`
  - `test_catchup_route_not_shadowed_by_batch_id`: `GET /api/batches/catchup` is 200, not 422
  - `test_catchup_run_conflict`: POST twice → second is 409
  - `test_catchup_run_rejects_unknown_pass`: `passes=["nope"]` → 400
  - `test_catchup_proxies_in_replica_mode`: set `PHOTOSEARCH_NAS_URL`, monkeypatch `_proxy` → both routes call it with `/api/batches/catchup` and `/api/batches/catchup/run`; the local DB is not written
  - `test_request_intent_rules`: `infer_intent("GET", "/api/batches/catchup", "")` == `"Load the catch-up summary"`; `POST /api/batches/catchup/run` → `"Record a catch-up fleet run"`

- [ ] **Step 2: Run** `venv/bin/pytest tests/test_batch_api.py -v` — expect FAIL.

- [ ] **Step 3: Implement** the routes and the two `_RULES` entries (copy as in the tests).

- [ ] **Step 4: Run** `venv/bin/pytest tests/test_batch_api.py -v` — expect PASS.

- [ ] **Step 5: Commit** `feat(batches): catch-up summary and run-marker endpoints`.

---

### Task 6: Catch-up launch, NAS kick, and per-batch refusal

**Files:**
- Modify: `photosearch/admin_api.py` (new request model + two routes after `admin_batch_launch_fleet`; a guard inside `admin_batch_launch_fleet`)
- Modify: `photosearch/request_intent.py` (`_RULES`)
- Test: `tests/test_admin_batch_catchup.py`

**Interfaces:**
- Consumes: Task 5 endpoints (via `batch_api._proxy` in replica mode, or the Task 1 functions locally); `admin_workers_start(WorkersStartRequest(...))`; Task 3 flag.
- Produces:
  - `class BatchCatchupRequest(BaseModel): count: int = 3`
  - `POST /api/admin/batch-catchup` → `{"fleet": dict | None, "run": dict | None, "passes": list[str], "kick": {"started": bool, "error": str | None}}`
  - `POST /api/admin/batch-catchup-kick` → `{"started": bool}`; runs `docker compose -p COMPOSE_PROJECT -f COMPOSE_FILE run -d --rm --no-deps COMPOSE_SERVICE batch-catchup --apply` with `cwd=REPO_DIR` (same constants as `admin_ingest_incoming`). In replica mode it proxies to the NAS's own `/api/admin/batch-catchup-kick` (plain POST via `requests` with `outbound_headers`).
  - `_catchup_summary() -> dict` — local `GET /api/batches/catchup` logic or `batch_api._proxy("GET", "/api/batches/catchup")`.

`POST /api/admin/batch-catchup` order:
1. `s = _catchup_summary()`. 400 `"nothing to catch up"` if `s["candidates"] == 0`. 409 if `s["run"]` or `s["open_fleet_jobs"] > 0`.
2. `passes = s["status"]["passes_needed"] if s["status"] else list(WORKER_PASSES)`.
3. If `passes`: `started = admin_workers_start(WorkersStartRequest(passes=passes, count=req.count, filters={"catchup": True}, sequential=True))`, then record the marker (`start_catchup_run` locally, or proxy POST `/api/batches/catchup/run` with `launched_from=socket.gethostname()`). If `passes` is empty, skip both (`fleet: None`, `run: None`).
4. Kick the NAS advance (local Popen or proxy); a kick failure is reported in `kick.error`, never raised.

Guard: before `admin_workers_start`, build-time check that the command will be scoped — `_filters_to_worker_flags(filters)` must contain `"--catchup"`, else 500 `"refusing to launch an unscoped catch-up fleet"`.

Per-batch refusal: at the top of `admin_batch_launch_fleet`, `if _catchup_summary().get("run"): raise HTTPException(409, "a catch-up fleet is running — it already covers this batch")`.

- [ ] **Step 1: Write the failing tests** (monkeypatch `admin_workers_start`, `subprocess.Popen`, `batch_api._proxy`; local mode unless stated):
  - `test_launch_uses_catchup_scope`: captured `WorkersStartRequest.filters == {"catchup": True}`, `sequential is True`, `count == 3`
  - `test_passes_from_status_record`: status `passes_needed=["faces","describe"]` → launched passes equal that
  - `test_passes_default_to_all_when_no_status`: no status → `list(WORKER_PASSES)`
  - `test_nothing_to_catch_up_400`
  - `test_refuses_when_run_live_409` and `test_refuses_when_open_fleet_job_409`
  - `test_marker_written_after_launch`: `live_catchup_run(db)["passes"] == passes`
  - `test_kick_failure_is_reported_not_raised`: `Popen` raises → 200 with `kick.started is False` and an error
  - `test_unscoped_guard`: monkeypatch `_filters_to_worker_flags` to return `[]` → 500, `admin_workers_start` not called
  - `test_per_batch_launch_refused_during_catchup`: live marker → `POST /api/admin/batch-launch-fleet` is 409; stale marker (heartbeat −2701 s) → not refused for that reason
  - `test_replica_mode_proxies`: `PHOTOSEARCH_NAS_URL` set → summary and marker go through `_proxy`; the kick posts to `<nas>/api/admin/batch-catchup-kick`; fleet still launched locally
  - `test_request_intent_rules`: `POST /api/admin/batch-catchup` → `"Launch a catch-up fleet over every unfinished batch"`; `POST /api/admin/batch-catchup-kick` → `"Run the catch-up advance on the NAS now"`

- [ ] **Step 2: Run** `venv/bin/pytest tests/test_admin_batch_catchup.py -v` — expect FAIL.

- [ ] **Step 3: Implement** as above.

- [ ] **Step 4: Run** `venv/bin/pytest tests/test_admin_batch_catchup.py tests/test_batch_api.py tests/test_batch_advance.py -v` — expect PASS.

- [ ] **Step 5: Commit** `feat(batches): Catch up launch, NAS kick, and per-batch launch guard`.

---

### Task 7: Catch-up card on `/batches`

**Files:**
- Modify: `frontend/dist/batches.html` (a `CatchupCard` component above the batch list; per-batch launch button label)
- Modify: `frontend/dist/batch-flow.js` only if a helper is shared with another page (otherwise keep it in the page)
- Test: `tests/test_batches_page.py` (extend), `node scripts/check-frontend-refs.js`

**Interfaces:**
- Consumes: `GET /api/batches/catchup`, `POST /api/admin/batch-catchup` (body `{"count": n}`).

Card copy (exact):

```
Catch-up                                   [ Catch up ]  workers: [3]
{ready} of {candidates} unfinished batches ready · {waiting} waiting on workers · {blocked} blocked
Last advance {ago} · next in ~{mins} min
```

- `waiting = candidates - ready - blocked` from the status record; with no record yet the second line reads `{candidates} unfinished batches · not checked yet`.
- `next in ~N min` = minutes until the next `:00`/`:30` boundary after `checked_at`.
- While `run` is live: the button is disabled and reads `Catch-up running`; every per-batch "Launch fleet" button is disabled and reads `Catch-up running`.
- `candidates == 0`: card reads `Nothing to catch up` and the button is disabled.
- If `candidates > list_limit`: add `Showing the newest {list_limit}; catch-up covers all {candidates}.`
- Button errors (409/400/5xx) show the server's `detail` inline under the card.
- Poll `GET /api/batches/catchup` with `PS.poll(fn, 30000)`; `fn` returns its fetch chain.

- [ ] **Step 1: Write the failing tests** in `tests/test_batches_page.py` (follow its existing static-page assertions): page contains `CatchupCard`, the string `Catch-up running`, `/api/batches/catchup`, `/api/admin/batch-catchup`, uses `PS.poll` and not `setInterval` for it.
- [ ] **Step 2: Run** `venv/bin/pytest tests/test_batches_page.py -v` — expect FAIL.
- [ ] **Step 3: Implement** the card and the per-batch button label.
- [ ] **Step 4: Run** `venv/bin/pytest tests/test_batches_page.py -v` and `node scripts/check-frontend-refs.js` — expect PASS / clean.
- [ ] **Step 5: Commit** `feat(batches): Catch-up card and button on /batches`.

---

### Task 8: Docs, CI run, deploy, cron

**Files:**
- Modify: `.claude/skills/photo-search/reference/nas-operations.md` (cron line + what it does)
- Modify: `.claude/rules/ingest.md` (one bullet: **Catch-up scope and marker** — candidates = not dismissed/not reviewed; never launch unscoped; per-batch launch refused while the marker is live; stale after 45 min)
- Modify: `.claude/skills/photo-search/reference/api-endpoints.md` (four endpoints)
- Modify: `docs/plans/README.md` (one status line)

- [ ] **Step 1: Write the docs.** Cron line exactly:
  `*/30 * * * * cd /volume1/docker/photosearch && flock -n /tmp/batch-catchup.lock docker compose -f docker-compose.nas.yml run --rm --no-deps photosearch batch-catchup --apply >> /var/log/batch-catchup.log 2>&1`
- [ ] **Step 2: Run** `./scripts/test-like-ci.sh` — expect all green (including `tests/test_context_budget.py` for the rule-file size cap).
- [ ] **Step 3: Scan the diff** for host names / IPs (`git diff main... | grep -nE '100\.[0-9]+\.|192\.168|dxp4800'`) — expect no output. Commit `docs(batches): catch-up runbook, rule and endpoints`.
- [ ] **Step 4: Deploy the NAS** (after the owner OKs the merge): rebuild + restart photosearch; confirm `/api/admin/version` shows the new SHA and the DB reports schema 44.
- [ ] **Step 5: Measure before scheduling:** on the NAS run `batch-catchup` (dry run) and record its wall time for the ~155 candidates. If it exceeds 10 min, stop and report before adding the cron.
- [ ] **Step 6: Add the cron** to the same crontab as the 04:00 ingest; run `batch-catchup --apply` once by hand and confirm the status record is written (`GET /api/batches/catchup` shows `checked_at`).
- [ ] **Step 7: Deploy the replica, then the workers** (workers must have the `--catchup` flag before any catch-up launch).
- [ ] **Step 8: End-to-end check:** click **Catch up** on the replica's `/batches`; confirm the fleet's `--status` shows the `catchup` scope, a per-batch launch returns 409, and the card shows `Catch-up running`.
