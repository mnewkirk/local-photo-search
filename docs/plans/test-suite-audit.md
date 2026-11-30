# Test suite audit — 2026-11-29

## How this was measured

- **Coverage:** the full suite run the way CI runs it (`scripts/test-like-ci.sh`: minimal dependencies, Topaz CLI unavailable). Line and branch coverage were recorded per test, so it is possible to see which tests reach which code.
- **Real usage:** the NAS request log, 441,211 `/api/*` requests from 2026-10-05 to 2026-11-30. Each request was matched to its route and split by caller (browser UI, worker fleet, replica, healthwatch, Claude). It does not cover CLI commands; nightly cron and `run-workers.sh` show which CLI commands production runs.
- **Reading the tests:** four reviewers read all 168 test files in full, one per subsystem: faces/people, video/visual/evals, web/search/DB/admin, and the pipeline (worker/batch/ingest). Anything called a duplicate was checked by reading both tests. I re-checked the bugs and the privacy finding myself.

## 1. What is our actual test coverage?

| | |
|---|---|
| Tests collected | **4,776** (4,705 pass, 1 fail locally, 70 skip). Suite time ≈ 75 s |
| Distinct test functions | ≈ 3,500. Parametrize matrices make up the rest |
| Line coverage | **73 %** (26.3k of 36.0k statements) |
| Branch coverage | **67 %** (8.4k of 12.6k branches) |
| Tests that execute no app code | 495. Of these, 173 test the `evals/` context harness and 49 are integration tests that always skip |

Where the "nearly 5,000" comes from: three files hold 877 of the tests (18 %).

- `test_search_indexes.py`: 493, of which 413 come from two Cartesian products: sorts × filters × page windows.
- `test_category_grounding_rules.py`: 211 rows of a rules table.
- `test_context_eval_harness.py`: 173 lint checks of eval items.

Most coverage gaps are in a handful of files:

| Module | Coverage | Missing stmts | Comment |
|---|---|---|---|
| `cli.py` | 40 % | 2,186 | 64 of 91 commands are below 15 %. Most are thin wrappers, but `ingest-incoming`, `worker` and `maintenance-sweep` run in production |
| `web.py` | 66 % | 1,211 | Replica branches and file serving are the gaps (see §2) |
| `index.py` | **19 %** | 863 | The indexing path behind nightly ingest |
| `worker.py` | 71 % | 367 | The client loop (heartbeat/renew/download/retry) is stubbed in every test |
| `search.py` | 69 % | 357 | Free-text re-ranking (`_text_rel`, `_description_relevance`) is never run |
| `quality.py` | **0 %** | 208 | Live: called from the worker quality pass (`worker.py:573`) |
| `book*.py`, `google_photos.py` | 0–54 % | ~700 | Features with almost no usage (see §2) |

Branch coverage tells the same story. A greedy set cover needs only 1,467 tests to reach every branch the suite reaches. The other ~3,300 tests add no new branch, though many of them check different data on the same path, which is legitimate.

## 2. How well covered is the functionality being used?

Of 259 API routes, **93 were called in the last 8 weeks**. Coverage tracks usage poorly in both directions.

**Heavily used, poorly tested (fix these first):**

| Route | Calls / 8 wk | Handler coverage | What's untested |
|---|---|---|---|
| `GET /api/videos/{id}/frames/{name}` | 94,803 (workers) | 56 % | Replica fetch-through, JPEG-magic cache guard, 404/400 paths |
| `GET /api/faces/crop/{id}` | 11,095 (97 % replica) | 57 % | Local render+cache on a miss; replica NAS proxy and its 502 |
| `GET /api/photos/{id}/preview` / `full` | 12,953 / 124,251 | 68 % / 80 % | Serving a real file from disk: every test fakes the NAS. Two 404 tests are skipped |
| `GET /api/worker/photo-detail/{id}` | 8,014 | **14 %** | Response shape that verify relies on; 404 |
| `POST /api/worker/renew-claim` | 3,826 | **33 %** | 200/410, expiry actually moving, and the client acting on 410 |
| `GET /api/stacks/{id}` | 2,877 (UI) | **29 %** | Whole handler |
| `GET /api/admin/incoming-status` / `workers/queue-status` | 442 / 154 | 11 % | Local vs NAS-proxy vs NAS-down fallback |
| `POST /api/admin/rerun-passes` | 38 (UI, writes) | **7 %** | Validation, queue vs sync dispatch, error collection |
| `PUT /api/videos/{id}/proxy` | 2,628 | 75 % | Locked DB → 503 + Retry-After; client disconnect leaves no tmp file |

The busiest automated paths are well covered: `claim-batch` 88 %, `submit-results` 93 %, `/api/batches*` 100 %, `/api/photos/{id}` 91 %.

**Production paths outside the HTTP log:**
- **Nightly `ingest-incoming`:** `test_cli_ingest_incoming_registers_batch_and_marks_registered` passes while the CLI prints `ERROR indexing …: not enough values to unpack` (I reproduced this). The CLIP, colour and EXIF stages of the nightly job are effectively unverified, because the tests use byte-stub JPEGs and monkeypatch `extract_exif`.
- **Worker client loop:** every `run_worker` test stubs `_ClaimHeartbeat`, `_download_batch` and `submit_results`. Renew, download failure, 503 back-off and "submit failed" never run.

**Heavily tested, unused:** 166 routes had no calls in 8 weeks (HTML page routes aren't logged, so ignore those). The well-tested ones among them are developer tooling: the 28 model-eval labelling routes are 91 % covered, and the vocab admin is 92 %. The books feature (31 routes, 0 calls, 2–50 % covered) and Google Photos (7 calls, 16 %) are under-tested, which is consistent with how rarely they're used. Also, `refile-unknown-camera`, a one-shot repair, has 75 tests and 89 % CLI coverage, while nightly ingest has a test that passes on an error.

## Bugs found during the audit (tests pin them instead of catching them)

**Status:** bugs 1 and 2 are fixed on branch `claude/test-suite-audit-55d8d1` (tests: `tests/test_verify.py`, `tests/test_verify_check_description.py`, `tests/test_claim_heartbeat.py`, `tests/test_worker_pass_lifecycle.py`). Bug 1 also covers `verify_photo` stamping 'pass' when the original is missing. Bug 2 was less serious than first reported: submit-results accepts results for an expired claim by design, so nothing was lost; the fix makes a lapsed claim visible and stops renewing a claim the server says is gone (410).

1. **A verify transport failure marks the photo as verified.** `verify.llm_verify_description` (`verify.py:360-362`) returns `[]` on any non-`UnusableAnswer` exception, and `[]` means "ALL CORRECT". A connection error or timeout therefore stamps the photo verified. That breaks CLAUDE.md rule 11. `test_verify.py:342 test_ollama_failure_returns_empty` locks this behaviour in.
2. **`_ClaimHeartbeat.healthy` is never read.** `worker.py:458,483` sets it after 3 failed renews, but nothing checks it, so a worker whose claim lapsed keeps working and submits anyway.
3. **Possible archive overwrite.** `ingest._move_to_archive` (`ingest.py:776`) unlinks an existing `.processed/<subpath>` file keyed by name, not hash, so a reused camera filename could delete an older archived file. This one is not verified; it's worth a look.

## Privacy finding

**Status:** `tests/test_video_probe.py` is scrubbed (`nas.example`, `203.0.113.7`). Still open: 19 other tracked files, including `sync-replica.sh`, `debug-db.sh`, `run-local-replica.sh`, `healthwatch/`, `evals/*` and the skill references, carry the same identifiers as runtime defaults. Scrubbing those means moving each default into an env var or local config. Git history is a separate decision.

Original finding: `tests/test_video_probe.py:316-346` contained the NAS's real hostname and a `192.168.x.x` LAN address, which breaks the no-device-identifiers rule. Swap them for `nas.example` and a TEST-NET address (`203.0.113.x`). The values are also in git history, so a history rewrite would be a separate decision. `test_video_probe.py:4` and `test_unwrap_zip_videos.py:300` also hard-code a home-directory path for local fixtures.

## 3. Duplicative or over-complicated?

The suite is mostly behavioural: real SQLite, real routes, with mocks at the LLM, network or cv2 boundary. Most regression tests name the incident they pin. **The cost of the suite is upkeep, not runtime.** True verbatim duplicates are rare: about 1–2 % of the suite. The recurring problems are these patterns:

| Pattern | Scale | Fix |
|---|---|---|
| `SCHEMA_VERSION == 44` hard-coded | ~20 assertions in ~13 files | Compare to `SCHEMA_VERSION`. Replace the ~10 copy-pasted "vN migrates" tests with one helper plus a parametrized table |
| `worker_api._shutting_down` leaks between tests | 17–21 files patch around it by hand; 3 tests skipped since 2026-06-20 | Reset it in one autouse conftest fixture, then un-skip `test_worker_claim_race.py` and two `test_api.py` 404 tests. Locally, the race test passes 3/3 with that reset alone |
| Source/HTML greps (`inspect.getsource`, `"literal" in html`, `inspect.signature`) | ~30 tests | Keep the deliberate lint guards: `test_frontend_refs`, `test_context_budget`, `test_inject_rules_hook`, the bare-filepath and LLM-helper guards. Turn the rest into behaviour tests or delete them |
| Vacuous assertions: `isinstance(list)`, `for r in results: assert …` on empty results, `>=` on seeded data, `… or True`, `status in (200, 404)` | ~25 tests | Assert a non-empty or exact expected result |
| Pinned constants and copy: model names, intent strings, TTLs, prompt bytes, claim limits | ~25 tests | Compare to the source table (`FLEET_ROLE_MODELS`, `request_intent._RULES`) or drop |
| Copy-pasted fixtures | `client` defined 9×; 24 files build their own `TestClient`; 67 build `PhotoDB` directly. Vector helpers ×5, batch builders ×5, `video_env` ×4–6, `model_eval_dir` ×9, `load_eval()` ×12 | Move to conftest / `tests/helpers/`. Stop importing fixtures from other test modules |
| Stubs too deep | Worker loop, ingest EXIF/CLIP | Stub at the HTTP or model boundary with real tiny JPEGs |
| Shared fixture data too small | conftest `db` has 1 temporal face and 1 calibratable person, so ~12 ordering/ranking tests can't fail | Add a richer `faces_db` fixture |
| EXPLAIN tests on tiny un-ANALYZEd tables | All of `test_search_indexes.py`. One already fails on local SQLite 3.54 (`test_structured_location_uses_nocase_indexes`, which gets `idx_photos_date`) | Seed `sqlite_stat1` with NAS-like counts in the `lib` fixture |
| Permanently-skipping tests | 49 integration tests (sample dir absent everywhere), `test_face_matching.py` (setup script deleted), `vocab_mining` (bare `mark.skip` despite spaCy being available) | Delete, or use `importorskip`. Consider failing CI on unexpected skips |

---

## Where to REMOVE (≈ 230 tests, of which ≈ 120 are near-certain)

High confidence:
- **`test_integration.py`: all 49.** It skips on CI and locally and has rotted (it imports `describe.tag_photo`, which no longer exists). If an ML smoke run is wanted, keep ~8 EXIF/CLIP/face tests under `-m integration`, set to fail rather than skip when that marker is requested.
- **`test_face_matching.py`: all.** It depends on a deleted `scripts/setup_sample.py` and a real DB. Move it to `evals/` or delete it.
- **`test_batches_page.py`:** 8 HTML-grep tests with identical coverage. Keep `serves`, `batch_flow_module_is_served` and the maintenance link test. Move "no `setInterval`" into `check-frontend-refs.js` for every page.
- **Verbatim and subset duplicates:**
  - `test_api.py::test_unclustered_group_photos_requires_a_filter` (= `test_person_inspect`)
  - `test_api.py::test_clear_face` (⊂ `test_rejected_marker`)
  - `test_person_inspect.py`: `scope_reports_the_denominator`, `widening_returns_everything_again`
  - `test_describe_extraction.py::test_extract_keywords_uses_bakeoff_parser` (= `test_text_pass_safeguards:376`)
  - `test_text_pass_safeguards.py:489`
  - `test_worker_pass_lifecycle.py::test_sequential_is_the_default`
  - `test_batch_advance.py:314`, `:788`
  - `test_refile.py:1330`, `:1450`
  - `test_openai_route.py:68`, `:85`
  - `test_book_history.py::test_archetype_switch_on_template_layout_is_unguarded`
  - `test_split_export.py::test_exported_panels_have_the_right_pixel_shape`
  - `test_video_probe.py::test_truncated_faststart_file_still_parses` (it never truncates)
  - `test_video_scan_submit.py:362`
  - `test_video_llm_roles.py:352`, `:361`
  - `test_rank_measure.py:71`
  - `text_match_param` signature tests (2 copies each, in two files)
- **Tests that test SQLite, not the app:** `test_db.py` `TestIgnoredClusters`, `TestReviewSelections`; `test_infer_location.py::test_utf8_place_name_roundtrip`.
- **Tautologies and always-true checks:**
  - `test_people_context.py::test_v2_prompt_version_is_stable_sha`
  - `test_face_label_conflicts.py::test_no_majority_suggestion_is_emitted`
  - `test_rejected_marker.py::test_rejected_is_distinct_from_the_dedupe_marker`
  - `test_worker_claim_race.py::test_two_workers_never_claim_the_same_photo` (both claims return empty)
  - `test_api.py` `test_search_by_color` / `_by_date_range` / `_by_min_quality` / `_sort_quality`, and `TestStaticServing`
  - `test_search_logic.py` `no_criteria_returns_empty`, `min_quality`
  - `test_stacking.py::test_returns_float`, `test_cull.py::test_returns_int_labels`
  - `test_video_guards.py:195`, `:206`
- **Constant-only tests:**
  - claim-limit tests (`test_video_probe:547`, `test_video_scan:455`)
  - `test_video_quality_sort:192`
  - `test_people_bind_checks::test_the_fleet_binds_with_the_eval_winner`
  - `test_video_eval::test_video_labeller_notes_exist`
  - `test_ingest_batches::test_start_sweep_returns_uuid4_hex_run_id`
  - `test_batch_catchup_store::test_schema_version_is_44`
- **Source greps with behaviour tests already present:**
  - `test_face_person_exclusions.py::test_both_matchers_use_the_shared_exclusion_loader`
  - `test_camera_filter.py::test_search_combined_has_camera_param`
  - `test_admin_pages.py` page-split tests
  - `test_sharpness_labels.py:382`
  - `test_catchup_flag_layers.py::test_run_workers_syntax` (4 tests execute the script anyway)
- **Visual-tags overlap:** ~20 tests across `visual_tags_derive` / `frozen` / `guard` / `parse_tolerance` / `prompt` / `merge_review_fixes` re-pin the same invariant. Each reviewer table lists line numbers. Rule: keep one owner file per invariant.

Medium confidence, depending on your plans:
- The one-off v30→v31 exclusion migration tests (`test_face_person_exclusions.py:90-190`). Keep the reusable backfill test.
- About 6 model-eval labelling-route tests, if no more labelling rounds are planned. Keep the scoring math, cache and spec-staleness tests: they decided shipped models and thresholds.
- 11 flag-on tests in `test_video_subject_share.py` that guard parked code. Keep them only while un-parking is planned.

## Where to MODIFY (collapses ≈ 450 tests without losing an assertion)

1. **Collapse the matrices.** `test_search_indexes.py` `test_sql_pagination_matches_the_python_path` (273) and `test_people_only_page_matches_full_rows` (140): loop sorts and windows inside one test per filter combo, which takes 413 tests down to ≈ 23. Cut the category-grounding negation grid from 40 to ≈ 13 (each negator once, each word once). Optionally fold the 116 context-eval item-lint cases into two collect-all-failures tests.
2. **One autouse `_shutting_down` reset**, then un-skip the 3 tests that were skipped for that reason.
3. **Stop pinning `SCHEMA_VERSION`**; write one migration helper.
4. **Parametrize near-identical groups:**
   - `test_date_parse` (16) and `test_stacking.TestParseDate` (7)
   - haversine ×6, Topaz exit codes ×3, the upscale scale matrix (cut to boundaries)
   - `test_face_merge` recluster/split/parse, ~11 → 4
   - `_iou` ×3, `test_worker_categories` clear-pass ×3
   - `test_db` count-unprocessed ×3, `test_tools` people-coercion ×3 and schema-advertises ×3
   - `test_maintenance` opt-in stages ×3, `sse_has_fatal` ×4
   - the `test_ingest` and `test_refile` pairs
5. **Shared fixtures:** `worker_client`, `fake_worker_loop` (stub the HTTP session, not the heartbeat), `ingest_env`, `video_env`, `exif_client`, `model_eval_dir`, `load_eval()`, `make_client(db_path)`, `replica_client`, `faces_db`, embedding-vector helpers, batch builders.
6. **Make weak tests real:**
   - Ingest CLI tests use real PIL JPEGs and fail on any `ERROR` in the output.
   - `test_png_support` runs an actual PNG ingest.
   - `test_rejected_marker` runs both matchers on a rejected face instead of grepping `{MATCHABLE_SQL}`.
   - The burst/percentile greps become `rival_db` behaviour tests.
   - `test_bulk_unmatch` label-health/preview tests get a fixture with 2–3 people, so ordering can fail.
   - `test_ingest_batches::test_open_jobs_scoped_to_batch` opens different steps per batch.
   - `test_video_match_margin::test_report_cli_is_read_only` adds faces.
   - `test_cull` / `test_stacking` / `test_maintenance` pin exact counts instead of `>=`.
7. **Fix brittleness:**
   - Seed `sqlite_stat1` for the EXPLAIN tests.
   - Seed mock vectors with `zlib.crc32`, not `hash()` (`test_verify:55,285`, which is randomised per run).
   - Replace the real `sleep(5)` thread in `test_openai_route` with an Event.
   - Remove the `try/except: pass` in `test_description_invalidation:101`.
   - Assert "an intent was inferred", not the exact sentence.
   - Write one table-driven test that walks `request_intent._RULES` against `app.routes` and replaces ~7 per-file intent tests.
8. **Fix the tests that pin bugs:** change `test_verify.py:342` to expect a failure row, and change `_PAYLOADS["tags"]` in `test_worker_submit_resilience` to expect a rejection, then delete the dead `tags` branch at `worker_api.py:1207`.
9. **`test_vocab_mining`:** use `importorskip("spacy")` instead of a bare skip. That gives `vocab_mining.py` its coverage back.

## Where to ADD

**P0: production paths with real risk**
- Verify transport failure → failure row, not verified (bug 1).
- `renew_claim` (200/410/expiry moves) and `_ClaimHeartbeat` acting on `healthy` (bug 2).
- `claim_batch` contended branch, tested deterministically. Then un-skip the threaded race test.
- `ingest-incoming` → `index.py` with real images: CLIP rows written, colours extracted, no ERROR.

**P1: most-used routes and destructive operations**
- File serving from a real tmp `photo_root`: full, preview, thumbnail and their 404s.
- `api_face_crop`: local render+cache, replica proxy, 502, 400 when there's no bbox.
- `api_video_frame`: replica fetch-through, JPEG-magic guard, 404/400. `PUT proxy`: locked DB → 503.
- `api_get_stack` plus the stack fields on search results.
- `admin_rerun_passes`, `rerun.run_pass_sync` / `requeue_passes` dispatch (`rerun.py` is at 60 %).
- `admin_incoming_status` / `workers_queue_status`, including the NAS-down fallback.
- `worker_api.photo_detail`; `WorkerClient._request` 503/Retry-After; `_download_batch` all-fail cleanup.
- `batch_api._proxy` when the NAS returns HTML (66k replica polls go through it).
- `exif.extract_exif`: make/model, GPS sign, orientation (55 %, and monkeypatched away everywhere).
- Scoped `match_faces_to_persons(photo_ids=…)`: runs on every ingest batch and writes labels.
- Search free-text re-ranking with a stubbed `embed_text`.
- `video_decode` (`Cv2Source.samples`, `ffprobe_basics`), `video_describe_store.is_stale`.
- Replica branches of destructive face routes: DELETE face, DELETE person, redetect / add-box.

**P2**
- `quality.py`: 0 %, but live through the worker quality pass. Confirm the pass still runs, then test `_classify_scores`.
- `rank_measure._measure_photo` (runs on every batch advance; crops in EXIF-oriented space).
- `cli maintenance_sweep` flag mapping; `_stage_geocode` apply loop; refusing an unscoped `clear_pass`.
- `api_ask` SSE wiring (terminal `done`, error path); `mcp_server.build_server` write/image gating.
- One smoke test each for `people_bind` crop drawing on a real JPEG and `eval_api`'s thumb path-traversal guard.

**Don't add:** books, Google Photos, model-eval video helpers, or `book_export.py` (0 %) until you decide whether those features are staying. `describe_photos_batch` (`describe.py:2016`) and `_index_collection` (`index.py:288`) are 0 %: check for callers and delete them if they're dead, rather than test them.

## Suggested order

1. Privacy scrub of `test_video_probe.py`.
2. Fix bugs 1 and 2 with their tests (P0).
3. Add the conftest `_shutting_down` reset and un-skip the 3 tests.
4. Bulk removal PR: integration, face_matching, batches_page greps, and the high-confidence list.
5. Matrix collapse plus `SCHEMA_VERSION` unpinning (the biggest drop in test count, the lowest risk).
6. Shared-fixture consolidation, file by file.
7. The P1 additions, ordered by request count.
