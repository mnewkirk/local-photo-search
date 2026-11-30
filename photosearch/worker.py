"""Remote worker — runs on a fast machine, processes photos from a NAS server.

Usage:
    python cli.py worker --server http://nas.local:8000 --passes clip --collection 3

The worker loop:
  1. Claims a batch of unprocessed photos from the server
  2. Downloads photo bytes to a temp directory
  3. Runs the specified indexing pass locally (fast GPU/CPU)
  4. POSTs results back to the server
  5. Cleans up temp files, repeats
"""

import gc
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Optional

import requests
from requests.exceptions import (
    ConnectionError as ReqConnectionError,
    Timeout as ReqTimeout,
    ReadTimeout as ReqReadTimeout,
    ChunkedEncodingError,
    ContentDecodingError,
)

# Transient errors worth retrying (network drop, sleep/wake, mid-stream truncation)
_TRANSIENT = (
    ReqConnectionError,
    ReqTimeout,
    ChunkedEncodingError,
    ContentDecodingError,
    ConnectionError,
    TimeoutError,
)

# Cache of Ollama model name -> short digest, for generation provenance.
_MODEL_VERSION_CACHE: dict = {}


def _model_version(model: str) -> Optional[str]:
    """Best-effort short digest for an Ollama model, for the generations log.

    Returns None on any failure — provenance is nice-to-have, never fatal.
    """
    if model in _MODEL_VERSION_CACHE:
        return _MODEL_VERSION_CACHE[model]
    version = None
    try:
        import ollama
        for m in ollama.list().models:
            name = m.model or ""
            if name == model or name.split(":")[0] == model or name.startswith(model):
                digest = getattr(m, "digest", None)
                version = digest[:12] if digest else None
                break
    except Exception:
        version = None
    _MODEL_VERSION_CACHE[model] = version
    return version


# Passes whose provenance rides on the REQUEST rather than on each result row.
# (`submit_results` reads `req.model` for these and `r.model` for the rest.)
_BATCH_LEVEL_PROVENANCE = {"describe", "verify"}


def _provenance_kwargs(pass_type: str, model: str, results: list,
                       role: Optional[str] = None) -> dict:
    """Stamp `model` / `model_version` for one submitted batch.

    Reports the model that ACTUALLY ran, not the name this worker was
    configured with: on the OpenAI-compatible (LM Studio) route the configured
    name is ignored and the model is chosen by ROLE, so logging the CLI default
    recorded a model that never executed — which is why 159,647 of 159,650
    `category-visual` generations on the live library claim `llava`.

    Shares `describe.effective_model` / `effective_model_version` with
    `rerun.py`, which already resolved this correctly. Don't reintroduce a
    second copy — a wrong provenance string still looks like a string, so
    drift here is invisible until someone asks which model tagged a photo.

    `role` overrides the pass's own role for the case where the logged artifact
    was produced by a DIFFERENT call than the pass is named for: `verify` logs
    the regenerated description, which the regen (describe-role) model wrote,
    not the verifier.

    Returns the kwargs to merge into the submit call; per-result passes are
    stamped in place on `results`.
    """
    role = role or describe_module_roles().get(pass_type)
    if role is None:
        return {}
    from .describe import effective_model, effective_model_version

    resolved = effective_model(model, role)
    version = effective_model_version(resolved)
    if pass_type in _BATCH_LEVEL_PROVENANCE:
        return {"model": resolved, "model_version": version}
    for r in results:
        r["model"] = resolved
        r["model_version"] = version
    return {}


def describe_module_roles() -> dict:
    """`describe.PASS_ROLES`, imported lazily (describe pulls in ollama)."""
    from .describe import PASS_ROLES

    return PASS_ROLES


def _unload_pass_models(pass_type: str) -> None:
    """Release torch models owned by a pass so MPS/CUDA memory is reclaimed.

    LLM passes keep their models in the backend (Ollama / LM Studio); those
    are released per pass at retirement by `_release_llm_models`.
    """
    if pass_type == "clip":
        from .clip_embed import unload_model as _unload
        _unload()
    elif pass_type == "quality":
        from .quality import unload_models as _unload
        _unload()
    elif pass_type == "faces":
        from .faces import unload_model as _unload
        _unload()
    elif pass_type == "verify":
        # Verify borrows clip_embed for its cross-check embeddings.
        from .clip_embed import unload_model as _unload
        _unload()
    elif pass_type == "video-scan":
        # InsightFace for the frames + CLIP for the keyframes.
        from .faces import unload_model as _unload_faces
        from .clip_embed import unload_model as _unload_clip
        _unload_faces()
        _unload_clip()


def _llm_models_for(pass_type: str, pass_models: dict) -> set[str]:
    """Effective LM Studio model ids a pass calls. `pass_models` maps pass ->
    [(nominal model, role)]; verify lists two (verifier + describe regen).

    A strict role this worker has no model for (`video` without
    PHOTOSEARCH_LLM_VIDEO_MODEL — another worker's video-describe claim)
    contributes nothing instead of raising: this runs while RETIRING a pass,
    and a crash there would kill a worker that never ran video-describe."""
    from .describe import RoleModelNotConfigured, effective_model
    out = set()
    for m, role in pass_models.get(pass_type, ()):
        try:
            out.add(effective_model(m, role))
        except RoleModelNotConfigured:
            continue
    return out


def _release_llm_models(client, retired: str, next_passes: list[str],
                        pass_models: dict, status_scope: dict) -> list[str]:
    """Unload the retired pass's LLMs from LM Studio, keeping any model that
    the next pass(es) or ANOTHER WORKER's live claim still needs.

    The claim check is what makes this safe with a fleet: workers drain a pass
    at different moments, and unloading under a sibling's in-flight batch would
    fail its requests. So the first worker out leaves the model alone and the
    last one out unloads it. If the status call fails we unload nothing — a
    resident model costs VRAM, a yanked one costs work.
    """
    if not os.environ.get("PHOTOSEARCH_TEXT_LLM_URL"):
        return []          # Ollama evicts on its own
    candidates = _llm_models_for(retired, pass_models)
    for p in next_passes:
        candidates -= _llm_models_for(p, pass_models)
    if not candidates:
        return []
    try:
        status = client.get_status(passes=[retired], **status_scope)
    except Exception as e:
        print(f"  (keeping {', '.join(sorted(candidates))} loaded: "
              f"cannot check other workers' claims: {e})")
        return []
    busy = set()
    for c in status.get("active_claims", []):
        if c.get("worker_id") != client.worker_id:
            busy |= _llm_models_for(c.get("pass_type"), pass_models)
    held = candidates & busy
    if held:
        print(f"  keeping {', '.join(sorted(held))} loaded: another worker is still using it")
    from .describe import unload_openai_models
    done = unload_openai_models(candidates - busy)
    if done:
        print(f"  ⏏ unloaded {', '.join(done)} from LM Studio")
    return done


def _utc_stamp() -> str:
    """verified_at, in UTC with an explicit Z. It used to be the worker's
    local clock with no zone (Pacific on every fleet machine since May 2026,
    UTC for the April in-process runs), which made it impossible to order
    against the UTC `generations` log — see stale_descriptions."""
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _flush_caches() -> None:
    """Drop tensor allocator caches between batches to prevent drift."""
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if hasattr(torch, "mps") and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except ImportError:
        pass


# worker_api answers 404 with this detail when a catch-up claim/status finds no
# unfinished batch left: for a catch-up fleet that is "done", not a failure.
CATCHUP_DONE_DETAIL = "No unfinished batches to catch up"
CATCHUP_UNCONFIRMED = "server did not confirm the catch-up scope — refusing to claim"


class CatchupComplete(RuntimeError):
    """The server has no unfinished batch left to catch up (404)."""


def _raise_if_catchup_done(r) -> None:
    if r.status_code == 404 and CATCHUP_DONE_DETAIL in (r.text or ""):
        raise CatchupComplete(CATCHUP_DONE_DETAIL)


def _retry(fn, max_retries=5, base_delay=5, label="request"):
    """Retry a callable on transient network errors (sleep/wake recovery).

    Does NOT retry HTTP 4xx/5xx — only connection-level failures.
    """
    for attempt in range(max_retries):
        try:
            return fn()
        except _TRANSIENT as e:
            if attempt == max_retries - 1:
                raise
            delay = base_delay * (2 ** attempt)  # 5, 10, 20, 40, 80
            print(f"  ⚠ {label} failed ({e.__class__.__name__}), retrying in {delay}s "
                  f"(attempt {attempt + 1}/{max_retries})...")
            time.sleep(delay)


class WorkerClient:
    """HTTP client for the worker API on the NAS."""

    def __init__(self, server_url: str, worker_id: str = None, probe: bool = True):
        self.server_url = server_url.rstrip("/")
        self.worker_id = worker_id or f"worker-{uuid.uuid4().hex[:8]}"
        self.session = requests.Session()
        # Labels the fleet's requests in the server's request log (its photo
        # downloads hit /api/photos/{id}/full, outside /api/worker/).
        self.session.headers["X-Photosearch-Source"] = "worker"
        # Quick connectivity test against /api/health, which touches no DB.
        # It used to be /api/stats — full-library COUNT scans, and every worker
        # in a fleet calls this at the same moment (3 x 117 s on a cold NAS,
        # 2026-10-07). Any HTTP answer proves the server is reachable: a 404
        # is an older server without /api/health. A *read* timeout also means
        # the TCP connection succeeded, so it warns and proceeds; only a
        # genuine connection failure is fatal. Callers that just submit a
        # single result (the M28 sync re-run path) pass probe=False.
        if probe:
            try:
                r = self.session.get(f"{self.server_url}/api/health", timeout=30)
                if r.status_code != 404:
                    r.raise_for_status()
            except ReqReadTimeout:
                print(f"  ⚠ {self.server_url}/api/health slow to respond — "
                      f"server is reachable, continuing")
            except Exception as e:
                raise ConnectionError(f"Cannot reach server at {self.server_url}: {e}")

    def _request(self, method: str, url: str, **kwargs) -> requests.Response:
        """Send a request, transparently backing off on HTTP 503 (server in
        graceful-shutdown mode signaling 'retry shortly') by sleeping for
        Retry-After seconds and looping. Connection-level errors are NOT
        handled here — caller's _retry() covers those.

        The server returns 503 to /api/worker/* and /api/photos/*/full while
        uvicorn is draining for a restart. Workers see this, back off (so
        uvicorn's drain actually completes), then come back when the new
        container is up and answering 200.
        """
        while True:
            r = self.session.request(method, url, **kwargs)
            if r.status_code != 503:
                return r
            retry_after = 30
            try:
                retry_after = max(1, int(r.headers.get("Retry-After", "30")))
            except (TypeError, ValueError):
                pass
            try:
                r.close()
            except Exception:
                pass
            print(f"  ⏸ server is restarting (503) — backing off {retry_after}s before retry")
            time.sleep(retry_after)

    def claim_batch(self, pass_type: str, limit: int = 16,
                    collection_id: Optional[int] = None,
                    directory: Optional[str] = None,
                    filters: Optional[dict] = None,
                    ttl_minutes: int = 30) -> dict:
        """Claim a batch of photos. Returns {batch_id, pass_type, photos: [...]}."""
        payload = {
            "worker_id": self.worker_id,
            "pass_type": pass_type,
            "limit": limit,
            "ttl_minutes": ttl_minutes,
        }
        if collection_id is not None:
            payload["collection_id"] = collection_id
        if directory is not None:
            payload["directory"] = directory
        if filters:
            payload["filters"] = filters
        r = self._request("POST", f"{self.server_url}/api/worker/claim-batch", json=payload, timeout=30)
        _raise_if_catchup_done(r)
        if not r.ok:
            detail = r.text[:200] if r.text else r.reason
            raise RuntimeError(f"claim-batch failed ({r.status_code}): {detail}")
        return r.json()

    def download_photo(self, photo_id: int, dest_path: str) -> int:
        """Download a photo's full-resolution bytes. Returns HTTP status code
        (200 on success, 404 if the NAS can't find the file, etc.)."""
        r = self._request(
            "GET",
            f"{self.server_url}/api/photos/{photo_id}/full",
            timeout=120,
            stream=True,
        )
        if r.status_code != 200:
            return r.status_code
        try:
            with open(dest_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=65536):
                    f.write(chunk)
        except _TRANSIENT:
            # Let the caller's retry loop handle it; clean up partial file
            try:
                os.remove(dest_path)
            except OSError:
                pass
            raise
        return 200

    def submit_results(self, batch_id: str, pass_type: str, **kwargs) -> dict:
        """Submit results for a batch. Returns {status, written, batch_id}."""
        payload = {
            "batch_id": batch_id,
            "pass_type": pass_type,
            **kwargs,
        }
        r = self._request(
            "POST",
            f"{self.server_url}/api/worker/submit-results",
            json=payload,
            timeout=120,
        )
        if not r.ok:
            detail = r.text[:200] if r.text else r.reason
            raise RuntimeError(f"submit-results failed ({r.status_code}): {detail}")
        return r.json()

    def get_status(self, collection_id: Optional[int] = None,
                   directory: Optional[str] = None,
                   passes: Optional[list[str]] = None,
                   filters: Optional[dict] = None) -> dict:
        """Get worker queue status.

        If passes is provided, the server only computes queue depth for those
        pass types — much cheaper than counting all six on a large library.
        """
        params: dict = {}
        if collection_id is not None:
            params["collection_id"] = collection_id
        if directory is not None:
            params["directory"] = directory
        if passes:
            params["passes"] = ",".join(passes)
        if filters:
            params["filters"] = json.dumps(filters)
        r = self.session.get(f"{self.server_url}/api/worker/status", params=params, timeout=60)
        _raise_if_catchup_done(r)
        r.raise_for_status()
        return r.json()

    def clear_pass(self, pass_type: str, collection_id: Optional[int] = None,
                   directory: Optional[str] = None,
                   filters: Optional[dict] = None) -> dict:
        """Clear processing state for a pass type on a collection, directory, or filter set."""
        payload = {"pass_type": pass_type}
        if collection_id is not None:
            payload["collection_id"] = collection_id
        if directory is not None:
            payload["directory"] = directory
        if filters:
            payload["filters"] = filters
        r = self.session.post(
            f"{self.server_url}/api/worker/clear-pass",
            json=payload,
            timeout=30,
        )
        r.raise_for_status()
        return r.json()

    def renew_claim(self, batch_id: str, ttl_minutes: int = 30) -> str:
        """Extend a claim's TTL (heartbeat).

        Returns RENEW_OK, RENEW_GONE (410: the claim expired or was cleared,
        so renewing again is pointless) or RENEW_FAILED (could not reach the
        server, or any other answer: worth retrying)."""
        try:
            r = self._request(
                "POST",
                f"{self.server_url}/api/worker/renew-claim",
                json={"batch_id": batch_id, "ttl_minutes": ttl_minutes},
                timeout=30,
            )
        except Exception:
            return RENEW_FAILED
        if r.ok:
            return RENEW_OK
        return RENEW_GONE if r.status_code == 410 else RENEW_FAILED

    def get_photo_detail(self, photo_id: int) -> Optional[dict]:
        """Get photo metadata + CLIP embedding for verify pass."""
        r = self.session.get(
            f"{self.server_url}/api/worker/photo-detail/{photo_id}",
            timeout=30,
        )
        if r.status_code == 404:
            return None
        r.raise_for_status()
        return r.json()


# WorkerClient.renew_claim answers.
RENEW_OK = "ok"
RENEW_GONE = "gone"
RENEW_FAILED = "failed"


class _ClaimHeartbeat:
    """Background thread that periodically renews a worker claim to prevent expiry.

    `claim_lapsed` is True once the server said the claim is gone (410), or
    after 3 consecutive failed beats (each retried once). The worker still
    submits — submit-results accepts results for an expired claim — but the
    photos may have been re-claimed and redone by another worker meanwhile,
    and the log says so.
    """

    MAX_FAILED_BEATS = 3

    def __init__(self, client: WorkerClient, batch_id: str, ttl_minutes: int):
        self._client = client
        self._batch_id = batch_id
        self._ttl_minutes = ttl_minutes
        # Renew at 40% of TTL, capped at 120s so even short jobs get heartbeats
        self._interval = max(30, min(ttl_minutes * 60 * 0.4, 120))
        self._retry_delay = 5
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.healthy = True   # False after MAX_FAILED_BEATS failed beats in a row
        self.gone = False     # the server answered 410: the claim no longer exists

    @property
    def claim_lapsed(self) -> bool:
        return self.gone or not self.healthy

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=5)

    def _run(self):
        consecutive_failures = 0
        while not self._stop.wait(self._interval):
            ans = self._client.renew_claim(self._batch_id, self._ttl_minutes)
            if ans == RENEW_FAILED:
                # Retry once after a short delay before counting a failure
                if self._stop.wait(self._retry_delay):
                    return
                ans = self._client.renew_claim(self._batch_id, self._ttl_minutes)
            if ans == RENEW_OK:
                consecutive_failures = 0
                self.healthy = True
                print(f"  ♻ Renewed claim {self._batch_id[:8]}... (next in {self._interval:.0f}s)")
            elif ans == RENEW_GONE:
                self.gone = True
                print(f"  ⚠ Claim {self._batch_id[:8]}... expired on the server — "
                      f"another worker may re-claim these photos; finishing anyway")
                return
            else:
                consecutive_failures += 1
                self.healthy = consecutive_failures < self.MAX_FAILED_BEATS
                print(f"  ⚠ Failed to renew claim {self._batch_id[:8]}... "
                      f"({consecutive_failures} consecutive failures)")

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()


def _download_batch(client: WorkerClient, photos: list[dict], temp_dir: str) -> list[tuple[dict, str]]:
    """Download photos to temp_dir. Returns [(photo_info, local_path)] for successful downloads."""
    downloaded = []
    for photo in photos:
        local_path = os.path.join(temp_dir, f"{photo['id']}_{photo['filename']}")
        print(f"    Downloading {photo['filename']}...", end="", flush=True)
        t0 = time.time()
        try:
            status = _retry(
                lambda pid=photo["id"], lp=local_path: client.download_photo(pid, lp),
                label=f"download {photo['filename']}",
            )
        except _TRANSIENT as e:
            print(f" FAILED after retries ({e.__class__.__name__})")
            continue
        if status == 200:
            elapsed = time.time() - t0
            size_mb = os.path.getsize(local_path) / (1024 * 1024)
            print(f" {size_mb:.1f}MB ({elapsed:.1f}s)")
            downloaded.append((photo, local_path))
        else:
            print(f" FAILED (HTTP {status})")
    return downloaded


def _failure_row(photo_id: int, error) -> dict:
    """A photo this worker tried and could NOT process (unloadable image,
    detection/verification raised). Split out of the result list by
    `_submit_kwargs` and sent as `failures`, which spends one of the photo's
    MAX_PROCESS_ATTEMPTS on the server without writing anything — so a poison
    photo is retired by the cap instead of re-claimed forever.

    NOT for timeouts or network errors: those are the worker's problem, not
    the photo's, and are omitted from the payload so they cost nothing.
    """
    return {"photo_id": photo_id, "error": (str(error) or type(error).__name__)[:500]}


def _is_failure_row(row: dict) -> bool:
    return "error" in row


def _submit_kwargs(results_key: str, results: list[dict]) -> dict:
    """Build submit kwargs, moving failure rows into the separate `failures`
    list. Kept out of the per-pass result rows on purpose: an older server
    ignores the unknown `failures` field, whereas a failure folded into a
    result row would 422 (QualityResult.aesthetic_score is required there) or
    be written as a real verification."""
    ok = [r for r in results if not _is_failure_row(r)]
    failed = [r for r in results if _is_failure_row(r)]
    kwargs = {results_key: ok}
    if failed:
        kwargs["failures"] = failed
    return kwargs


def _process_clip(downloaded: list[tuple[dict, str]], batch_size: int = 8) -> list[dict]:
    """Run CLIP embedding on downloaded photos. Returns list of {photo_id, embedding}."""
    from .clip_embed import embed_images_stream

    paths = [path for _, path in downloaded]
    results = []
    embedded = set()
    for idx, emb in embed_images_stream(paths, batch_size=batch_size):
        photo_info = downloaded[idx][0]
        results.append({"photo_id": photo_info["id"], "embedding": emb})
        embedded.add(idx)
    # embed_images_stream skips an image it cannot open. Report it, so the
    # attempts cap retires it — before this it left no trace and headed every
    # clip claim forever (a ZIP-wrapped Live Photo saved as .JPG).
    for idx, (photo_info, _) in enumerate(downloaded):
        if idx not in embedded:
            results.append(_failure_row(
                photo_info["id"], "CLIP embedding failed (image could not be loaded)"))
    return results


def _process_quality(downloaded: list[tuple[dict, str]], batch_size: int = 8) -> list[dict]:
    """Run aesthetic scoring on downloaded photos."""
    from .quality import score_photos_stream, analyze_photos_stream

    paths = [path for _, path in downloaded]
    results = []

    # Score
    scores = {}
    for idx, score in score_photos_stream(paths, batch_size=batch_size):
        photo_info = downloaded[idx][0]
        scores[photo_info["id"]] = score

    # Concept analysis
    concepts = {}
    for idx, concept_data in analyze_photos_stream(paths, batch_size=batch_size):
        photo_info = downloaded[idx][0]
        concepts[photo_info["id"]] = json.dumps(concept_data)

    for photo_info, _ in downloaded:
        pid = photo_info["id"]
        if pid in scores:
            results.append({
                "photo_id": pid,
                "aesthetic_score": scores[pid],
                "aesthetic_concepts": concepts.get(pid),
            })
        else:
            # score_photos_stream skips an image it cannot open. That used to
            # drop the photo silently, so it was re-claimed every TTL forever;
            # report it so the attempts cap can retire it.
            results.append(_failure_row(pid, "quality scoring failed (image could not be loaded)"))
    return results


def _process_faces(downloaded: list[tuple[dict, str]]) -> list[dict]:
    """Run face detection on downloaded photos."""
    from .faces import detect_faces, check_available
    check_available()

    results = []
    for photo_info, path in downloaded:
        try:
            faces = detect_faces(path, use_cnn=False)
            face_data = []
            for face in faces:
                face_data.append({
                    "bbox": list(face["bbox"]),
                    "encoding": face["encoding"],
                    "det_score": face.get("det_score"),
                })
            results.append({
                "photo_id": photo_info["id"],
                "faces": face_data,
            })
        except Exception as e:
            # NEVER `faces: []` here: the server now treats an empty list as a
            # clean "nobody in frame" and retires the photo in one submit. An
            # error is a failure row — it spends ONE attempt, so a transient
            # detection failure still gets retried.
            print(f"    Face detection failed for {photo_info['filename']}: {e}")
            results.append(_failure_row(photo_info["id"], e))
    return results


def _process_bodies(downloaded: list[tuple[dict, str]]) -> list[dict]:
    """bodies (schema v43): person boxes + matched keypoints per photo
    (``person_boxes.detect_people``). A clean empty result is terminal on the
    server, so a detection ERROR is a failure row, never ``bodies: []``."""
    from .person_boxes import DETECTOR_VERSION, detect_people
    results = []
    for photo_info, path in downloaded:
        try:
            bodies = detect_people(path)
        except Exception as e:  # noqa: BLE001 — a per-photo failure must not kill the batch
            print(f"    Body detection failed for {photo_info['filename']}: {e}")
            results.append(_failure_row(photo_info["id"], e))
            continue
        results.append({"photo_id": photo_info["id"], "bodies": bodies,
                        "detector_version": DETECTOR_VERSION})
    return results


def _process_describe(downloaded: list[tuple[dict, str]], model: str = "llama3.2-vision") -> list[dict]:
    """Generate scene descriptions via Ollama. Returns list of {photo_id, description}.

    Always includes every photo in results (description may be None) so the
    server can mark them as processed and avoid infinite reclaim loops.
    """
    from .describe import UnusableAnswer, describe_photo, check_available
    check_available(model)

    results = []
    total = len(downloaded)
    for idx, (photo_info, path) in enumerate(downloaded, 1):
        fname = photo_info["filename"]
        print(f"    [{idx}/{total}] {fname} ...", end="", flush=True)
        t0 = time.time()
        try:
            desc = describe_photo(path, model=model, raise_unusable=True)
            elapsed = time.time() - t0
            if desc:
                preview = desc[:80].replace("\n", " ")
                print(f" ({elapsed:.1f}s) {preview}...")
            else:
                print(f" ({elapsed:.1f}s) no description")
            results.append({"photo_id": photo_info["id"], "description": desc})
        except UnusableAnswer as e:
            # Cut off / looping / mid-sentence even after the retries: one
            # attempt spent and logged, nothing written.
            print(f" ({time.time() - t0:.1f}s) unusable: {e}")
            results.append(_failure_row(photo_info["id"], e))
        except Exception as e:
            print(f" ERROR: {e}")
            results.append({"photo_id": photo_info["id"], "description": None})
    return results


def _grounding_summary(kept: list, dropped: Optional[dict]) -> str:
    """`kept N, dropped M (reason: terms; ...)` for one category-content answer."""
    dropped = dropped or {}
    by_reason: dict[str, list[str]] = {}
    for term, reason in dropped.items():
        by_reason.setdefault(reason, []).append(term)
    why = "; ".join(f"{r}: {', '.join(t)}" for r, t in by_reason.items())
    return f"kept {len(kept)}, dropped {len(dropped)}" + (f" ({why})" if why else "")


def _process_category_content(
    photos: list[dict],
    model: str = "llama3.2:3b",
) -> list[dict]:
    """Text-only pass: read description from photo dicts, extract in-vocab categories.

    photos is the raw list from claim_batch's response — each dict has 'id',
    'filename', 'filepath', and 'description'. No image download required.
    Returns one entry per SUCCESSFUL photo (categories may be [] = genuinely
    none). Photos whose extraction timed out / errored are OMITTED so the
    server does NOT mark them processed — they get re-claimed and retried later
    instead of being permanently recorded with empty categories on a stall.
    """
    from .describe import (UnusableAnswer, extract_categories_from_description,
                           check_available)
    check_available(model)
    results = []
    total = len(photos)
    for idx, photo in enumerate(photos, 1):
        fname = photo["filename"]
        print(f"    [{idx}/{total}] {fname} ...", end="", flush=True)
        t0 = time.time()
        report: dict = {}
        try:
            cats = extract_categories_from_description(photo.get("description"),
                                                       model=model, report=report)
        except UnusableAnswer as e:
            # The model answered, twice, with something unstorable. Unlike a
            # stall this is the PHOTO's attempt: spend it and log it, so a
            # photo that always comes back bad is retired by the cap.
            print(f" ({time.time() - t0:.1f}s) unusable: {e}")
            results.append(_failure_row(photo["id"], e))
            continue
        except Exception as e:
            cats, err = None, str(e)
        else:
            err = None
        elapsed = time.time() - t0
        if cats is None:
            # timeout/error → defer (omit from results so it isn't marked done)
            print(f" ({elapsed:.1f}s) deferring (timeout/error{': ' + err if err else ''})")
            continue
        print(f" ({elapsed:.1f}s) {_grounding_summary(cats, report.get('dropped'))}: "
              f"{', '.join(cats) if cats else 'no categories'}")
        row = {"photo_id": photo["id"], "categories": cats}
        raw = report.get("raw_terms")
        if raw and raw != cats:
            # The answer before grounding; the server logs it as the
            # category-content-raw generation. An older server ignores it.
            row["raw_categories"] = raw
        results.append(row)
    return results


def _process_keywords(
    photos: list[dict],
    model: str = "llama3.2:3b",
) -> list[dict]:
    """Text-only pass: read description from photo dicts, extract free-form keywords."""
    from .describe import (UnusableAnswer, extract_keywords_from_description,
                           check_available)
    check_available(model)
    results = []
    total = len(photos)
    for idx, photo in enumerate(photos, 1):
        fname = photo["filename"]
        print(f"    [{idx}/{total}] {fname} ...", end="", flush=True)
        t0 = time.time()
        try:
            kws = extract_keywords_from_description(photo.get("description"), model=model)
        except UnusableAnswer as e:
            print(f" ({time.time() - t0:.1f}s) unusable: {e}")
            results.append(_failure_row(photo["id"], e))
            continue
        except Exception as e:
            kws, err = None, str(e)
        else:
            err = None
        elapsed = time.time() - t0
        if kws is None:
            # timeout/error → defer (omit so the server doesn't mark it done)
            print(f" ({elapsed:.1f}s) deferring (timeout/error{': ' + err if err else ''})")
            continue
        print(f" ({elapsed:.1f}s) {', '.join(kws) if kws else 'no keywords'}")
        results.append({"photo_id": photo["id"], "keywords": kws})
    return results


def _process_category_visual(
    downloaded: list[tuple[dict, str]],
    model: str = "llava",
) -> list[dict]:
    """Vision pass: PERCEIVED visual tags (the capture facts are derived from
    EXIF server-side — see photosearch/visual_tags_derive.py).

    `visual_tags: []` and `visual_tags: None` mean different things and must
    not be conflated: `[]` is a real result ("the model looked and found
    nothing"), which the server persists as '[]' so the photo is done in one
    pass. `None` is "no usable answer" — the server leaves the column NULL so
    the photo stays claimable, but still marks it processed so a repeatable
    failure is bounded by MAX_PROCESS_ATTEMPTS. Same shape as the aesthetics
    pass's empty-scores row, and the reason an unparseable response no longer
    retires a photo from the queue forever.
    """
    from . import describe as _describe
    _describe.check_available(model)
    results = []
    total = len(downloaded)
    for idx, (photo, path) in enumerate(downloaded, 1):
        fname = photo["filename"]
        print(f"    [{idx}/{total}] {fname} ...", end="", flush=True)
        t0 = time.time()
        try:
            tags = _describe.tag_visual_photo(path, model=model, raise_unusable=True)
        except _describe.UnusableAnswer as e:
            # Same attempt the `visual_tags: None` row spent, plus a logged
            # reason — those used to retire photos `blocked` with no trace.
            print(f" ({time.time() - t0:.1f}s) no usable answer: {e}")
            results.append(_failure_row(photo["id"], e))
            continue
        except Exception as e:
            print(f" ERROR: {e}")
            results.append({"photo_id": photo["id"], "visual_tags": None})
            continue
        elapsed = time.time() - t0
        if tags:
            print(f" ({elapsed:.1f}s) {', '.join(tags)}")
        elif tags is None:
            print(f" ({elapsed:.1f}s) no usable answer (will retry)")
        else:
            print(f" ({elapsed:.1f}s) no visual tags")
        results.append({"photo_id": photo["id"], "visual_tags": tags})
    return results


def _process_aesthetics(
    downloaded: list[tuple[dict, str]],
    model: str = "qwen2.5-vl",
) -> list[dict]:
    """Vision pass: score photos across aesthetic dimensions + style critique.

    Returns one row per photo that scored successfully, each carrying the flat
    scalar columns for the DB plus the JSON style/critique fields. Photos whose
    VLM response couldn't be parsed are OMITTED (not returned with nulls) so the
    server doesn't mark them permanently done — the attempts cap in the claim
    predicate retires genuinely-unparseable photos after N tries.
    """
    from .aesthetics import score_photo_aesthetics, compute_overall
    from .describe import check_available
    check_available(model)
    results = []
    total = len(downloaded)
    for idx, (photo, path) in enumerate(downloaded, 1):
        fname = photo["filename"]
        print(f"    [{idx}/{total}] {fname} ...", end="", flush=True)
        t0 = time.time()
        try:
            aes = score_photo_aesthetics(path, model=model)
            elapsed = time.time() - t0
            if not aes:
                # Send an empty-scores row so the server marks the photo
                # processed (attempts++). The attempts cap then retires
                # genuinely-unparseable photos after N tries, while a still-NULL
                # aes_overall lets transient failures retry until then — avoids
                # the CLIP-style infinite re-claim.
                print(f" ({elapsed:.1f}s) no aesthetics (deferred)")
                results.append({"photo_id": photo["id"], "scores": {}})
                continue
            # Flatten sub-attribute + dimension + overall scores into aes_* cols
            # in a `scores` dict the server passes straight to update_photo.
            scores = {f"aes_{sub}": val for sub, val in aes["sub_scores"].items()}
            scores.update({f"aes_{dim}": val for dim, val in aes["dim_scores"].items()})
            scores["aes_overall"] = aes["overall"]
            row = {
                "photo_id": photo["id"],
                "scores": scores,
                "aes_style": json.dumps(
                    {"facets": aes["style"], "critiques": aes["critiques"]}),
                "aes_style_tags": json.dumps(aes["style_tags"]),
            }
            # Subject-aware quality: ground the primary subject and re-score its
            # crop so wow/impact judge the subject, not the background. Additive —
            # a grounding/crop failure just omits the subject fields (the
            # full-frame score above still lands). See photosearch/subjects.py.
            subj_note = ""
            try:
                from .subjects import score_photo_subject
                subj = score_photo_subject(path, model=model)
                if subj["subject_boxes"] is not None:
                    row["subject_boxes"] = json.dumps(subj["subject_boxes"])
                    sa = subj["subject_aes"]
                    if sa:
                        row["aes_subject_overall"] = sa["overall"]
                        row["aes_subject"] = json.dumps({
                            "dim_scores": sa["dim_scores"],
                            "sub_scores": sa["sub_scores"],
                            "style": sa["style"], "style_tags": sa["style_tags"],
                            "critiques": sa["critiques"]})
                        subj_note = f" subj={sa['overall']}"
                    else:
                        subj_note = f" subj=none({len(subj['subject_boxes'])} box)"
            except Exception as e:
                subj_note = f" subj_err={e}"
            print(f" ({elapsed:.1f}s) overall={aes['overall']}{subj_note}")
            results.append(row)
        except Exception as e:
            print(f" ERROR: {e}")
            results.append({"photo_id": photo["id"], "scores": {}})
    return results


def _process_verify(
    downloaded: list[tuple[dict, str]],
    client: "WorkerClient",
    verify_model: str = "llava",
    regen_model: str = "llama3.2-vision",
) -> list[dict]:
    """Run hallucination verification on downloaded photos.

    This is more complex than other passes because it needs:
    1. The photo's existing CLIP embedding (from NAS DB, via API)
    2. The photo's existing description and tags (from NAS DB, via API)
    3. Local Ollama for LLM verification
    4. Local CLIP for cross-checking

    Returns list of {photo_id, status, description, tags, verified_at, ...}
    """
    from .describe import check_available as desc_check
    desc_check(verify_model)

    results = []
    total = len(downloaded)
    for idx, (photo_info, path) in enumerate(downloaded, 1):
        fname = photo_info["filename"]
        pid = photo_info["id"]
        print(f"    [{idx}/{total}] {fname} ...", end="", flush=True)
        t0 = time.time()

        try:
            # Fetch photo detail from server (includes description, tags, CLIP embedding)
            detail = client.get_photo_detail(pid)
            if not detail:
                print(f" could not fetch detail")
                continue

            description = detail.get("description") or ""
            tags_raw = detail.get("tags")
            tags = json.loads(tags_raw) if tags_raw and isinstance(tags_raw, str) else (tags_raw or [])
            clip_embedding = detail.get("clip_embedding")

            if not description and not tags:
                print(f" no description/tags to verify")
                results.append({
                    "photo_id": pid,
                    "status": "pass",
                    "verified_at": _utc_stamp(),
                    "hallucination_flags": None,
                })
                continue

            # Passes 1-3 (CLIP gate, LLM, CLIP override) live in
            # verify.check_description so the model eval measures this exact
            # pipeline (evals/verify_eval.py --mode pipeline).
            from .verify import check_description
            chk = check_description(path, description, tags, clip_embedding,
                                    verify_model=verify_model)
            clip_flags = chk["clip_flags"]
            if chk["stage"] != "confirmed":
                elapsed = time.time() - t0
                label = {"clip_clean": "CLIP clean", "llm_cleared": "LLM cleared",
                         "clip_override": "CLIP override"}[chk["stage"]]
                print(f" ({elapsed:.1f}s) pass ({label})")
                results.append({
                    "photo_id": pid,
                    "status": "pass",
                    "verified_at": _utc_stamp(),
                    "hallucination_flags": json.dumps(clip_flags) if clip_flags else None,
                })
                continue
            verified_confirmed = chk["confirmed"]

            # Hallucinations confirmed — regenerate
            confirmed_nouns = {c["noun"] for c in verified_confirmed}
            elapsed = time.time() - t0

            from .describe import describe_photo as _describe, DESCRIBE_PROMPT
            strict_prompt = DESCRIBE_PROMPT + (
                "\n\nIMPORTANT: A previous description was found to contain "
                "hallucinated objects. Be extra careful to ONLY describe what you "
                "can clearly see. Do NOT mention: "
                + ", ".join(sorted(confirmed_nouns)) + "."
            )
            new_desc = _describe(path, model=regen_model, prompt=strict_prompt)
            # No visual re-tag here: it wrote the legacy `tags` column (dead
            # since v23) and dragged the visual model into VRAM beside the
            # verifier and the regen model. visual_tags come from the pixels,
            # not the description, so a rewrite does not make them stale; the
            # server re-queues what DOES depend on the text.

            # Mirror verify.py: 'regenerated' only if we actually produced a new
            # description. Otherwise the photo's description in the DB is still
            # the one containing hallucinations — mark it 'fail' so it surfaces.
            if new_desc:
                status = "regenerated"
                print(f" ({elapsed:.1f}s) REGENERATED — {', '.join(confirmed_nouns)}")
            else:
                status = "fail"
                print(f" ({elapsed:.1f}s) FAIL — {', '.join(confirmed_nouns)}")

            result = {
                "photo_id": pid,
                "status": status,
                "verified_at": _utc_stamp(),
                "hallucination_flags": json.dumps(
                    [{"noun": n, "llm_says": "NO"} for n in confirmed_nouns]
                ),
            }
            if new_desc:
                result["description"] = new_desc
            results.append(result)

        except _TRANSIENT as e:
            # Network / LLM-backend timeout — the worker's problem, not the
            # photo's. Omit it so the photo comes back without spending an
            # attempt.
            print(f" deferring ({e.__class__.__name__}: {e})")
        except Exception as e:
            print(f" ERROR: {e}")
            results.append(_failure_row(pid, e))
    return results


class _TimestampedStream:
    """Prefix every output line with a local timestamp.

    Worker logs had none, so "how long did describe take" or "how long does a
    submit sit on the NAS" could only be guessed. Stamps at the START of a
    line only: the worker writes a line in pieces ("Downloading X..." then
    "19.0MB (0.5s)" on the same line), and those must not be split.
    """

    def __init__(self, stream):
        self._s = stream
        self._at_line_start = True

    def write(self, text):
        if not text:
            return 0
        out = []
        for piece in text.splitlines(keepends=True):
            if self._at_line_start and piece not in ("\n", "\r\n"):
                out.append(time.strftime("[%Y-%m-%d %H:%M:%S] "))
            out.append(piece)
            self._at_line_start = piece.endswith("\n")
        self._s.write("".join(out))
        return len(text)

    def __getattr__(self, name):          # flush, fileno, isatty, encoding …
        return getattr(self._s, name)


def install_log_timestamps() -> None:
    """Wrap stdout/stderr so every worker log line carries a timestamp."""
    if not isinstance(sys.stdout, _TimestampedStream):
        sys.stdout = _TimestampedStream(sys.stdout)
    if not isinstance(sys.stderr, _TimestampedStream):
        sys.stderr = _TimestampedStream(sys.stderr)


# Passes whose claim size is fixed by the pass, not by --batch-size: the probe
# is cheap per video (a 12-byte read, ffprobe, one frame), so 25 per claim
# keeps the claim overhead down without holding many videos per worker.
PASS_CLAIM_LIMITS = {"video-probe": 25, "video-scan": 1,
                     # one download + one transcode per video
                     "video-proxy": 1,
                     # ~9 grounding calls per typical video at 2-3 s each
                     "video-subjects": 2,
                     # one K-image call per video (~10-30 s on a 9B VLM)
                     "video-describe": 4}

# Passes that read the NAS file themselves (over HTTP Range, or as one
# rate-capped streamed download) instead of through _download_batch.
# video-subjects reads only the scan's uploaded segment keyframes.
# video-describe reads only the scan's K uploaded keyframes.
# people-bind fetches the image itself and only for photos the rule tier could
# not decide (no model, no download for the single-face case).
SELF_READ_PASSES = {"video-probe", "video-proxy", "video-scan", "video-subjects",
                    "video-describe", "people-bind"}


class TruncatedDownload(ConnectionError):
    """The stream ended before Content-Length bytes arrived. A ConnectionError
    so it is in _TRANSIENT: the video is omitted and re-claimed for free."""


def _download_hashed(client: "WorkerClient", photo_id: int, dest_path: str) -> dict:
    """Stream ``/full?purpose=worker`` to ``dest_path``, SHA-256 as it goes.

    The NAS rate-caps the stream (PHOTOSEARCH_VIDEO_STREAM_MBPS) and answers
    503 + Retry-After when its worker-stream slots are full;
    ``WorkerClient._request`` backs off and retries. Returns ``{"status",
    "sha256", "bytes"}``; raises :class:`TruncatedDownload` when fewer bytes
    than Content-Length arrived."""
    import hashlib
    r = client._request("GET", f"{client.server_url}/api/photos/{photo_id}/full",
                        params={"purpose": "worker"}, timeout=120, stream=True)
    try:
        if r.status_code != 200:
            return {"status": r.status_code, "sha256": None, "bytes": 0}
        expected = r.headers.get("Content-Length")
        h = hashlib.sha256()
        n = 0
        try:
            with open(dest_path, "wb") as fh:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    if not chunk:
                        continue
                    fh.write(chunk)
                    h.update(chunk)
                    n += len(chunk)
        except _TRANSIENT:
            try:
                os.remove(dest_path)
            except OSError:
                pass
            raise
        if expected is not None and expected.isdigit() and int(expected) != n:
            try:
                os.remove(dest_path)
            except OSError:
                pass
            raise TruncatedDownload(f"got {n} of {expected} bytes")
        return {"status": 200, "sha256": h.hexdigest(), "bytes": n}
    finally:
        r.close()


def _process_video_probe(client: "WorkerClient", photos: list[dict],
                         tz_name: Optional[str] = None) -> list[dict]:
    """video-probe (docs/plans/video-support.md step 2b) for claimed videos.

    Per video: a 12-byte Range read (ZIP magic) -> ffprobe over HTTP Range
    -> one cv2 first frame -> poster JPEGs uploaded to the NAS -> a result
    row. Nothing is downloaded whole.

    Outcomes, following the worker conventions:
      * transport trouble (timeout, refused, 5xx, a DNS failure resolving
        the server host) -> OMITTED: no attempt spent, re-claimed after
        the TTL;
      * ffprobe read the bytes and they are not a playable video -> a RESULT
        with `probe_error` (`zip_wrapped` / `unreadable: ...`): stored, the
        row exists for exactly this, never re-probed;
      * ffprobe itself CRASHED (a signal, e.g. SIGSEGV) -> raises
        `PassHalted`: not a verdict about the video and not an attempt —
        whatever broke the tool breaks on every later video too, so the
        caller submits what finished and stops claiming this pass;
      * anything else (404, unknown ffprobe failure, a poster the NAS
        rejected) -> a failure row: one of MAX_PROCESS_ATTEMPTS spent.
    A readable video whose first frame cv2 cannot decode still gets its
    probe stored (`poster_error` in probe_json) and the static placeholder.
    """
    from . import video_probe as VP

    out: list[dict] = []
    for photo in photos:
        pid = photo["id"]
        url = f"{client.server_url}/api/photos/{pid}/full?purpose=worker"
        label = photo.get("filename") or str(pid)
        try:
            r = client._request("GET", url, headers={"Range": "bytes=0-11"},
                                timeout=60, stream=True)
            try:
                if r.status_code not in (200, 206):
                    print(f"    {label}: HTTP {r.status_code} on the magic read")
                    out.append(_failure_row(pid, f"HTTP {r.status_code} reading the file"))
                    continue
                head = r.raw.read(12) or b""
            finally:
                r.close()
            if VP.is_zip_magic(head):
                print(f"    {label}: ZIP-wrapped (left for video-scan)")
                out.append({"photo_id": pid, "probe_version": VP.PROBE_VERSION,
                            "probe_error": VP.ZIP_WRAPPED,
                            "probe_json": {"magic": head[:4].hex()}})
                continue

            data = VP.run_ffprobe(url)
            if "_verdict" in data:
                print(f"    {label}: {data['_verdict']}")
                out.append({"photo_id": pid, "probe_version": VP.PROBE_VERSION,
                            "probe_error": data["_verdict"],
                            "probe_json": {"magic": head[:4].hex()}})
                continue
            res = VP.parse_probe(data, tz_name=tz_name)
            probe_json = res.pop("probe_json")
            if res.get("probe_error"):
                print(f"    {label}: {res['probe_error']}")
                out.append({"photo_id": pid, "probe_version": VP.PROBE_VERSION,
                            "probe_error": res["probe_error"],
                            "probe_json": probe_json})
                continue

            frame, t = VP.grab_first_frame(
                url, interlaced=VP.video_stream_interlaced(data))
            if frame is None:
                probe_json["poster_error"] = "could not decode a first frame"
            else:
                jpegs = VP.poster_jpegs(frame)
                up = client._request(
                    "POST", f"{client.server_url}/api/videos/{pid}/assets",
                    json=VP.poster_assets_body(jpegs, VP.PROBE_VERSION), timeout=120)
                if not up.ok:
                    print(f"    {label}: poster upload HTTP {up.status_code}")
                    out.append(_failure_row(
                        pid, f"poster upload HTTP {up.status_code}: {up.text[:200]}"))
                    continue
            for k in ("camera_family", "gps_alt"):
                res.pop(k, None)
            res.update({"photo_id": pid, "probe_version": VP.PROBE_VERSION,
                        "poster_t": t if frame is not None else None,
                        "probe_json": probe_json})
            print(f"    {label}: {res.get('codec')} {res.get('width')}x{res.get('height')} "
                  f"{res.get('duration_s')}s date={res.get('date_taken')} "
                  f"({res.get('date_source')})")
            out.append(res)
        except (_TRANSIENT + (VP.ProbeTransportError,)) as e:
            print(f"    {label}: transport ({e}) — will be retried")
            continue
        except VP.ProbeCrashError as e:
            # The tool crashed, not the video. Don't spend an attempt and
            # don't keep feeding it videos it will crash on one by one —
            # submit what finished and let the dispatcher stop this pass.
            print(f"    {label}: {e} — halting video-probe")
            raise PassHalted(str(e), out) from e
        except VP.ProbeToolError as e:
            print(f"    {label}: {e}")
            out.append(_failure_row(pid, e))
        except Exception as e:  # noqa: BLE001 — a per-video bug must not kill the batch
            print(f"    {label}: {type(e).__name__}: {e}")
            out.append(_failure_row(pid, e))
    return out


# The proxy upload's own 503 back-off: WorkerClient._request would RE-SEND a
# consumed file body, so the PUT loops here and reopens the file each try.
_PROXY_UPLOAD_RETRIES = 20


def _upload_proxy(client: "WorkerClient", photo_id: int, path: str, version: int,
                  width: Optional[int], height: Optional[int]) -> requests.Response:
    """Stream one proxy file to ``PUT /api/videos/{id}/proxy`` (raw
    ``video/mp4`` body, never base64). Backs off on 503 + Retry-After (the
    server is restarting, or its DB was locked when recording the proxy)."""
    url = f"{client.server_url}/api/videos/{photo_id}/proxy"
    params = {"version": int(version)}
    if width:
        params["w"] = int(width)
    if height:
        params["h"] = int(height)
    for _ in range(_PROXY_UPLOAD_RETRIES):
        with open(path, "rb") as fh:
            r = client.session.put(url, params=params, data=fh, timeout=600,
                                   headers={"Content-Type": "video/mp4"})
        if r.status_code != 503:
            return r
        try:
            wait = max(1, int(r.headers.get("Retry-After", "30")))
        except (TypeError, ValueError):
            wait = 30
        r.close()
        print(f"    proxy upload: server busy (503) — backing off {wait}s")
        time.sleep(wait)
    raise ConnectionError(f"proxy upload still 503 after {_PROXY_UPLOAD_RETRIES} tries")


def _process_video_proxy(client: "WorkerClient", photos: list[dict], workdir: str) -> list[dict]:
    """video-proxy (photosearch/video_proxy.py, D12 fallback) for claimed
    videos (one per claim). Per video: one rate-capped download of the
    original (``/full?purpose=worker``) -> unwrap a ZIP-wrapped file -> ffmpeg
    to H.264 High 8-bit yuv420p, long edge <= PROXY_LONG_EDGE, HDR tone-mapped
    -> ffprobe check (h264, yuv420p, duration within 1 s) -> streamed
    ``PUT /api/videos/{id}/proxy`` -> a result row.

    Outcomes, following the worker conventions:
      * transport trouble, a truncated download, an upload that keeps
        getting 503 -> OMITTED (no attempt spent, re-claimed after the TTL);
      * ffmpeg missing/failing on the COMPLETE file, an output that does not
        verify, a bad ZIP, a 4xx from the NAS -> a failure row (one of
        MAX_PROCESS_ATTEMPTS spent; three strikes retire the video, which
        then reads `blocked` on /batches and keeps its Download link).
    """
    from . import video_probe as VP
    from . import video_proxy as VPx

    out: list[dict] = []
    for photo in photos:
        pid = photo["id"]
        label = photo.get("filename") or str(pid)
        meta = photo.get("proxy_input")
        if not meta:
            out.append(_failure_row(pid, "claim carried no proxy_input (no probe on record)"))
            continue
        vdir = tempfile.mkdtemp(prefix=f"vproxy-{pid}-", dir=workdir)
        try:
            t0 = time.time()
            path = os.path.join(vdir, "video.bin")
            dl = _download_hashed(client, pid, path)
            if dl["status"] != 200:
                print(f"    {label}: HTTP {dl['status']} downloading")
                out.append(_failure_row(pid, f"HTTP {dl['status']} downloading the video"))
                continue
            t_dl = time.time() - t0
            with open(path, "rb") as fh:
                head = fh.read(4)
            if VP.is_zip_magic(head):
                # video-scan already unwrapped this one's probe; the file on
                # the NAS is still the ZIP (video_scan_store sets
                # proxy_needed = 1). Same safety rules as the scan.
                from . import video_scan as VS
                try:
                    path = VS.unwrap_zip(path, vdir)
                except VS.ZipRefused as e:
                    out.append(_failure_row(pid, f"zip: {e}"))
                    continue
                meta = VPx.local_meta(path)
            dst = os.path.join(vdir, "proxy.mp4")
            res = VPx.transcode(path, dst, meta)
            up = _upload_proxy(client, pid, dst, VPx.PROXY_VERSION,
                               res["width"], res["height"])
            if not up.ok:
                print(f"    {label}: proxy upload HTTP {up.status_code}")
                out.append(_failure_row(pid, f"proxy upload HTTP {up.status_code}: "
                                             f"{up.text[:200]}"))
                continue
            print(f"    {label}: {dl['bytes'] / 1e6:.1f} MB in {t_dl:.1f}s -> "
                  f"{res['width']}x{res['height']} {res['bytes'] / 1e6:.1f} MB "
                  f"in {res['seconds']:.1f}s")
            out.append({"photo_id": pid, "proxy_version": VPx.PROXY_VERSION,
                        "bytes": res["bytes"], "width": res["width"],
                        "height": res["height"], "seconds": res["seconds"]})
        except (_TRANSIENT + (TruncatedDownload,)) as e:
            print(f"    {label}: transport ({e}) — will be retried")
            continue
        except VPx.ProxyToolError as e:
            print(f"    {label}: {e}")
            out.append(_failure_row(pid, e))
        except Exception as e:  # noqa: BLE001 — a per-video bug must not kill the batch
            print(f"    {label}: {type(e).__name__}: {e}")
            out.append(_failure_row(pid, f"{type(e).__name__}: {e}"))
        finally:
            shutil.rmtree(vdir, ignore_errors=True)
    return out


def _process_video_scan(client: "WorkerClient", photos: list[dict], workdir: str,
                        tz_name: Optional[str] = None) -> list[dict]:
    """video-scan (docs/plans/video-support.md step 3) for claimed videos
    (one per claim). Per video: one rate-capped, hashed download -> unwrap a
    ZIP-wrapped file (and ffprobe the inner video) -> ``video_scan.scan_video``
    (one sequential decode, InsightFace on sampled frames) ->
    ``build_scan_result`` (tracks, identities, quality, CLIP mean) -> the
    keyframes / segment keyframes / rep frames / face crops / poster uploaded
    through ``/api/videos/{id}/assets`` -> a result row.

    Outcomes, following the worker conventions:
      * transport trouble, a truncated download -> OMITTED (retried free);
      * cv2 cannot open the COMPLETE file, a bad ZIP, an unreadable inner
        file -> a RESULT with ``scan_error``: stored, version set, never
        re-claimed (counted "N unreadable");
      * anything else (detection raising, an asset upload the NAS rejected,
        a 404) -> a failure row: one of MAX_PROCESS_ATTEMPTS spent.
    """
    from . import video_scan as VS
    from .video_scan_store import SCAN_VERSION

    out: list[dict] = []
    for photo in photos:
        pid = photo["id"]
        label = photo.get("filename") or str(pid)
        vdir = tempfile.mkdtemp(prefix=f"vscan-{pid}-", dir=workdir)
        scan = None
        try:
            t0 = time.time()
            path = os.path.join(vdir, "video.bin")
            dl = _download_hashed(client, pid, path)
            if dl["status"] != 200:
                print(f"    {label}: HTTP {dl['status']} downloading")
                out.append(_failure_row(pid, f"HTTP {dl['status']} downloading the video"))
                continue
            t_dl = time.time() - t0
            print(f"    {label}: {dl['bytes'] / 1e6:.1f} MB in {t_dl:.1f}s")
            base = {"photo_id": pid, "scan_version": SCAN_VERSION,
                    "file_hash": dl["sha256"], "file_size": dl["bytes"]}
            duration = photo.get("duration_s")
            probe = None
            if VS.is_zip_file(path):
                try:
                    path = VS.unwrap_zip(path, vdir)
                except VS.ZipRefused as e:
                    print(f"    {label}: ZIP refused — {e}")
                    out.append(dict(base, scan_error=f"zip: {e}"))
                    continue
                pr = VS.probe_local(path, tz_name=tz_name)
                if "verdict" in pr:
                    print(f"    {label}: ZIP inner file unreadable — {pr['verdict']}")
                    out.append(dict(base, scan_error=f"zip inner {pr['verdict']}"))
                    continue
                probe = pr["ok"]
                duration = probe.get("duration_s") or duration
                print(f"    {label}: unwrapped ZIP -> {probe.get('codec')} "
                      f"{probe.get('width')}x{probe.get('height')} {duration}s")
            try:
                scan = VS.scan_video(path, duration=duration)
            except VS.ScanOpenError as e:
                print(f"    {label}: {e}")
                out.append(dict(base, scan_error=f"unreadable: {e}", probe=probe))
                continue
            t1 = time.time()
            built = VS.build_scan_result(scan)
            t_build = time.time() - t1
            # A fresh staging generation: a re-scan never overwrites the
            # files the live faces point at until its submit commits.
            generation = VS.new_generation()
            for body in VS.assets_bodies(built["assets"], built["poster"],
                                         generation=generation):
                up = client._request("POST", f"{client.server_url}/api/videos/{pid}/assets",
                                     json=body, timeout=120)
                if not up.ok:
                    raise RuntimeError(f"asset upload HTTP {up.status_code}: {up.text[:200]}")
            res = dict(base, **built["result"])
            res["generation"] = generation
            if probe:
                res["probe"] = probe
            res["quality_json"]["timings"].update(
                download=round(t_dl, 3), build=round(t_build, 3),
                total=round(time.time() - t0, 3))
            n_id = len(res["identities"])
            print(f"    {label}: {scan.duration:.1f}s {scan.width}x{scan.height}, "
                  f"{len(scan.frames)} samples, {n_id} identit{'y' if n_id == 1 else 'ies'}, "
                  f"{len(built['assets'])} assets, scan {scan.timings.get('total', 0):.1f}s "
                  f"+ build {t_build:.1f}s")
            out.append(res)
        except (_TRANSIENT + (TruncatedDownload,)) as e:
            print(f"    {label}: transport ({e}) — will be retried")
            continue
        except Exception as e:  # noqa: BLE001 — a per-video bug must not kill the batch
            print(f"    {label}: {type(e).__name__}: {e}")
            out.append(_failure_row(pid, f"{type(e).__name__}: {e}"))
        finally:
            if scan is not None:
                scan.cleanup()
            shutil.rmtree(vdir, ignore_errors=True)
    return out


def _frame_params(inp: dict) -> dict:
    """Query for /api/videos/{id}/frames: the scan version, and the staged
    generation when the claim named one, so a keyframe is read from exactly
    the scan the claim described (never a re-scan landed since)."""
    params = {"v": inp["scan_version"]}
    if inp.get("scan_generation"):
        params["g"] = inp["scan_generation"]
    return params


class PassHalted(RuntimeError):
    """A CONFIGURATION failure that no retry of this pass can fix — the
    request does not fit the model's context (``describe.ContextOverflow``)
    or the role has no model (``RoleModelNotConfigured``). The worker
    submits whatever finished (``results``), spends no attempts on the rest
    (they are omitted, so the claim release re-queues them for free) and
    stops claiming this pass."""

    def __init__(self, message: str, results: list):
        super().__init__(message)
        self.results = results


class _GroundingDeferred(ConnectionError):
    """The grounding call came back with no answer (transport / unreadable
    request) — the video is omitted and re-claimed, no attempt spent."""


def _subjects_for_video(client: "WorkerClient", pid: int, inp: dict, model: str,
                        label: str, credit: str = "S1") -> dict:
    """Ground every segment keyframe of one scanned video and score it.

    Returns a ``VideoSubjectsResult`` dict, or a failure row when more than
    ``MAX_FAILED_SEGMENT_FRAC`` of the segments produced no usable answer.
    Raises transport errors / :class:`_GroundingDeferred` (omit the video)
    and ContextOverflow / RoleModelNotConfigured (stop the pass)."""
    import io

    from PIL import Image

    from . import video_subjects as VSub
    from .describe import UnusableAnswer
    from .subjects import ground_frame_subjects
    from .video_subjects_store import MAX_FAILED_SEGMENT_FRAC, SUBJECTS_VERSION

    segs = list(inp.get("segments") or [])
    W = float(inp.get("W") or 0) or 1.0
    H = float(inp.get("H") or 0) or 1.0
    groundings: list = []
    failed: list = []
    t0 = time.time()
    for i, s in enumerate(segs):
        r = client._request("GET", f"{client.server_url}/api/videos/{pid}/frames/{s['name']}",
                            params=_frame_params(inp), timeout=60)
        if r.status_code != 200:
            failed.append({"seg": i, "error": f"keyframe HTTP {r.status_code}"})
            groundings.append(None)
            continue
        data = r.content
        try:
            with Image.open(io.BytesIO(data)) as im:
                im.verify()
        except Exception as e:  # noqa: BLE001 — a corrupt keyframe is this segment's problem
            failed.append({"seg": i, "error": f"keyframe unreadable: {e}"})
            groundings.append(None)
            continue
        try:
            g = ground_frame_subjects(data, model=model, raise_unusable=True)
        except UnusableAnswer as e:
            failed.append({"seg": i, "error": str(e)[:200]})
            groundings.append(None)
            continue
        if g is None:
            raise _GroundingDeferred(f"segment {i}: no answer from the grounding model")
        groundings.append(g)
    if segs and len(failed) > MAX_FAILED_SEGMENT_FRAC * len(segs):
        return _failure_row(pid, f"{len(failed)}/{len(segs)} segment keyframes had no "
                                 f"usable grounding (first: {failed[0]['error']})")

    segments = [(float(s["start"]), float(s["end"])) for s in segs]
    kts = [float(s.get("t", (s["start"] + s["end"]) / 2.0)) for s in segs]
    layer = VSub.face_layer_from_manifest(segs, inp.get("tracks") or [], W, H,
                                          inp.get("sample_fps"))
    if layer is None and inp.get("tracks"):
        print(f"    {label}: scan has no per-segment face boxes — person subjects "
              f"stay unidentified (re-scan to link them)")
    an = VSub.score_subjects(segments, groundings, faces=layer, W=W, H=H,
                             keyframe_times=kts, params=VSub.SubjectParams(credit=credit))
    subjects = []
    for sj in an.subjects:
        d = sj.to_json()
        d["rep_frame"] = segs[sj.rep_seg].get("frame_ix") if sj.rep_seg < len(segs) else None
        subjects.append(d)
    analysis = an.to_json()
    analysis.update(groundings=groundings, keyframe_times=kts, failed_segments=failed,
                    subjects_version=SUBJECTS_VERSION, scan_version=inp["scan_version"],
                    face_layer=layer is not None, summary=an.summary_text(),
                    seconds=round(time.time() - t0, 2))
    print(f"    {label}: {len(segs)} segments in {time.time() - t0:.1f}s"
          f"{f' ({len(failed)} failed)' if failed else ''} — {an.summary_text() or 'no subject'}")
    return {"photo_id": pid, "scan_version": inp["scan_version"],
            "scan_generation": inp.get("scan_generation"),
            "subjects_version": SUBJECTS_VERSION, "subjects": subjects,
            "analysis": analysis}


def _process_people_bind(client: "WorkerClient", photos: list[dict], model: str,
                         workdir: str) -> list[dict]:
    """people-bind (docs/plans/description-names.md): bind phrases of the RAW
    description to anonymous numbered face boxes. Label-free: the claim carries
    no names. Rule tier first (no model, no download); only an undecided photo
    downloads its image and goes to the VLM tier.

    Outcomes, following the worker conventions:
      * a result (including ``slots == []``) -> a row;
      * transport trouble, a call with no answer, a failed download -> OMITTED
        (re-claimed for free);
      * a truncated / unparseable / invalid-phrase answer -> a failure row
        (one attempt + ``index_errors``, nothing written);
      * ContextOverflow / RoleModelNotConfigured -> :class:`PassHalted`.
    """
    from . import people_bind as PB
    from .describe import ContextOverflow, RoleModelNotConfigured, UnusableAnswer
    out: list[dict] = []
    for photo in photos:
        pid = photo["id"]
        label = photo.get("filename") or str(pid)
        inp = photo.get("people_bind_input")
        if not inp:
            print(f"    {label}: no people-bind input in the claim (no description) — skipped")
            continue
        t0 = time.time()

        def fetch(photo=photo):
            dest = os.path.join(workdir, f"{photo['id']}_{photo['filename']}")
            status = _retry(lambda: client.download_photo(photo["id"], dest),
                            label=f"download {photo['filename']}")
            return dest if status == 200 else None

        trace: list = []
        try:
            slots, method = PB.bind_photo(photo, fetch, model, trace=trace)
        except (ContextOverflow, RoleModelNotConfigured) as e:
            raise PassHalted(f"{type(e).__name__}: {e}", out) from e
        except UnusableAnswer as e:
            print(f"    {label}: unusable answer: {e}")
            out.append(_failure_row(pid, e))
            continue
        except _TRANSIENT as e:
            print(f"    {label}: transport ({e}) — will be retried")
            continue
        except Exception as e:  # noqa: BLE001 — a per-photo bug must not kill the batch
            print(f"    {label}: {type(e).__name__}: {e}")
            out.append(_failure_row(pid, f"{type(e).__name__}: {e}"))
            continue
        if slots is None:
            print(f"    {label}: no answer — will be retried")
            continue
        names = "; ".join(f"{s['spans'][0]['text']!r} -> {[f['face_id'] for f in s['faces']]}"
                          for s in slots)
        checks = [t["overlap"] for t in trace if "overlap" in t]
        dropped = [c["phrase"] for c in checks if not c["kept"]]
        mode = "body" if inp.get("bodies") is not None else "face"
        print(f"    {label} ({time.time() - t0:.1f}s, {method}, {mode} mode): "
              f"{names or 'nothing bindable'}"
              + (f" [overlap checks {len(checks)}, dropped {dropped}]" if checks else ""))
        out.append({"photo_id": pid, "description_sha": inp["description_sha"],
                    "slots": slots, "method": method})
    return out


def _process_video_subjects(client: "WorkerClient", photos: list[dict], model: str,
                            credit: Optional[str] = None) -> list[dict]:
    """video-subjects (docs/plans/video-support.md step 3b) for claimed videos:
    one VLM grounding call per segment keyframe (``subjects.ground_frame_subjects``,
    role ``subject``), scored with :func:`video_subjects.score_subjects` against
    the scan's face tracks.

    Outcomes, following the worker conventions:
      * transport trouble, a grounding call with no answer -> OMITTED;
      * an unusable answer (retried once inside) or unreadable keyframe ->
        that segment counts "no subject", if at most 20% of segments failed;
        more than that -> a failure row (one attempt spent);
      * ContextOverflow / RoleModelNotConfigured -> :class:`PassHalted`
        (configuration: no attempts spent, the pass stops);
      * anything else -> a failure row.
    """
    from .describe import ContextOverflow, RoleModelNotConfigured
    credit = credit or os.environ.get("PHOTOSEARCH_VIDEO_SUBJECTS_CREDIT") or "S1"
    out: list[dict] = []
    for photo in photos:
        pid = photo["id"]
        label = photo.get("filename") or str(pid)
        inp = photo.get("subjects_input")
        if not inp:
            # an older server, or the scan was replaced since the claim
            print(f"    {label}: no subjects input in the claim (no current scan) — skipped")
            continue
        try:
            out.append(_subjects_for_video(client, pid, inp, model, label, credit))
        except (ContextOverflow, RoleModelNotConfigured) as e:
            raise PassHalted(f"{type(e).__name__}: {e}", out) from e
        except (_TRANSIENT + (_GroundingDeferred,)) as e:
            print(f"    {label}: transport ({e}) — will be retried")
            continue
        except Exception as e:  # noqa: BLE001 — a per-video bug must not kill the batch
            print(f"    {label}: {type(e).__name__}: {e}")
            out.append(_failure_row(pid, f"{type(e).__name__}: {e}"))
    return out


def _describe_one_video(client: "WorkerClient", pid: int, inp: dict, model: str,
                        label: str) -> dict:
    """Fetch one video's K keyframes and describe it in one call.

    Returns a ``VideoDescribeResult`` dict or a failure row. Raises transport
    errors (incl. ``describe.VideoTransportError``: omit the video),
    ContextOverflow / RoleModelNotConfigured (stop the pass)."""
    import io

    from PIL import Image

    from .describe import UnusableAnswer, describe_video

    kfs = list(inp.get("keyframes") or [])
    if not kfs:
        return _failure_row(pid, "the scan uploaded no keyframes to describe")
    frames, times = [], []
    for k in kfs:
        r = client._request("GET", f"{client.server_url}/api/videos/{pid}/frames/{k['name']}",
                            params=_frame_params(inp), timeout=60)
        if r.status_code != 200:
            return _failure_row(pid, f"keyframe {k['name']}: HTTP {r.status_code}")
        try:
            with Image.open(io.BytesIO(r.content)) as im:
                im.verify()
        except Exception as e:  # noqa: BLE001 — a corrupt keyframe is this video's problem
            return _failure_row(pid, f"keyframe {k['name']} unreadable: {e}")
        frames.append(r.content)
        times.append(float(k.get("t") or 0.0))
    t0 = time.time()
    try:
        text = describe_video(frames, times, float(inp.get("duration") or times[-1] or 0.0),
                              model=model, raise_unusable=True,
                              subject_summary=inp.get("subject_summary"))
    except UnusableAnswer as e:
        # Cut off (TruncatedOutput, even at double the budget) / looping /
        # mid-sentence after the retry: one attempt spent, nothing written.
        print(f"    {label}: unusable after {time.time() - t0:.1f}s: {e}")
        return _failure_row(pid, e)
    if not text:
        # With raise_unusable, describe_video raises for transport
        # (VideoTransportError, a ConnectionError -> deferred by the caller)
        # and for a bad answer. A bare None is left only for "no backend at
        # all"; deferring it would re-claim the video forever, so it spends
        # an attempt like any other per-video failure.
        print(f"    {label}: no description returned")
        return _failure_row(pid, "video-describe: no description returned")
    print(f"    {label}: {len(frames)} keyframes in {time.time() - t0:.1f}s — "
          f"{text[:80].replace(chr(10), ' ')}...")
    return {"photo_id": pid, "description": text, "scan_version": inp["scan_version"],
            "scan_generation": inp.get("scan_generation")}


def _process_video_describe(client: "WorkerClient", photos: list[dict],
                            model: str) -> list[dict]:
    """video-describe (docs/plans/video-support.md step 5): one multi-image
    ``describe.describe_video`` call (role ``video``) per claimed video, over
    the K keyframes video-scan uploaded, with the video-subjects timeline
    (person names resolved server-side at claim time) when it exists.

    Outcomes, following the worker conventions:
      * an unusable answer (cut off even at double the budget, looping,
        mid-sentence, empty or not a description — after the retry), no
        description at all, or a missing / corrupt keyframe -> a failure row
        (one attempt spent, nothing written);
      * transport trouble (VideoTransportError, network errors) -> OMITTED
        (re-claimed, no attempt);
      * ContextOverflow / RoleModelNotConfigured -> :class:`PassHalted`
        (configuration: no attempts spent, the pass stops);
      * anything else -> a failure row.
    """
    from .describe import ContextOverflow, RoleModelNotConfigured
    out: list[dict] = []
    for photo in photos:
        pid = photo["id"]
        label = photo.get("filename") or str(pid)
        inp = photo.get("describe_input")
        if not inp:
            print(f"    {label}: no describe input in the claim (no clean current scan) — skipped")
            continue
        try:
            out.append(_describe_one_video(client, pid, inp, model, label))
        except (ContextOverflow, RoleModelNotConfigured) as e:
            raise PassHalted(f"{type(e).__name__}: {e}", out) from e
        except (_TRANSIENT + (_GroundingDeferred,)) as e:
            print(f"    {label}: transport ({e}) — will be retried")
            continue
        except Exception as e:  # noqa: BLE001 — a per-video bug must not kill the batch
            print(f"    {label}: {type(e).__name__}: {e}")
            out.append(_failure_row(pid, f"{type(e).__name__}: {e}"))
    return out


def run_worker(
    server: str,
    passes: list[str],
    collection_id: Optional[int] = None,
    directory: Optional[str] = None,
    filters: Optional[dict] = None,
    batch_size: int = 16,
    model_batch_size: int = 8,
    ttl_minutes: int = 30,
    one_shot: bool = False,
    stay_alive: bool = False,
    sequential: bool = True,
    force: bool = False,
    describe_model: str = "llama3.2-vision",
    tags_model: str = "llava",
    verify_model: str = "llava",
    category_content_model: str = "llama3.2:3b",
    category_visual_model: str = "llava",
    keywords_model: str = "llama3.2:3b",
    aesthetics_model: str = "qwen2.5-vl",
    subjects_model: str = "qwen2.5-vl",
    video_describe_model: str = "qwen2.5-vl",
    bind_model: str = "qwen2.5-vl",
):
    """Main worker loop. Connects to server and processes photos until queue is empty.

    Args:
        server: NAS server URL (e.g. http://nas.local:8000)
        passes: List of pass types to process (clip, faces, quality, describe, verify, ...)
        collection_id: Optional collection to scope work to
        directory: Optional directory path on the NAS to scope work to
        filters: Optional structured filter set (date_from/date_to, people,
            location, min_quality, min_aesthetic, camera, category, visual_tag,
            keyword, style_tag) resolved server-side to a photo-id scope
        batch_size: Number of photos to claim per batch
        model_batch_size: Batch size for model inference
        ttl_minutes: Claim TTL in minutes
        one_shot: If True, process one batch per pass and exit
        stay_alive: If True, keep polling forever even when every queue is
            empty (the old behaviour). By default a pass is RETIRED the first
            time its queue comes back empty, and the worker exits once every
            pass has been retired — so a fleet started for a specific backlog
            shuts itself down instead of idling. Idle polling is not free: each
            claim opens BEGIN IMMEDIATE on the NAS's SQLite file and takes the
            single write lock, which has previously starved face assignments,
            collection writes and an entire overnight ingest.
        sequential: If True (the default), drain one pass completely before
            starting the next, in the order given. False is round-robin, one
            batch per pass per cycle. Sequential avoids thrashing model weights in and
            out of memory between passes (-p clip,quality otherwise alternates
            ViT-B/16 and ViT-L/14 every batch).
        force: If True, clear existing data and re-process from scratch
        describe_model: Ollama model for descriptions (default: llama3.2-vision)
        tags_model: Ollama model for the (removed) tags pass
        verify_model: Ollama model for verification (default: llava)
        category_content_model: Ollama model for category-content text pass (default: llama3.2:3b)
        category_visual_model: Ollama model for category-visual vision pass (default: llava)
        keywords_model: Ollama model for keywords text pass (default: llama3.2:3b)
        aesthetics_model: Vision model for the aesthetics scoring pass (default: qwen2.5-vl)
        subjects_model: Vision model for video-subjects grounding (default:
            qwen2.5-vl; on LM Studio the `subject` role env var decides)
        video_describe_model: Multi-image vision model for video-describe on
            the Ollama route (default: qwen2.5-vl). On LM Studio the strict
            `video` role (PHOTOSEARCH_LLM_VIDEO_MODEL) decides — no fallback.
    """
    if "video-describe" in passes:
        from .describe import RoleModelNotConfigured, require_role_model
        try:
            require_role_model("video", video_describe_model)
        except RoleModelNotConfigured as e:
            # Fail fast and loudly, before a single claim: never describe a
            # video with some other role's model (D8).
            print(f"Error: video-describe: {e} — dropping the pass.", file=sys.stderr)
            passes = [p for p in passes if p != "video-describe"]
            if not passes:
                return
    if "video-proxy" in passes:
        from .video_probe import find_ffprobe
        from .video_proxy import find_ffmpeg
        if not (find_ffmpeg() and find_ffprobe()):
            # A missing tool must not spend three attempts on every video.
            print("Error: video-proxy needs ffmpeg + ffprobe (PATH, ~/.local/bin, or "
                  "PHOTOSEARCH_FFMPEG / PHOTOSEARCH_FFPROBE) — dropping the pass.",
                  file=sys.stderr)
            passes = [p for p in passes if p != "video-proxy"]
            if not passes:
                return
    if "video-scan" in passes:
        from .video_probe import find_ffprobe
        from .video_proxy import find_ffmpeg
        if not (find_ffmpeg() and find_ffprobe()):
            # video_decode reads field_order with ffprobe and decodes
            # interlaced / cv2-black videos with ffmpeg; without them an
            # AVCHD .m2ts would be scanned on black (or stale) frames.
            print("Error: video-scan needs ffmpeg + ffprobe (PATH, ~/.local/bin, or "
                  "PHOTOSEARCH_FFMPEG / PHOTOSEARCH_FFPROBE) — dropping the pass.",
                  file=sys.stderr)
            passes = [p for p in passes if p != "video-scan"]
            if not passes:
                return
    if "video-probe" in passes:
        from .video_probe import find_ffprobe
        if not find_ffprobe():
            # Never let a missing tool turn into stored verdicts: drop the
            # pass instead of claiming videos it cannot probe.
            print("Error: video-probe needs ffprobe (PATH, ~/.local/bin, or "
                  "PHOTOSEARCH_FFPROBE) — dropping the pass.", file=sys.stderr)
            passes = [p for p in passes if p != "video-probe"]
            if not passes:
                return

    print(f"Connecting to {server}...")
    client = WorkerClient(server)
    print(f"Connected as {client.worker_id}")

    scope_label = (f"collection {collection_id}" if collection_id
                   else f"directory {directory}" if directory
                   else f"filters {filters}" if filters
                   else "all photos")

    # The server 400s clear-pass with catchup; refuse before touching it.
    if force and filters and filters.get("catchup"):
        raise SystemExit("--force cannot be combined with the catch-up scope")

    # Force mode: clear existing data for the requested passes
    if force:
        if collection_id is None and directory is None and not filters:
            print("Error: --force requires --collection, --directory, or a filter (safety measure).",
                  file=sys.stderr)
            return
        for pass_type in passes:
            print(f"Clearing {pass_type} data for {scope_label}...")
            resp = client.clear_pass(pass_type, collection_id=collection_id,
                                     directory=directory, filters=filters)
            print(f"  Cleared {resp['cleared']} entries across {resp['photo_count']} photos.")

    # Catch-up fleet: the initial status call is the scope handshake. An old
    # server would ignore the `catchup` key and resolve the request to the
    # WHOLE library, so it must succeed AND echo the scope before any claim.
    # A 404 "No unfinished batches" here means there is nothing to do.
    if filters and filters.get("catchup"):
        try:
            # One pass is enough: the scope echo does not depend on passes,
            # and every counted pass is a scan on the NAS.
            status = _retry(lambda: client.get_status(
                collection_id=collection_id, directory=directory,
                passes=passes[:1], filters=filters,
            ), label="status")
        except CatchupComplete:
            print(f"\n{CATCHUP_DONE_DETAIL} — nothing to do.")
            return
        except Exception as e:
            print(f"Error: catch-up status call failed: {e}", file=sys.stderr)
            raise SystemExit(CATCHUP_UNCONFIRMED)
        if status.get("scope") != "catchup":
            raise SystemExit(CATCHUP_UNCONFIRMED)

    # Show initial status — informational only, non-fatal. Under concurrent
    # worker startup the status endpoint can be slow (counts scan the library),
    # so we don't want a timeout here to prevent the worker from proceeding.
    try:
        if not (filters and filters.get("catchup")):
            status = client.get_status(
                collection_id=collection_id, directory=directory, passes=passes,
                filters=filters,
            )
        print(f"\nQueue depth:")
        for pass_type, count in status["queue_depth"].items():
            if pass_type in passes:
                marker = " <--" if count > 0 else ""
                print(f"  {pass_type}: {count} photos{marker}")

        if status["active_claims"]:
            print(f"\nActive claims: {len(status['active_claims'])}")
            for claim in status["active_claims"]:
                print(f"  {claim['worker_id']}: {claim['pass_type']} ({claim['photo_count']} photos)")
    except Exception as e:
        print(f"\n(Could not fetch initial queue status: {e} — proceeding to claim loop)")

    temp_base = tempfile.mkdtemp(prefix="photosearch-worker-")
    print(f"\nTemp directory: {temp_base}")

    total_processed = 0
    # Track which pass's torch model is currently resident so we can drop it
    # before loading a different pass's model (prevents both ViT-B/16 and
    # ViT-L/14 being held simultaneously when running -p clip,quality).
    loaded_pass: Optional[str] = None
    # Passes still worth claiming. A pass is removed from here once its queue
    # reports empty (unless --stay-alive); when the list empties, we're done.
    active: list[str] = list(passes)
    seq_idx = 0
    # LLM passes -> the (nominal model, role) pairs they call, so a retiring
    # pass can unload exactly its own LM Studio models (_release_llm_models).
    pass_models = {
        "describe":         [(describe_model, "describe")],
        "verify":           [(verify_model, "verify"), (describe_model, "describe")],
        "category-content": [(category_content_model, "text")],
        "keywords":         [(keywords_model, "text")],
        "category-visual":  [(category_visual_model, "visual")],
        "aesthetics":       [(aesthetics_model, "aesthetics")],
        "video-subjects":   [(subjects_model, "subject")],
        "video-describe":   [(video_describe_model, "video")],
        "people-bind":      [(bind_model, "bind")],
    }
    status_scope = {"collection_id": collection_id, "directory": directory,
                    "filters": filters}
    mode = ("sequential" if sequential else "round-robin") + \
           (", stay-alive" if stay_alive else ", exit when drained")
    print(f"\nPass order: {' -> '.join(active)}  ({mode})")

    try:
        while True:
            if not active:
                print(f"\nEvery pass drained. Processed {total_processed} photos total.")
                break

            any_work = False
            drained: list[str] = []

            if sequential:
                seq_idx %= len(active)
                cycle = [active[seq_idx]]
            else:
                cycle = list(active)

            for pass_type in cycle:
                if loaded_pass is not None and loaded_pass != pass_type:
                    _unload_pass_models(loaded_pass)
                    loaded_pass = None
                # Claim a batch (with retry for sleep/wake)
                print(f"\n{'='*60}")
                claim_limit = PASS_CLAIM_LIMITS.get(pass_type, batch_size)
                print(f"Claiming {pass_type} batch (limit={claim_limit})...")
                try:
                    batch = _retry(
                        lambda pt=pass_type: client.claim_batch(
                            pass_type=pt, limit=claim_limit,
                            collection_id=collection_id, directory=directory,
                            filters=filters, ttl_minutes=ttl_minutes,
                        ),
                        label=f"claim {pass_type}",
                    )
                except _TRANSIENT as e:
                    print(f"  ✗ Cannot reach server after retries: {e}")
                    print(f"  Skipping {pass_type}, will retry next loop.")
                    continue

                if not batch.get("batch_id") or not batch.get("photos"):
                    if batch.get("contended"):
                        # The server found work but lost the claim race to
                        # another worker every retry. Emphatically NOT an empty
                        # queue — retiring here would shrink a busy fleet
                        # precisely when it is busiest.
                        print(f"  {pass_type}: lost the claim race, retrying.")
                        continue
                    # A genuinely EMPTY QUEUE — and only this — retires a pass.
                    # Transport failures take the _TRANSIENT path above and
                    # `continue` without touching `drained`, so a lock, a
                    # timeout or a 503 mid-deploy can never silently kill the
                    # fleet.
                    print(f"  No unprocessed {pass_type} photos in queue.")
                    drained.append(pass_type)
                    continue

                any_work = True
                photos = batch["photos"]
                batch_id = batch["batch_id"]
                remaining = batch.get("remaining", "?")
                print(f"  Claimed {len(photos)} photos (batch {batch_id[:8]}...), {remaining} remaining")

                # Start heartbeat to keep claim alive during long processing
                heartbeat = _ClaimHeartbeat(client, batch_id, ttl_minutes)
                heartbeat.start()

                # Download (with retry per photo — handled inside _download_batch)
                # Text-only passes work off `description` from the claim response
                # and skip the download entirely.
                batch_temp = os.path.join(temp_base, batch_id[:8])
                os.makedirs(batch_temp, exist_ok=True)

                TEXT_ONLY_PASSES = {"category-content", "keywords"}
                # The video passes read the file themselves (Range / one
                # rate-capped hashed download).
                needs_images = pass_type not in TEXT_ONLY_PASSES | SELF_READ_PASSES

                if needs_images:
                    print(f"\n  Downloading {len(photos)} photos...")
                    t0 = time.time()
                    downloaded = _download_batch(client, photos, batch_temp)
                    dl_elapsed = time.time() - t0
                    print(f"  Downloaded {len(downloaded)}/{len(photos)} in {dl_elapsed:.1f}s")
                    if not downloaded:
                        print(f"  No photos downloaded, skipping batch.")
                        heartbeat.stop()
                        continue
                else:
                    downloaded = None  # not used by text-only passes

                # Process (local — no network needed except verify)
                print(f"\n  Processing {pass_type}...")
                t0 = time.time()

                if pass_type == "clip":
                    results = _process_clip(downloaded, batch_size=model_batch_size)
                    kwargs = _submit_kwargs("clip_results", results)
                elif pass_type == "quality":
                    results = _process_quality(downloaded, batch_size=model_batch_size)
                    kwargs = _submit_kwargs("quality_results", results)
                elif pass_type == "faces":
                    results = _process_faces(downloaded)
                    kwargs = _submit_kwargs("face_results", results)
                elif pass_type == "bodies":
                    results = _process_bodies(downloaded)
                    kwargs = _submit_kwargs("bodies_results", results)
                elif pass_type == "describe":
                    results = _process_describe(downloaded, model=describe_model)
                    kwargs = {**_submit_kwargs("describe_results", results),
                              **_provenance_kwargs(pass_type, describe_model, results)}
                elif pass_type == "verify":
                    results = _process_verify(
                        downloaded, client=client,
                        verify_model=verify_model, regen_model=describe_model,
                    )
                    # regen_model == describe_model produces any regenerated
                    # text, so the artifact's provenance is the DESCRIBE role.
                    kwargs = {**_submit_kwargs("verify_results", results),
                              **_provenance_kwargs(pass_type, describe_model,
                                                   results, role="describe")}
                elif pass_type == "category-content":
                    results = _process_category_content(photos, model=category_content_model)
                    _provenance_kwargs(pass_type, category_content_model, results)
                    kwargs = _submit_kwargs("category_content_results", results)
                elif pass_type == "category-visual":
                    results = _process_category_visual(downloaded, model=category_visual_model)
                    _provenance_kwargs(pass_type, category_visual_model, results)
                    kwargs = _submit_kwargs("category_visual_results", results)
                elif pass_type == "keywords":
                    results = _process_keywords(photos, model=keywords_model)
                    _provenance_kwargs(pass_type, keywords_model, results)
                    kwargs = _submit_kwargs("keywords_results", results)
                elif pass_type == "video-probe":
                    try:
                        results = _process_video_probe(client, photos)
                    except PassHalted as e:
                        # The tool crashed (e.g. a segfault resolving a
                        # hostname), not the videos: submit what finished
                        # (the rest is omitted -> released, no attempt) and
                        # stop claiming this pass.
                        results = e.results
                        print(f"  ✗ stopping {pass_type}: {e} — fix the ffmpeg/ffprobe "
                              f"install and relaunch")
                        if pass_type in active:
                            active.remove(pass_type)
                    kwargs = _submit_kwargs("video_probe_results", results)
                elif pass_type == "video-proxy":
                    results = _process_video_proxy(client, photos, batch_temp)
                    kwargs = _submit_kwargs("video_proxy_results", results)
                elif pass_type == "video-scan":
                    results = _process_video_scan(client, photos, batch_temp)
                    kwargs = _submit_kwargs("video_scan_results", results)
                elif pass_type == "video-subjects":
                    try:
                        results = _process_video_subjects(client, photos, model=subjects_model)
                    except PassHalted as e:
                        # Configuration, not the videos: submit what finished
                        # (the rest is omitted -> released, no attempt) and
                        # stop claiming this pass.
                        results = e.results
                        print(f"  ✗ stopping {pass_type}: {e} — fix the model "
                              f"configuration (context length / role model) and relaunch")
                        if pass_type in active:
                            active.remove(pass_type)
                    _provenance_kwargs(pass_type, subjects_model, results)
                    kwargs = _submit_kwargs("video_subjects_results", results)
                elif pass_type == "video-describe":
                    try:
                        results = _process_video_describe(client, photos,
                                                          model=video_describe_model)
                    except PassHalted as e:
                        results = e.results
                        print(f"  ✗ stopping {pass_type}: {e} — fix the model "
                              f"configuration (context length / role model) and relaunch")
                        if pass_type in active:
                            active.remove(pass_type)
                    _provenance_kwargs(pass_type, video_describe_model, results)
                    kwargs = _submit_kwargs("video_describe_results", results)
                elif pass_type == "people-bind":
                    try:
                        results = _process_people_bind(client, photos, bind_model,
                                                       batch_temp)
                    except PassHalted as e:
                        results = e.results
                        print(f"  ✗ stopping {pass_type}: {e} — fix the model "
                              f"configuration (context length / role model) and relaunch")
                        if pass_type in active:
                            active.remove(pass_type)
                    # The rule tier ran no model: only VLM rows carry provenance
                    # (the server logs a generation for those alone).
                    for r in results:
                        if r.get("method") == "rule":
                            r["model"], r["model_version"] = "rule", None
                    _provenance_kwargs(pass_type, bind_model,
                                       [r for r in results if r.get("method") == "vlm"])
                    kwargs = _submit_kwargs("people_bind_results", results)
                elif pass_type == "aesthetics":
                    results = _process_aesthetics(downloaded, model=aesthetics_model)
                    _provenance_kwargs(pass_type, aesthetics_model, results)
                    kwargs = {"aesthetics_results": results}
                else:
                    print(f"  Pass type '{pass_type}' not yet implemented in worker.")
                    heartbeat.stop()
                    continue

                loaded_pass = pass_type

                proc_elapsed = time.time() - t0
                print(f"  Processed {len(results)} results in {proc_elapsed:.1f}s")

                # Stop heartbeat before submit (no longer needed)
                heartbeat.stop()
                if heartbeat.claim_lapsed:
                    # submit-results accepts late results, so submit anyway;
                    # but the photos were claimable by others meanwhile.
                    print(f"  ⚠ Claim {batch_id[:8]}... lapsed during processing — "
                          f"submitting anyway; another worker may have redone these photos")

                # Submit (with retry — this is where sleep/wake crashes hit)
                print(f"  Submitting results...")
                try:
                    resp = _retry(
                        lambda: client.submit_results(batch_id, pass_type, **kwargs),
                        label="submit results",
                    )
                except _TRANSIENT as e:
                    print(f"  ✗ Failed to submit after retries: {e}")
                    print(f"  Results lost for this batch — photos will be reclaimed after TTL.")
                    shutil.rmtree(batch_temp, ignore_errors=True)
                    continue

                n_written = resp.get("written", 0)
                n_processed = resp.get("processed", n_written)
                if pass_type == "faces":
                    print(f"  Server processed {n_processed} photos ({n_written} faces found).")
                elif pass_type in ("describe", "category-content", "category-visual", "keywords",
                                   "aesthetics", "video-probe", "video-proxy", "video-scan",
                                   "video-subjects", "video-describe", "people-bind"):
                    print(f"  Server processed {n_processed} photos ({n_written} with {pass_type}).")
                elif pass_type == "bodies":
                    print(f"  Server processed {n_processed} photos ({n_written} person boxes).")
                else:
                    print(f"  Server wrote {n_written} results.")
                # The server defers a result blocked by a transient DB LOCK (a
                # sweep holding the write lock) instead of spending one of the
                # photo's MAX_PROCESS_ATTEMPTS on its own contention. Any other
                # failure still counts the attempt, so the cap bounds it.
                n_deferred = resp.get("deferred", 0)
                if n_deferred:
                    ids = resp.get("deferred_photo_ids") or []
                    shown = ", ".join(str(i) for i in ids[:8])
                    more = f", +{len(ids) - 8} more" if len(ids) > 8 else ""
                    # Careful with the wording: on a failed batch commit only
                    # the FINAL flush is known not to have landed — earlier
                    # rows may be on disk, in which case the claim predicate
                    # simply won't offer them again.
                    print(f"  ⚠ Server deferred {n_deferred} result(s) it could not "
                          f"commit ({shown}{more}) — no attempt was spent; any "
                          f"that did not land will be reclaimed.")
                total_processed += n_processed

                # Cleanup temp files
                shutil.rmtree(batch_temp, ignore_errors=True)

                # Drop allocator caches (MPS especially) and force a GC so
                # intermediate tensors/PIL buffers don't drift upward.
                del downloaded, results
                _flush_caches()

            # Retire drained passes, or (stay-alive + sequential) move along so
            # the head pass isn't polled forever while later ones have work.
            for pt in drained:
                if not stay_alive:
                    if pt in active:
                        active.remove(pt)
                        left = ", ".join(active) if active else "none"
                        print(f"  → retiring '{pt}' (queue empty). Remaining: {left}")
                        # Sequential: only the pass up next keeps its model
                        # resident — one model at a time. Round-robin: every
                        # remaining pass is still in rotation.
                        if sequential and active:
                            keep = [active[seq_idx % len(active)]]
                        else:
                            keep = list(active)
                        _release_llm_models(client, pt, keep, pass_models,
                                            status_scope)
                elif sequential:
                    seq_idx += 1
            if not active:
                continue    # top of the loop reports completion and breaks

            if not any_work:
                if one_shot:
                    print(f"\nAll queues empty. Processed {total_processed} photos total.")
                    break
                # Queues are empty — drop any resident model so we're not
                # sitting on ~1 GB of weights while idle. Reload cost
                # (~2–5s) is trivial compared to the idle duration.
                if loaded_pass is not None:
                    _unload_pass_models(loaded_pass)
                    loaded_pass = None
                    _flush_caches()
                print(f"\nAll queues empty. Waiting 10s before retrying...")
                time.sleep(10)
            elif one_shot:
                print(f"\nOne-shot mode: processed {total_processed} photos total.")
                break

    except CatchupComplete:
        # Only a catch-up claim can raise this: every unfinished batch is done.
        print(f"\n{CATCHUP_DONE_DETAIL} — catch-up complete. "
              f"Processed {total_processed} photos total.")
    except KeyboardInterrupt:
        print(f"\n\nInterrupted. Processed {total_processed} photos total.")
    finally:
        if loaded_pass is not None:
            _unload_pass_models(loaded_pass)
        _flush_caches()
        shutil.rmtree(temp_base, ignore_errors=True)
        print(f"Cleaned up temp directory.")
