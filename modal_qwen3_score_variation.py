from __future__ import annotations

import html
import json
import subprocess
import sys
import time
from pathlib import Path

import modal


APP_NAME = "qwen3-score-variation"
RESULT_ROOT = Path("/results/qwen3_30b_a3b/gsm8k_1256x1028")
CANARY_ROOT = Path("/results/qwen3_30b_a3b/canary")
PROJECT_ROOT = "/root/project"
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

app = modal.App(APP_NAME)

base_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-devel-ubuntu22.04",
        add_python="3.12",
    )
    .uv_sync(".")
    .uv_pip_install("fastapi>=0.115", "pytest>=8.0")
    .env({"PYTHONPATH": PROJECT_ROOT})
)

project_ignores = [
    ".git",
    ".venv",
    "__pycache__",
    "*.pyc",
    "*.pt",
    "*.pth",
    "*.safetensors",
    "results",
]
image = base_image.add_local_dir(
    ".", remote_path=PROJECT_ROOT, ignore=project_ignores
)
response_audit_image = base_image.uv_pip_install(
    "lm-eval[hf]==0.4.13",
    "transformers==4.57.6",
).env({"HF_HUB_OFFLINE": "1"}).add_local_dir(
    ".", remote_path=PROJECT_ROOT, ignore=project_ignores
)

hf_cache = modal.Volume.from_name("qwen3-score-hf-cache", create_if_missing=True)
results_volume = modal.Volume.from_name(
    "qwen3-score-results", create_if_missing=True
)
huggingface_secret = modal.Secret.from_name("huggingface")

volumes = {
    "/root/.cache/huggingface": hf_cache,
    "/results": results_volume,
}


def _commit() -> None:
    results_volume.commit()


def _ensure_project_path() -> None:
    if PROJECT_ROOT not in sys.path:
        sys.path.insert(0, PROJECT_ROOT)


@app.function(image=image, timeout=10 * 60)
def unit_tests() -> None:
    _ensure_project_path()
    subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "tests/test_qwen3_score_variation.py"],
        cwd=PROJECT_ROOT,
        check=True,
    )


@app.function(
    image=image,
    gpu="H100",
    timeout=24 * 60 * 60,
    volumes=volumes,
    secrets=[huggingface_secret],
)
def collect_gpu(
    canary: bool = False,
    force: bool = False,
) -> dict:
    _ensure_project_path()
    from src.qwen3_score_variation.experiment import collect_scores

    root = CANARY_ROOT if canary else RESULT_ROOT
    try:
        return collect_scores(
            root,
            sample_count=2 if canary else 1256,
            sequence_length=128 if canary else 1028,
            batch_size=1,
            force=force,
            checkpoint=_commit,
        )
    finally:
        results_volume.commit()


@app.function(
    image=image,
    gpu="H100",
    timeout=24 * 60 * 60,
    volumes=volumes,
    secrets=[huggingface_secret],
    max_containers=3,
)
def evaluate_gpu(
    strategy: str,
    ratio: float | None,
    canary: bool = False,
    force: bool = False,
) -> dict:
    _ensure_project_path()
    from src.qwen3_score_variation.experiment import evaluate_configuration

    root = CANARY_ROOT if canary else RESULT_ROOT
    try:
        return evaluate_configuration(
            root,
            strategy,
            ratio,
            limit=2 if canary else None,
            force=force,
            checkpoint=_commit,
        )
    finally:
        results_volume.commit()


@app.function(
    image=response_audit_image,
    gpu="H100",
    timeout=75 * 60,
    retries=0,
    volumes=volumes,
    secrets=[huggingface_secret],
    max_containers=1,
)
def response_audit_gpu(sample_count: int = 64) -> dict:
    """Log answers for the saved REAP and replaceability 50% masks."""
    _ensure_project_path()
    from src.qwen3_score_variation.response_audit import run_response_audit

    try:
        return run_response_audit(
            RESULT_ROOT,
            Path(f"/results/qwen3_30b_a3b/response_audit_{sample_count}"),
            sample_count=sample_count,
            checkpoint=_commit,
        )
    finally:
        results_volume.commit()


@app.function(
    image=response_audit_image,
    gpu="H100",
    timeout=12 * 60,
    retries=0,
    volumes=volumes,
    max_containers=1,
)
def response_audit_canary_gpu() -> dict:
    """Four logged questions per method with a short billing bound."""
    _ensure_project_path()
    from src.qwen3_score_variation.response_audit import run_response_audit

    try:
        return run_response_audit(
            RESULT_ROOT,
            Path("/results/qwen3_30b_a3b/response_audit_4"),
            sample_count=4,
            checkpoint=_commit,
        )
    finally:
        results_volume.commit()


@app.function(
    image=response_audit_image,
    volumes={"/root/.cache/huggingface": hf_cache},
    timeout=5 * 60,
)
def response_audit_preflight() -> dict:
    """Check cached model files and versions without requesting a GPU."""
    _ensure_project_path()
    import importlib.metadata
    from src.qwen3_score_variation.response_audit import MODEL_SNAPSHOT
    import transformers

    files = sorted(MODEL_SNAPSHOT.glob("model-*.safetensors"))
    broken = [str(path.name) for path in files if not path.resolve().is_file()]
    report = {
        "snapshot_exists": MODEL_SNAPSHOT.is_dir(),
        "weight_shards": len(files),
        "broken_weight_shards": broken,
        "weight_bytes": sum(path.stat().st_size for path in files if path.is_file()),
        "lm_eval": importlib.metadata.version("lm-eval"),
        "transformers": transformers.__version__,
    }
    print(json.dumps(report), flush=True)
    return report


@app.function(image=image, timeout=24 * 60 * 60, volumes=volumes)
def canary_pipeline(force: bool = False) -> dict:
    _ensure_project_path()
    from src.qwen3_score_variation.experiment import update_status

    status = CANARY_ROOT / "status" / "pipeline.json"
    update_status(status, state="collecting", started_at=time.time())
    results_volume.commit()
    try:
        collect_gpu.remote(canary=True, force=force)
        update_status(status, state="evaluating_unpruned")
        results_volume.commit()
        evaluate_gpu.remote("unpruned", None, canary=True, force=force)
        update_status(status, state="evaluating_pruned")
        results_volume.commit()
        evaluate_gpu.remote(
            "coverage_replaceability", 0.25, canary=True, force=force
        )
        update_status(status, state="complete", completed_at=time.time())
        results_volume.commit()
        return {"state": "complete", "path": str(CANARY_ROOT)}
    except Exception as error:
        update_status(status, state="failed", error=repr(error))
        results_volume.commit()
        raise


@app.function(image=image, timeout=24 * 60 * 60, volumes=volumes)
def full_pipeline(force: bool = False) -> dict:
    _ensure_project_path()
    from src.qwen3_score_variation.experiment import (
        build_summary,
        update_status,
    )
    from src.qwen3_score_variation.scoring import SCORE_KEYS

    status = RESULT_ROOT / "status" / "pipeline.json"
    update_status(status, state="collecting", started_at=time.time())
    results_volume.commit()
    try:
        collect_gpu.remote(canary=False, force=force)
        configurations = [("unpruned", None)] + [
            (strategy, ratio)
            for strategy in (*SCORE_KEYS, "least_frequency")
            for ratio in (0.25, 0.50)
        ]
        update_status(
            status,
            state="evaluating",
            total_configurations=len(configurations),
            completed_configurations=0,
        )
        results_volume.commit()
        calls = [
            (
                strategy,
                ratio,
                evaluate_gpu.spawn(strategy, ratio, canary=False, force=force),
            )
            for strategy, ratio in configurations
        ]
        failures = []
        started = time.monotonic()
        for index, (strategy, ratio, call) in enumerate(calls, 1):
            try:
                call.get()
            except Exception as error:
                failures.append(
                    {"strategy": strategy, "ratio": ratio, "error": repr(error)}
                )
            elapsed = time.monotonic() - started
            update_status(
                status,
                state="evaluating" if index < len(calls) else "summarizing",
                completed_configurations=index,
                total_configurations=len(calls),
                elapsed_evaluation_seconds=elapsed,
                eta_seconds=(elapsed / index) * (len(calls) - index),
                failures=failures,
            )
            results_volume.commit()
        results_volume.reload()
        summary = build_summary(RESULT_ROOT)
        state = "complete" if not failures else "partial_failure"
        update_status(
            status,
            state=state,
            completed_at=time.time(),
            failures=failures,
            summary_rows=len(summary["rows"]),
        )
        results_volume.commit()
        if failures:
            raise RuntimeError(f"{len(failures)} configurations failed: {failures}")
        return {"state": state, "path": str(RESULT_ROOT)}
    except Exception as error:
        if not status.exists() or json.loads(status.read_text()).get("state") != "partial_failure":
            update_status(status, state="failed", error=repr(error))
        results_volume.commit()
        raise


def _format_duration(value: object) -> str:
    if not isinstance(value, (int, float)):
        return "—"
    minutes, seconds = divmod(max(0, int(value)), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:d}h {minutes:02d}m" if hours else f"{minutes:d}m {seconds:02d}s"


@app.function(image=image, volumes=volumes, timeout=10 * 60)
@modal.asgi_app()
def dashboard():
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

    web = FastAPI(title="Qwen3 Score Variation")

    def statuses() -> list[dict]:
        results_volume.reload()
        rows = []
        for root_name, root in (("full", RESULT_ROOT), ("canary", CANARY_ROOT)):
            finalization = root / "status" / "finalization.json"
            for path in sorted((root / "status").glob("*.json")):
                # A detached orchestration call can stop updating while its
                # child evaluations finish. Once reconciliation exists, hide
                # that stale pipeline card instead of showing a false ETA.
                if path.name == "pipeline.json" and finalization.exists():
                    continue
                try:
                    data = json.loads(path.read_text())
                except (OSError, json.JSONDecodeError):
                    continue
                data["name"] = f"{root_name}/{path.stem}"
                rows.append(data)
        return rows

    @web.get("/api/status")
    def api_status():
        return JSONResponse(statuses())

    @web.get("/api/files")
    def api_files():
        results_volume.reload()
        return {
            "files": [
                str(path.relative_to("/results"))
                for path in sorted(Path("/results").glob("qwen3_30b_a3b/**/*"))
                if path.is_file()
            ]
        }

    @web.get("/api/file/{requested:path}")
    def api_file(requested: str):
        results_volume.reload()
        candidate = (Path("/results") / requested).resolve()
        if Path("/results") not in candidate.parents or not candidate.is_file():
            raise HTTPException(status_code=404, detail="File not found")
        if candidate.suffix == ".json":
            return JSONResponse(json.loads(candidate.read_text()))
        return FileResponse(candidate)

    @web.get("/", response_class=HTMLResponse)
    def index():
        cards = []
        for row in statuses():
            progress = row.get("progress")
            if progress is None and row.get("total_configurations"):
                progress = row.get("completed_configurations", 0) / row["total_configurations"]
            percent = f"{100 * progress:.1f}%" if isinstance(progress, (int, float)) else "—"
            state = html.escape(str(row.get("state", "unknown")))
            name = html.escape(str(row["name"]))
            detail = html.escape(str(row.get("current_task", "")))
            cards.append(
                f"<article><h2>{name}</h2><div class='state {state}'>{state}</div>"
                f"<p><b>Progress:</b> {percent}</p>"
                f"<p><b>ETA:</b> {_format_duration(row.get('eta_seconds'))}</p>"
                f"<p><b>Current task:</b> {detail or '—'}</p>"
                f"<p><b>Updated:</b> {html.escape(str(row.get('updated_at', '—')))}</p></article>"
            )
        body = "".join(cards) or "<p>No jobs have written status yet.</p>"
        return HTMLResponse(
            """<!doctype html><html><head><meta charset='utf-8'>
<meta http-equiv='refresh' content='20'><title>Qwen3 score sweep</title>
<style>body{font:16px system-ui;background:#0c111b;color:#edf2f7;margin:0;padding:32px}
h1{margin-top:0}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:16px}
article{background:#172033;border:1px solid #2d3b55;border-radius:12px;padding:18px}
h2{font-size:17px}.state{display:inline-block;padding:5px 9px;border-radius:99px;background:#334155}
.complete{background:#166534}.failed,.partial_failure{background:#991b1b}.running,.evaluating,.collecting{background:#1d4ed8}
a{color:#7dd3fc}</style></head><body><h1>Qwen3-30B-A3B score variation</h1>
<p>Auto-refreshes every 20 seconds. <a href='/api/status'>Status JSON</a> · <a href='/api/files'>Artifact list</a></p>
<div class='grid'>"""
            + body
            + "</div></body></html>"
        )

    return web


@app.local_entrypoint()
def main(mode: str = "canary", force: bool = False):
    if mode == "canary":
        print(canary_pipeline.remote(force=force))
    elif mode == "full":
        print(full_pipeline.remote(force=force))
    elif mode == "collect":
        print(collect_gpu.remote(canary=False, force=force))
    else:
        raise ValueError("mode must be canary, full, or collect")
