import subprocess

import modal


app = modal.App("experiment-one-tests")
image = modal.Image.debian_slim(python_version="3.12").uv_sync(".").add_local_dir(
    ".",
    remote_path="/root/experiment",
    ignore=[".git", ".venv", "__pycache__", "*.pyc", "outputs"],
)


@app.function(image=image, timeout=60 * 20)
def test_suite():
    subprocess.run(
        [
            "python",
            "-m",
            "pytest",
            "-q",
            "tests/test_reap_rank_sweep_collector.py",
            "tests/test_reap_rank_sweep_analysis.py",
        ],
        cwd="/root/experiment",
        check=True,
    )
    return "tests passed"


@app.local_entrypoint()
def main():
    print(test_suite.remote())
