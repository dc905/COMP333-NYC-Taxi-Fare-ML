"""Run the modeling notebook on Modal (https://modal.com) instead of a local machine.

Usage, from the repository root:
    pip install modal
    modal setup                 # one-time login in the browser
    modal run modal_run.py

Modal builds a container with requirements.txt, downloads the November 2025 trip file there, executes
notebooks/COMP_333_-_NYC_Taxi_Modeling.ipynb on the full data, and copies the executed notebook and
everything in results/ back into this folder.

Note: this script was checked against the Modal 1.7 client API but has not been run on Modal yet.
"""
from pathlib import Path

import modal

TRIPS_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2025-11.parquet"
NOTEBOOK = "COMP_333_-_NYC_Taxi_Modeling.ipynb"
REMOTE = Path("/project")
LOCAL = Path(__file__).parent

image = (
    modal.Image.debian_slim(python_version="3.13")
    .pip_install_from_requirements(str(LOCAL / "requirements.txt"))
    .add_local_dir(LOCAL / "data", str(REMOTE / "data"), copy=True, ignore=["*.parquet"])
    .add_local_dir(LOCAL / "notebooks", str(REMOTE / "notebooks"), copy=True,
                   ignore=["__pycache__", ".ipynb_checkpoints"])
    .add_local_dir(LOCAL / "results", str(REMOTE / "results"), copy=True)
)

app = modal.App("comp333-taxi-fare", image=image)


@app.function(cpu=8, memory=32768, timeout=3 * 60 * 60)
def run_notebook() -> dict:
    import subprocess
    import urllib.request

    urllib.request.urlretrieve(TRIPS_URL, REMOTE / "data" / "yellow_tripdata_2025-11.parquet")
    subprocess.run(["jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                    "--ExecutePreprocessor.timeout=-1", NOTEBOOK],
                   cwd=REMOTE / "notebooks", check=True)
    files = {f"notebooks/{NOTEBOOK}": (REMOTE / "notebooks" / NOTEBOOK).read_bytes()}
    for f in (REMOTE / "results").rglob("*"):
        if f.is_file():
            files[str(f.relative_to(REMOTE))] = f.read_bytes()
    return files


@app.local_entrypoint()
def main():
    files = run_notebook.remote()
    for rel, data in files.items():
        out = LOCAL / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
        print("saved", rel)
