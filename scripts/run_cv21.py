"""Resume the pinned CV21 experiment, then run paired development decodes."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys

from scripts.generalization import ROOT, MODEL, LM, read

DATA = ROOT.parent / "local-audit/cv21"
TRAIN_SHA = "af3ec69ec3ebd4efd2b6ff0f03dec2a412f698016e953ee2db27510c3badf939"


def run(module, *args):
    print("Running", module, *args, flush=True)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    if getattr(sys.flags, "safe_path", False):
        env["PYTHONSAFEPATH"] = "1"
    subprocess.run([sys.executable, "-m", "scripts." + module, *args], check=True, env=env)


def check_manifest(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != TRAIN_SHA:
        raise ValueError("CV21 train differs from the pinned run. Check data and MP3 decoding.")


def main():
    for path in (Path(LM), MODEL/"acoustic.npz", MODEL/"lexicon.txt", MODEL/"config.json"):
        if not path.is_file():
            raise FileNotFoundError(path)
    manifest = DATA/"train-72000.json"
    if not manifest.exists():
        run("cv21", "--full")
    check_manifest(manifest)
    from scripts.compare_acoustics import cv_model
    model = cv_model(allow_missing=True)
    if model is None or not all((model/name).is_file() for name in ('lexicon.txt', 'config.json')):
        run("diversity_pilot", "--full", "--manifest", str(manifest))
        model = cv_model()
    print("Completed model:", model, flush=True)
    if not all((ROOT/r["path"]).is_file() for r in read(ROOT/"validation.json")):
        run("fetch_order_dev", "C")
    run("fetch_order_dev", "E")
    if not (DATA/(MODEL.name+"-results.json")).exists():
        run("cv_dev")
    run("compare_acoustics", "cv21", "C", "E", "CV")


if __name__ == "__main__":
    main()
