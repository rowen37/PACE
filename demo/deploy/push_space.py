"""Push the PACE demo service to a Hugging Face Space (Docker SDK, free cpu-basic).

Usage:
    HF_TOKEN=hf_... .venv/bin/python demo/deploy/push_space.py --space USERNAME/pace-demo

Creates the Space if needed, then uploads the Dockerfile, the server code and
the four engine data files in a single commit (data >10MB goes via LFS
automatically). Re-run to update the demo; the Space rebuilds on every push.

Optional Space secrets (set in the Space's Settings page, never committed):
    DEEPSEEK_API_KEY   enables the agent planner (rate-limited by serve.py);
                       without it the planner degrades to recorded data.
"""
from pathlib import Path
import argparse
import os
import shutil
import sys
import tempfile

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[2]
DEPLOY = ROOT / "demo" / "deploy"

CODE_PATHS = [
    "demo/serve.py",
    "demo/cuisine.py",
    "demo/deepseek_agent.py",
    "demo/requirements.txt",
]
CODE_DIRS = ["demo/engine", "demo/data_prep", "demo/web"]
DATA_PATHS = [
    "outputs/pace_manhattan/city.json",
    "outputs/pace_manhattan/area_data.json",
    "outputs/pace_manhattan/perception.json",
    "outputs/pace_manhattan/graph_features.npz",
]
SKIP_NAMES = {".DS_Store"}
SKIP_DIRS = {"__pycache__"}
SKIP_SUFFIXES = {".pyc", ".pptx"}


def stage_tree(stage: Path):
    """Copy the Space repository layout into a staging directory."""
    for name in ("Dockerfile",):
        shutil.copyfile(DEPLOY / name, stage / name)
    shutil.copyfile(DEPLOY / "space_README.md", stage / "README.md")
    for rel in CODE_PATHS:
        (stage / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, stage / rel)
    for rel_dir in CODE_DIRS:
        for source in sorted((ROOT / rel_dir).rglob("*")):
            if (not source.is_file()
                    or source.name in SKIP_NAMES
                    or any(part in SKIP_DIRS for part in source.parts)
                    or source.suffix in SKIP_SUFFIXES):
                continue
            target = stage / source.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
    for rel in DATA_PATHS:
        source = ROOT / rel
        if not source.is_file():
            sys.exit(f"Missing engine data file: {rel}")
        target = stage / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--space", required=True, help="Space id, e.g. username/pace-demo")
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN"),
                        help="HF write token (or set HF_TOKEN)")
    args = parser.parse_args()
    if not args.token:
        sys.exit("Provide a write token via --token or the HF_TOKEN environment variable.")
    api = HfApi(token=args.token)
    api.create_repo(repo_id=args.space, repo_type="space", space_sdk="docker", exist_ok=True)
    try:
        api.add_space_hardware(args.space, "cpu-basic")  # free tier: 2 vCPU / 16GB RAM
    except Exception as error:  # already set or default differs — non-fatal
        print(f"hardware note: {error}")
    with tempfile.TemporaryDirectory(prefix="pace_space_") as tmp:
        stage = Path(tmp) / "space"
        stage.mkdir()
        stage_tree(stage)
        total = sum(p.stat().st_size for p in stage.rglob("*") if p.is_file()) / 1e6
        print(f"Uploading {sum(1 for p in stage.rglob('*') if p.is_file())} files "
              f"({total:.1f} MB) to Space {args.space} …")
        api.upload_folder(folder_path=stage, repo_id=args.space, repo_type="space")
    print(f"Done: https://huggingface.co/spaces/{args.space}")


if __name__ == "__main__":
    main()
