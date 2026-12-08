#!/usr/bin/env python3
"""Orchestrate focused Phase C training (M1, M3, M4) on a Google Colab T4 GPU via colab-cli."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
REMOTE_DIR = "/content/MEDA-DRL"
REMOTE_BUNDLE = "/content/meda_phase_c_bundle.tar.gz"
DEFAULT_METHODS = ["M1", "M3", "M4"]
DEFAULT_SEEDS = [42, 123, 777, 1024, 2026]


def _colab_base(config_path: str | None = None) -> list[str]:
    return ["colab", "--config", config_path] if config_path else ["colab"]


def _run_colab(args: Sequence[str], *, check: bool = True, config_path: str | None = None) -> subprocess.CompletedProcess[str]:
    cmd = [*_colab_base(config_path), *args]
    print(f"[colab-orch] $ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, check=check, text=True)


def create_repo_bundle(bundle_path: Path) -> None:
    """Package source code, scripts, configs, and warm-start checkpoint into a compact tarball."""
    include_paths = [
        REPO_ROOT / "src",
        REPO_ROOT / "scripts",
        REPO_ROOT / "configs",
        REPO_ROOT / "outputs" / "colab_transfer" / "checkpoints" / "meda_30x30_fault10.pt",
    ]
    with tarfile.open(bundle_path, "w:gz") as tar:
        for item in include_paths:
            if not item.exists():
                print(f"[colab-orch] Warning: missing optional path {item}", file=sys.stderr)
                continue
            rel = item.relative_to(REPO_ROOT)
            tar.add(
                item,
                arcname=str(rel),
                filter=lambda ti: None if "__pycache__" in ti.name or ti.name.endswith(".pyc") else ti,
            )


def provision_session(session: str, gpu: str, config_path: str | None = None) -> None:
    _run_colab(["new", "--gpu", gpu, "-s", session], config_path=config_path)


def sync_workspace(session: str, config_path: str | None = None) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        bundle = Path(tmpdir) / "meda_phase_c_bundle.tar.gz"
        create_repo_bundle(bundle)
        _run_colab(["upload", "-s", session, str(bundle), REMOTE_BUNDLE], config_path=config_path)

    setup_code = f"""
import os, subprocess, sys, torch
os.makedirs("{REMOTE_DIR}", exist_ok=True)
subprocess.run(["tar", "-xzf", "{REMOTE_BUNDLE}", "-C", "{REMOTE_DIR}"], check=True)
os.chdir("{REMOTE_DIR}")
print("PyTorch:", torch.__version__, "| CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
for pkg in ("yaml", "scipy", "matplotlib"):
    try:
        __import__(pkg)
    except ImportError:
        pip_name = "pyyaml" if pkg == "yaml" else pkg
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pip_name], check=True)
"""
    subprocess.run([*_colab_base(config_path), "exec", "-s", session, "--timeout", "0"], input=setup_code, text=True, check=True)


def run_seed(
    session: str,
    seed: int,
    methods: Sequence[str],
    preset: str,
    transition_mode: str,
    epochs: int | None,
    config_path: str | None = None,
) -> None:
    methods_repr = repr(list(methods))
    epochs_arg = f", '--epochs', '{epochs}'" if epochs is not None else ""
    remote_out = f"outputs/phase_c/seed_{seed}"
    train_code = f"""
import os, pathlib, subprocess, sys
os.chdir("{REMOTE_DIR}")
out_path = pathlib.Path("{remote_out}")
out_path.mkdir(parents=True, exist_ok=True)
log_path = out_path / "train.log"
cmd = [
    sys.executable, "-u", "scripts/train_sensing_aware.py",
    "--methods", *{methods_repr},
    "--preset", "{preset}",
    "--transition-mode", "{transition_mode}",
    "--seed", "{seed}",
    "--device", "cuda",
    "--out-dir", "{remote_out}"{epochs_arg},
]
env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
print("Running:", " ".join(cmd), flush=True)
with open(log_path, "a", encoding="utf-8") as lf:
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        lf.write(line)
        lf.flush()
    rc = proc.wait()
if rc != 0:
    raise RuntimeError(f"train_sensing_aware.py failed with exit code {{rc}}")
"""
    subprocess.run([*_colab_base(config_path), "exec", "-s", session, "--timeout", "0"], input=train_code, text=True, check=True)


def download_seed(session: str, seed: int, config_path: str | None = None) -> None:
    local_dir = REPO_ROOT / "outputs" / "phase_c" / f"seed_{seed}"
    local_dir.mkdir(parents=True, exist_ok=True)
    remote_out = f"{REMOTE_DIR}/outputs/phase_c/seed_{seed}"
    remote_tar = f"/content/seed_{seed}_out.tar.gz"
    tar_code = f"""
import tarfile
with tarfile.open("{remote_tar}", "w:gz") as tf:
    tf.add("{remote_out}", arcname=".")
print("Packed", "{remote_tar}")
"""
    subprocess.run([*_colab_base(config_path), "exec", "-s", session, "--timeout", "0"], input=tar_code, text=True, check=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        local_tar = Path(tmpdir) / f"seed_{seed}_out.tar.gz"
        _run_colab(["download", "-s", session, remote_tar, str(local_tar)], config_path=config_path)
        with tarfile.open(local_tar, "r:gz") as tf:
            tf.extractall(local_dir)
    print(f"[colab-orch] Extracted seed {seed} artifacts to {local_dir}", flush=True)


def stop_session(session: str, config_path: str | None = None) -> None:
    _run_colab(["stop", "-s", session], config_path=config_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run focused Phase C training on Colab T4.")
    parser.add_argument(
        "--action",
        choices=["provision", "sync", "train", "download", "stop", "all"],
        required=True,
    )
    parser.add_argument("--session", default="meda_phase_c")
    parser.add_argument("--config", default=None, help="Optional isolated colab-cli session state path.")
    parser.add_argument("--gpu", default="T4")
    parser.add_argument("--methods", nargs="+", default=DEFAULT_METHODS)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--preset", default="full", choices=["quick", "full"])
    parser.add_argument("--transition-mode", default="mixed", choices=["linear", "threshold", "mixed"])
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()

    if args.action in ("provision", "all"):
        provision_session(args.session, args.gpu, config_path=args.config)
    if args.action in ("sync", "all"):
        sync_workspace(args.session, config_path=args.config)
    if args.action in ("train", "all"):
        for seed in args.seeds:
            run_seed(
                args.session,
                seed,
                args.methods,
                args.preset,
                args.transition_mode,
                args.epochs,
                config_path=args.config,
            )
            download_seed(args.session, seed, config_path=args.config)
    elif args.action == "download":
        for seed in args.seeds:
            download_seed(args.session, seed, config_path=args.config)
    if args.action in ("stop", "all"):
        stop_session(args.session, config_path=args.config)


if __name__ == "__main__":
    main()
