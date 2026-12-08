#!/usr/bin/env python3
"""Orchestrate 30x30 -> 60x60 -> 120x120 progressive transfer training & evaluation on Colab."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
REMOTE_DIR = "/content/MEDA-DRL"
REMOTE_BUNDLE = "/content/meda_transfer_bundle.tar.gz"
REMOTE_OUT_BASE = "outputs/phase_c/transfer_seed42"


def _colab_base(config_path: str | None = None) -> list[str]:
    return ["colab", "--config", config_path] if config_path else ["colab"]


def _run_colab(
    args: Sequence[str],
    *,
    check: bool = True,
    config_path: str | None = None,
) -> subprocess.CompletedProcess[str]:
    cmd = [*_colab_base(config_path), *args]
    print(f"[colab-xfer] $ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, check=check, text=True)


def create_transfer_bundle(bundle_path: Path) -> None:
    """Package source code, scripts, configs, Seed 42 30x30 checkpoints, and B0 checkpoints."""
    include_paths = [
        REPO_ROOT / "src",
        REPO_ROOT / "scripts",
        REPO_ROOT / "configs",
        REPO_ROOT / "outputs" / "phase_c" / "seed_42" / "checkpoints" / "m1_meda_30x30.pt",
        REPO_ROOT / "outputs" / "phase_c" / "seed_42" / "checkpoints" / "m3_meda_30x30.pt",
        REPO_ROOT / "outputs" / "phase_c" / "seed_42" / "checkpoints" / "m4_meda_30x30.pt",
        REPO_ROOT / "outputs" / "colab_transfer" / "checkpoints" / "meda_60x60_fault10.pt",
        REPO_ROOT / "outputs" / "colab_transfer" / "checkpoints" / "meda_120x120_fault10.pt",
    ]
    with tarfile.open(bundle_path, "w:gz", dereference=True) as tar:
        for item in include_paths:
            if not item.exists():
                raise FileNotFoundError(f"Required bundle input missing: {item}")
            rel = item.relative_to(REPO_ROOT)
            tar.add(
                item,
                arcname=str(rel),
                filter=lambda ti: None if "__pycache__" in ti.name or ti.name.endswith(".pyc") else ti,
            )


def provision_session(session: str, gpu: str, high_mem: bool = False, config_path: str | None = None) -> None:
    cmd = ["new", "--gpu", gpu, "-s", session]
    if high_mem:
        cmd.append("--high-mem")
    _run_colab(cmd, config_path=config_path)


def sync_workspace(session: str, config_path: str | None = None) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        bundle = Path(tmpdir) / "meda_transfer_bundle.tar.gz"
        create_transfer_bundle(bundle)
        size_mb = bundle.stat().st_size / (1024 * 1024)
        print(f"[colab-xfer] Uploading bundle ({size_mb:.2f} MB)...", flush=True)
        _run_colab(["upload", "-s", session, str(bundle), REMOTE_BUNDLE], config_path=config_path)

    setup_code = f"""
import os, subprocess, sys, torch
os.makedirs("{REMOTE_DIR}", exist_ok=True)
subprocess.run(["tar", "-xzf", "{REMOTE_BUNDLE}", "-C", "{REMOTE_DIR}"], check=True)
os.chdir("{REMOTE_DIR}")
print("PyTorch:", torch.__version__, "| CUDA available:", torch.cuda.is_available(), flush=True)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0), "| VRAM:", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1), "GB", flush=True)
print("CPU cores:", os.cpu_count(), flush=True)
for pkg in ("yaml", "scipy", "matplotlib"):
    try:
        __import__(pkg)
    except ImportError:
        pip_name = "pyyaml" if pkg == "yaml" else pkg
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pip_name], check=True)
"""
    subprocess.run([*_colab_base(config_path), "exec", "-s", session, "--timeout", "0"], input=setup_code, text=True, check=True)


def run_parallel_transfer_stage(
    session: str,
    chip_size: int,
    prev_size: int,
    methods_list: Sequence[str],
    epochs: int,
    eval_episodes: int,
    lr_init: float,
    seed: int,
    max_workers: int = 1,
    config_path: str | None = None,
) -> None:
    """Run transfer training for ``methods_list`` in batches of ``max_workers``, streaming logs live."""
    remote_out = f"{REMOTE_OUT_BASE}/{chip_size}x{chip_size}"
    prev_dir = (
        f"outputs/phase_c/seed_{seed}/checkpoints"
        if prev_size == 30
        else f"{REMOTE_OUT_BASE}/{prev_size}x{prev_size}/checkpoints"
    )
    methods_pairs = [(m.upper(), m.lower()) for m in methods_list]
    stage_code = f"""
import json, os, pathlib, queue, shutil, subprocess, sys, threading, time
os.chdir("{REMOTE_DIR}")
t_stage0 = time.perf_counter()
out_base = pathlib.Path("{remote_out}")
ckpt_dir = out_base / "checkpoints"
ckpt_dir.mkdir(parents=True, exist_ok=True)
log_path = out_base / "train_{chip_size}x{chip_size}.log"
hist_path = out_base / "training_histories.json"

methods = {methods_pairs!r}
max_workers = max(1, int({max_workers}))
env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
threads = str(os.cpu_count() or 2) if max_workers == 1 else "1"
env["OMP_NUM_THREADS"] = threads
env["MKL_NUM_THREADS"] = threads

tmp_dirs = {{}}
with open(log_path, "a", encoding="utf-8") as lf:
    for b_start in range(0, len(methods), max_workers):
        batch = methods[b_start : b_start + max_workers]
        q = queue.Queue()
        procs = {{}}
        for code, low in batch:
            sub_dir = out_base / f"_tmp_{{code}}"
            sub_dir.mkdir(parents=True, exist_ok=True)
            tmp_dirs[code] = sub_dir
            init_ckpt = f"{prev_dir}/{{low}}_meda_{prev_size}x{prev_size}.pt"
            assert pathlib.Path(init_ckpt).exists(), f"Missing warm-start ckpt: {{init_ckpt}}"
            cmd = [
                sys.executable, "-u", "scripts/train_sensing_aware.py",
                "--methods", code,
                "--preset", "full",
                "--epochs", "{epochs}",
                "--steps-per-epoch", "16384",
                "--eval-episodes", "{eval_episodes}",
                "--chip-size", "{chip_size}",
                "--transition-mode", "mixed",
                "--lr-init", "{lr_init}",
                "--init-checkpoint", init_ckpt,
                "--seed", "{seed}",
                "--device", "cuda",
                "--out-dir", str(sub_dir),
            ]
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
            procs[code] = p
            def _reader(c=code, pipe=p.stdout):
                assert pipe is not None
                for line in pipe:
                    q.put((c, line))
                q.put((c, None))
            threading.Thread(target=_reader, daemon=True).start()

        done_readers = 0
        while done_readers < len(batch):
            code, line = q.get()
            if line is None:
                done_readers += 1
                continue
            prefixed = f"[{chip_size}x{chip_size} {{code}}] {{line}}"
            sys.stdout.write(prefixed)
            sys.stdout.flush()
            lf.write(prefixed)
            lf.flush()

        rcs = {{code: p.wait() for code, p in procs.items()}}
        if any(rc != 0 for rc in rcs.values()):
            raise RuntimeError(f"Transfer stage {chip_size}x{chip_size} batch failed: {{rcs}}")

merged_hist = json.loads(hist_path.read_text(encoding="utf-8")) if hist_path.exists() else {{}}
for code, low in methods:
    sub_dir = tmp_dirs[code]
    src_ckpt = sub_dir / "checkpoints" / f"{{low}}_meda_{chip_size}x{chip_size}.pt"
    shutil.copy2(src_ckpt, ckpt_dir / src_ckpt.name)
    h_data = json.loads((sub_dir / "training_histories.json").read_text(encoding="utf-8"))
    merged_hist.update(h_data)
    shutil.rmtree(sub_dir)

hist_path.write_text(json.dumps(merged_hist, indent=2), encoding="utf-8")
elapsed = time.perf_counter() - t_stage0
print(f"[{chip_size}x{chip_size} {{','.join(c for c, _ in methods)}}] Stage complete in {{elapsed/60.0:.2f}} min!", flush=True)
"""
    subprocess.run([*_colab_base(config_path), "exec", "-s", session, "--timeout", "0"], input=stage_code, text=True, check=True)


def run_remote_eval(
    session: str,
    episodes: int,
    seed: int,
    config_path: str | None = None,
) -> None:
    """Evaluate 60x60 then 120x120 sequentially with full VM compute and generate summary/plot."""
    eval_code = f"""
import os, subprocess, sys, time
os.chdir("{REMOTE_DIR}")
t0 = time.perf_counter()
env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
threads = str(os.cpu_count() or 2)
env["OMP_NUM_THREADS"] = threads
env["MKL_NUM_THREADS"] = threads

for sz in (60, 120):
    t_sz = time.perf_counter()
    cmd = [
        sys.executable, "-u", "scripts/eval_transfer_sizes.py",
        "--out-dir", "{REMOTE_OUT_BASE}",
        "--sizes", str(sz),
        "--episodes", "{episodes}",
        "--seed", "{seed}",
        "--device", "cuda",
    ]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
    assert p.stdout is not None
    for line in p.stdout:
        sys.stdout.write(f"[eval {{sz}}x{{sz}}] {{line}}")
        sys.stdout.flush()
    rc = p.wait()
    if rc != 0:
        raise RuntimeError(f"Evaluation failed for {{sz}}x{{sz}} with rc={{rc}}")
    print(f"[eval {{sz}}x{{sz}}] Finished in {{(time.perf_counter() - t_sz)/60.0:.2f}} min", flush=True)

subprocess.run([
    sys.executable, "-u", "scripts/eval_transfer_sizes.py",
    "--out-dir", "{REMOTE_OUT_BASE}",
    "--sizes", "60", "120",
    "--plot-only",
], check=True, env=env)
print(f"[eval] Complete in {{(time.perf_counter() - t0)/60.0:.2f}} min!", flush=True)
"""
    subprocess.run([*_colab_base(config_path), "exec", "-s", session, "--timeout", "0"], input=eval_code, text=True, check=True)


def download_outputs(session: str, config_path: str | None = None) -> None:
    local_dir = REPO_ROOT / REMOTE_OUT_BASE
    local_dir.mkdir(parents=True, exist_ok=True)
    remote_tar = "/content/transfer_seed42_out.tar.gz"
    tar_code = f"""
import tarfile
with tarfile.open("{remote_tar}", "w:gz") as tf:
    tf.add("{REMOTE_DIR}/{REMOTE_OUT_BASE}", arcname=".")
print("Packed", "{remote_tar}", flush=True)
"""
    subprocess.run([*_colab_base(config_path), "exec", "-s", session, "--timeout", "0"], input=tar_code, text=True, check=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        local_tar = Path(tmpdir) / "transfer_seed42_out.tar.gz"
        _run_colab(["download", "-s", session, remote_tar, str(local_tar)], config_path=config_path)
        with tarfile.open(local_tar, "r:gz") as tf:
            tf.extractall(local_dir)
    print(f"[colab-xfer] Extracted transfer outputs to {local_dir}", flush=True)


def stop_session(session: str, config_path: str | None = None) -> None:
    _run_colab(["stop", "-s", session], check=False, config_path=config_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Progressive 30->60->120 transfer orchestration on Colab.")
    parser.add_argument("--session", default="meda_t4")
    parser.add_argument("--reuse-session", action="store_true", help="Reuse an already running Colab session.")
    parser.add_argument("--gpu", default="T4")
    parser.add_argument("--high-mem", action="store_true")
    parser.add_argument("--methods", nargs="+", default=["M3", "M4"], choices=["M1", "M3", "M4"])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr-init", type=float, default=1.0e-4)
    parser.add_argument("--max-workers", type=int, default=1)
    parser.add_argument("--eval-episodes-60", type=int, default=100)
    parser.add_argument("--eval-episodes-120", type=int, default=60)
    parser.add_argument("--eval-episodes", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-seed", type=int, default=2026)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    t_all = time.perf_counter()
    active_session = False
    try:
        if not args.reuse_session:
            provision_session(args.session, args.gpu, high_mem=args.high_mem, config_path=args.config)
        active_session = True
        sync_workspace(args.session, config_path=args.config)

        # Stage 1: 30x30 -> 60x60
        if args.max_workers == 1 and len(args.methods) > 1:
            for m in args.methods:
                run_parallel_transfer_stage(
                    args.session,
                    chip_size=60,
                    prev_size=30,
                    methods_list=[m],
                    epochs=args.epochs,
                    eval_episodes=args.eval_episodes_60,
                    lr_init=args.lr_init,
                    seed=args.seed,
                    max_workers=1,
                    config_path=args.config,
                )
                download_outputs(args.session, config_path=args.config)
        else:
            run_parallel_transfer_stage(
                args.session,
                chip_size=60,
                prev_size=30,
                methods_list=args.methods,
                epochs=args.epochs,
                eval_episodes=args.eval_episodes_60,
                lr_init=args.lr_init,
                seed=args.seed,
                max_workers=args.max_workers,
                config_path=args.config,
            )
            download_outputs(args.session, config_path=args.config)

        # Stage 2: 60x60 -> 120x120
        if args.max_workers == 1 and len(args.methods) > 1:
            for m in args.methods:
                run_parallel_transfer_stage(
                    args.session,
                    chip_size=120,
                    prev_size=60,
                    methods_list=[m],
                    epochs=args.epochs,
                    eval_episodes=args.eval_episodes_120,
                    lr_init=args.lr_init,
                    seed=args.seed,
                    max_workers=1,
                    config_path=args.config,
                )
                download_outputs(args.session, config_path=args.config)
        else:
            run_parallel_transfer_stage(
                args.session,
                chip_size=120,
                prev_size=60,
                methods_list=args.methods,
                epochs=args.epochs,
                eval_episodes=args.eval_episodes_120,
                lr_init=args.lr_init,
                seed=args.seed,
                max_workers=args.max_workers,
                config_path=args.config,
            )
            download_outputs(args.session, config_path=args.config)

        # Stage 3: 10-scenario evaluation + plots
        run_remote_eval(
            args.session,
            episodes=args.eval_episodes,
            seed=args.eval_seed,
            config_path=args.config,
        )
        download_outputs(args.session, config_path=args.config)
        print(f"[colab-xfer] Total transfer workflow finished in {(time.perf_counter() - t_all)/60.0:.2f} min!", flush=True)
    finally:
        if active_session:
            stop_session(args.session, config_path=args.config)


if __name__ == "__main__":
    main()
