"""Evaluation helpers and publication-style plotting functions (Figs. 4, 6, 7, 8, 9, 13, 14)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from drl_meda.action_space import Box
from drl_meda.baselines import BaseRoutingPolicy
from drl_meda.bioassays import BioassayResult, RoutingJob, execute_bioassay
from drl_meda.config import BiochipConfig, DegradationConfig
from drl_meda.degradation import create_health_state, simulate_dmfb_degradation_curve
from drl_meda.ppo import TrainingHistory


def evaluate_bioassay_cdf(
    bioassay_name: str,
    biochip_cfg: BiochipConfig,
    jobs: List[RoutingJob],
    policies: Sequence[BaseRoutingPolicy],
    degradation_cfg: DegradationConfig,
    n_trials: int = 50,
    seed: int = 100,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Run Monte Carlo bioassay trials to produce completion probability vs cycles k (Fig. 9)."""
    results: Dict[str, Dict[str, np.ndarray]] = {}
    for pol in policies:
        cycles_list: List[int] = []
        success_list: List[bool] = []
        synth_times: List[float] = []
        dec_times: List[float] = []
        for trial in range(n_trials):
            res: BioassayResult = execute_bioassay(
                bioassay_name=bioassay_name,
                biochip_cfg=biochip_cfg,
                jobs=jobs,
                policy=pol,
                degradation_cfg=degradation_cfg,
                seed=seed + trial,
            )
            cycles_list.append(res.total_cycles)
            success_list.append(res.success)
            synth_times.append(res.total_synthesis_time_s)
            dec_times.append(res.total_decision_time_s)

        results[pol.name] = {
            "cycles": np.asarray(cycles_list, dtype=np.int32),
            "success": np.asarray(success_list, dtype=bool),
            "synth_time_s": np.asarray(synth_times, dtype=np.float64),
            "decision_time_s": np.asarray(dec_times, dtype=np.float64),
        }
    return results


def plot_training_curves(
    histories: Dict[str, TrainingHistory],
    output_path: str | Path,
    title: str = "CNN Training Performance",
) -> Path:
    """Plot score, number of cycles, and success rate vs training epochs (Figs. 4, 7, 8)."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    n_panels = len(histories)
    fig, axes = plt.subplots(1, n_panels, figsize=(4.5 * n_panels, 3.6), squeeze=False)
    for idx, (label, hist) in enumerate(histories.items()):
        ax = axes[0, idx]
        d = hist.to_dict()
        ep = d["epoch"]
        ax.plot(ep, np.asarray(d["mean_score"]) / 100.0, label="Score (x10^2)", color="tab:red", lw=1.8)
        ax.plot(ep, np.asarray(d["mean_cycles"]) / 100.0, "--", label="No. Cycles (x10^2)", color="tab:blue", lw=1.4)
        ax.plot(ep, d["success_rate"], "x", label="Succ. Rate", color="tab:green", markersize=5)
        ax.set_title(label)
        ax.set_xlabel("Training Epochs")
        ax.set_ylim(-1.1, 2.0)
        ax.grid(True, alpha=0.3)
        if idx == 0:
            ax.legend(fontsize=8, loc="upper left")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def plot_degradation_physics(output_path: str | Path, seed: int = 0) -> Path:
    """Plot capacitance increase and EWOD force degradation curves matching Fig. 6 (Sec. V-A)."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    acts = np.linspace(0, 1200, 17)
    data = simulate_dmfb_degradation_curve(acts, seed=seed)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.5, 5.2), sharex=True)
    markers = ["o", "s", "^", "d", "x"]
    for i in range(data["capacitance_nf"].shape[0]):
        ax1.plot(acts, data["capacitance_nf"][i], markers[i], markersize=4, label=f"DMFB{i+1}")
        ax2.plot(acts, data["force_mn"][i], markers[i], markersize=4, label=f"DMFB{i+1}")

    ax1.plot(acts, data["capacitance_nf"].mean(axis=0), "-+", color="black", lw=1.6, label="Mean")
    ax2.plot(acts, data["force_mn"].mean(axis=0), "-+", color="black", lw=1.6, label="Mean")
    ax1.set_ylabel("Capacitance (nF)")
    ax2.set_ylabel("Force (mN)")
    ax2.set_xlabel("Number of Actuations n")
    ax1.grid(True, alpha=0.3)
    ax2.grid(True, alpha=0.3)
    ax2.legend(ncol=3, fontsize=8, loc="lower left")
    fig.suptitle("Electrode Capacitance Increase & EWOD Force Degradation (Sec. V-A)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def plot_bioassay_cdf(
    rat_data: Dict[str, Dict[str, np.ndarray]],
    pcr_data: Dict[str, Dict[str, np.ndarray]],
    output_path: str | Path,
) -> Path:
    """Plot probability of successful bioassay completion vs cycles k (Fig. 9)."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.8))

    styles = {
        "Baseline": ("k:", 1.8),
        "Formal": ("b--", 1.8),
        "DRL": ("r-", 2.0),
    }

    for ax, title, data in ((ax1, "COVID-RAT", rat_data), (ax2, "COVID-PCR", pcr_data)):
        all_c = np.concatenate([v["cycles"] for v in data.values()])
        k_grid = np.arange(int(all_c.min()) - 5, int(all_c.max()) + 6)
        for name, metrics in data.items():
            c = metrics["cycles"]
            succ = metrics["success"]
            cdf = np.array([np.mean((c <= k) & succ) for k in k_grid])
            fmt, lw = styles.get(name, ("-", 1.6))
            ax.plot(k_grid, cdf, fmt, lw=lw, label=name)
        ax.set_title(title)
        ax.set_xlabel("Number of Cycles (k)")
        ax.set_ylabel("Probability of Success")
        ax.set_ylim(-0.02, 1.04)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def plot_dmfb_tasks_comparison(
    stats_0pct: Dict[str, Dict[str, Tuple[float, float]]],
    stats_10pct: Dict[str, Dict[str, Tuple[float, float]]],
    output_path: str | Path,
) -> Path:
    """Plot average clock cycles for T1-T5 under 0% and 10% faults (Fig. 13 top)."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tasks = ["T1", "T2", "T3", "T4", "T5"]
    x = np.arange(len(tasks))
    w = 0.35

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.8))
    for ax, title, st in ((ax1, "Fault Rate of 0%", stats_0pct), (ax2, "Fault Rate of 10%", stats_10pct)):
        b_means = [st["Baseline"][t][0] for t in tasks]
        b_stds = [st["Baseline"][t][1] for t in tasks]
        d_means = [st["DRL"][t][0] for t in tasks]
        d_stds = [st["DRL"][t][1] for t in tasks]
        ax.bar(x - w / 2, b_means, w, yerr=b_stds, capsize=3, label="Baseline", color="tab:blue")
        ax.bar(x + w / 2, d_means, w, yerr=d_stds, capsize=3, label="DRL", color="tab:orange")
        ax.set_title(title)
        ax.set_xticks(x, tasks)
        ax.set_xlabel("Routing Tasks")
        ax.set_ylabel("Avg. Number of Clock Cycles")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def trace_single_job_trajectory(
    biochip_cfg: BiochipConfig,
    job: RoutingJob,
    fault_mask: np.ndarray,
    policy: BaseRoutingPolicy,
    degradation_cfg: DegradationConfig,
    seed: int = 0,
) -> Tuple[List[Box], bool]:
    """Trace droplet trajectory on a single job (e.g. Fig. 14 visualization)."""
    rng = np.random.default_rng(seed)
    health_state = create_health_state(biochip_cfg.width, biochip_cfg.height, degradation_cfg, rng)
    health_state.injected_fault_mask = fault_mask.copy()
    h_mat = health_state.quantized_health_matrix(degradation_cfg.health_bits)
    policy.prepare_job(h_mat, degradation_cfg.health_bits, job.start, job.goal, job.hazard_bounds)

    droplet = job.start
    path: List[Box] = [droplet]
    for _ in range(job.k_max):
        if droplet == job.goal:
            break
        h_mat = health_state.quantized_health_matrix(degradation_cfg.health_bits)
        dx, dy = policy.select_step(h_mat, degradation_cfg.health_bits, droplet, job.goal, job.hazard_bounds)
        proposed = droplet.shift(dx, dy)
        if (dx != 0 or dy != 0) and job.hazard_bounds.contains(proposed):
            from drl_meda.action_space import build_actuation_pattern
            from drl_meda.degradation import sample_stochastic_displacement

            u = build_actuation_pattern(biochip_cfg.width, biochip_cfg.height, droplet, dx, dy)
            health_state.update_actuations(u)
            adx, ady = sample_stochastic_displacement(
                droplet, dx, dy, health_state.true_health, degradation_cfg, rng
            )
            droplet = droplet.shift(adx, ady)
        path.append(droplet)
    return path, (droplet == job.goal)
