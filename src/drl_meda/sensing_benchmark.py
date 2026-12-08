"""Unified 10-scenario sensing-fault benchmark runner, metrics aggregation, and plotting."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from drl_meda.action_space import Box
from drl_meda.baselines import BaseRoutingPolicy, SensingAwareDRLPolicy
from drl_meda.bioassays import (
    BioassayResult,
    RoutingJob,
    execute_bioassay,
)
from drl_meda.config import BiochipConfig, DegradationConfig, RewardConfig, SensingFaultConfig
from drl_meda.env import MEDARoutingEnv
from drl_meda.sensing_faults import (
    BENCHMARK_SCENARIO_NAMES,
    SenseMode,
    make_fault_preset,
)


def evaluate_policy_on_scenario(
    policy: BaseRoutingPolicy,
    scenario_name: str,
    biochip_cfg: BiochipConfig,
    degradation_cfg: DegradationConfig,
    n_episodes: int = 100,
    seed: int = 2026,
    localizer_mode: str = "template_match",
    sensing_cfg_override: Optional[SensingFaultConfig] = None,
) -> Dict[str, float]:
    """Evaluate a routing policy on a single sensing-fault scenario with matched episode seeds."""
    s_cfg = sensing_cfg_override or make_fault_preset(scenario_name, localizer_mode=localizer_mode)
    is_sensing_drl = isinstance(policy, SensingAwareDRLPolicy)
    use_belief = is_sensing_drl and policy.use_belief_filter
    active_sensing = is_sensing_drl and policy.active_sensing
    if hasattr(policy, "reset_rng"):
        policy.reset_rng(seed)  # type: ignore[attr-defined]

    # Instantiate env without internal belief filter (policy owns its own belief/GRU state)
    env = MEDARoutingEnv(
        biochip_cfg=biochip_cfg,
        degradation_cfg=degradation_cfg,
        reward_cfg=RewardConfig(),
        unified_obs_size=None,
        seed=seed,
        sensing_fault_cfg=s_cfg,
        use_belief_filter=False,
        active_sensing=active_sensing,
        always_emit_readout=is_sensing_drl,
    )

    successes: List[float] = []
    cycles_list: List[int] = []
    false_terms: List[float] = []
    loc_errs: List[float] = []
    sense_fracs: List[float] = []
    final_healths: List[float] = []
    dec_times_ms: List[float] = []
    synth_times_ms: List[float] = []

    for ep in range(n_episodes):
        _, _ = env.reset(seed=seed + ep * 97)
        t_synth0 = time.perf_counter()
        if is_sensing_drl:
            policy.reset_bioassay_state()
            if env.last_readout is not None:
                est_box = policy.prepare_job_with_readout(
                    env.last_readout, env.droplet_start, env.goal, env.hazard_bounds
                )
                if use_belief:
                    env.estimated_droplet = est_box
            else:
                policy.prepare_job(
                    env.health_state.quantized_health_matrix(degradation_cfg.health_bits),
                    degradation_cfg.health_bits,
                    env.droplet_start,
                    env.goal,
                    env.hazard_bounds,
                )
        else:
            h_init = (
                env.last_readout.h_tilde
                if env.last_readout is not None
                else env.health_state.quantized_health_matrix(degradation_cfg.health_bits)
            )
            h_bits = env.last_readout.health_bits if env.last_readout is not None else degradation_cfg.health_bits
            policy.prepare_job(h_init, h_bits, env.droplet_start, env.goal, env.hazard_bounds)
        synth_times_ms.append((time.perf_counter() - t_synth0) * 1000.0)

        terminated = False
        truncated = False
        info: Dict[str, Any] = {}
        step_idx = 0
        bf_confirm_count = 0
        bf_loc_err_sum = 0
        while not (terminated or truncated):
            t0 = time.perf_counter()
            if is_sensing_drl and env.last_readout is not None:
                dx, dy, sense_mode, working_box = policy.select_action_from_readout(
                    readout=env.last_readout,
                    goal=env.goal,
                    hazard_bounds=env.hazard_bounds,
                    is_first_step=True,
                )
                if use_belief:
                    env.estimated_droplet = working_box
            else:
                h_cur = (
                    env.last_readout.h_tilde
                    if env.last_readout is not None
                    else env.health_state.quantized_health_matrix(degradation_cfg.health_bits)
                )
                h_bits = env.last_readout.health_bits if env.last_readout is not None else degradation_cfg.health_bits
                working_box = env.estimated_droplet if (s_cfg.enabled and s_cfg.control_plane_coupling) else env.droplet
                dx, dy = policy.select_step(h_cur, h_bits, working_box, env.goal, env.hazard_bounds)
                sense_mode = (
                    SenseMode.LOCAL_ROI
                    if s_cfg.selective_sensing_mode == "roi"
                    else SenseMode.FULL_SCAN
                )
            dec_times_ms.append((time.perf_counter() - t0) * 1000.0)

            # Map (dx, dy) back to discrete Action index for env.step; preserve sense_mode for ROI policies
            act_dir = _delta_to_action_int(dx, dy)
            action_arg: Any = (act_dir, int(sense_mode)) if (active_sensing or is_sensing_drl) else act_dir
            _, _, terminated, truncated, info = env.step(action_arg)

            # Update policy's belief filter once after observing post-step readout
            if (
                is_sensing_drl
                and use_belief
                and policy._belief_filter is not None
                and env.last_readout is not None
            ):
                int_dx, int_dy = info.get("intended_delta", (0, 0))
                valid = bool(info.get("valid_action", True))
                est_after = policy._belief_filter.update(env.last_readout, int_dx, int_dy, valid)
                env.estimated_droplet = est_after
                bf_loc_err_sum += est_after.manhattan_to(env.droplet)
                # Re-check controller termination using filtered belief estimate (avoids raw-sensor false terms!)
                if s_cfg.enabled and s_cfg.control_plane_coupling:
                    goal_req = bool(info.get("goal_requested_sensed", True))
                    confirm_needed = max(1, int(s_cfg.confirm_goal_steps))
                    if est_after == env.goal:
                        if (not s_cfg.require_goal_sense_confirmation) or goal_req:
                            bf_confirm_count += 1
                        else:
                            bf_confirm_count = 0
                        if bf_confirm_count >= confirm_needed:
                            env._ctrl_terminated = True
                            terminated = True
                            if env.droplet == env.goal:
                                env._false_termination = False
                                info["is_success"] = True
                                info["false_termination"] = False
                            else:
                                env._false_termination = True
                                info["is_success"] = False
                                info["false_termination"] = True
                        else:
                            env._ctrl_terminated = False
                            env._false_termination = False
                            info["false_termination"] = False
                            info["is_success"] = False
                            terminated = False
                            if env.cycle >= env.k_max:
                                truncated = True
                    else:
                        bf_confirm_count = 0
                        if terminated:
                            # Belief filter rejected raw-sensor arrival -> keep running or timeout!
                            env._ctrl_terminated = False
                            env._false_termination = False
                            env._goal_confirm_count = 0
                            info["false_termination"] = False
                            info["is_success"] = False
                            terminated = False
                            if env.cycle >= env.k_max:
                                truncated = True
            step_idx += 1

        successes.append(1.0 if info.get("is_success", False) else 0.0)
        cycles_list.append(int(info.get("cycle", step_idx)))
        false_terms.append(1.0 if info.get("false_termination", False) else 0.0)
        if use_belief and step_idx > 0:
            loc_errs.append(float(bf_loc_err_sum) / float(step_idx))
        else:
            loc_errs.append(float(info.get("mean_localization_l1_err", 0.0)))
        sense_fracs.append(float(info.get("mean_sense_fraction", 1.0)))
        final_healths.append(float(info.get("mean_true_health", 1.0)))

    return {
        "success_rate": float(np.mean(successes)),
        "mean_cycles": float(np.mean(cycles_list)),
        "std_cycles": float(np.std(cycles_list)),
        "false_term_rate": float(np.mean(false_terms)),
        "timeout_rate": float(max(0.0, 1.0 - np.mean(successes) - np.mean(false_terms))),
        "mean_loc_err": float(np.mean(loc_errs)),
        "mean_sense_frac": float(np.mean(sense_fracs)),
        "mean_final_health": float(np.mean(final_healths)),
        "mean_synth_ms": float(np.mean(synth_times_ms)) if synth_times_ms else 0.0,
        "mean_decision_ms": float(np.mean(dec_times_ms)) if dec_times_ms else 0.0,
        "p99_decision_ms": float(np.percentile(dec_times_ms, 99)) if dec_times_ms else 0.0,
    }


def _delta_to_action_int(dx: int, dy: int) -> int:
    """Convert signed displacement (dx, dy) into Action enum integer (0..7)."""
    sx = 1 if dx > 0 else (-1 if dx < 0 else 0)
    sy = 1 if dy > 0 else (-1 if dy < 0 else 0)
    mapping = {
        (0, 1): 0,   # N
        (0, -1): 1,  # S
        (1, 0): 2,   # E
        (-1, 0): 3,  # W
        (1, 1): 4,   # NE
        (-1, 1): 5,  # NW
        (1, -1): 6,  # SE
        (-1, -1): 7, # SW
    }
    return mapping.get((sx, sy), 0)


def run_benchmark_matrix(
    policies: Sequence[BaseRoutingPolicy],
    biochip_cfg: BiochipConfig,
    degradation_cfg: DegradationConfig,
    scenario_names: Sequence[str] = BENCHMARK_SCENARIO_NAMES,
    n_episodes: int = 80,
    seed: int = 2026,
    localizer_mode: str = "template_match",
    verbose: bool = True,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Run all policies across all sensing-fault scenarios and return nested metrics dictionary."""
    results: Dict[str, Dict[str, Dict[str, float]]] = {}
    for pol in policies:
        results[pol.name] = {}
        if verbose:
            print(f"\n--- Benchmarking policy: {pol.name} ---")
        for sc in scenario_names:
            metrics = evaluate_policy_on_scenario(
                policy=pol,
                scenario_name=sc,
                biochip_cfg=biochip_cfg,
                degradation_cfg=degradation_cfg,
                n_episodes=n_episodes,
                seed=seed,
                localizer_mode=localizer_mode,
            )
            results[pol.name][sc] = metrics
            if verbose:
                print(
                    f"  {sc:<26s} succ={metrics['success_rate']*100:5.1f}% "
                    f"cyc={metrics['mean_cycles']:5.1f} "
                    f"ft={metrics['false_term_rate']*100:4.1f}% "
                    f"sense={metrics['mean_sense_frac']*100:5.1f}% "
                    f"lat={metrics['mean_decision_ms']:4.2f}ms"
                )
    return results


def evaluate_bioassay_under_sensing_faults(
    bioassay_name: str,
    biochip_cfg: BiochipConfig,
    jobs: List[RoutingJob],
    policies: Sequence[BaseRoutingPolicy],
    degradation_cfg: DegradationConfig,
    sensing_fault_cfg: SensingFaultConfig,
    n_trials: int = 25,
    seed: int = 500,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Run multi-trial bioassay evaluation under persistent sensing faults & sensing wear."""
    out: Dict[str, Dict[str, np.ndarray]] = {}
    for pol in policies:
        cycles_l: List[int] = []
        succ_l: List[bool] = []
        job_succ_rate_l: List[float] = []
        all_job_cycles_l: List[int] = []
        all_job_succ_l: List[bool] = []
        ft_l: List[int] = []
        sense_l: List[float] = []
        true_h_l: List[float] = []
        dec_l: List[float] = []
        for trial in range(n_trials):
            res: BioassayResult = execute_bioassay(
                bioassay_name=bioassay_name,
                biochip_cfg=biochip_cfg,
                jobs=jobs,
                policy=pol,
                degradation_cfg=degradation_cfg,
                seed=seed + trial,
                sensing_fault_cfg=sensing_fault_cfg,
            )
            cycles_l.append(res.total_cycles)
            succ_l.append(res.success)
            js_vals = list(res.job_success.values())
            jc_vals = list(res.job_cycles.values())
            job_succ_rate_l.append(float(np.mean(js_vals)) if js_vals else 0.0)
            all_job_succ_l.extend(js_vals)
            all_job_cycles_l.extend(jc_vals)
            ft_l.append(res.false_terminations)
            sense_l.append(res.mean_sense_fraction)
            true_h_l.append(res.final_true_mean_health)
            dec_l.append(res.total_decision_time_s)
        out[pol.name] = {
            "cycles": np.asarray(cycles_l, dtype=np.int32),
            "success": np.asarray(succ_l, dtype=bool),
            "job_success_rate": np.asarray(job_succ_rate_l, dtype=np.float64),
            "all_job_cycles": np.asarray(all_job_cycles_l, dtype=np.int32),
            "all_job_success": np.asarray(all_job_succ_l, dtype=bool),
            "false_terminations": np.asarray(ft_l, dtype=np.int32),
            "mean_sense_fraction": np.asarray(sense_l, dtype=np.float64),
            "final_true_mean_health": np.asarray(true_h_l, dtype=np.float64),
            "decision_time_s": np.asarray(dec_l, dtype=np.float64),
        }
        print(
            f"  [{bioassay_name}] {pol.name:<22s} assay_succ={np.mean(succ_l)*100:5.1f}% "
            f"job_succ={np.mean(job_succ_rate_l)*100:5.1f}% "
            f"cyc={np.mean(cycles_l):6.1f} ft={np.mean(ft_l):.2f} "
            f"sense={np.mean(sense_l)*100:5.1f}% true_h={np.mean(true_h_l):.3f}"
        )
    return out


def format_markdown_table(
    results: Dict[str, Dict[str, Dict[str, float]]],
    scenario_names: Sequence[str] = BENCHMARK_SCENARIO_NAMES,
) -> str:
    """Format benchmark results into a clean GitHub-flavored Markdown comparison table."""
    policies = list(results.keys())
    lines: List[str] = []
    lines.append("### Success Rate (%) Across 10 Sensing-Fault Scenarios\n")
    header = "| Scenario | " + " | ".join(policies) + " |"
    sep = "|---|" + "|".join(["---:" for _ in policies]) + "|"
    lines.extend([header, sep])

    for sc in scenario_names:
        row = f"| `{sc}` | " + " | ".join(
            f"{results[p][sc]['success_rate'] * 100:.1f}%" for p in policies
        ) + " |"
        lines.append(row)

    # Macro averages (all 10 scenarios + faulty 9 scenarios)
    fault_scenarios = [s for s in scenario_names if s != "01_clean"]
    lines.append(
        "| **Mean (All 10)** | "
        + " | ".join(
            f"**{np.mean([results[p][s]['success_rate'] for s in scenario_names]) * 100:.1f}%**"
            for p in policies
        )
        + " |"
    )
    if fault_scenarios:
        lines.append(
            "| **Mean (9 Faulty)** | "
            + " | ".join(
                f"**{np.mean([results[p][s]['success_rate'] for s in fault_scenarios]) * 100:.1f}%**"
                for p in policies
            )
            + " |"
        )

    lines.append("\n### Aggregate Operational Metrics (Averaged Over 9 Faulty Scenarios)\n")
    lines.append(
        "| Method | Faulty Succ. (%) | Mean Cycles | False-Term (%) | Sense Frac (%) | Final Health | Latency (ms) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    target_sc = fault_scenarios or list(scenario_names)
    for p in policies:
        sr = np.mean([results[p][s]["success_rate"] for s in target_sc]) * 100.0
        cy = np.mean([results[p][s]["mean_cycles"] for s in target_sc])
        ft = np.mean([results[p][s]["false_term_rate"] for s in target_sc]) * 100.0
        sf = np.mean([results[p][s]["mean_sense_frac"] for s in target_sc]) * 100.0
        fh = np.mean([results[p][s]["mean_final_health"] for s in target_sc])
        lat = np.mean([results[p][s]["mean_decision_ms"] for s in target_sc])
        lines.append(f"| {p} | {sr:.1f}% | {cy:.1f} | {ft:.1f}% | {sf:.1f}% | {fh:.3f} | {lat:.2f} |")

    return "\n".join(lines) + "\n"


def save_benchmark_json(results: Dict[str, Any], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    return path


def plot_method_scenario_heatmap(
    results: Dict[str, Dict[str, Dict[str, float]]],
    output_path: str | Path,
    scenario_names: Sequence[str] = BENCHMARK_SCENARIO_NAMES,
    metric: str = "success_rate",
    title: str = "Routing Success Rate (%) Across MEDA Sensing-Fault Scenarios",
) -> Path:
    """Plot publication-style Methods x Scenarios heatmap."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    policies = list(results.keys())
    mat = np.zeros((len(policies), len(scenario_names)), dtype=np.float64)
    scale = 100.0 if metric in ("success_rate", "false_term_rate", "timeout_rate", "mean_sense_frac") else 1.0
    for i, p in enumerate(policies):
        for j, sc in enumerate(scenario_names):
            mat[i, j] = results[p][sc][metric] * scale

    fig, ax = plt.subplots(figsize=(max(9.5, 1.05 * len(scenario_names)), max(3.6, 0.65 * len(policies) + 1.6)))
    cmap = "RdYlGn" if metric == "success_rate" else "YlOrRd"
    vmin, vmax = (0.0, 100.0) if scale == 100.0 else (float(mat.min()), float(mat.max()))
    im = ax.imshow(mat, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)

    short_labels = [s.split("_", 1)[1].replace("_", "\n") if "_" in s else s for s in scenario_names]
    ax.set_xticks(np.arange(len(scenario_names)), short_labels, fontsize=8.5)
    ax.set_yticks(np.arange(len(policies)), policies, fontsize=9.5)
    ax.set_title(title, fontsize=11, pad=10)

    for i in range(len(policies)):
        for j in range(len(scenario_names)):
            val = mat[i, j]
            txt = f"{val:.1f}%" if scale == 100.0 else f"{val:.1f}"
            color = "white" if (metric == "success_rate" and (val < 30.0 or val > 85.0)) else "black"
            ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=8.5, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Success Rate (%)" if metric == "success_rate" else metric)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def plot_failure_breakdown(
    results: Dict[str, Dict[str, Dict[str, float]]],
    policy_name: str,
    output_path: str | Path,
    scenario_names: Sequence[str] = BENCHMARK_SCENARIO_NAMES,
) -> Path:
    """Stacked bar breakdown of Success vs False-Termination vs Timeout for a single policy."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    succ = [results[policy_name][s]["success_rate"] * 100.0 for s in scenario_names]
    ft = [results[policy_name][s]["false_term_rate"] * 100.0 for s in scenario_names]
    to = [results[policy_name][s]["timeout_rate"] * 100.0 for s in scenario_names]
    x = np.arange(len(scenario_names))
    short_labels = [s.split("_", 1)[1].replace("_", "\n") if "_" in s else s for s in scenario_names]

    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    ax.bar(x, succ, label="Success", color="tab:green", alpha=0.88)
    ax.bar(x, ft, bottom=succ, label="False Termination (Premature Stop)", color="tab:red", alpha=0.88)
    ax.bar(x, to, bottom=np.array(succ) + np.array(ft), label="Timeout / Stall Loop", color="tab:orange", alpha=0.88)
    ax.set_xticks(x, short_labels, fontsize=8.5)
    ax.set_ylabel("Episodes (%)")
    ax.set_ylim(0, 105)
    ax.set_title(f"Failure Mode Breakdown Under MEDA Sensing Faults — {policy_name}")
    ax.legend(loc="lower left", fontsize=8.5)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def plot_sensing_training_curves(
    histories_dict: Dict[str, Dict[str, List[float]]],
    output_path: str | Path,
    title: str = "Sensing-Fault-Aware DRL Training Dynamics",
) -> Path:
    """Plot appropriately scaled 2x2 comparative training curves across B1, M1-M4."""
    from matplotlib.ticker import MaxNLocator

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2))

    palette = {
        "B1": ("#ff7f0e", "o", "--"),
        "M1": ("#2ca02c", "s", "-"),
        "M2": ("#d62728", "^", "-."),
        "M3": ("#9467bd", "D", "-"),
        "M4": ("#1f77b4", "P", "-"),
    }

    all_succ: List[float] = []
    all_cyc: List[float] = []
    all_score: List[float] = []
    for name, d in histories_dict.items():
        ep = np.asarray(d["epoch"])
        succ = np.asarray(d["success_rate"]) * 100.0
        cyc = np.asarray(d["mean_cycles"])
        score = np.asarray(d["mean_score"])
        all_succ.extend(succ.tolist())
        all_cyc.extend(cyc.tolist())
        all_score.extend(score.tolist())
        color, marker, ls = palette.get(name, ("tab:gray", "o", "-"))

        axes[0, 0].plot(ep, succ, marker=marker, ls=ls, color=color, lw=2.0, markersize=6, label=name)
        axes[0, 1].plot(ep, cyc, marker=marker, ls=ls, color=color, lw=2.0, markersize=6, label=name)
        axes[1, 0].plot(ep, score, marker=marker, ls=ls, color=color, lw=2.0, markersize=6, label=name)

        if "mean_sense_frac" in d:
            sf = np.asarray(d["mean_sense_frac"]) * 100.0
            axes[1, 1].plot(ep, sf, marker=marker, ls=ls, color=color, lw=1.9, markersize=5, label=f"{name} Sense%")

    # Panel (0,0): Success Rate
    ax = axes[0, 0]
    y_lo = max(0.0, float(min(all_succ)) - 8.0) if all_succ else 0.0
    ax.set_ylim(y_lo, 105.0)
    ax.set_title("Eval Success Rate (%)")
    ax.set_ylabel("Success Rate (%)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5, ncol=2, loc="lower right")

    # Panel (0,1): Mean Cycles
    ax = axes[0, 1]
    ax.set_ylim(0.0, (max(all_cyc) * 1.25) if all_cyc else 50.0)
    ax.set_title("Mean Routing Cycles (Lower = Faster)")
    ax.set_ylabel("Clock Cycles")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5, ncol=3, loc="upper right")

    # Panel (1,0): Mean Episode Score
    ax = axes[1, 0]
    if all_score:
        pad = max(2.0, 0.18 * (max(all_score) - min(all_score)))
        ax.set_ylim(min(all_score) - pad, max(all_score) + pad)
    ax.set_title("Mean Episode Return (Score)")
    ax.set_xlabel("Training Epoch")
    ax.set_ylabel("Episode Return")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5, ncol=2, loc="lower right")

    # Panel (1,1): Sensing Fraction & Aux Fault Loss
    ax = axes[1, 1]
    ax.set_ylim(0.0, 112.0)
    ax.set_title("Selective Sensing Fraction (%) & Aux Fault BCE Loss")
    ax.set_xlabel("Training Epoch")
    ax.set_ylabel("Array Sensed per Cycle (%)")
    ax.grid(True, alpha=0.3)
    ax2 = ax.twinx()
    aux_plotted = False
    for name in ("M3", "M4"):
        if name in histories_dict and "aux_loss" in histories_dict[name]:
            ep = np.asarray(histories_dict[name]["epoch"])
            aux = np.asarray(histories_dict[name]["aux_loss"])
            mask = ep >= 1
            if np.any(mask) and float(aux[mask].max()) > 0.0:
                color = palette[name][0]
                ax2.plot(ep[mask], aux[mask], ls=":", marker="x", color=color, lw=1.8, label=f"{name} Aux BCE")
                aux_plotted = True
    if aux_plotted:
        ax2.set_ylabel("Aux Fault BCE Loss")
        ax2.set_ylim(0.0, 0.85)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=7.6, ncol=2, loc="center left")
    else:
        ax.legend(fontsize=8.5, loc="center left")

    for row in axes:
        for sub_ax in row:
            sub_ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def plot_sensing_bioassay_cdf(
    rat_data: Dict[str, Dict[str, np.ndarray]],
    pcr_data: Dict[str, Dict[str, np.ndarray]],
    output_path: str | Path,
    title: str = "COVID-RAT & COVID-PCR Completion Under Unified Sensing Faults + Sensing Wear",
) -> Path:
    """Plot 2x2 bioassay completion CDFs: per-job linear CDF (top) + full-assay log-x CDF (bottom)."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.0))

    styles = [
        ("#1f77b4", "-", "o", 2.0),
        ("#ff7f0e", "--", "s", 2.0),
        ("#2ca02c", "-.", "^", 2.1),
        ("#d62728", ":", "v", 2.0),
        ("#9467bd", "-", "D", 2.2),
        ("#8c564b", "--", "P", 2.0),
        ("#e377c2", "-.", "*", 2.1),
        ("#17becf", "-", "X", 2.2),
    ]

    for col, (sub_title, data) in enumerate((("COVID-RAT (25 Jobs)", rat_data), ("COVID-PCR (91 Jobs)", pcr_data))):
        ax_job = axes[0, col]
        ax_assay = axes[1, col]

        # Top row: Per-job completion CDF (linear k in [1 .. max_job_k])
        has_job_data = all("all_job_cycles" in v and "all_job_success" in v for v in data.values())
        if has_job_data:
            max_jk = int(max(int(v["all_job_cycles"].max()) for v in data.values()))
            jk_grid = np.arange(1, min(max_jk + 2, 125))
            for idx, (name, m) in enumerate(data.items()):
                jc = m["all_job_cycles"]
                js = m["all_job_success"]
                cdf_j = np.array([np.mean((jc <= k) & js) for k in jk_grid])
                col_c, ls, mk, lw = styles[idx % len(styles)]
                ax_job.plot(
                    jk_grid,
                    cdf_j * 100.0,
                    color=col_c,
                    linestyle=ls,
                    linewidth=lw,
                    marker=mk,
                    markevery=max(1, len(jk_grid) // 10),
                    markersize=4.5,
                    label=f"{name} ({np.mean(js)*100:.1f}%)",
                )
            ax_job.set_title(f"{sub_title} — Individual Job Completion CDF")
            ax_job.set_xlabel("Per-Job Clock Cycles (k)")
            ax_job.set_ylabel("Jobs Completed (%)")
            ax_job.set_ylim(-2.0, 105.0)
            ax_job.grid(True, alpha=0.3)
            job_loc = "lower right" if col == 0 else "upper left"
            ax_job.legend(fontsize=7.4, loc=job_loc, ncol=1 if col == 0 else 2, framealpha=0.92)

        # Bottom row: Full-assay completion CDF (log-x axis + micro-stagger for 0% overlap visibility)
        all_c = np.concatenate([v["cycles"] for v in data.values()])
        c_min = max(10, int(all_c.min() * 0.9))
        c_max = int(all_c.max() * 1.1)
        k_grid = np.unique(np.round(np.geomspace(c_min, c_max, 250)).astype(int))
        zero_idx = 0
        for idx, (name, m) in enumerate(data.items()):
            c = m["cycles"]
            succ = m["success"]
            cdf = np.array([np.mean((c <= k) & succ) for k in k_grid]) * 100.0
            col_c, ls, mk, lw = styles[idx % len(styles)]
            if float(cdf.max()) == 0.0:
                cdf = cdf + 0.65 * zero_idx
                zero_idx += 1
            ax_assay.plot(
                k_grid,
                cdf,
                color=col_c,
                linestyle=ls,
                linewidth=lw,
                marker=mk,
                markevery=max(1, len(k_grid) // 8),
                markersize=4.5,
                alpha=0.92,
                label=f"{name} ({np.mean(succ)*100:.0f}%)",
            )
        ax_assay.set_xscale("log")
        ax_assay.set_title(f"{sub_title} — Full-Assay All-or-Nothing CDF (Log Scale)")
        ax_assay.set_xlabel("Total Assay Clock Cycles (k, log scale)")
        ax_assay.set_ylabel("Full Assays Passed (%)")
        ax_assay.set_ylim(-2.5, 105.0)
        ax_assay.grid(True, which="both", alpha=0.25)
        ax_assay.legend(fontsize=7.6, loc="upper left")

    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def _pareto_frontier_indices(xs: np.ndarray, ys: np.ndarray, minimize_x: bool) -> List[int]:
    """Return sorted indices of non-dominated Pareto-optimal points (maximizing y)."""
    order = np.argsort(xs) if minimize_x else np.argsort(-xs)
    frontier: List[int] = []
    best_y = -1e18
    for idx in order:
        if ys[idx] > best_y + 1e-9:
            frontier.append(int(idx))
            best_y = float(ys[idx])
    return frontier


def plot_lifetime_pareto(
    pareto_entries: Sequence[Dict[str, Any]],
    output_path: str | Path,
    title: str = "Sensing Wear & Chip Lifetime vs. Routing Reliability Pareto Frontier",
) -> Path:
    """Plot clean two-panel Pareto frontier using color/marker-coded legend (upper-right = best)."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 5.0))

    method_styles = {
        "B0_Vanilla_Elfar": ("#1f77b4", "o", 105),
        "B1_DR_CNN": ("#ff7f0e", "s", 105),
        "M1_Belief_CNN": ("#2ca02c", "^", 115),
        "M2_GRU_Asym": ("#d62728", "v", 115),
        "M3_Hybrid_All": ("#9467bd", "D", 105),
        "M4_Active_Hybrid": ("#8c564b", "P", 125),
        "Baseline": ("#e377c2", "*", 170),
        "M3_Static_ROI": ("#17becf", "X", 130),
    }
    fallback_colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#17becf"]
    fallback_markers = ["o", "s", "^", "v", "D", "P", "*", "X"]

    # Panel 1: Single-job sensing overhead (inverted so right = less wear) vs faulty success rate
    p1_entries = [e for e in pareto_entries if "faulty_success_rate" in e or "job_success_rate" in e]
    if not p1_entries:
        p1_entries = list(pareto_entries)
    xs1 = np.array([e.get("single_sense_frac", e["mean_sense_frac"]) * 100.0 for e in p1_entries])
    ys1 = np.array([e.get("faulty_success_rate", e.get("job_success_rate", e["success_rate"])) * 100.0 for e in p1_entries])

    handles = []
    labels = []
    for idx, (entry, x, y) in enumerate(zip(p1_entries, xs1, ys1)):
        name = entry["label"]
        col, mk, sz = method_styles.get(
            name, (fallback_colors[idx % len(fallback_colors)], fallback_markers[idx % len(fallback_markers)], 105)
        )
        sc = ax1.scatter(x, y, s=sz, color=col, marker=mk, edgecolors="black", linewidths=0.75, zorder=4, label=name)
        handles.append(sc)
        labels.append(name)

    f1 = _pareto_frontier_indices(xs1, ys1, minimize_x=True)
    if len(f1) >= 2:
        (f1_line,) = ax1.plot(xs1[f1], ys1[f1], "--", color="#111111", lw=1.6, zorder=3, label="Pareto Frontier")
        handles.append(f1_line)
        labels.append("Pareto Frontier")

    # Orient x-axis from 108% (left, full scan) down to -4% (right, zero wear) so upper-right = best!
    ax1.set_xlim(108.0, max(-6.0, float(xs1.min()) - 10.0))
    y1_lo = max(0.0, float(ys1.min()) - 6.0)
    ax1.set_ylim(y1_lo, min(102.0, float(ys1.max()) + 6.0))
    ax1.set_xlabel("Array Sensed per Cycle (%)  [Lower Wear →]")
    ax1.set_ylabel("Single-Job Faulty Success Rate (%)  [↑ Higher]")
    ax1.set_title("Single-Job Benchmark: Sensing Cost vs. Reliability")
    ax1.grid(True, alpha=0.3)

    # Panel 2: Multi-job COVID-RAT remaining chip health vs per-job completion rate
    xs2 = np.array([e["final_true_mean_health"] for e in pareto_entries])
    ys2 = np.array([e.get("job_success_rate", e["success_rate"]) * 100.0 for e in pareto_entries])

    for idx, (entry, x, y) in enumerate(zip(pareto_entries, xs2, ys2)):
        name = entry["label"]
        col, mk, sz = method_styles.get(
            name, (fallback_colors[idx % len(fallback_colors)], fallback_markers[idx % len(fallback_markers)], 105)
        )
        ax2.scatter(x, y, s=sz, color=col, marker=mk, edgecolors="black", linewidths=0.75, zorder=4)

    f2 = _pareto_frontier_indices(xs2, ys2, minimize_x=False)
    if len(f2) >= 2:
        ax2.plot(xs2[f2], ys2[f2], "--", color="#111111", lw=1.6, zorder=3)
    elif len(f2) == 1:
        opt_sc = ax2.scatter(
            [xs2[f2[0]]],
            [ys2[f2[0]]],
            s=280,
            facecolors="none",
            edgecolors="#111111",
            linewidths=1.8,
            zorder=5,
            label="Pareto-Dominant Optimum",
        )
        handles.append(opt_sc)
        labels.append("Pareto-Dominant Optimum")

    x2_pad = max(0.012, 0.09 * float(xs2.max() - xs2.min()))
    ax2.set_xlim(float(xs2.min()) - x2_pad, min(1.0, float(xs2.max()) + x2_pad))
    ax2.set_ylim(max(0.0, float(ys2.min()) - 6.0), 104.0)
    ax2.set_xlabel("Final Mean True MC Health  [Higher Lifetime →]")
    ax2.set_ylabel("COVID-RAT Job Completion Rate (%)  [↑ Higher]")
    ax2.set_title("COVID-RAT Bioassay: Chip Lifetime vs. Job Reliability")
    ax2.grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=12, y=0.98)
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=5,
        fontsize=8.6,
        frameon=True,
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.tight_layout(rect=(0.0, 0.11, 1.0, 0.94))
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path
