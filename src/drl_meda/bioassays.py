"""Benchmark bioassays from Section V-B (COVID-RAT, COVID-PCR) and Section VI (9x12 PCB DMFB)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from drl_meda.action_space import Box, build_actuation_pattern
from drl_meda.baselines import BaseRoutingPolicy, SensingAwareDRLPolicy
from drl_meda.config import BiochipConfig, DegradationConfig, SensingFaultConfig
from drl_meda.degradation import (
    BiochipHealthState,
    create_health_state,
    inject_fault_clusters,
    inject_inherent_defects,
    sample_actuation_overlap_displacement,
    sample_stochastic_displacement,
)
from drl_meda.sensing_faults import SenseMode, SensingChannel, make_sense_mask


@dataclass(frozen=True)
class RoutingJob:
    """Single-droplet routing task within a bioassay."""

    name: str
    start: Box
    goal: Box
    hazard_bounds: Box
    k_max: int


@dataclass
class BioassayResult:
    """Outcome of running an entire multi-job bioassay under a routing policy."""

    bioassay_name: str
    policy_name: str
    total_cycles: int
    success: bool
    job_cycles: Dict[str, int]
    job_success: Dict[str, bool]
    total_synthesis_time_s: float
    total_decision_time_s: float
    final_min_health: float
    final_mean_health: float
    false_terminations: int = 0
    mean_sense_fraction: float = 1.0
    final_true_min_health: float = 1.0
    final_true_mean_health: float = 1.0


def build_covid_rat_bioassay(chip_size: int = 30) -> Tuple[BiochipConfig, List[RoutingJob]]:
    """Representative Rapid Antigen Test (COVID-RAT) routing job sequence (Sec. V-B, Fig. 9).

    Models sample dispensing, lysis buffer mixing, conjugate interaction, detection
    zone delivery, and waste disposal across droplet sizes w, h in {3..6} so that
    DRL completion falls in the ~170-215 cycle regime of Fig. 9.
    """
    if chip_size < 30:
        raise ValueError("COVID-RAT bioassay requires chip_size >= 30.")
    s = chip_size / 30.0

    def sc(v: int) -> int:
        return int(round(v * s))

    full = Box(0, 0, chip_size - 1, chip_size - 1)
    k_lim = 2 * (chip_size + chip_size)

    def make_box(x: int, y: int, w: int, h: int) -> Box:
        x0 = min(max(0, sc(x)), chip_size - w)
        y0 = min(max(0, sc(y)), chip_size - h)
        return Box(x0, y0, x0 + w - 1, y0 + h - 1)

    jobs = [
        # Dispense swab sample (4x4) -> Mixing zone M1
        RoutingJob("RAT_Sample_to_M1", make_box(0, 14, 4, 4), make_box(12, 13, 4, 4), full, k_lim),
        # Dispense extraction buffer (4x4) -> Mixing zone M1
        RoutingJob("RAT_Buffer_to_M1", make_box(13, 0, 4, 4), make_box(12, 13, 4, 4), full, k_lim),
        # Mixed sample (6x6) -> Incubation / Conjugate pad
        RoutingJob("RAT_M1_to_Conj", make_box(11, 12, 6, 6), make_box(22, 22, 6, 6), full, k_lim),
        # Conjugate wash buffer (4x4) -> Conjugate pad
        RoutingJob("RAT_Wash_to_Conj", make_box(26, 2, 4, 4), make_box(22, 22, 4, 4), full, k_lim),
        # Complex (6x6) -> Test detection strip De1
        RoutingJob("RAT_Conj_to_De1", make_box(22, 22, 6, 6), make_box(4, 23, 6, 6), full, k_lim),
        # Control aliquot (4x4) -> Control line De2
        RoutingJob("RAT_Split_to_De2", make_box(5, 23, 4, 4), make_box(4, 3, 4, 4), full, k_lim),
        # Waste (5x5) -> Waste reservoir
        RoutingJob("RAT_De_to_Waste", make_box(4, 3, 5, 5), make_box(25, 0, 5, 5), full, k_lim),
        # Calibration check droplet (5x5) -> Detector -> Waste
        RoutingJob("RAT_Calib_to_De", make_box(0, 2, 5, 5), make_box(20, 14, 5, 5), full, k_lim),
        RoutingJob("RAT_Calib_to_Waste", make_box(20, 14, 5, 5), make_box(25, 25, 5, 5), full, k_lim),
    ]
    # Mixed sample oscillations across M1/Conj (6x6 combined droplet) -> ~185 cycles total (Fig. 9a)
    for idx in range(16):
        a = make_box(5, 7, 6, 6) if idx % 2 == 0 else make_box(20, 20, 6, 6)
        b = make_box(20, 20, 6, 6) if idx % 2 == 0 else make_box(5, 7, 6, 6)
        jobs.append(RoutingJob(f"RAT_MixLoop_{idx+1}", a, b, full, k_lim))

    return BiochipConfig(width=chip_size, height=chip_size), jobs


def build_covid_pcr_bioassay(chip_size: int = 30) -> Tuple[BiochipConfig, List[RoutingJob]]:
    """Representative PCR-based (COVID-PCR) bioassay routing job sequence (Sec. V-B, Fig. 9).

    Models sample/primer/master-mix preparation, multi-stage thermal-cycling loops
    between denaturation (hot) and annealing/extension (cool) zones, optical readout,
    and waste routing (~700-780 cycles total for DRL, matching Fig. 9).
    """
    if chip_size < 30:
        raise ValueError("COVID-PCR bioassay requires chip_size >= 30.")
    s = chip_size / 30.0

    def sc(v: int) -> int:
        return int(round(v * s))

    full = Box(0, 0, chip_size - 1, chip_size - 1)
    k_lim = 2 * (chip_size + chip_size)

    def make_box(x: int, y: int, w: int, h: int) -> Box:
        x0 = min(max(0, sc(x)), chip_size - w)
        y0 = min(max(0, sc(y)), chip_size - h)
        return Box(x0, y0, x0 + w - 1, y0 + h - 1)

    jobs: List[RoutingJob] = [
        # Reagent dispensing & mixing
        RoutingJob("PCR_Sample_to_M1", make_box(0, 5, 4, 4), make_box(12, 12, 4, 4), full, k_lim),
        RoutingJob("PCR_Primer_to_M1", make_box(0, 22, 4, 4), make_box(12, 12, 4, 4), full, k_lim),
        RoutingJob("PCR_MasterMix_to_M2", make_box(26, 5, 4, 4), make_box(14, 14, 4, 4), full, k_lim),
        RoutingJob("PCR_Enzyme_to_M2", make_box(26, 22, 4, 4), make_box(14, 14, 4, 4), full, k_lim),
        RoutingJob("PCR_Combine_M1_M2", make_box(12, 12, 6, 6), make_box(5, 14, 6, 6), full, k_lim),
    ]

    # Thermal cycling transport loops between Denaturation (21, 21), Extension (20, 4), and Annealing (3, 4)
    # Using 6x6 PCR reaction droplets over 28 thermal cycles -> ~700-760 cycles for DRL (Fig. 9b)
    hot_zone = make_box(21, 21, 6, 6)
    anneal_zone = make_box(3, 4, 6, 6)
    ext_zone = make_box(20, 4, 6, 6)
    for cycle_idx in range(28):
        jobs.append(RoutingJob(f"PCR_TC{cycle_idx+1}_ToHot", anneal_zone, hot_zone, full, k_lim))
        jobs.append(RoutingJob(f"PCR_TC{cycle_idx+1}_ToExt", hot_zone, ext_zone, full, k_lim))
        jobs.append(RoutingJob(f"PCR_TC{cycle_idx+1}_ToAnneal", ext_zone, anneal_zone, full, k_lim))

    # Post-PCR fluorescence readout & waste
    jobs.extend(
        [
            RoutingJob("PCR_To_Detector", anneal_zone, make_box(13, 23, 6, 6), full, k_lim),
            RoutingJob("PCR_To_Waste", make_box(13, 23, 6, 6), make_box(24, 0, 6, 6), full, k_lim),
        ]
    )

    return BiochipConfig(width=chip_size, height=chip_size), jobs


def build_dmfb_prototype_bioassay() -> Tuple[BiochipConfig, List[RoutingJob]]:
    """9x12 PCB DMFB bioassay (Tasks T1-T5, Fig. 12, Sec. VI-A/B).

    Grid: 12 columns (x in [0, 11]) x 9 rows (y in [0, 8]), four side reservoirs,
    1x1 electrode droplets, and max_cycles k_max = 40 per task.
    """
    W, H = 12, 9
    full = Box(0, 0, W - 1, H - 1)
    k_lim = 40

    def pt(x: int, y: int) -> Box:
        return Box(x, y, x, y)

    # T1..T5 span ~8-13 Manhattan/Chebyshev electrode steps across the 9x12 board (matching Fig. 13)
    jobs = [
        RoutingJob("T1", pt(1, 6), pt(8, 2), full, k_lim),   # D1/D2 -> M1
        RoutingJob("T2", pt(8, 2), pt(2, 7), full, k_lim),   # S1/D3 -> M2
        RoutingJob("T3", pt(2, 7), pt(10, 5), full, k_lim),  # M2/D4 -> M3
        RoutingJob("T4", pt(10, 5), pt(3, 1), full, k_lim),  # M3/D5 -> M4
        RoutingJob("T5", pt(3, 1), pt(10, 7), full, k_lim),  # S2 -> De
    ]
    cfg = BiochipConfig(
        width=W,
        height=H,
        droplet_sizes=(1,),
        allow_unit_droplet=True,
        k_max_alpha=2.0,
    )
    return cfg, jobs


def build_fig14_task_t1_scenario() -> Tuple[BiochipConfig, RoutingJob, np.ndarray]:
    """Deterministic Fig. 14(a) routing scenario on 9x12 DMFB with two degraded electrodes.

    Droplet A on left routes toward droplet B on right across two degraded electrodes
    directly on the shortest path: baseline gets stuck, DRL detours around them.
    """
    W, H = 12, 9
    full = Box(0, 0, W - 1, H - 1)
    job = RoutingJob("T1_Fig14", Box(2, 4, 2, 4), Box(9, 4, 9, 4), full, 40)
    fault_mask = np.zeros((H, W), dtype=bool)
    # Two degraded electrodes marked in red on the direct shortest path
    fault_mask[4, 5] = True
    fault_mask[4, 6] = True
    cfg = BiochipConfig(width=W, height=H, droplet_sizes=(1,), allow_unit_droplet=True)
    return cfg, job, fault_mask


def execute_bioassay(
    bioassay_name: str,
    biochip_cfg: BiochipConfig,
    jobs: List[RoutingJob],
    policy: BaseRoutingPolicy,
    degradation_cfg: DegradationConfig,
    seed: int = 42,
    fixed_fault_mask: Optional[np.ndarray] = None,
    reset_health_per_job: bool = False,
    sensing_fault_cfg: Optional[SensingFaultConfig] = None,
) -> BioassayResult:
    """Execute a multi-job bioassay with persistent MC actuation, degradation, & optional sensing faults."""
    import time

    rng = np.random.default_rng(seed)
    health_state: BiochipHealthState = create_health_state(
        biochip_cfg.width, biochip_cfg.height, degradation_cfg, rng
    )
    if fixed_fault_mask is not None:
        health_state.injected_fault_mask = np.asarray(fixed_fault_mask, dtype=bool).copy()
    elif degradation_cfg.fault_rate > 0.0:
        inject_fault_clusters(
            health_state,
            fault_rate=degradation_cfg.fault_rate,
            cluster_size=degradation_cfg.fault_cluster_size,
            rng=rng,
            exclude_endpoints=False,
            ensure_reachable=False,
        )

    if degradation_cfg.inherent_defect_rate > 0.0:
        inject_inherent_defects(
            health_state,
            defect_rate=degradation_cfg.inherent_defect_rate,
            rng=rng,
            exclude_endpoints=False,
        )

    use_sensing = sensing_fault_cfg is not None and (
        sensing_fault_cfg.enabled
        or sensing_fault_cfg.sensing_wear_weight > 0.0
        or degradation_cfg.sensing_wear_weight > 0.0
        or isinstance(policy, SensingAwareDRLPolicy)
    )
    eff_s_cfg = sensing_fault_cfg or SensingFaultConfig(enabled=False)
    wear_w = max(float(degradation_cfg.sensing_wear_weight), float(eff_s_cfg.sensing_wear_weight))
    sensing_channel: Optional[SensingChannel] = None
    if use_sensing:
        sensing_channel = SensingChannel(eff_s_cfg)
        if jobs:
            sensing_channel.reset(
                health_state=health_state,
                droplet_start=jobs[0].start,
                goal=jobs[0].goal,
                hazard_bounds=jobs[0].hazard_bounds,
                rng=rng,
                health_bits=degradation_cfg.health_bits,
            )
    if isinstance(policy, SensingAwareDRLPolicy):
        policy.reset_bioassay_state()
    if hasattr(policy, "reset_rng"):
        policy.reset_rng(seed)  # type: ignore[attr-defined]

    total_cycles = 0
    all_success = True
    job_cycles: Dict[str, int] = {}
    job_success: Dict[str, bool] = {}
    total_synth_s = 0.0
    total_dec_s = 0.0
    false_terms = 0
    total_sense_frac = 0.0

    for job in jobs:
        if reset_health_per_job:
            health_state = create_health_state(biochip_cfg.width, biochip_cfg.height, degradation_cfg, rng)
            if fixed_fault_mask is not None:
                health_state.injected_fault_mask = np.asarray(fixed_fault_mask, dtype=bool).copy()
            elif degradation_cfg.fault_rate > 0.0:
                min_fh = (
                    degradation_cfg.transition_threshold
                    if degradation_cfg.transition_mode == "threshold"
                    else 0.0
                )
                inject_fault_clusters(
                    health_state,
                    fault_rate=degradation_cfg.fault_rate,
                    cluster_size=degradation_cfg.fault_cluster_size,
                    rng=rng,
                    hazard_bounds=job.hazard_bounds,
                    droplet_start=job.start,
                    droplet_goal=job.goal,
                    exclude_endpoints=degradation_cfg.exclude_endpoints_from_faults,
                    ensure_reachable=degradation_cfg.ensure_reachable,
                    min_frontier_health=min_fh,
                )
            if degradation_cfg.inherent_defect_rate > 0.0:
                inject_inherent_defects(
                    health_state,
                    defect_rate=degradation_cfg.inherent_defect_rate,
                    rng=rng,
                    droplet_start=job.start,
                    droplet_goal=job.goal,
                    exclude_endpoints=degradation_cfg.exclude_endpoints_from_faults,
                )
            if use_sensing and sensing_channel is not None:
                sensing_channel.reset(
                    health_state=health_state,
                    droplet_start=job.start,
                    goal=job.goal,
                    hazard_bounds=job.hazard_bounds,
                    rng=rng,
                    health_bits=degradation_cfg.health_bits,
                )

        if not use_sensing or sensing_channel is None:
            h_mat = health_state.quantized_health_matrix(degradation_cfg.health_bits)
            total_synth_s += policy.prepare_job(
                h_mat, degradation_cfg.health_bits, job.start, job.goal, job.hazard_bounds
            )

            droplet = job.start
            cycles = 0
            while droplet != job.goal and cycles < job.k_max:
                h_mat = health_state.quantized_health_matrix(degradation_cfg.health_bits)
                t_dec0 = time.perf_counter()
                dx, dy = policy.select_step(
                    h_mat, degradation_cfg.health_bits, droplet, job.goal, job.hazard_bounds
                )
                total_dec_s += time.perf_counter() - t_dec0

                proposed = droplet.shift(dx, dy)
                if (dx != 0 or dy != 0) and job.hazard_bounds.contains(proposed):
                    u = build_actuation_pattern(
                        biochip_cfg.width, biochip_cfg.height, droplet, dx, dy
                    )
                    health_state.update_actuations(u)
                    adx, ady = sample_stochastic_displacement(
                        droplet, dx, dy, health_state.true_health, degradation_cfg, rng
                    )
                    droplet = droplet.shift(adx, ady)
                cycles += 1
                total_sense_frac += 1.0

            ok = droplet == job.goal
        else:
            # Clear per-job delay buffers while keeping persistent hardware/biofouling faults
            if sensing_channel.state is not None:
                sensing_channel.state.y_delay_buf.clear()
                sensing_channel.state.h_delay_buf.clear()
                sensing_channel.state.mask_delay_buf.clear()
            init_sense = make_sense_mask(
                biochip_cfg.height,
                biochip_cfg.width,
                SenseMode.FULL_SCAN,
                job.start,
                eff_s_cfg.selective_roi_margin,
                job.hazard_bounds,
            )
            readout = sensing_channel.observe(
                true_droplet=job.start,
                health_state=health_state,
                health_bits=degradation_cfg.health_bits,
                prev_estimated_droplet=job.start,
                hazard_bounds=job.hazard_bounds,
                rng=rng,
                sense_mask=init_sense,
            )
            if isinstance(policy, SensingAwareDRLPolicy):
                working_box = policy.prepare_job_with_readout(readout, job.start, job.goal, job.hazard_bounds)
            else:
                total_synth_s += policy.prepare_job(
                    readout.h_tilde, readout.health_bits, job.start, job.goal, job.hazard_bounds
                )
                working_box = readout.estimated_droplet

            droplet = job.start
            cycles = 0
            confirm_cnt = 0
            job_false_term = False
            job_completed = False
            use_coupling = bool(eff_s_cfg.enabled and eff_s_cfg.control_plane_coupling)

            while cycles < job.k_max:
                if not use_coupling and droplet == job.goal:
                    break
                t_dec0 = time.perf_counter()
                if isinstance(policy, SensingAwareDRLPolicy):
                    # Belief filter is updated once at the end of each cycle below, so skip_update=True here
                    dx, dy, sense_mode, working_box = policy.select_action_from_readout(
                        readout=readout,
                        goal=job.goal,
                        hazard_bounds=job.hazard_bounds,
                        is_first_step=True,
                    )
                else:
                    working_box = readout.estimated_droplet if use_coupling else droplet
                    dx, dy = policy.select_step(
                        readout.h_tilde, readout.health_bits, working_box, job.goal, job.hazard_bounds
                    )
                    sense_mode = (
                        SenseMode.LOCAL_ROI
                        if eff_s_cfg.selective_sensing_mode == "roi"
                        else SenseMode.FULL_SCAN
                    )
                total_dec_s += time.perf_counter() - t_dec0

                ctrl_box = working_box if use_coupling else droplet
                proposed = ctrl_box.shift(dx, dy)
                is_valid = (dx != 0 or dy != 0) and job.hazard_bounds.contains(proposed)

                if is_valid:
                    prev_true = droplet
                    u = build_actuation_pattern(biochip_cfg.width, biochip_cfg.height, ctrl_box, dx, dy)
                    health_state.update_actuations(u)
                    if ctrl_box == droplet:
                        adx, ady = sample_stochastic_displacement(
                            droplet, dx, dy, health_state.true_health, degradation_cfg, rng
                        )
                    else:
                        adx, ady = sample_actuation_overlap_displacement(
                            droplet, u, dx, dy, health_state.true_health, degradation_cfg, rng
                        )
                    droplet = droplet.shift(adx, ady)
                    sensing_channel.update_post_step(prev_true, droplet, rng)

                if (
                    eff_s_cfg.require_goal_sense_confirmation
                    and sense_mode == SenseMode.SKIP
                    and (proposed == job.goal or ctrl_box == job.goal)
                ):
                    sense_mode = SenseMode.LOCAL_ROI

                roi_center = proposed if is_valid else ctrl_box
                sense_mask = make_sense_mask(
                    biochip_cfg.height,
                    biochip_cfg.width,
                    sense_mode,
                    roi_center,
                    eff_s_cfg.selective_roi_margin,
                    job.hazard_bounds,
                )
                goal_requested_sensed = (sense_mode != SenseMode.SKIP) and bool(
                    np.any(sense_mask[job.goal.ya : job.goal.yb + 1, job.goal.xa : job.goal.xb + 1])
                )
                total_sense_frac += float(np.mean(sense_mask))
                if wear_w > 0.0:
                    health_state.update_sensing_wear(sense_mask, wear_w)

                readout = sensing_channel.observe(
                    true_droplet=droplet,
                    health_state=health_state,
                    health_bits=degradation_cfg.health_bits,
                    prev_estimated_droplet=ctrl_box,
                    hazard_bounds=job.hazard_bounds,
                    rng=rng,
                    sense_mask=sense_mask,
                )
                cycles += 1

                if (
                    isinstance(policy, SensingAwareDRLPolicy)
                    and policy.use_belief_filter
                    and policy._belief_filter is not None
                ):
                    est_check = policy._belief_filter.update(readout, dx, dy, is_valid)
                else:
                    est_check = readout.estimated_droplet

                if use_coupling:
                    if est_check == job.goal:
                        if (not eff_s_cfg.require_goal_sense_confirmation) or goal_requested_sensed:
                            confirm_cnt += 1
                    else:
                        confirm_cnt = 0
                    if confirm_cnt >= max(1, int(eff_s_cfg.confirm_goal_steps)):
                        job_completed = True
                        if droplet != job.goal:
                            job_false_term = True
                            false_terms += 1
                        break

            if use_coupling:
                ok = job_completed and (droplet == job.goal) and (not job_false_term)
            else:
                ok = (droplet == job.goal) and (not job_false_term)

        job_cycles[job.name] = cycles
        job_success[job.name] = ok
        total_cycles += cycles
        if not ok:
            all_success = False

    sensed = health_state.sensed_health
    true_h = health_state.true_health
    return BioassayResult(
        bioassay_name=bioassay_name,
        policy_name=policy.name,
        total_cycles=total_cycles,
        success=all_success,
        job_cycles=job_cycles,
        job_success=job_success,
        total_synthesis_time_s=total_synth_s,
        total_decision_time_s=total_dec_s,
        final_min_health=float(np.min(sensed)),
        final_mean_health=float(np.mean(sensed)),
        false_terminations=false_terms,
        mean_sense_fraction=total_sense_frac / float(max(1, total_cycles)),
        final_true_min_health=float(np.min(true_h)),
        final_true_mean_health=float(np.mean(true_h)),
    )
