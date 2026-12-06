"""Benchmark bioassays from Section V-B (COVID-RAT, COVID-PCR) and Section VI (9x12 PCB DMFB)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from drl_meda.action_space import Box, build_actuation_pattern
from drl_meda.baselines import BaseRoutingPolicy
from drl_meda.config import BiochipConfig, DegradationConfig
from drl_meda.degradation import (
    BiochipHealthState,
    create_health_state,
    inject_fault_clusters,
    inject_inherent_defects,
    sample_stochastic_displacement,
)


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
) -> BioassayResult:
    """Execute a multi-job bioassay with persistent MC actuation & degradation."""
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

    total_cycles = 0
    all_success = True
    job_cycles: Dict[str, int] = {}
    job_success: Dict[str, bool] = {}
    total_synth_s = 0.0
    total_dec_s = 0.0

    for job in jobs:
        if reset_health_per_job:
            health_state = create_health_state(biochip_cfg.width, biochip_cfg.height, degradation_cfg, rng)
            if fixed_fault_mask is not None:
                health_state.injected_fault_mask = np.asarray(fixed_fault_mask, dtype=bool).copy()
            elif degradation_cfg.fault_rate > 0.0:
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

        ok = droplet == job.goal
        job_cycles[job.name] = cycles
        job_success[job.name] = ok
        total_cycles += cycles
        if not ok:
            all_success = False

    sensed = health_state.sensed_health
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
    )
