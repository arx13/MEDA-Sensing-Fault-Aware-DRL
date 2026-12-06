"""Unit tests for baselines, Formal MDP solver, and benchmark bioassays."""

from drl_meda.baselines import FormalMDPPolicy, HealthAgnosticShortestPathPolicy
from drl_meda.bioassays import (
    build_covid_pcr_bioassay,
    build_covid_rat_bioassay,
    build_dmfb_prototype_bioassay,
    build_fig14_task_t1_scenario,
    execute_bioassay,
)
from drl_meda.config import DegradationConfig
from drl_meda.evaluation import trace_single_job_trajectory


def test_fig14_baseline_stalls_and_formal_routes_around() -> None:
    cfg, job, fault_mask = build_fig14_task_t1_scenario()
    deg_cfg = DegradationConfig()

    baseline = HealthAgnosticShortestPathPolicy(max_step=1)
    formal = FormalMDPPolicy(max_step=1, degradation_cfg=deg_cfg)

    base_path, base_ok = trace_single_job_trajectory(cfg, job, fault_mask, baseline, deg_cfg, seed=0)
    form_path, form_ok = trace_single_job_trajectory(cfg, job, fault_mask, formal, deg_cfg, seed=0)

    # Baseline walks into degraded electrode (5, 4) and gets stuck until k_max=40 (Fig. 14b-c)
    assert not base_ok
    assert len(base_path) - 1 == job.k_max

    # Formal MDP solver avoids degraded electrodes and reaches goal
    assert form_ok
    assert len(form_path) - 1 < 15


def test_covid_bioassays_and_dmfb_tasks_run_end_to_end() -> None:
    deg_cfg = DegradationConfig()
    baseline = HealthAgnosticShortestPathPolicy(max_step=2)

    rat_cfg, rat_jobs = build_covid_rat_bioassay(30)
    rat_res = execute_bioassay("COVID-RAT", rat_cfg, rat_jobs, baseline, deg_cfg, seed=11)
    assert rat_res.success
    assert 120 <= rat_res.total_cycles <= 320

    pcr_cfg, pcr_jobs = build_covid_pcr_bioassay(30)
    pcr_res = execute_bioassay("COVID-PCR", pcr_cfg, pcr_jobs, baseline, deg_cfg, seed=11)
    assert pcr_res.success
    assert 500 <= pcr_res.total_cycles <= 1100

    dmfb_cfg, dmfb_jobs = build_dmfb_prototype_bioassay()
    dmfb_res = execute_bioassay("DMFB_0pct", dmfb_cfg, dmfb_jobs, HealthAgnosticShortestPathPolicy(max_step=1), deg_cfg, seed=11)
    assert dmfb_res.success
    assert len(dmfb_res.job_cycles) == 5
