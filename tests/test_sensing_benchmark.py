"""Integration tests for the unified sensing-fault benchmark & bioassays under sensing faults."""

from __future__ import annotations

from pathlib import Path

from drl_meda.baselines import HealthAgnosticShortestPathPolicy, SensingAwareDRLPolicy
from drl_meda.bioassays import build_covid_rat_bioassay, build_dmfb_prototype_bioassay, execute_bioassay
from drl_meda.config import BiochipConfig, DegradationConfig
from drl_meda.model import MEDARecurrentPolicy
from drl_meda.sensing_benchmark import (
    format_markdown_table,
    plot_method_scenario_heatmap,
    run_benchmark_matrix,
)
from drl_meda.sensing_faults import make_fault_preset


def test_benchmark_matrix_and_bioassays_under_sensing_faults(tmp_path: Path) -> None:
    bio = BiochipConfig(width=20, height=20, droplet_sizes=(2, 3))
    deg = DegradationConfig(fault_rate=0.05)

    m4_net = MEDARecurrentPolicy(
        obs_shape=(30, 30, 6),
        critic_obs_shape=(30, 30, 6),
        gru_hidden_size=64,
        use_aux_fault_head=True,
        active_sensing=True,
        use_belief_filter=True,
    )
    policies = [
        SensingAwareDRLPolicy(
            m4_net,
            name="M4_Smoke",
            use_belief_filter=True,
            active_sensing=True,
            degradation_cfg=deg,
        ),
        HealthAgnosticShortestPathPolicy(max_step=2),
    ]
    scenarios = ("01_clean", "03_health_false_healthy", "06_scan_chain_correlated", "09_unified_moderate")
    res = run_benchmark_matrix(
        policies=policies,
        biochip_cfg=bio,
        degradation_cfg=deg,
        scenario_names=scenarios,
        n_episodes=3,
        seed=7,
        verbose=False,
    )

    for pol in policies:
        for sc in scenarios:
            m = res[pol.name][sc]
            assert 0.0 <= m["success_rate"] <= 1.0
            # Verify Elfar et al.'s < 200 ms real-time latency constraint
            assert m["mean_decision_ms"] < 200.0

    md = format_markdown_table(res, scenarios)
    assert "M4_Smoke" in md
    hm = plot_method_scenario_heatmap(res, tmp_path / "hm.png", scenario_names=scenarios)
    assert hm.exists()

    # Bioassay execution under sensing faults + sensing wear (COVID-RAT & 9x12 DMFB)
    s_cfg = make_fault_preset("09_unified_moderate")
    rat_cfg, rat_jobs = build_covid_rat_bioassay(30)
    rat_out = execute_bioassay(
        "COVID-RAT",
        rat_cfg,
        rat_jobs[:3],
        policies[0],
        DegradationConfig(fault_rate=0.05, sensing_wear_weight=0.05),
        seed=11,
        sensing_fault_cfg=s_cfg,
    )
    assert rat_out.total_cycles > 0
    assert 0.0 <= rat_out.mean_sense_fraction <= 1.0
    assert rat_out.final_true_mean_health <= 1.0

    dmfb_cfg, dmfb_jobs = build_dmfb_prototype_bioassay()
    dmfb_out = execute_bioassay(
        "DMFB_T1_T5",
        dmfb_cfg,
        dmfb_jobs[:2],
        HealthAgnosticShortestPathPolicy(max_step=1),
        DegradationConfig(fault_rate=0.05),
        seed=13,
        sensing_fault_cfg=make_fault_preset("04_droplet_stuck_at"),
    )
    assert dmfb_out.total_cycles > 0
