"""Hardware circuit-to-fault calibration, Liang-2020 wear model, and deployment profiler.

Analytically grounds ``SensingFaultConfig`` parameters in 0.35-um CMOS capacitive sensing
circuit physics (Ho et al. ISCAS 2016, Li et al. ITC 2016, Liang et al. TCAD 2020,
Elfar et al. TCAD 2023 Sec. V-A / Eq. 1-3) and profiles real-time CPU latency, memory
footprint, and MACs/FLOPs across 30x30 to 180x180 MEDA arrays against the 200 ms Raspberry
Pi 4 budget and FormalMDP synthesis cost.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from drl_meda.action_space import Box
from drl_meda.baselines import (
    BaseRoutingPolicy,
    FormalMDPPolicy,
    SensingAwareDRLPolicy,
)
from drl_meda.config import BiochipConfig, DegradationConfig, SensingFaultConfig
from drl_meda.degradation import create_health_state, inject_fault_clusters
from drl_meda.sensing_faults import SenseMode, SensingChannel


def _norm_cdf(z: float) -> float:
    """Standard normal CDF Phi(z) using math.erfc (zero external dependencies)."""
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


@dataclass
class CMOSCircuitParams:
    """0.35-um CMOS MEDA capacitive sensing & HMU electrical parameters."""

    # Layer 1-2 Droplet Capacitive Sensing Inverter/Latch Chain (Ho et al. ISCAS 2016)
    v_dd: float = 3.3                 # CMOS supply voltage [V]
    v_m: float = 1.65                 # Nominal inverter switching threshold V_DD / 2 [V]
    c_air_ff: float = 12.0            # MC parasitic + air/filler oil capacitance [fF]
    c_drop_ff: float = 48.0           # MC capacitance with aqueous droplet overlap [fF]
    r_dis_kohm: float = 250.0         # Pre-charged node discharge resistance [kOhm]
    t_sample_ns: float = 4.5          # Latch sampling window between air and droplet tau [ns]
    sigma_v_mv: float = 35.0          # RMS thermal + supply coupling node noise [mV]
    delta_vth_mv: float = 0.0         # BTI / aging / PVT threshold shift Delta V_th [mV]
    biofouling_dc_ff: float = 0.0     # Residual surface biofouling film Delta C_foul [fF]

    # Layer 2 Health Monitoring Unit (HMU) Capacitance Oscillator/Counter (Elfar Eq. 1-3)
    hmu_c0_nf: float = 0.17           # Fresh dielectric capacitance C_0 [nF]
    hmu_delta_c_per_act_nf: float = 5e-5  # Capacitance drift per actuation cycle [nF]
    hmu_c_span_nf: float = 0.10       # Operating capacitance degradation span [nF]
    hmu_sigma_c_nf: float = 0.008     # HMU capacitance readout noise sigma_C [nF]
    hmu_bias_c_nf: float = 0.0        # HMU systematic offset (>0 overestimates health) [nF]
    hmu_bits: int = 8                 # HMU ADC / counter resolution b [bits]

    # Optional Layer 3/4 Digital / System Fault Rates Coupled to Operating Corner
    scan_shift_prob: float = 0.0
    scan_stuck_fault_prob: float = 0.0
    h_bit_flip_prob: float = 0.0
    ijtag_blackout_tiles: int = 0
    readout_delay: int = 0
    hysteresis_prob: float = 0.0
    satellite_prob: float = 0.0
    boundary_jitter_prob: float = 0.0
    static_biofouling_rate: float = 0.0
    adversarial_spoof_clusters: int = 0


def derive_sensing_fault_config_from_circuit(
    params: CMOSCircuitParams,
    selective_sensing_mode: str = "full",
    sensing_wear_weight: float = 0.25,
    localizer_mode: str = "template_match",
) -> Tuple[SensingFaultConfig, Dict[str, float]]:
    """Analytically map CMOS circuit physics to a calibrated ``SensingFaultConfig``.

    Under capacitive-discharge droplet sensing, an MC pre-charged to ``V_DD`` decays as
    ``V(t_s) = V_DD * exp(-t_s / (R_dis * C_eff))``. Comparing ``V(t_s) + N(0, sigma_v^2)``
    against ``V_th = V_M + Delta V_th`` yields closed-form false-negative and false-positive
    probabilities via Gaussian tail integrals.
    """
    # Convert units consistently: R [Ohm], C [F] -> tau [ns] = R_kOhm * C_fF * 1e-3 ns
    # Wait: (1e3 Ohm) * (1e-15 F) = 1e-12 s = 1e-3 ns. Let's preserve exact SI units:
    r_ohm = params.r_dis_kohm * 1e3
    c_air_eff_f = max(1e-18, (params.c_air_ff + max(0.0, params.biofouling_dc_ff)) * 1e-15)
    c_drop_eff_f = max(1e-18, params.c_drop_ff * 1e-15)

    tau_air_ns = (r_ohm * c_air_eff_f) * 1e9
    tau_drop_ns = (r_ohm * c_drop_eff_f) * 1e9

    v_air_ts = params.v_dd * math.exp(-params.t_sample_ns / tau_air_ns)
    v_drop_ts = params.v_dd * math.exp(-params.t_sample_ns / tau_drop_ns)
    v_th_eff = params.v_m + (params.delta_vth_mv * 1e-3)
    sigma_v = max(1e-6, params.sigma_v_mv * 1e-3)

    # Droplet sensed when V(t_s) + eps > V_th_eff
    z_fn = (v_th_eff - v_drop_ts) / sigma_v
    z_fp = (v_th_eff - v_air_ts) / sigma_v
    p_fn = float(min(0.45, max(0.0, _norm_cdf(z_fn))))
    p_fp = float(min(0.45, max(0.0, 1.0 - _norm_cdf(z_fp))))

    span_nf = max(1e-6, params.hmu_c_span_nf)
    h_noise_std = float(max(0.0, params.hmu_sigma_c_nf / span_nf))
    h_bias_mean = float(params.hmu_bias_c_nf / span_nf)

    cfg = SensingFaultConfig(
        enabled=True,
        static_biofouling_rate=float(params.static_biofouling_rate),
        hysteresis_prob=float(params.hysteresis_prob),
        satellite_prob=float(params.satellite_prob),
        boundary_jitter_prob=float(params.boundary_jitter_prob),
        y_fn_prob=p_fn,
        y_fp_prob=p_fp,
        h_noise_std=h_noise_std,
        h_bias_mean=h_bias_mean,
        h_bias_std=float(0.5 * h_noise_std),
        h_override_bits=int(params.hmu_bits),
        scan_stuck_fault_prob=float(params.scan_stuck_fault_prob),
        scan_shift_prob=float(params.scan_shift_prob),
        h_bit_flip_prob=float(params.h_bit_flip_prob),
        ijtag_blackout_tiles=int(params.ijtag_blackout_tiles),
        readout_delay=int(params.readout_delay),
        adversarial_spoof_clusters=int(params.adversarial_spoof_clusters),
        selective_sensing_mode=selective_sensing_mode,  # type: ignore[arg-type]
        sensing_wear_weight=float(sensing_wear_weight),
        localizer_mode=localizer_mode,  # type: ignore[arg-type]
        control_plane_coupling=True,
        require_goal_sense_confirmation=True,
    )

    diagnostics: Dict[str, float] = {
        "tau_air_ns": float(tau_air_ns),
        "tau_drop_ns": float(tau_drop_ns),
        "v_air_ts_v": float(v_air_ts),
        "v_drop_ts_v": float(v_drop_ts),
        "v_th_eff_v": float(v_th_eff),
        "sense_margin_v": float(0.5 * (v_drop_ts - v_air_ts)),
        "y_fn_prob": p_fn,
        "y_fp_prob": p_fp,
        "h_noise_std": h_noise_std,
        "h_bias_mean": h_bias_mean,
        "hmu_bits": float(params.hmu_bits),
    }
    return cfg, diagnostics


def circuit_corner_presets() -> Dict[str, CMOSCircuitParams]:
    """Return 3 physically grounded 0.35-um CMOS operating corners."""
    return {
        "nominal_035um": CMOSCircuitParams(
            sigma_v_mv=35.0,
            delta_vth_mv=0.0,
            biofouling_dc_ff=0.0,
            hmu_sigma_c_nf=0.002,
            hmu_bias_c_nf=0.0,
            hmu_bits=8,
        ),
        "aged_bti_biofouled": CMOSCircuitParams(
            sigma_v_mv=140.0,
            delta_vth_mv=360.0,
            biofouling_dc_ff=16.0,
            hmu_sigma_c_nf=0.010,
            hmu_bias_c_nf=0.015,
            hmu_bits=8,
            hysteresis_prob=0.12,
            satellite_prob=0.08,
            boundary_jitter_prob=0.10,
            static_biofouling_rate=0.02,
            scan_shift_prob=0.08,
            h_bit_flip_prob=0.004,
            readout_delay=1,
        ),
        "extreme_pvt_drift": CMOSCircuitParams(
            sigma_v_mv=220.0,
            delta_vth_mv=520.0,
            biofouling_dc_ff=24.0,
            hmu_sigma_c_nf=0.016,
            hmu_bias_c_nf=0.028,
            hmu_bits=4,
            hysteresis_prob=0.22,
            satellite_prob=0.15,
            boundary_jitter_prob=0.18,
            static_biofouling_rate=0.04,
            scan_stuck_fault_prob=0.35,
            scan_shift_prob=0.18,
            h_bit_flip_prob=0.010,
            ijtag_blackout_tiles=2,
            readout_delay=1,
            adversarial_spoof_clusters=1,
        ),
    }


def calibrate_liang_2020_sensing_wear(
    chip_width: int,
    chip_height: int,
    droplet_w: int = 4,
    droplet_h: int = 4,
    roi_margin: int = 3,
    target_sensing_share: float = 0.94,
) -> Dict[str, float]:
    """Calibrate ``sensing_wear_weight`` against Liang et al. (TCAD 2020).

    Liang et al. report that periodic full-array capacitive sensing induces ~94% of total
    MC dielectric charging/discharging stress compared to ~6% from droplet actuation.
    Given ``N_act = droplet_w * droplet_h`` actuated MCs/cycle and ``N_full = W * H`` sensed
    MCs/cycle, ``f_sense = (w_s * N_full) / (N_act + w_s * N_full)``, yielding a closed-form
    calibration for ``sensing_wear_weight = w_s`` and the analytical chip-lifetime extension factor
    under local-ROI selective sensing.
    """
    n_act = float(max(1, droplet_w * droplet_h))
    n_full = float(max(1, chip_width * chip_height))
    f_t = float(min(0.999, max(0.01, target_sensing_share)))

    w_s = (f_t / (1.0 - f_t)) * (n_act / n_full)
    roi_w = min(chip_width, droplet_w + 2 * roi_margin)
    roi_h = min(chip_height, droplet_h + 2 * roi_margin)
    n_roi = float(roi_w * roi_h)
    roi_fraction = n_roi / n_full

    total_wear_full = n_act + w_s * n_full
    total_wear_roi = n_act + w_s * n_roi
    achieved_full_share = (w_s * n_full) / total_wear_full
    achieved_roi_share = (w_s * n_roi) / total_wear_roi
    lifetime_extension = total_wear_full / max(1e-9, total_wear_roi)

    return {
        "chip_width": float(chip_width),
        "chip_height": float(chip_height),
        "droplet_area": n_act,
        "roi_area": n_roi,
        "roi_scan_fraction": float(roi_fraction),
        "calibrated_sensing_wear_weight": float(w_s),
        "full_scan_sensing_wear_share": float(achieved_full_share),
        "roi_scan_sensing_wear_share": float(achieved_roi_share),
        "predicted_lifetime_extension_x": float(lifetime_extension),
    }


def estimate_policy_macs(
    model: nn.Module,
    obs_shape: Tuple[int, int, int],
    use_gru: bool = False,
) -> Dict[str, Any]:
    """Count exact parameters, FP32 footprint (MB), and 1-step forward MACs via forward hooks."""
    total_params = int(sum(p.numel() for p in model.parameters()))
    macs = 0
    handles = []

    def conv_hook(mod: nn.Conv2d, inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        nonlocal macs
        # out: [B, C_out, H_out, W_out]
        _, c_out, h_out, w_out = out.shape
        k_h, k_w = mod.kernel_size
        c_in_grp = mod.in_channels // max(1, mod.groups)
        macs += int(c_out * h_out * w_out * (c_in_grp * k_h * k_w + (1 if mod.bias is not None else 0)))

    def linear_hook(mod: nn.Linear, inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        nonlocal macs
        macs += int(mod.in_features * mod.out_features + (mod.out_features if mod.bias is not None else 0))

    def gru_hook(mod: nn.GRU, inp: Tuple[torch.Tensor, ...], out: Tuple[torch.Tensor, torch.Tensor]) -> None:
        nonlocal macs
        # 3 gates for input->hidden and hidden->hidden
        i_sz = mod.input_size
        h_sz = mod.hidden_size
        n_layers = mod.num_layers
        for layer in range(n_layers):
            in_d = i_sz if layer == 0 else h_sz
            macs += int(3 * h_sz * (in_d + h_sz + 2))

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            handles.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(linear_hook))
        elif isinstance(m, nn.GRU):
            handles.append(m.register_forward_hook(gru_hook))

    H, W, C = obs_shape
    dummy_obs = torch.zeros((1, H, W, C), dtype=torch.float32)
    with torch.no_grad():
        if hasattr(model, "step_actor_critic") and use_gru:
            hidden = model.init_hidden(1, torch.device("cpu"))  # type: ignore[operator]
            model.step_actor_critic(dummy_obs, hidden)  # type: ignore[operator]
        else:
            model.forward(dummy_obs)

    for h in handles:
        h.remove()

    return {
        "num_params": total_params,
        "fp32_size_mb": float(total_params * 4.0 / 1e6),
        "macs_per_step": int(macs),
        "flops_per_step": int(2 * macs),
    }


def profile_deployment_footprint(
    policies: Mapping[str, BaseRoutingPolicy],
    chip_sizes: Sequence[int] = (30, 60, 90, 120, 180),
    n_steps: int = 20,
    warmup_steps: int = 5,
    formal_mdp_sizes: Optional[Sequence[int]] = (30, 60, 90, 120),
    formal_mdp_max_vi_iters: int = 120,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Profile parameters, MACs/FLOPs, belief-filter vs NN step latency, and FormalMDP scaling."""
    model_stats: Dict[str, Dict[str, Any]] = {}
    latency_by_policy: Dict[str, Dict[str, Dict[str, float]]] = {}

    for name, pol in policies.items():
        if isinstance(pol, SensingAwareDRLPolicy):
            net = pol.policy
            m_info = estimate_policy_macs(
                net,
                obs_shape=net.obs_shape,
                use_gru=pol.is_recurrent,
            )
            m_info["uses_belief_filter"] = bool(pol.use_belief_filter)
            m_info["uses_gru"] = bool(pol.is_recurrent)
            m_info["active_sensing"] = bool(pol.active_sensing)
            model_stats[name] = m_info
        else:
            model_stats[name] = {
                "num_params": 0,
                "fp32_size_mb": 0.0,
                "macs_per_step": 0,
                "flops_per_step": 0,
                "uses_belief_filter": False,
                "uses_gru": False,
                "active_sensing": False,
            }
        latency_by_policy[name] = {}

    s_cfg = SensingFaultConfig(
        enabled=True,
        y_fn_prob=0.05,
        y_fp_prob=0.03,
        h_noise_std=0.08,
        readout_delay=1,
        control_plane_coupling=True,
    )

    for size in chip_sizes:
        rng = np.random.default_rng(seed + size)
        drop_w = min(6, max(4, size // 10))
        d_cfg = DegradationConfig(fault_rate=0.10, fault_cluster_size=(2, 2))
        hs = create_health_state(size, size, d_cfg, rng)
        bounds = Box(0, 0, size - 1, size - 1)
        start = Box(1, 1, 1 + drop_w - 1, 1 + drop_w - 1)
        goal = Box(size - drop_w - 2, size - drop_w - 2, size - 3, size - 3)
        inject_fault_clusters(
            hs,
            fault_rate=0.10,
            cluster_size=(2, 2),
            rng=rng,
            hazard_bounds=bounds,
            droplet_start=start,
            droplet_goal=goal,
        )
        channel = SensingChannel(s_cfg)
        channel.reset(hs, start, goal, bounds, rng=rng, health_bits=d_cfg.health_bits)
        readout = channel.observe(
            true_droplet=start,
            health_state=hs,
            health_bits=d_cfg.health_bits,
            prev_estimated_droplet=start,
            hazard_bounds=bounds,
            rng=rng,
        )

        size_key = f"{size}x{size}"
        for name, pol in policies.items():
            if isinstance(pol, SensingAwareDRLPolicy):
                pol.reset_bioassay_state()
                pol.prepare_job_with_readout(readout, start, goal, bounds)

                bf_times: List[float] = []
                nn_times: List[float] = []
                tot_times: List[float] = []

                total_iters = warmup_steps + n_steps
                for step_i in range(total_iters):
                    t_start = time.perf_counter()
                    if pol.use_belief_filter and pol._belief_filter is not None and step_i > 0:
                        t_b0 = time.perf_counter()
                        pol._belief_filter.update(readout, 1, 0, True)
                        t_b1 = time.perf_counter()
                        bf_ms = (t_b1 - t_b0) * 1000.0
                    else:
                        bf_ms = 0.0
                        t_b1 = t_start

                    pol.select_action_from_readout(readout, goal, bounds, is_first_step=True)
                    t_end = time.perf_counter()
                    nn_ms = (t_end - t_b1) * 1000.0
                    tot_ms = (t_end - t_start) * 1000.0

                    if step_i >= warmup_steps:
                        bf_times.append(bf_ms)
                        nn_times.append(nn_ms)
                        tot_times.append(tot_ms)

                latency_by_policy[name][size_key] = {
                    "belief_filter_ms": float(np.mean(bf_times)),
                    "nn_forward_ms": float(np.mean(nn_times)),
                    "total_step_ms": float(np.mean(tot_times)),
                    "p95_step_ms": float(np.percentile(tot_times, 95)),
                    "synth_ms": 0.0,
                }
            elif isinstance(pol, FormalMDPPolicy):
                run_sizes = formal_mdp_sizes if formal_mdp_sizes is not None else chip_sizes
                if size in run_sizes:
                    orig_iters = pol.max_vi_iters
                    pol.max_vi_iters = min(orig_iters, formal_mdp_max_vi_iters)
                    h_mat = hs.quantized_health_matrix(d_cfg.health_bits)
                    synth_s = pol.prepare_job(h_mat, d_cfg.health_bits, start, goal, bounds)
                    dec_times = []
                    for step_i in range(warmup_steps + n_steps):
                        t0 = time.perf_counter()
                        pol.select_step(h_mat, d_cfg.health_bits, start, goal, bounds)
                        dt_ms = (time.perf_counter() - t0) * 1000.0
                        if step_i >= warmup_steps:
                            dec_times.append(dt_ms)
                    pol.max_vi_iters = orig_iters
                    latency_by_policy[name][size_key] = {
                        "belief_filter_ms": 0.0,
                        "nn_forward_ms": float(np.mean(dec_times)),
                        "total_step_ms": float(np.mean(dec_times)),
                        "p95_step_ms": float(np.percentile(dec_times, 95)),
                        "synth_ms": float(synth_s * 1000.0),
                    }
            else:
                h_mat = hs.quantized_health_matrix(d_cfg.health_bits)
                dec_times = []
                for step_i in range(warmup_steps + n_steps):
                    t0 = time.perf_counter()
                    pol.select_step(h_mat, d_cfg.health_bits, start, goal, bounds)
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    if step_i >= warmup_steps:
                        dec_times.append(dt_ms)
                latency_by_policy[name][size_key] = {
                    "belief_filter_ms": 0.0,
                    "nn_forward_ms": float(np.mean(dec_times)),
                    "total_step_ms": float(np.mean(dec_times)),
                    "p95_step_ms": float(np.percentile(dec_times, 95)),
                    "synth_ms": 0.0,
                }

    return {
        "chip_sizes": [int(s) for s in chip_sizes],
        "realtime_budget_ms": 200.0,
        "model_stats": model_stats,
        "latency_by_policy": latency_by_policy,
    }


def export_calibration_summary() -> Dict[str, Any]:
    """Build JSON-serializable summary of circuit corners and Liang-2020 calibration."""
    corners_out: Dict[str, Dict[str, Any]] = {}
    for name, cparams in circuit_corner_presets().items():
        scfg, diag = derive_sensing_fault_config_from_circuit(cparams)
        corners_out[name] = {
            "circuit_params": asdict(cparams),
            "diagnostics": diag,
            "sensing_fault_cfg": asdict(scfg),
        }

    wear_table = [calibrate_liang_2020_sensing_wear(sz, sz) for sz in (30, 60, 90, 120, 180)]
    return {
        "corners": corners_out,
        "liang_2020_wear_calibration": wear_table,
    }
