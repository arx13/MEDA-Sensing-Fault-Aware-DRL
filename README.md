# Sensing-Fault-Aware DRL based routing for MEDA DMFB

Modular PyTorch & Gymnasium framework implementing **Elfar et al. (IEEE TCAD 2023)** (*"Deep Reinforcement Learning-Based Approach for Efficient and Reliable Droplet Routing on MEDA Biochips"*) alongside **sensing-fault-aware POMDP extensions**: analytical $0.35\,\mu\text{m}$ CMOS capacitive/HMU calibration, a 4-layer sensing & readout fault simulator, an $O(HW)$ Multi-Lag Bayesian Belief and Motion-Residual Filter (`MEDABeliefFilter`), recurrent asymmetric PPO2 with auxiliary spatial fault supervision, and active selective sensing.

---

## Repository Structure

| Component | Description | Implementation |
|---|---|---|
| **Baseline Biochip Physics & Actions** | MEDA grid, adaptive multi-cell displacement, exponential dielectric wear, EWOD linear & threshold-pinning transitions, bioassays (`COVID-RAT`, `COVID-PCR`, $9\times 12$ DMFB) | [`degradation.py`](src/drl_meda/degradation.py), [`action_space.py`](src/drl_meda/action_space.py), [`bioassays.py`](src/drl_meda/bioassays.py), [`env.py`](src/drl_meda/env.py) |
| **Circuit-Calibrated Fault Channel** | Analytical $0.35\,\mu\text{m}$ CMOS RC/HMU fault calibration, Liang et al. (2020) sensing-wear scaling, and 4-layer sensing/readout fault injection (`S1`–`S10`) | [`circuit_calibration.py`](src/drl_meda/circuit_calibration.py), [`sensing_faults.py`](src/drl_meda/sensing_faults.py), [`circuit_fault_calibration.md`](docs/circuit_fault_calibration.md) |
| **Bayesian Belief Filter (`MEDABeliefFilter`)** | Multi-lag ($d \in \{0,1,2\}$) 2D summed-area HMM localization, IJTAG blackout handling, Huber-clipped health EMA, motion-residual stall diagnosis | [`belief_filter.py`](src/drl_meda/belief_filter.py) |
| **Models, Resampling & PPO2 Training** | Hybrid area/max-pool multi-scale observation resampling, stateless CNN (`MEDACnnPolicy`), residual-GRU + asymmetric critic + auxiliary fault decoder + active sensing (`MEDARecurrentPolicy`) | [`observation.py`](src/drl_meda/observation.py), [`model.py`](src/drl_meda/model.py), [`ppo.py`](src/drl_meda/ppo.py) |
| **Baselines & Formal Planner** | Health-agnostic shortest path, Exact Value Iteration MDP (`FormalMDPPolicy`), `SensingAwareDRLPolicy`, static-ROI & goal-confirmation wrappers | [`baselines.py`](src/drl_meda/baselines.py), [`sensing_benchmark.py`](src/drl_meda/sensing_benchmark.py), [`evaluation.py`](src/drl_meda/evaluation.py) |
| **Training, Evaluation & Plotting Scripts** | Single/multi-seed training (`train_sensing_aware.py`, `run_phase_c_colab.py`), method comparison, threshold pinning, DMFB/scalability, bioassays, and figures | [`scripts/`](scripts/) |
| **Checkpoints & Evaluation Outputs** | Saved single/3-seed checkpoints (`.pt`), benchmark summaries (`.json`), logs, and plots across `30x30` MEDA and `9x12` DMFB | [`outputs/`](outputs/) |

---

## Installation & Verification

```bash
pip install -e ".[dev]"
pytest -v
```

## Quickstart Commands

### 1. Train Baseline DRL Agents (Elfar et al. Transfer Pipeline)

```bash
python3 scripts/train.py \
  --mode transfer \
  --sizes 30 60 90 120 \
  --fault-rates 0.0 0.1 0.2 \
  --epochs 20 \
  --transfer-epochs 8 \
  --out-dir outputs/transfer_run
```

### 2. Train Sensing-Fault-Aware DRL Models

```bash
python3 scripts/train_sensing_aware.py \
  --methods M1 M3 M4 \
  --preset full \
  --transition-mode mixed \
  --seed 42 \
  --out-dir outputs/sensing_study
```

### 3. Benchmark Suite, Multi-Job Bioassays & Circuit Scalability

```bash
# Multi-scenario evaluation (10 fault regimes) + COVID-RAT/PCR bioassays
python3 scripts/compare_methods.py --out-dir outputs/sensing_study

# EWOD threshold pinning, 9x12 DMFB transfer, and CPU latency/circuit calibration
python3 scripts/benchmark_phase_b.py --phase-c-dir outputs/phase_c/seed_42

# 3-seed aggregation across seeds 42, 123, 1024
python3 scripts/aggregate_phase_c.py --phase-c-dir outputs/phase_c
```

### 4. Baseline Bioassay & Physics Utilities

```bash
python3 scripts/evaluate_bioassays.py \
  --checkpoint outputs/transfer_run/checkpoints/meda_30x30_fault10.pt \
  --chip-size 30 --trials 30 --out outputs/covid_bioassay_cdf.png

python3 scripts/evaluate_dmfb.py \
  --checkpoint outputs/transfer_run/checkpoints/meda_30x30_fault10.pt \
  --finetune-epochs 4 --trials 20 --out outputs/dmfb_t1_t5.png

python3 scripts/plot_degradation.py --out outputs/degradation_physics.png
```

---

## Implementation Notes & Research Hooks

1. **Formal Synthesis Equivalent (`FormalMDPPolicy`)**: The paper compares against PRISM-games [18]. `FormalMDPPolicy` solves the exact Bellman MDP over single- and double-step movements ($|\lambda_x|, |\lambda_y| \le 2$) on the quantized sensed health matrix $\mathbf{H}$ via Value Iteration, faithfully reproducing both optimal health avoidance and the $\le 2$-step / runtime scaling constraints without requiring external Java/PRISM binaries.
2. **COVID-RAT & COVID-PCR Job Definitions**: Because the exact coordinate tables for COVID-RAT and COVID-PCR reside in [18]/[34], `build_covid_rat_bioassay` and `build_covid_pcr_bioassay` define representative multi-stage routing schedules whose droplet sizes, persistent MC wear, and cycle ranges align with Fig. 9.
3. **Extensibility for Error Analysis & Fault Tolerance**:
   - `DegradationConfig.transition_mode` (`"linear"`, `"power"`, `"threshold"`) lets you study different EWOD static-friction / force-threshold error physics.
   - `BiochipHealthState` cleanly decouples **sensed health** (`sensed_health`, visible via $\mathbf{H}^{(k)}$) from **physical health** (`true_health`, which includes unobservable `inherent_defect_mask`).
   - `DegradationConfig.ensure_reachable` and `fault_cluster_size` can be varied to evaluate adversarial or non-uniform fault distributions.
