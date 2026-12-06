# DRL-MEDA

Implementation of **Elfar et al., "Deep Reinforcement Learning-Based Approach for Efficient and Reliable Droplet Routing on MEDA Biochips," *IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems (TCAD)*, Vol. 42, No. 4, pp. 1212–1222, April 2023**.

Designed as a clean, modular, and extensible research codebase for **Error Analysis and Fault Tolerance in MEDA Biochips**.

---

## Mapping Paper Components to Source Code

| Paper Section / Figure / Algorithm | Description | Implementation |
|---|---|---|
| **Sec. III-A & Eq. (1)** | MEDA grid, droplet $\delta = (x_a, y_a, x_b, y_b)$, actuation counter $n_{ij}$, exponential aging $D_{ij}^{(n)} = \tau_{ij}^{n_{ij}/c_{ij}}$, $b$-bit health quantization $H_{ij}^{(n)} = \lfloor 2^b D_{ij}^{(n)} \rfloor$, frontier probabilistic transitions | [`degradation.py`](src/drl_meda/degradation.py) |
| **Sec. III-B, Fig. 1, Algorithm 1** | Parameterized 8-direction action space $\mathcal{A} = \{a_N, a_S, a_E, a_W, a_{NE}, a_{NW}, a_{SE}, a_{SW}\}$, adaptive signed displacement $(\lambda_x, \lambda_y)$, actuation pattern $\mathbf{U}^{(k)} = \delta_{\text{next}} \setminus \delta^{(k)}$ | [`action_space.py`](src/drl_meda/action_space.py) |
| **Sec. III-C, Fig. 2** | 3-channel $(H, W, 3)$ observation tensor (health + hazard-zone masking, current droplet, goal) | [`observation.py`](src/drl_meda/observation.py) |
| **Sec. III-D** | Shaped reward $r^{(k)} = \alpha_{\text{dis}} r_{\text{dis}}^{(k)} + \alpha_{\text{ter}} r_{\text{ter}}^{(k)} + \alpha_{\text{act}} r_{\text{act}}^{(k)}$ and anti-state-aliasing truncation handling | [`env.py`](src/drl_meda/env.py) |
| **Sec. IV-A & Table I** | CNN actor-critic architecture (`Conv 64/128/128`, stride `3`, padding `1`, `FC 256`, 8 action logits + value head) | [`model.py`](src/drl_meda/model.py) |
| **Sec. IV-B & Algorithm 2** | Parallelized PPO2 (`N_actor = 8`, `2^14` steps/epoch), GAE truncation bootstrapping, dynamic LR scheduler ($\eta_0 = 3.5 \times 10^{-4}, \beta_\eta = 0.7, \eta_{\min} = 10^{-6}$) | [`ppo.py`](src/drl_meda/ppo.py) |
| **Sec. IV-C & Fig. 3** | Traditional learning vs. sequential transfer learning with pixel-area-relation (`INTER_AREA`) resampling to `(30, 30, 3)` | [`observation.py`](src/drl_meda/observation.py), [`ppo.py`](src/drl_meda/ppo.py) |
| **Sec. V-A & Fig. 6** | RC electrode charging $V_C(t) = V_{pp}(1 - e^{-t/RC})$ and EWOD force degradation $F = \frac{C(V_C - V_T)^2}{2} \frac{dA}{dx}$ ($\tau \in [0.5, 0.7], c \in [500, 800]$) | [`degradation.py`](src/drl_meda/degradation.py), [`scripts/plot_degradation.py`](scripts/plot_degradation.py) |
| **Sec. V-B & Figs. 7–9** | Healthy & $2 \times 2$ cluster fault-injection training (10%, 20%), health-agnostic baseline, formal MDP solver ($\le 2$ steps), COVID-RAT & COVID-PCR benchmarks | [`baselines.py`](src/drl_meda/baselines.py), [`bioassays.py`](src/drl_meda/bioassays.py), [`scripts/evaluate_bioassays.py`](scripts/evaluate_bioassays.py) |
| **Sec. VI & Figs. 12–14** | $9 \times 12$ DMFB prototype bioassay (`T1`–`T5`, $k_{\max} = 40$), 0% & 10% injected faults, 5% unobservable inherent defects, Fig. 14 stall-vs-detour scenario | [`bioassays.py`](src/drl_meda/bioassays.py), [`scripts/evaluate_dmfb.py`](scripts/evaluate_dmfb.py) |

---

## Installation & Quickstart

```bash
pip install -e ".[dev]"
pytest -v
```

### 1. Train DRL Agents (Transfer Learning Pipeline)

```bash
python3 scripts/train.py \
  --mode transfer \
  --sizes 30 60 90 120 \
  --fault-rates 0.0 0.1 0.2 \
  --epochs 20 \
  --transfer-epochs 8 \
  --out-dir outputs/transfer_run
```

For traditional (scratch) training without unified resizing:

```bash
python3 scripts/train.py --mode traditional --sizes 30 60 --fault-rates 0.0 --epochs 25 --out-dir outputs/trad_run
```

### 2. Evaluate COVID-RAT & COVID-PCR Bioassays (Fig. 9)

```bash
python3 scripts/evaluate_bioassays.py \
  --checkpoint outputs/transfer_run/checkpoints/meda_30x30_fault10.pt \
  --chip-size 30 \
  --trials 30 \
  --out outputs/covid_bioassay_cdf.png
```

### 3. Evaluate $9 \times 12$ Prototype DMFB Tasks T1–T5 & Fig. 14 Scenario

```bash
python3 scripts/evaluate_dmfb.py \
  --checkpoint outputs/transfer_run/checkpoints/meda_30x30_fault10.pt \
  --finetune-epochs 4 \
  --trials 20 \
  --out outputs/dmfb_t1_t5.png
```

### 4. Generate Capacitance & EWOD Force Degradation Curves (Fig. 6)

```bash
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
