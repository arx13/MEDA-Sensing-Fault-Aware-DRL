# Hardware Circuit-to-Fault Calibration Reference

This note documents the analytical grounding implemented in
[`src/drl_meda/circuit_calibration.py`](../src/drl_meda/circuit_calibration.py), mapping physical
0.35-$\mu\text{m}$ CMOS MEDA microelectrode-cell (MC) circuit parameters and dielectric wear data
to `SensingFaultConfig` and `DegradationConfig.sensing_wear_weight`.

## 1. Layer 1–2 Capacitive Droplet Sensing Model (Ho et al., ISCAS 2016; Li et al., ITC 2016)

Each MC employs a switched-capacitor discharge sense node pre-charged to $V_{DD} = 3.3\text{ V}$
followed by a clocked latch / inverter with nominal threshold $V_M = V_{DD}/2 = 1.65\text{ V}$:

$$
V_{\text{air}}(t_s) = V_{DD} \exp\!\left(-\frac{t_s}{R_{\text{dis}} (C_{\text{air}} + \Delta C_{\text{foul}})}\right), \qquad
V_{\text{drop}}(t_s) = V_{DD} \exp\!\left(-\frac{t_s}{R_{\text{dis}} C_{\text{drop}}}\right)
$$

Under additive node noise $\varepsilon \sim \mathcal{N}(0, \sigma_v^2)$ and BTI/PVT inverter threshold
shift $V_{\text{th}} = V_M + \Delta V_{\text{th}}$:

- **False-Negative Probability ($Y_{ij} = 1 \to \tilde{Y}_{ij} = 0$):**
  $$p_{\text{FN}} = \Phi\!\left(\frac{V_{\text{th}} - V_{\text{drop}}(t_s)}{\sigma_v}\right)$$
- **False-Positive Probability ($Y_{ij} = 0 \to \tilde{Y}_{ij} = 1$):**
  $$p_{\text{FP}} = 1 - \Phi\!\left(\frac{V_{\text{th}} - V_{\text{air}}(t_s)}{\sigma_v}\right)$$

Surface biofouling $\Delta C_{\text{foul}} > 0$ raises $V_{\text{air}}(t_s)$ toward $V_{\text{th}}$,
causing false positives and trailing phantom pixels; BTI/aging drift $\Delta V_{\text{th}} > 0$ narrows
the droplet sensing margin and raises $p_{\text{FN}}$.

## 2. Layer 2 Health Monitoring Unit (HMU) Noise & Offset Calibration (Elfar et al., TCAD 2023 Eq. 1–3)

From Elfar et al., nominal dielectric capacitance is $C_0 = 0.17\text{ nF}$ with linear aging drift
$\Delta C \approx 5 \times 10^{-5}\text{ nF}$ per actuation across an operating span
$\Delta C_{\text{span}} \approx 0.10\text{ nF}$ quantized to $b$ bits ($b \in \{4, 8\}$). An HMU
oscillator/counter jitter $\sigma_C$ and systematic comparator offset $b_C$ map to:

$$
\sigma_H = \frac{\sigma_C}{\Delta C_{\text{span}}}, \qquad \mu_{\text{bias}, H} = \frac{b_C}{\Delta C_{\text{span}}}
$$

where $b_C > 0$ causes systematic **false-healthy bias** ($\tilde{H} > H_{\text{true}}$).

## 3. Sensing-Wear Paradox Calibration (Liang et al., TCAD 2020)

Liang et al. established that periodic full-chip sensing accounts for ~**94%** of total MC dielectric
charging/discharging stress relative to droplet actuation (~6%). For an $H \times W$ array and
$w \times h$ droplet ($N_{\text{act}} = wh$, $N_{\text{full}} = HW$), matching target sensing share
$f_s = 0.94$ yields:

$$
w_s = \frac{f_s}{1 - f_s} \cdot \frac{N_{\text{act}}}{H W}
$$

- On a `30x30` chip ($w=h=4$): $w_s \approx 0.278$ (validating our `sensing_wear_weight = 0.25` regime).
- Local ROI sensing ($10 \times 10$ window, $11.1\%$ scan fraction) reduces total wear by **~6.2×**
  relative to unconditional full-chip scanning while keeping actuation stress unchanged.
