### Success Rate (%) Across 10 Sensing-Fault Scenarios

| Scenario | B0_Vanilla_Elfar | M1_Belief_CNN | M3_Hybrid_All | M4_Active_Hybrid | Baseline |
|---|---:|---:|---:|---:|---:|
| `01_clean` | 87.5% | 95.0% | 97.5% | 92.5% | 92.5% |
| `02_health_noise_quant` | 90.0% | 97.5% | 97.5% | 85.0% | 92.5% |
| `03_health_false_healthy` | 90.0% | 95.0% | 97.5% | 92.5% | 92.5% |
| `04_droplet_stuck_at` | 52.5% | 95.0% | 95.0% | 92.5% | 95.0% |
| `05_biofouling_hysteresis` | 52.5% | 92.5% | 95.0% | 92.5% | 92.5% |
| `06_scan_chain_correlated` | 75.0% | 92.5% | 92.5% | 85.0% | 95.0% |
| `07_ijtag_blackout_delay` | 45.0% | 57.5% | 67.5% | 67.5% | 87.5% |
| `08_adversarial_spoof` | 90.0% | 90.0% | 97.5% | 85.0% | 95.0% |
| `09_unified_moderate` | 55.0% | 92.5% | 87.5% | 87.5% | 85.0% |
| `10_unified_severe_ood` | 20.0% | 45.0% | 52.5% | 62.5% | 75.0% |
| **Mean (All 10)** | **65.8%** | **85.2%** | **88.0%** | **84.2%** | **90.3%** |
| **Mean (9 Faulty)** | **63.3%** | **84.2%** | **86.9%** | **83.3%** | **90.0%** |

### Aggregate Operational Metrics (Averaged Over 9 Faulty Scenarios)

| Method | Faulty Succ. (%) | Mean Cycles | False-Term (%) | Sense Frac (%) | Final Health | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| B0_Vanilla_Elfar | 63.3% | 41.7 | 5.3% | 100.0% | 0.867 | 0.59 |
| M1_Belief_CNN | 84.2% | 22.4 | 9.2% | 100.0% | 0.868 | 0.75 |
| M3_Hybrid_All | 86.9% | 23.2 | 6.9% | 100.0% | 0.868 | 1.06 |
| M4_Active_Hybrid | 83.3% | 26.7 | 4.7% | 10.1% | 0.868 | 0.78 |
| Baseline | 90.0% | 19.6 | 0.3% | 100.0% | 0.868 | 0.00 |
