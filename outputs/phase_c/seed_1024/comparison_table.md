### Success Rate (%) Across 10 Sensing-Fault Scenarios

| Scenario | B0_Vanilla_Elfar | M1_Belief_CNN | M3_Hybrid_All | M4_Active_Hybrid | Baseline |
|---|---:|---:|---:|---:|---:|
| `01_clean` | 87.5% | 92.5% | 90.0% | 97.5% | 92.5% |
| `02_health_noise_quant` | 90.0% | 92.5% | 95.0% | 95.0% | 92.5% |
| `03_health_false_healthy` | 90.0% | 90.0% | 95.0% | 90.0% | 92.5% |
| `04_droplet_stuck_at` | 52.5% | 95.0% | 90.0% | 95.0% | 95.0% |
| `05_biofouling_hysteresis` | 52.5% | 95.0% | 90.0% | 97.5% | 92.5% |
| `06_scan_chain_correlated` | 75.0% | 97.5% | 92.5% | 97.5% | 95.0% |
| `07_ijtag_blackout_delay` | 45.0% | 70.0% | 65.0% | 65.0% | 87.5% |
| `08_adversarial_spoof` | 90.0% | 95.0% | 97.5% | 95.0% | 95.0% |
| `09_unified_moderate` | 55.0% | 92.5% | 95.0% | 87.5% | 85.0% |
| `10_unified_severe_ood` | 20.0% | 52.5% | 55.0% | 47.5% | 75.0% |
| **Mean (All 10)** | **65.8%** | **87.3%** | **86.5%** | **86.8%** | **90.3%** |
| **Mean (9 Faulty)** | **63.3%** | **86.7%** | **86.1%** | **85.6%** | **90.0%** |

### Aggregate Operational Metrics (Averaged Over 9 Faulty Scenarios)

| Method | Faulty Succ. (%) | Mean Cycles | False-Term (%) | Sense Frac (%) | Final Health | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| B0_Vanilla_Elfar | 63.3% | 41.7 | 5.3% | 100.0% | 0.867 | 7.77 |
| M1_Belief_CNN | 86.7% | 23.5 | 7.5% | 100.0% | 0.868 | 16.14 |
| M3_Hybrid_All | 86.1% | 23.1 | 7.5% | 100.0% | 0.868 | 6.26 |
| M4_Active_Hybrid | 85.6% | 24.3 | 7.2% | 10.3% | 0.868 | 5.55 |
| Baseline | 90.0% | 19.6 | 0.3% | 100.0% | 0.868 | 0.01 |
