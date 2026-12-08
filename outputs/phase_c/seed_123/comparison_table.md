### Success Rate (%) Across 10 Sensing-Fault Scenarios

| Scenario | B0_Vanilla_Elfar | M1_Belief_CNN | M3_Hybrid_All | M4_Active_Hybrid | Baseline |
|---|---:|---:|---:|---:|---:|
| `01_clean` | 87.5% | 87.5% | 92.5% | 95.0% | 92.5% |
| `02_health_noise_quant` | 90.0% | 92.5% | 95.0% | 92.5% | 92.5% |
| `03_health_false_healthy` | 90.0% | 92.5% | 95.0% | 95.0% | 92.5% |
| `04_droplet_stuck_at` | 52.5% | 82.5% | 97.5% | 92.5% | 95.0% |
| `05_biofouling_hysteresis` | 52.5% | 87.5% | 90.0% | 90.0% | 92.5% |
| `06_scan_chain_correlated` | 75.0% | 87.5% | 90.0% | 92.5% | 95.0% |
| `07_ijtag_blackout_delay` | 45.0% | 60.0% | 65.0% | 72.5% | 87.5% |
| `08_adversarial_spoof` | 90.0% | 90.0% | 95.0% | 92.5% | 95.0% |
| `09_unified_moderate` | 55.0% | 85.0% | 95.0% | 92.5% | 85.0% |
| `10_unified_severe_ood` | 20.0% | 47.5% | 62.5% | 52.5% | 75.0% |
| **Mean (All 10)** | **65.8%** | **81.2%** | **87.8%** | **86.8%** | **90.3%** |
| **Mean (9 Faulty)** | **63.3%** | **80.6%** | **87.2%** | **85.8%** | **90.0%** |

### Aggregate Operational Metrics (Averaged Over 9 Faulty Scenarios)

| Method | Faulty Succ. (%) | Mean Cycles | False-Term (%) | Sense Frac (%) | Final Health | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| B0_Vanilla_Elfar | 63.3% | 41.7 | 5.3% | 100.0% | 0.867 | 2.02 |
| M1_Belief_CNN | 80.6% | 30.2 | 7.2% | 100.0% | 0.868 | 21.16 |
| M3_Hybrid_All | 87.2% | 24.0 | 6.4% | 100.0% | 0.868 | 6.49 |
| M4_Active_Hybrid | 85.8% | 25.9 | 6.4% | 19.5% | 0.868 | 6.41 |
| Baseline | 90.0% | 19.6 | 0.3% | 100.0% | 0.868 | 0.01 |
