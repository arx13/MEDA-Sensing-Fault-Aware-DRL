### Success Rate (%) Across 10 Sensing-Fault Scenarios

| Scenario | B0_Vanilla_Elfar | B1_DR_CNN | M1_Belief_CNN | M2_GRU_Asym | M3_Hybrid_All | M4_Active_Hybrid | Baseline |
|---|---:|---:|---:|---:|---:|---:|---:|
| `01_clean` | 87.5% | 92.5% | 90.0% | 87.5% | 90.0% | 87.5% | 92.5% |
| `02_health_noise_quant` | 90.0% | 95.0% | 92.5% | 82.5% | 92.5% | 92.5% | 92.5% |
| `03_health_false_healthy` | 90.0% | 92.5% | 95.0% | 85.0% | 90.0% | 90.0% | 92.5% |
| `04_droplet_stuck_at` | 52.5% | 42.5% | 92.5% | 55.0% | 92.5% | 90.0% | 95.0% |
| `05_biofouling_hysteresis` | 52.5% | 52.5% | 90.0% | 47.5% | 87.5% | 87.5% | 92.5% |
| `06_scan_chain_correlated` | 75.0% | 70.0% | 90.0% | 72.5% | 90.0% | 90.0% | 95.0% |
| `07_ijtag_blackout_delay` | 45.0% | 62.5% | 55.0% | 52.5% | 67.5% | 55.0% | 87.5% |
| `08_adversarial_spoof` | 90.0% | 87.5% | 92.5% | 85.0% | 87.5% | 92.5% | 95.0% |
| `09_unified_moderate` | 55.0% | 45.0% | 90.0% | 52.5% | 82.5% | 85.0% | 85.0% |
| `10_unified_severe_ood` | 20.0% | 25.0% | 62.5% | 15.0% | 65.0% | 42.5% | 75.0% |
| **Mean (All 10)** | **65.8%** | **66.5%** | **85.0%** | **63.5%** | **84.5%** | **81.2%** | **90.3%** |
| **Mean (9 Faulty)** | **63.3%** | **63.6%** | **84.4%** | **60.8%** | **83.9%** | **80.6%** | **90.0%** |

### Aggregate Operational Metrics (Averaged Over 9 Faulty Scenarios)

| Method | Faulty Succ. (%) | Mean Cycles | False-Term (%) | Sense Frac (%) | Final Health | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| B0_Vanilla_Elfar | 63.3% | 41.7 | 5.3% | 100.0% | 0.867 | 0.52 |
| B1_DR_CNN | 63.6% | 41.8 | 5.0% | 100.0% | 0.867 | 0.50 |
| M1_Belief_CNN | 84.4% | 25.8 | 6.7% | 100.0% | 0.868 | 0.61 |
| M2_GRU_Asym | 60.8% | 44.6 | 4.4% | 100.0% | 0.867 | 0.50 |
| M3_Hybrid_All | 83.9% | 25.6 | 5.0% | 100.0% | 0.868 | 0.58 |
| M4_Active_Hybrid | 80.6% | 26.9 | 9.2% | 21.3% | 0.868 | 0.65 |
| Baseline | 90.0% | 19.6 | 0.3% | 100.0% | 0.868 | 0.00 |
