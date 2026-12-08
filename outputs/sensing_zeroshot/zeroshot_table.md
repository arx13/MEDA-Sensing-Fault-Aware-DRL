### Success Rate (%) Across 10 Sensing-Fault Scenarios

| Scenario | B0_Vanilla_Elfar (raw) | B0_Vanilla_Elfar (+stall_rec) | Baseline | B0_Vanilla_Elfar (naive_bbox) |
|---|---:|---:|---:|---:|
| `01_clean` | 88.0% | 96.0% | 92.0% | 88.0% |
| `02_health_noise_quant` | 84.0% | 96.0% | 92.0% | 84.0% |
| `03_health_false_healthy` | 78.0% | 96.0% | 92.0% | 78.0% |
| `04_droplet_stuck_at` | 56.0% | 64.0% | 94.0% | 0.0% |
| `05_biofouling_hysteresis` | 34.0% | 62.0% | 94.0% | 0.0% |
| `06_scan_chain_correlated` | 68.0% | 78.0% | 96.0% | 56.0% |
| `07_ijtag_blackout_delay` | 62.0% | 54.0% | 88.0% | 58.0% |
| `08_adversarial_spoof` | 80.0% | 96.0% | 96.0% | 80.0% |
| `09_unified_moderate` | 50.0% | 68.0% | 88.0% | 0.0% |
| `10_unified_severe_ood` | 22.0% | 22.0% | 78.0% | 0.0% |
| **Mean (All 10)** | **62.2%** | **73.2%** | **91.0%** | **44.4%** |
| **Mean (9 Faulty)** | **59.3%** | **70.7%** | **90.9%** | **39.6%** |

### Aggregate Operational Metrics (Averaged Over 9 Faulty Scenarios)

| Method | Faulty Succ. (%) | Mean Cycles | False-Term (%) | Sense Frac (%) | Final Health | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| B0_Vanilla_Elfar (raw) | 59.3% | 46.6 | 1.1% | 100.0% | 0.867 | 0.46 |
| B0_Vanilla_Elfar (+stall_rec) | 70.7% | 36.8 | 5.1% | 100.0% | 0.867 | 0.48 |
| Baseline | 90.9% | 19.1 | 0.2% | 100.0% | 0.868 | 0.00 |
| B0_Vanilla_Elfar (naive_bbox) | 39.6% | 61.0 | 0.4% | 100.0% | 0.867 | 0.49 |
