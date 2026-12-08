### Success Rate (%) Across 10 Sensing-Fault Scenarios

| Scenario | B0_Vanilla_Elfar (raw) | B0_Vanilla_Elfar (+stall_rec) | Baseline | B0_Vanilla_Elfar (naive_bbox) |
|---|---:|---:|---:|---:|
| `01_clean` | 85.0% | 95.0% | 92.5% | 85.0% |
| `02_health_noise_quant` | 82.5% | 95.0% | 92.5% | 82.5% |
| `03_health_false_healthy` | 77.5% | 95.0% | 92.5% | 77.5% |
| `04_droplet_stuck_at` | 55.0% | 65.0% | 95.0% | 0.0% |
| `05_biofouling_hysteresis` | 32.5% | 55.0% | 92.5% | 0.0% |
| `06_scan_chain_correlated` | 65.0% | 77.5% | 95.0% | 52.5% |
| `07_ijtag_blackout_delay` | 60.0% | 55.0% | 87.5% | 57.5% |
| `08_adversarial_spoof` | 80.0% | 95.0% | 95.0% | 80.0% |
| `09_unified_moderate` | 45.0% | 67.5% | 85.0% | 0.0% |
| `10_unified_severe_ood` | 22.5% | 22.5% | 75.0% | 0.0% |
| **Mean (All 10)** | **60.5%** | **72.2%** | **90.3%** | **43.5%** |
| **Mean (9 Faulty)** | **57.8%** | **69.7%** | **90.0%** | **38.9%** |

### Aggregate Operational Metrics (Averaged Over 9 Faulty Scenarios)

| Method | Faulty Succ. (%) | Mean Cycles | False-Term (%) | Sense Frac (%) | Final Health | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| B0_Vanilla_Elfar (raw) | 57.8% | 47.6 | 0.8% | 100.0% | 0.867 | 0.50 |
| B0_Vanilla_Elfar (+stall_rec) | 69.7% | 37.7 | 5.0% | 100.0% | 0.867 | 0.53 |
| Baseline | 90.0% | 19.6 | 0.3% | 100.0% | 0.868 | 0.00 |
| B0_Vanilla_Elfar (naive_bbox) | 38.9% | 61.5 | 0.3% | 100.0% | 0.867 | 0.50 |
