# Resilient Three-Tier Hierarchical Wireless Sensor Network (WSN) Architecture

## Overview
Distributed Wireless Sensor Networks (WSNs) and Cyber-Physical Systems (CPS) are vulnerable to **False Data Injection (FDI)** attacks, where compromised field sensors transmit falsified telemetry to corrupt central decision-making. 

This repository implements and experimentally evaluates a **three-tier hierarchical sensing framework** featuring an **offline-trained Isolation Forest** paired with a **Modified Z-Score (MAD) statistical filter** at the Tier 2 Cluster Head layer to isolate compromised sensors prior to telemetry aggregation.

---

## System Architecture
1. **Tier 1 — Multi-Sensor Nodes (Edge Observation Layer):**
   - 20 distributed sensor nodes collect physical measurements (`220V` nominal signal with `0.8V` Gaussian noise) and transmit observations to local Cluster Heads.
2. **Tier 2 — Adaptive Cluster Heads (Secure Aggregation & Fusion Layer):**
   - 4 Cluster Heads execute real-time inference using an **offline-trained Isolation Forest** (`n=500` historical cycles) and **Modified Z-Score** outlier detection, comparing **`AND`** vs. **`OR`** decision-fusion rules before aggregating clean readings.
3. **Tier 3 — Sink Node / Central Base Station (Global Integration Layer):**
   - Integrates verified telemetry packets across all clusters into a unified central signal.

---

## Experimental Benchmarks (15% Compromised Nodes, `t >= 50`)

| Aggregation Strategy | Sink RMSE (V) | Error Reduction | Recall (Detection) | False Positive Rate | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Unprotected Baseline (Mean)** | `2.589 V` | — | — | — | — |
| **Tier-2 Secure Fusion (`AND` Rule)** | `0.343 V` | `86.8%` | `90.7%` | `1.1%` | **`92.2%`** |
| **Tier-2 Secure Fusion (`OR` Rule)** | **`0.214 V`** | **`91.7%`** | **`100.0%`** | `7.4%` | `82.6%` |

* **Inference Latency:** Offline pre-training reduced Tier-2 execution time from `642.8 ms/step` to **`35.46 ms/step`** across all 4 clusters (`~8.9 ms` per Cluster Head).
* **Backhaul Packet Overhead:** Hierarchical clustering reduced backhaul packet count to the Base Station by **80%** (`2,000` raw packets reduced to `400` aggregated packets over 100 cycles).

---

## Visual Results

### 1. Base Station Telemetry Resilience (`Baseline` vs. `AND` vs. `OR`)
![Attack Mitigation](chart1_attack_mitigation.png)

### 2. Precision, Recall, and F1-Score Across Attack Ratios (5%–30%)
![Detection Metrics](chart2_detection_accuracy.png)

### 3. Backhaul Packet-Count Reduction (Tier 2 → Tier 3)
![Overhead Efficiency](chart3_overhead_efficiency.png)

---

## How to Run
```bash
pip install numpy matplotlib scikit-learn
python simulate_3tier_wsn.py
```
