import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

# Set random seed for reproducible results
np.random.seed(42)

# ==========================================
# 1. NETWORK & SIMULATION PARAMETERS
# ==========================================
TIME_STEPS = 100
NUM_CLUSTERS = 4
NODES_PER_CLUSTER = 5
TOTAL_NODES = NUM_CLUSTERS * NODES_PER_CLUSTER
ATTACK_START = 50       # Time step when False Data Injection (FDI) begins
NOISE_STD = 0.8         # Natural sensor Gaussian noise standard deviation (V)
BASE_VOLTAGE = 220.0    # Nominal physical signal baseline (V)

# Generate ground-truth physical signal (e.g., grid voltage / ambient telemetry)
t = np.arange(TIME_STEPS)
true_signal = BASE_VOLTAGE + 3.0 * np.sin(2 * np.pi * t / 40.0)


# ==========================================
# 2. OFFLINE TRAINING FOR TIER 2 DETECTOR
# ==========================================
def train_offline_isolation_forest(num_training_cycles=500):
    """Pre-trains Isolation Forest offline on clean historical sensor residuals
    (node reading minus cluster median) so Tier 2 Cluster Heads perform fast,
    statistically sound inference without re-training on n=5 samples per step."""
    clean_residuals = []
    for _ in range(num_training_cycles):
        # Simulate clean 5-node cluster readings with normal sensor noise
        cluster_sample = BASE_VOLTAGE + np.random.normal(0, NOISE_STD, NODES_PER_CLUSTER)
        cluster_median = np.median(cluster_sample)
        residuals = np.abs(cluster_sample - cluster_median)
        clean_residuals.extend(residuals)

    X_train = np.array(clean_residuals).reshape(-1, 1)
    iso_model = IsolationForest(
        n_estimators=100,
        contamination=0.02,  # Expected natural outlier rate in clean operation
        random_state=42
    )
    iso_model.fit(X_train)
    return iso_model


# ==========================================
# 3. TIER 1: MULTI-SENSOR NODES
# ==========================================
def generate_tier1_observations(compromised_ratio=0.15):
    """Simulates Tier 1 sensor nodes collecting local readings with Gaussian noise,
    plus False Data Injection (FDI) attacks on compromised nodes after t=50."""
    num_compromised = max(1, int(round(TOTAL_NODES * compromised_ratio)))
    compromised_indices = np.random.choice(TOTAL_NODES, num_compromised, replace=False)

    readings = np.zeros((TIME_STEPS, TOTAL_NODES))
    ground_truth_labels = np.zeros((TIME_STEPS, TOTAL_NODES), dtype=int)

    for step in range(TIME_STEPS):
        # Normal sensor observations with natural Gaussian noise
        readings[step, :] = true_signal[step] + np.random.normal(0, NOISE_STD, TOTAL_NODES)

        # Inject False Data Injection (moderate-to-high bias + jitter) after ATTACK_START
        if step >= ATTACK_START:
            for idx in compromised_indices:
                # Include both subtle (+6V to +15V) and strong (+15V to +30V) injections
                readings[step, idx] += np.random.uniform(6.0, 28.0)
                ground_truth_labels[step, idx] = 1

    return readings, ground_truth_labels


# ==========================================
# 4. TIER 2: ADAPTIVE CLUSTER HEADS
# ==========================================
def tier2_unprotected_fusion(readings):
    """Baseline Cluster Head: Simple mean aggregation without security filtering."""
    cluster_outputs = np.zeros((TIME_STEPS, NUM_CLUSTERS))
    for c in range(NUM_CLUSTERS):
        start_idx = c * NODES_PER_CLUSTER
        end_idx = start_idx + NODES_PER_CLUSTER
        cluster_outputs[:, c] = np.mean(readings[:, start_idx:end_idx], axis=1)
    return cluster_outputs


def tier2_secure_adaptive_fusion(readings, iso_model, fusion_mode="OR", z_thresh=3.0):
    """Proposed Secure Cluster Head: Combines Modified Z-Score (MAD-based) with
    pre-trained Isolation Forest inference. Supports 'AND' vs 'OR' decision rules."""
    cluster_outputs = np.zeros((TIME_STEPS, NUM_CLUSTERS))
    detected_labels = np.zeros_like(readings, dtype=int)
    inference_times_ms = []
    packets_sent_to_tier3 = 0

    for step in range(TIME_STEPS):
        t0 = time.perf_counter()
        for c in range(NUM_CLUSTERS):
            start_idx = c * NODES_PER_CLUSTER
            end_idx = start_idx + NODES_PER_CLUSTER
            cluster_data = readings[step, start_idx:end_idx]

            # 1. Statistical Check: Modified Z-Score using Median Absolute Deviation
            median = np.median(cluster_data)
            residuals = np.abs(cluster_data - median)
            mad = np.median(residuals) + 1e-6
            modified_z = 0.6745 * residuals / mad

            # 2. ML Check: Fast Inference using Pre-Trained Isolation Forest
            iso_preds = iso_model.predict(residuals.reshape(-1, 1))  # -1 = Anomaly

            # 3. Decision Rule Comparison ('AND' vs 'OR')
            clean_values = []
            for i in range(NODES_PER_CLUSTER):
                z_flag = modified_z[i] > z_thresh
                iso_flag = (iso_preds[i] == -1)

                if fusion_mode == "AND":
                    is_malicious = z_flag and iso_flag
                else:  # "OR" fusion rule
                    is_malicious = z_flag or iso_flag

                if is_malicious:
                    detected_labels[step, start_idx + i] = 1
                else:
                    clean_values.append(cluster_data[i])

            # Resilient fallback to cluster median if majority of nodes are flagged
            if len(clean_values) > 0:
                cluster_outputs[step, c] = np.mean(clean_values)
            else:
                cluster_outputs[step, c] = median

            # 1 fused telemetry packet transmitted per cluster to Tier 3 Base Station
            packets_sent_to_tier3 += 1

        t1 = time.perf_counter()
        inference_times_ms.append((t1 - t0) * 1000.0)

    return cluster_outputs, detected_labels, np.mean(inference_times_ms), packets_sent_to_tier3


# ==========================================
# 5. TIER 3: SINK NODE / BASE STATION
# ==========================================
def tier3_base_station_integration(cluster_outputs):
    """Central Base Station integrates fused telemetry across all clusters."""
    return np.mean(cluster_outputs, axis=1)


# ==========================================
# 6. EVALUATION & CHART GENERATION
# ==========================================
def compute_classification_metrics(y_true, y_pred):
    """Computes Precision, Recall, F1-Score, and False Positive Rate (FPR)."""
    precision = precision_score(y_true, y_pred, zero_division=0) * 100.0
    recall = recall_score(y_true, y_pred, zero_division=0) * 100.0
    f1 = f1_score(y_true, y_pred, zero_division=0) * 100.0
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = (fp / (fp + tn)) * 100.0 if (fp + tn) > 0 else 0.0
    return precision, recall, f1, fpr


if __name__ == "__main__":
    # Step A: Offline model training
    iso_model = train_offline_isolation_forest(num_training_cycles=500)

    # Step B: Primary Experiment (15% compromised nodes) comparing Baseline, AND, and OR
    readings, gt_labels = generate_tier1_observations(compromised_ratio=0.15)

    unprotected_sink = tier3_base_station_integration(tier2_unprotected_fusion(readings))

    and_clusters, and_preds, and_latency, _ = tier2_secure_adaptive_fusion(
        readings, iso_model, fusion_mode="AND", z_thresh=3.5
    )
    and_sink = tier3_base_station_integration(and_clusters)

    or_clusters, or_preds, or_latency, secure_packets = tier2_secure_adaptive_fusion(
        readings, iso_model, fusion_mode="OR", z_thresh=3.0
    )
    or_sink = tier3_base_station_integration(or_clusters)

    # Calculate Attack-Window RMSE (t >= 50)
    rmse_base = np.sqrt(np.mean((unprotected_sink[ATTACK_START:] - true_signal[ATTACK_START:]) ** 2))
    rmse_and = np.sqrt(np.mean((and_sink[ATTACK_START:] - true_signal[ATTACK_START:]) ** 2))
    rmse_or = np.sqrt(np.mean((or_sink[ATTACK_START:] - true_signal[ATTACK_START:]) ** 2))
    rmse_reduction_or = ((rmse_base - rmse_or) / rmse_base) * 100.0

    # Calculate Detection Metrics during Attack Window (t >= 50)
    gt_flat = gt_labels[ATTACK_START:].flatten()
    p_and, r_and, f1_and, fpr_and = compute_classification_metrics(gt_flat, and_preds[ATTACK_START:].flatten())
    p_or, r_or, f1_or, fpr_or = compute_classification_metrics(gt_flat, or_preds[ATTACK_START:].flatten())

    print("=================================================================")
    print("   UPGRADED 3-TIER WSN SECURITY BENCHMARK (15% COMPROMISED)      ")
    print("=================================================================")
    print(f"Unprotected Baseline Sink RMSE : {rmse_base:.3f} V")
    print(f"Secure Fusion ('AND' Rule) RMSE: {rmse_and:.3f} V  (F1: {f1_and:.1f}%, Recall: {r_and:.1f}%, FPR: {fpr_and:.1f}%)")
    print(f"Secure Fusion ('OR' Rule)  RMSE: {rmse_or:.3f} V  (F1: {f1_or:.1f}%, Recall: {r_or:.1f}%, FPR: {fpr_or:.1f}%)")
    print(f"RMSE Error Reduction ('OR' vs Baseline): {rmse_reduction_or:.1f}%")
    print(f"Average Tier-2 Inference Latency ('OR'): {or_latency:.3f} ms/step (Pre-trained offline)")
    print("=================================================================\n")

    # --- CHART 1: Attack Mitigation Comparison (Baseline vs AND vs OR) ---
    plt.figure(figsize=(10, 5))
    plt.plot(t, true_signal, label="Ground Truth Physical Signal", color="black", linestyle="--", linewidth=2)
    plt.plot(t, unprotected_sink, label=f"Unprotected Baseline (RMSE: {rmse_base:.2f}V)", color="#d62728", alpha=0.8)
    plt.plot(t, and_sink, label=f"Tier-2 'AND' Fusion (RMSE: {rmse_and:.2f}V)", color="#ff7f0e", alpha=0.85)
    plt.plot(t, or_sink, label=f"Tier-2 'OR' Fusion (RMSE: {rmse_or:.2f}V)", color="#1f77b4", linewidth=2)
