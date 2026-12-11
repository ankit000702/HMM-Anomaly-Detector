"""
Anomaly Detector with Hidden Markov Models (HMMs)
-------------------------------------------------
Creates simulated machine sensor data, trains a Gaussian HMM on normal
operating data, calibrates a likelihood threshold, and detects anomalies
using overlapping sliding windows.

Run:
    pip install -r requirements.txt
    python main.py
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from hmmlearn.hmm import GaussianHMM
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

RANDOM_SEED = 42
N_TRAIN = 2500
N_TEST = 1400
WINDOW_SIZE = 50
STEP_SIZE = 5
N_STATES = 3
THRESHOLD_PERCENTILE = 1.0

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "dataset"
OUTPUT_DIR = ROOT / "outputs"
DATA_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)


def simulate_normal_sensor_data(n_samples, rng):
    """Simulate a normal machine with three persistent operating regimes."""
    # State 0: idle, State 1: regular production, State 2: high load.
    means = np.array([38.0, 55.0, 72.0])
    stds = np.array([1.8, 2.5, 3.0])
    transition = np.array([
        [0.94, 0.055, 0.005],
        [0.035, 0.93, 0.035],
        [0.005, 0.055, 0.94],
    ])

    states = np.zeros(n_samples, dtype=int)
    readings = np.zeros(n_samples, dtype=float)
    states[0] = 1

    for i in range(n_samples):
        if i > 0:
            states[i] = rng.choice(3, p=transition[states[i - 1]])
        readings[i] = rng.normal(means[states[i]], stds[states[i]])

    return readings, states


def create_dataset():
    """Create normal training data and a test stream with injected anomalies."""
    rng = np.random.default_rng(RANDOM_SEED)
    train_values, train_states = simulate_normal_sensor_data(N_TRAIN, rng)
    test_values, test_states = simulate_normal_sensor_data(N_TEST, rng)

    # Inject several abnormal patterns into the test stream:
    # a short spike, a sustained elevated level, and a gradual drift.
    anomaly_intervals = [(260, 300), (650, 760), (1050, 1140)]
    test_values[260:300] += 22.0
    test_values[650:760] += 15.0
    test_values[1050:1140] += np.linspace(0, 24, 90)

    point_labels = np.zeros(N_TEST, dtype=int)
    for start, end in anomaly_intervals:
        point_labels[start:end] = 1

    train_df = pd.DataFrame({
        "time": np.arange(N_TRAIN),
        "sensor_reading": train_values,
        "operating_state_simulated": train_states,
    })
    test_df = pd.DataFrame({
        "time": np.arange(N_TEST),
        "sensor_reading": test_values,
        "is_anomaly": point_labels,
        "operating_state_simulated": test_states,
    })

    train_df.to_csv(DATA_DIR / "normal_training_data.csv", index=False)
    test_df.to_csv(DATA_DIR / "machine_sensor_test_data.csv", index=False)
    return train_df, test_df, anomaly_intervals


def make_windows(values, window_size, step_size):
    """Return windows and their starting positions."""
    starts = np.arange(0, len(values) - window_size + 1, step_size)
    windows = [values[s:s + window_size].reshape(-1, 1) for s in starts]
    return windows, starts


def score_windows(model, windows):
    """Average log-likelihood per observation for each window."""
    return np.array([model.score(window) / len(window) for window in windows])


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    train_df, test_df, anomaly_intervals = create_dataset()

    x_train = train_df["sensor_reading"].to_numpy().reshape(-1, 1)
    x_test = test_df["sensor_reading"].to_numpy()

    # Train the Gaussian HMM on normal data only.
    # Three states represent idle, normal production, and high-load operation.
    model = GaussianHMM(
        n_components=N_STATES,
        covariance_type="diag",
        n_iter=200,
        tol=1e-3,
        random_state=RANDOM_SEED,
        min_covar=1e-3,
    )
    model.fit(x_train)

    train_windows, _ = make_windows(x_train.ravel(), WINDOW_SIZE, STEP_SIZE)
    train_scores = score_windows(model, train_windows)

    # A low likelihood means that a window is unlikely under normal operation.
    threshold = np.percentile(train_scores, THRESHOLD_PERCENTILE)

    test_windows, test_starts = make_windows(x_test, WINDOW_SIZE, STEP_SIZE)
    test_scores = score_windows(model, test_windows)
    window_flags = test_scores < threshold

    # Convert window-level flags to point-level flags. Every point covered by
    # a flagged window is marked as anomalous.
    point_predictions = np.zeros(len(x_test), dtype=int)
    for start, flagged in zip(test_starts, window_flags):
        if flagged:
            point_predictions[start:start + WINDOW_SIZE] = 1

    point_truth = test_df["is_anomaly"].to_numpy()
    precision = precision_score(point_truth, point_predictions, zero_division=0)
    recall = recall_score(point_truth, point_predictions, zero_division=0)
    f1 = f1_score(point_truth, point_predictions, zero_division=0)
    matrix = confusion_matrix(point_truth, point_predictions, labels=[0, 1])

    print("\nHMM ANOMALY DETECTION RESULTS")
    print("----------------------------")
    print(f"Hidden states: {N_STATES}")
    print(f"Window size: {WINDOW_SIZE}")
    print(f"Window step: {STEP_SIZE}")
    print(f"Training likelihood threshold (per observation): {threshold:.4f}")
    print(f"Precision: {precision:.3f}")
    print(f"Recall:    {recall:.3f}")
    print(f"F1-score:  {f1:.3f}")
    print("Confusion matrix [[TN, FP], [FN, TP]]:")
    print(matrix)
    print("\nLearned state means:")
    print(np.sort(model.means_.ravel()))

    # Plot the sensor stream and shade detected anomaly regions.
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(test_df["time"], x_test, color="steelblue", linewidth=1,
            label="Sensor reading")
    ax.fill_between(
        test_df["time"], x_test.min() - 5, x_test.max() + 5,
        where=point_truth.astype(bool), color="orange", alpha=0.18,
        label="Injected anomaly (ground truth)"
    )
    ax.fill_between(
        test_df["time"], x_test.min() - 5, x_test.max() + 5,
        where=point_predictions.astype(bool), color="red", alpha=0.22,
        label="HMM detected anomaly"
    )
    ax.set_title("Machine Sensor Anomaly Detection using a Gaussian HMM")
    ax.set_xlabel("Time step")
    ax.set_ylabel("Sensor reading")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "anomaly_detection.png", dpi=160)
    plt.close(fig)

    # Plot likelihood scores against the learned threshold.
    fig, ax = plt.subplots(figsize=(14, 4))
    centers = test_starts + WINDOW_SIZE // 2
    ax.plot(centers, test_scores, color="purple", linewidth=1,
            label="Test window log-likelihood per observation")
    ax.axhline(threshold, color="red", linestyle="--",
               label=f"Threshold ({THRESHOLD_PERCENTILE}th training percentile)")
    ax.set_title("Sliding-window HMM likelihood scores")
    ax.set_xlabel("Window center (time step)")
    ax.set_ylabel("Average log-likelihood")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "likelihood_scores.png", dpi=160)
    plt.close(fig)

    # Save scores and point predictions for inspection.
    result_df = test_df.copy()
    result_df["hmm_anomaly_prediction"] = point_predictions
    result_df.to_csv(OUTPUT_DIR / "detection_results.csv", index=False)

    print(f"\nFiles saved in: {OUTPUT_DIR}")
    print("- anomaly_detection.png")
    print("- likelihood_scores.png")
    print("- detection_results.csv")


if __name__ == "__main__":
    main()
