from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from hmmlearn.hmm import GaussianHMM
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset"

st.set_page_config(
    page_title="HMM Machine Anomaly Detector",
    page_icon="📈",
    layout="wide",
)

st.title("📈 Machine Sensor Anomaly Detection")
st.caption("Gaussian Hidden Markov Model (HMM) · Predictive maintenance demonstration")

@st.cache_data
def load_data():
    train = pd.read_csv(DATA / "normal_training_data.csv")
    test = pd.read_csv(DATA / "machine_sensor_test_data.csv")
    return train, test

train_df, test_df = load_data()

with st.sidebar:
    st.header("Model configuration")
    n_states = st.slider("Hidden states", 2, 6, 3)
    window_size = st.slider("Sliding window size", 20, 100, 50, 5)
    step_size = st.slider("Window step", 1, 20, 5)
    percentile = st.slider("Training threshold percentile", 0.5, 10.0, 1.0, 0.5)
    st.caption("The HMM is trained only on normal training sensor readings.")

st.markdown(
    "This demo learns normal machine behavior, scores overlapping test windows, "
    "and flags windows whose average log-likelihood falls below the training threshold."
)

c1, c2, c3 = st.columns(3)
c1.metric("Training observations", f"{len(train_df):,}")
c2.metric("Test observations", f"{len(test_df):,}")
c3.metric("Injected anomaly intervals", "3")

with st.expander("About the simulated dataset"):
    st.write(
        "The training stream simulates three operating regimes: idle, regular "
        "production, and high load. The test stream contains a short spike, a "
        "sustained elevated level, and a gradual drift. Ground-truth labels are "
        "included only to evaluate this educational simulation."
    )

def make_windows(values, size, step):
    starts = np.arange(0, len(values) - size + 1, step)
    windows = [values[s:s + size].reshape(-1, 1) for s in starts]
    return windows, starts

def score_windows(model, windows):
    return np.asarray([model.score(w) / len(w) for w in windows])

@st.cache_data(show_spinner=False)
def run_detection(n_states, window_size, step_size, percentile):
    x_train = train_df["sensor_reading"].to_numpy().reshape(-1, 1)
    x_test = test_df["sensor_reading"].to_numpy()
    model = GaussianHMM(
        n_components=n_states,
        covariance_type="diag",
        n_iter=200,
        tol=1e-3,
        random_state=42,
        min_covar=1e-3,
    )
    model.fit(x_train)

    train_windows, _ = make_windows(x_train.ravel(), window_size, step_size)
    train_scores = score_windows(model, train_windows)
    threshold = float(np.percentile(train_scores, percentile))

    test_windows, starts = make_windows(x_test, window_size, step_size)
    scores = score_windows(model, test_windows)
    window_flags = scores < threshold

    point_pred = np.zeros(len(x_test), dtype=int)
    for start, flagged in zip(starts, window_flags):
        if flagged:
            point_pred[start:start + window_size] = 1

    truth = test_df["is_anomaly"].to_numpy()
    metrics = {
        "precision": precision_score(truth, point_pred, zero_division=0),
        "recall": recall_score(truth, point_pred, zero_division=0),
        "f1": f1_score(truth, point_pred, zero_division=0),
        "matrix": confusion_matrix(truth, point_pred, labels=[0, 1]),
    }
    return threshold, starts, scores, point_pred, metrics, np.sort(model.means_.ravel())

run_button = st.button("▶ Run anomaly detection", type="primary", use_container_width=True)

if "run_model" not in st.session_state:
    st.session_state.run_model = True

if run_button:
    st.session_state.run_model = True

if st.session_state.run_model:
    with st.spinner("Training Gaussian HMM and scoring sliding windows..."):
        threshold, starts, scores, point_pred, metrics, state_means = run_detection(
            n_states, window_size, step_size, percentile
        )

    st.success("Detection completed.")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Precision", f"{metrics['precision']:.1%}")
    m2.metric("Recall", f"{metrics['recall']:.1%}")
    m3.metric("F1-score", f"{metrics['f1']:.1%}")
    m4.metric("Likelihood threshold", f"{threshold:.4f}")

    st.subheader("Sensor readings and detected anomalies")
    fig, ax = plt.subplots(figsize=(14, 5))
    x = test_df["sensor_reading"].to_numpy()
    t = test_df["time"].to_numpy()
    y_min, y_max = float(x.min() - 5), float(x.max() + 5)
    ax.plot(t, x, color="#2878B5", linewidth=1, label="Sensor reading")
    ax.fill_between(
        t, y_min, y_max,
        where=test_df["is_anomaly"].to_numpy().astype(bool),
        color="orange", alpha=0.20, label="Injected anomaly (ground truth)"
    )
    ax.fill_between(
        t, y_min, y_max,
        where=point_pred.astype(bool),
        color="red", alpha=0.20, label="HMM detected anomaly"
    )
    ax.set_xlabel("Time step")
    ax.set_ylabel("Sensor reading")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.subheader("Sliding-window likelihood scores")
    centers = starts + window_size // 2
    fig2, ax2 = plt.subplots(figsize=(14, 4))
    ax2.plot(centers, scores, color="purple", linewidth=1.2, label="Average log-likelihood")
    ax2.axhline(threshold, color="red", linestyle="--", label=f"Threshold ({percentile}th percentile)")
    ax2.set_xlabel("Window center (time step)")
    ax2.set_ylabel("Average log-likelihood")
    ax2.grid(alpha=0.25)
    ax2.legend()
    fig2.tight_layout()
    st.pyplot(fig2, use_container_width=True)
    plt.close(fig2)

    st.subheader("Model evaluation")
    cm = metrics["matrix"]
    eval_df = pd.DataFrame(
        cm,
        index=["Actual normal", "Actual anomaly"],
        columns=["Predicted normal", "Predicted anomaly"],
    )
    st.dataframe(eval_df, use_container_width=True)
    st.write("Learned state means:", ", ".join(f"{v:.2f}" for v in state_means))

    results = test_df.copy()
    results["hmm_anomaly_prediction"] = point_pred
    st.download_button(
        "⬇ Download detection results CSV",
        results.to_csv(index=False).encode("utf-8"),
        file_name="hmm_detection_results.csv",
        mime="text/csv",
    )

with st.expander("Model selection and methodology"):
    st.markdown("""
    **Hidden-state selection:** The default is three states because the simulated
    machine has three operating regimes: idle, regular production, and high load.
    For real data, compare several state counts on held-out normal data and assess
    likelihood, stability, and operational interpretability.

    **Threshold:** The default threshold is the selected low percentile of
    average training-window log-likelihood. A test window is flagged when its
    score is below this threshold.

    **Sliding window:** The window moves through the continuous test stream by
    the configured step size. Every time point covered by a flagged window is
    marked as an anomaly.

    **Limitation:** This is a synthetic educational demonstration, not a
    validated industrial safety or predictive-maintenance system.
    """)

st.divider()
st.caption("HMM Anomaly Detector · Educational project · Simulated sensor data")
