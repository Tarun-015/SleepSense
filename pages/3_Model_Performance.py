
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

from sklearn.metrics import confusion_matrix as sk_confusion_matrix

RESULTS = Path(__file__).resolve().parent.parent / "final output"
STAGES = ["W", "N1", "N2", "N3", "REM"]


@st.cache_data
def load_results():
    comparison = pd.read_csv(RESULTS / "model_comparison.csv").rename(
        columns={"Cohen Kappa": "Cohen's Kappa"}
    )
    stage_wise = pd.read_csv(RESULTS / "stage_wise_comparison.csv")
    predictions = pd.read_csv(RESULTS / "final_test_predictions.csv")
    return comparison, stage_wise, predictions


comparison_df, stage_wise_df, predictions_df = load_results()

st.set_page_config(
    page_title="Model Performance | SleepSense",
    page_icon="🧠",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #F8F7FF, #F1F7FF);
}
h1, h2, h3 {
    color: #303C70 !important;
}
div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #E7EAF5;
    padding: 16px;
    border-radius: 14px;
}
</style>
""", unsafe_allow_html=True)


# ---------------- HEADER ----------------

st.title("Model Performance")
st.caption(
    "Evaluation and comparison of classical machine-learning models "
    "for EEG-based sleep-stage classification."
)

st.divider()


# ---------------- EXPERIMENT CONTEXT ----------------

st.subheader("Evaluation Methodology")

st.markdown("""
The final comparison holds out one whole person: neither of their two
nights is used in training or tuning.

| | Recordings | People |
|---|---|---|
| Development (training and tuning) | SC4001, SC4002, SC4011, SC4012 | 2 |
| Held-out test | SC4021, SC4022 | 1 |

- Each person has two recordings (nights); the last digit of the ID is the night.
- Evaluation: subject-independent held-out test
- Primary metrics: Macro F1 and Balanced Accuracy
""")

c1, c2, c3 = st.columns(3)
c1.metric("Development", "4 recordings · 2 people")
c2.metric("Held-out test", "2 recordings · 1 person")
c3.metric("Held-out Epochs", f"{len(predictions_df):,}")

st.warning(
    "The held-out test set is one person (two nights). "
    "These results are preliminary and should not be interpreted "
    "as evidence of clinical or population-wide generalization."
)

st.divider()


# ---------------- OVERALL COMPARISON ----------------

st.subheader("Overall Model Comparison")

display_df = comparison_df.copy()

metric_columns = [
    "Accuracy",
    "Balanced Accuracy",
    "Macro F1",
    "Cohen's Kappa"
]

for col in metric_columns:
    display_df[col] = display_df[col].map(
        lambda value: f"{value:.4f}"
    )

st.dataframe(
    display_df,
    width="stretch",
    hide_index=True
)

st.caption(
    "All three models were evaluated on the same held-out recordings. "
    "Source: final output/model_comparison.csv."
)


# ---------------- KEY METRICS ----------------

st.subheader("Selected Model: Baseline SVM")

metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)

selected = comparison_df.set_index("Model").loc["Baseline SVM"]

metric_col1.metric("Accuracy", f"{selected['Accuracy']:.2%}")
metric_col2.metric("Balanced Accuracy", f"{selected['Balanced Accuracy']:.2%}")
metric_col3.metric("Macro F1", f"{selected['Macro F1']:.2%}")
kappa = selected["Cohen's Kappa"]
metric_col4.metric("Cohen's Kappa", f"{kappa:.4f}")

st.info(
    "Baseline SVM is retained as the current preferred model because "
    "it achieved the highest Macro F1 and Balanced Accuracy among "
    "the three evaluated models."
)

st.divider()


# ---------------- METRIC COMPARISON CHART ----------------

st.subheader("Performance Across Models")

selected_metric = st.selectbox(
    "Choose evaluation metric",
    metric_columns,
    index=2
)

fig, ax = plt.subplots(figsize=(10, 4))

ax.bar(
    comparison_df["Model"],
    comparison_df[selected_metric] * 100
)

ax.set_ylabel(f"{selected_metric} (%)")
ax.set_title(f"{selected_metric} Comparison")
ax.set_ylim(0, 105)
ax.grid(axis="y", alpha=0.2)

fig.tight_layout()
st.pyplot(fig)
plt.close(fig)


# ---------------- STAGE-WISE F1 ----------------

st.divider()
st.subheader("Sleep-Stage Classification Performance")

stage_f1 = (
    stage_wise_df.pivot(index="Sleep Stage", columns="Model", values="F1 Score")
    .reindex(STAGES)
    .reset_index()
)

st.markdown(
    "Macro-level metrics can hide differences between individual "
    "sleep stages. The chart below shows the F1 score for each stage."
)

fig, ax = plt.subplots(figsize=(11, 5))

x = np.arange(len(stage_f1))
width = 0.24

ax.bar(
    x - width,
    stage_f1["Baseline SVM"],
    width,
    label="Baseline SVM"
)

ax.bar(
    x,
    stage_f1["Tuned SVM"],
    width,
    label="Tuned SVM"
)

ax.bar(
    x + width,
    stage_f1["Random Forest"],
    width,
    label="Random Forest"
)

ax.set_xticks(x)
ax.set_xticklabels(stage_f1["Sleep Stage"])
ax.set_ylabel("F1 Score")
ax.set_ylim(0, 1.05)
ax.set_title("F1 Score by Sleep Stage")
ax.legend()
ax.grid(axis="y", alpha=0.2)

fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

st.dataframe(
    stage_f1.style.format({
        "Baseline SVM": "{:.4f}",
        "Tuned SVM": "{:.4f}",
        "Random Forest": "{:.4f}"
    }),
    width="stretch",
    hide_index=True
)

st.warning(
    "N1 remains the most challenging class. Its low F1 scores indicate "
    "that the current feature-based models struggle to distinguish "
    "N1 reliably."
)


# ---------------- CONFUSION MATRICES ----------------

def plot_confusion_matrix(matrix, title):
    fig, ax = plt.subplots(figsize=(8, 6))
    image = ax.imshow(matrix, interpolation="nearest")
    ax.set_title(title)
    ax.set_xlabel("Predicted Stage")
    ax.set_ylabel("Actual Stage")
    ax.set_xticks(np.arange(len(STAGES)))
    ax.set_yticks(np.arange(len(STAGES)))
    ax.set_xticklabels(STAGES)
    ax.set_yticklabels(STAGES)
    threshold = matrix.max() / 2
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                    color="white" if matrix[i, j] > threshold else "black")
    fig.colorbar(image, ax=ax, label="Number of Epochs")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


st.divider()
st.subheader("Baseline SVM Confusion Matrix")

st.caption(
    "The model used by the Sleep Prediction page, on the held-out person. "
    "Rows are actual stages, columns are predicted stages. "
    "Computed from final output/final_test_predictions.csv."
)

plot_confusion_matrix(
    sk_confusion_matrix(
        predictions_df["actual_stage"], predictions_df["predicted_stage"], labels=STAGES
    ),
    "Baseline SVM: Confusion Matrix",
)

with st.expander("Tuned SVM confusion matrix (for comparison)"):
    st.caption(
        "From the tuning notebook (05_Model_Optimization). Its per-epoch "
        "predictions are not saved in the repository, so these counts are "
        "recorded here rather than recomputed."
    )
    plot_confusion_matrix(
        np.array([
            [3675, 87, 13, 0, 3],
            [34, 65, 86, 0, 93],
            [2, 35, 847, 36, 27],
            [8, 3, 73, 130, 0],
            [7, 16, 14, 1, 304],
        ]),
        "Tuned SVM: Confusion Matrix",
    )


# ---------------- INTERPRETATION ----------------

st.divider()
st.subheader("Research Interpretation")

st.markdown("""
**1. Wake-stage classification**

All three models perform strongly on Wake (W). However, this class
has the largest representation in the dataset.

**2. N1 classification**

N1 remains difficult to classify. The baseline SVM achieves a
higher N1 F1 score than the tuned SVM and Random Forest.

**3. N2 and N3 classification**

The baseline SVM performs comparatively well on N2 and N3.
The tuned SVM improves some metrics but does not improve overall
macro-level performance.

**4. Model selection**

Hyperparameter tuning improved accuracy and Cohen's Kappa, but
reduced Macro F1 and Balanced Accuracy. This illustrates why
accuracy alone is insufficient for imbalanced sleep-stage data.
""")

st.divider()

st.caption(
    "SleepSense | Model Evaluation | Research and educational use only."
)
