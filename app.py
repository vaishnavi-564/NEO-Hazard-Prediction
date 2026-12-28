
import streamlit as st
import numpy as np
import tensorflow as tf
import joblib
import json
import pandas as pd
import matplotlib.pyplot as plt

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="NEO Hazard Prediction",
    page_icon="☄️",
    layout="wide"
)

# ---------------- THEME ----------------

if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = True

# ---------------- SIDEBAR THEME TOGGLE ----------------

st.sidebar.title("☄️ NEO SYSTEM")

if st.sidebar.button("☀️ / 🌙 Toggle Theme"):
    st.session_state.dark_mode = not st.session_state.dark_mode

if st.session_state.dark_mode:
    bg = "#0B1120"
    card = "#172238"
    text = "#F1F5F9"
    accent = "#38BDF8"
    muted = "#A7B5C8"
else:
    bg = "#F1F5F9"
    card = "#FFFFFF"
    text = "#172033"
    accent = "#0284C7"
    muted = "#526174"

st.markdown(f"""
<style>
.stApp {{
    background-color: {bg};
    color: {text};
}}

[data-testid="stSidebar"] {{
    background-color: {card};
}}

h1, h2, h3, p, label, span {{
    color: {text};
}}

.hero {{
    background: linear-gradient(120deg, #102A43, #164E63);
    padding: 35px;
    border-radius: 18px;
    margin-bottom: 25px;
}}

.hero h1 {{
    color: #FFFFFF;
    font-size: 38px;
}}

.hero p {{
    color: #CBEAFE;
    font-size: 16px;
}}

.metric-card {{
    background: {card};
    padding: 22px;
    border-radius: 14px;
    border: 1px solid {accent};
    text-align: center;
    margin-bottom: 12px;
}}

.metric-value {{
    font-size: 28px;
    font-weight: bold;
    color: {accent};
}}

.metric-label {{
    font-size: 14px;
    color: {muted};
}}

div.stButton > button {{
    background-color: {accent};
    color: #FFFFFF;
    border-radius: 10px;
    border: none;
    font-weight: bold;
    padding: 12px 22px;
}}

</style>
""", unsafe_allow_html=True)


# ---------------- LOAD MODEL ----------------

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

@st.cache_resource
def load_model_files():

    model = tf.keras.models.load_model(
    BASE_DIR / "neo_hazard_ann.h5",
    compile=False
)

    scaler = joblib.load(BASE_DIR / "neo_scaler.pkl")

    with open(BASE_DIR / "neo_threshold.json", "r") as file:
        threshold = json.load(file)["threshold"]

    return model, scaler, threshold


try:
    model, scaler, threshold = load_model_files()

except Exception as e:
    st.error(f"Unable to load model files: {e}")
    st.stop()

# ---------------- HERO SECTION ----------------

st.markdown("""
<div class="hero">
    <h1>☄️ NEO HAZARD PREDICTION</h1>
    <p>Artificial Intelligence Based Near-Earth Object Classification System</p>
</div>
""", unsafe_allow_html=True)

# ---------------- PAGE NAVIGATION ----------------

if "current_page" not in st.session_state:
    st.session_state.current_page = "prediction"

tab1, tab2 = st.tabs([
    "🔭 NEO Prediction",
    "📊 Model Performance"
])

with tab1:

    st.session_state.current_page = "prediction"

    st.subheader("🔭 Asteroid Information")

    # Put your complete prediction input section here.
    # Put your prediction button and prediction results here.

with tab2:

    st.session_state.current_page = "performance"

    st.title("📊 Model Performance Dashboard")

    # Put your complete model performance section here.
    # Comparison table, highlights, graphs,
    # confusion matrix and project conclusion.

# ---------------- PROJECT METRICS ----------------

st.subheader("Project Overview")

c1, c2, c3, c4 = st.columns(4)

metrics = [
    ("90,836", "Dataset Records"),
    ("5", "Input Features"),
    ("2,497", "ANN Parameters"),
    ("0.9101", "ROC-AUC")
]

for col, (value, label) in zip([c1, c2, c3, c4], metrics):
    with col:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{value}</div>
            <div class="metric-label">{label}</div>
        </div>
        """, unsafe_allow_html=True)

st.divider()

# ---------------- INPUT SECTION ----------------

st.subheader("🔭 Asteroid Information")
st.write("Enter the asteroid's physical and orbital measurements.")

col1, col2 = st.columns(2)

with col1:
    diameter_min = st.number_input(
        "Minimum Diameter (km)",
        min_value=0.0001,
        value=0.1,
        format="%.4f"
    )

    relative_velocity = st.number_input(
        "Relative Velocity (km/h)",
        min_value=0.0,
        value=48000.0
    )

    absolute_magnitude = st.number_input(
        "Absolute Magnitude",
        value=23.5
    )

with col2:
    diameter_max = st.number_input(
        "Maximum Diameter (km)",
        min_value=0.0001,
        value=0.25,
        format="%.4f"
    )

    miss_distance = st.number_input(
        "Miss Distance (km)",
        min_value=0.0,
        value=37000000.0
    )

st.caption("All measurements must use the same units as the training dataset.")

# ---------------- PREDICTION ----------------

if st.button("🚀 PREDICT HAZARD STATUS", use_container_width=True):

    if diameter_max < diameter_min:
        st.error("Maximum diameter cannot be smaller than minimum diameter.")

    else:
        input_data = np.array([[
            diameter_min,
            diameter_max,
            relative_velocity,
            miss_distance,
            absolute_magnitude
        ]])

        scaled_input = scaler.transform(input_data)

        probability = float(
            model.predict(scaled_input, verbose=0)[0][0]
        )

        st.divider()
        st.subheader("Prediction Results")

        result_col1, result_col2 = st.columns(2)

        with result_col1:
            st.metric(
                "Hazard Probability",
                f"{probability * 100:.2f}%"
            )

        with result_col2:
            st.metric(
                "Classification Threshold",
                f"{threshold:.2f}"
            )

        st.progress(probability)

        if probability >= threshold:
            st.error("⚠️ POTENTIALLY HAZARDOUS OBJECT")
        else:
            st.success("✅ NON-HAZARDOUS OBJECT")

        st.warning(
            "This is an educational machine-learning prediction, "
            "not an official astronomical risk assessment."
        )

# =========================================================
# MODEL PERFORMANCE SECTION
# =========================================================

st.divider()

st.title("📊 MODEL PERFORMANCE DASHBOARD")

st.write(
    "Evaluation and comparison of four machine-learning models "
    "developed for Near-Earth Object hazard prediction."
)

# ---------------------------------------------------------
# MODEL COMPARISON DATA
# ---------------------------------------------------------

performance = pd.DataFrame({

    "Model": [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "Artificial Neural Network"
    ],

    "Accuracy": [
        78.44, 79.14, 80.74, 78.56
    ],

    "Precision": [
        29.86, 30.89, 31.99, 30.63
    ],

    "Recall": [
        93.95, 96.57, 91.15, 99.24
    ],

    "F1 Score": [
        45.32, 46.81, 47.36, 46.81
    ],

    "ROC-AUC": [
        87.96, 89.49, 90.00, 91.01
    ]

})

# ---------------------------------------------------------
# MODEL COMPARISON TABLE
# ---------------------------------------------------------

st.subheader("🏆 Model Comparison")

display_table = performance.copy()

for column in [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score",
    "ROC-AUC"
]:
    display_table[column] = display_table[column].map(
        lambda value: f"{value:.2f}%"
    )

st.markdown(
    display_table.to_html(index=False, border=0),
    unsafe_allow_html=True
)

st.caption(
    "ANN comparison metrics use the original 0.50 classification threshold."
)

# ---------------------------------------------------------
# BEST MODEL HIGHLIGHTS
# ---------------------------------------------------------

st.subheader("✨ Key Model Highlights")

c1, c2, c3, c4 = st.columns(4)

with c1:
    st.metric(
        "Best Accuracy",
        "80.74%"
    )
    st.caption("Random Forest")

with c2:
    st.metric(
        "Best Recall",
        "99.24%"
    )
    st.caption("ANN")

with c3:
    st.metric(
        "Best ROC-AUC",
        "91.01%"
    )
    st.caption("ANN")

with c4:
    st.metric(
        "Best F1 Score",
        "47.36%"
    )
    st.caption("Random Forest")

# ---------------------------------------------------------
# ACCURACY COMPARISON GRAPH
# ---------------------------------------------------------

st.divider()

st.subheader("📈 Accuracy Comparison")

fig1, ax1 = plt.subplots(figsize=(12, 5))

bars = ax1.bar(
    performance["Model"],
    performance["Accuracy"]
)

ax1.set_title("Accuracy of Different Models")
ax1.set_ylabel("Accuracy (%)")
ax1.set_ylim(0, 100)
ax1.tick_params(axis="x", rotation=15)

for bar in bars:
    height = bar.get_height()

    ax1.text(
        bar.get_x() + bar.get_width() / 2,
        height + 1,
        f"{height:.2f}%",
        ha="center"
    )

fig1.tight_layout()

st.pyplot(fig1, use_container_width=True)

plt.close(fig1)

# ---------------------------------------------------------
# INDIVIDUAL METRIC COMPARISON
# ---------------------------------------------------------

st.divider()

st.subheader("📊 Individual Metric Comparison")

selected_metric = st.selectbox(
    "Select a performance metric",
    [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC-AUC"
    ]
)

fig2, ax2 = plt.subplots(figsize=(12, 5))

bars = ax2.bar(
    performance["Model"],
    performance[selected_metric]
)

ax2.set_title(f"{selected_metric} Comparison")
ax2.set_ylabel(f"{selected_metric} (%)")
ax2.set_ylim(0, 105)
ax2.tick_params(axis="x", rotation=15)

for bar in bars:
    height = bar.get_height()

    ax2.text(
        bar.get_x() + bar.get_width() / 2,
        height + 1,
        f"{height:.2f}%",
        ha="center"
    )

fig2.tight_layout()

st.pyplot(fig2, use_container_width=True)

plt.close(fig2)

# ---------------------------------------------------------
# OVERALL MODEL COMPARISON
# ---------------------------------------------------------

st.divider()

st.subheader("📉 Overall Model Performance")

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score",
    "ROC-AUC"
]

fig3, ax3 = plt.subplots(figsize=(13, 6))

x = np.arange(len(metrics))
width = 0.18

for i, row in performance.iterrows():

    values = [
        row["Accuracy"],
        row["Precision"],
        row["Recall"],
        row["F1 Score"],
        row["ROC-AUC"]
    ]

    ax3.bar(
        x + (i - 1.5) * width,
        values,
        width,
        label=row["Model"]
    )

ax3.set_title("Comparison of All Model Metrics")
ax3.set_ylabel("Score (%)")
ax3.set_xticks(x)
ax3.set_xticklabels(metrics)
ax3.set_ylim(0, 110)

ax3.legend(
    loc="upper right",
    fontsize=8
)

fig3.tight_layout()

st.pyplot(fig3, use_container_width=True)

plt.close(fig3)

# ---------------------------------------------------------
# ANN CONFUSION MATRIX
# ---------------------------------------------------------

st.divider()

st.subheader("🧠 ANN Confusion Matrix")

st.write(
    "The following results use the selected classification "
    "threshold of 0.70."
)

confusion_matrix = np.array([
    [13095, 3257],
    [200, 1518]
])

fig4, ax4 = plt.subplots(figsize=(8, 5))

matrix_image = ax4.imshow(confusion_matrix)

ax4.set_title("ANN Confusion Matrix")

ax4.set_xlabel("Predicted Label")
ax4.set_ylabel("Actual Label")

ax4.set_xticks([0, 1])
ax4.set_yticks([0, 1])

ax4.set_xticklabels([
    "Not Hazardous",
    "Hazardous"
])

ax4.set_yticklabels([
    "Not Hazardous",
    "Hazardous"
])

for i in range(2):
    for j in range(2):

        ax4.text(
            j,
            i,
            f"{confusion_matrix[i, j]:,}",
            ha="center",
            va="center",
            fontsize=13,
            fontweight="bold"
        )

fig4.colorbar(matrix_image, ax=ax4)

fig4.tight_layout()

st.pyplot(fig4, use_container_width=True)

plt.close(fig4)

# ---------------------------------------------------------
# PROJECT CONCLUSION
# ---------------------------------------------------------

st.divider()

st.subheader("📝 Model Performance Conclusion")

st.markdown("**Key Findings**")

st.write(
    "1. Random Forest achieved the highest accuracy of 80.74%."
)

st.write(
    "2. ANN achieved the highest recall of 99.24%."
)

st.write(
    "3. ANN achieved the highest ROC-AUC of 91.01%."
)

st.write(
    "4. Random Forest achieved the highest F1 Score of 47.36%."
)

st.markdown("**Final Observation**")

st.info(
    "The ANN demonstrates strong capability in identifying "
    "potentially hazardous Near-Earth Objects. However, its "
    "relatively low precision indicates that false positive "
    "predictions remain a challenge. The system is best treated "
    "as a preliminary screening tool rather than a definitive "
    "astronomical risk assessment."
)

# ---------------- MODEL INFORMATION ----------------

st.divider()

st.subheader("About the ANN Model")

info1, info2, info3 = st.columns(3)

with info1:
    st.markdown("**Architecture**")
    st.write("5 → 64 → 32 → 1")

with info2:
    st.markdown("**Activation Functions**")
    st.write("ReLU and Sigmoid")

with info3:
    st.markdown("**Optimizer**")
    st.write("Adam")

st.caption(
    "NEO Hazard Prediction System | Python | TensorFlow | Scikit-learn | Streamlit"
)
