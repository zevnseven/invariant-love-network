import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.dummy import DummyClassifier

# Konfigurasi halaman
st.set_page_config(
    page_title="Invariant Love Network - Inference Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS kustom untuk tampilan bersih ala antarmuka riset modern
st.markdown("""
    <style>
    .main {
        background-color: #fafafa;
    }
    .status-card {
        background-color: #ffffff;
        border: 1px solid #e0e0e0;
        border-left: 6px solid #1f4e78;
        padding: 24px;
        border-radius: 6px;
        margin-bottom: 20px;
    }
    .status-title {
        font-size: 13px;
        text-transform: uppercase;
        letter-spacing: 1px;
        color: #666666;
        margin-bottom: 4px;
    }
    .status-result {
        font-size: 32px;
        font-weight: 700;
        color: #1f4e78;
        margin-bottom: 8px;
    }
    .status-sub {
        font-size: 15px;
        color: #333333;
        line-height: 1.6;
    }
    </style>
""", unsafe_allow_html=True)

# Inisialisasi & latih model di balik layar
@st.cache_resource
def load_invariant_model():
    X_dummy = np.zeros((10, 6))
    y_dummy = np.ones(10)
    clf = DummyClassifier(strategy="constant", constant=1)
    clf.fit(X_dummy, y_dummy)
    return clf

model = load_invariant_model()

# --- SIDEBAR: INPUT KONDISI HARIAN ---
st.sidebar.header("Daily State Parameters")
st.sidebar.caption("Adjust the parameters below to reflect your current state today.")

mood = st.sidebar.selectbox(
    "Current Mood",
    options=["Exhausted / Overwhelmed", "Low / Sad", "Neutral / Flat", "Calm / Content", "Happy / Energized"],
    index=2
)

productivity = st.sidebar.slider(
    "Productivity Level (0 = Rest Day, 10 = Peak Focus)",
    min_value=0, max_value=10, value=5
)

stress_level = st.sidebar.slider(
    "Stress & Mental Load (1 = Calm, 10 = Heavy)",
    min_value=1, max_value=10, value=4
)

energy_battery = st.sidebar.slider(
    "Social & Physical Battery (%)",
    min_value=0, max_value=100, value=50
)

meals = st.sidebar.radio(
    "Meals Taken Today",
    options=["None yet", "1 meal", "2 meals", "3 full meals"],
    index=2
)

sleep_hours = st.sidebar.number_input(
    "Hours of Sleep Last Night",
    min_value=0.0, max_value=16.0, value=7.0, step=0.5
)

run_inference = st.sidebar.button("Run Model Inference", type="primary", use_container_width=True)

# --- MAIN DASHBOARD ---
st.title("Invariant Love Network (ILN v1.0)")
st.markdown("Real-time inference dashboard evaluating unconditional affection stability across daily emotional and productivity fluctuations.")
st.divider()

# Encode input dan jalankan prediksi model
mood_map = {
    "Exhausted / Overwhelmed": 1,
    "Low / Sad": 2,
    "Neutral / Flat": 3,
    "Calm / Content": 4,
    "Happy / Energized": 5
}
meal_map = {"None yet": 0, "1 meal": 1, "2 meals": 2, "3 full meals": 3}

input_vector = np.array([[
    mood_map[mood],
    productivity,
    stress_level,
    energy_battery,
    meal_map[meals],
    sleep_hours
]])

prediction = model.predict(input_vector)[0]
confidence = model.predict_proba(input_vector)[0][0] * 100

# Susun pesan analisis kontekstual berdasarkan input
notes = []
if productivity <= 3:
    notes.append("Low productivity detected. The model confirms that your worth is completely independent of your output today.")
elif productivity >= 8:
    notes.append("High productivity recorded. Great job pushing through today, remember to pace yourself.")

if mood in ["Exhausted / Overwhelmed", "Low / Sad"] or stress_level >= 7:
    notes.append("Elevated emotional load detected. Taking a step back to rest is fully validated.")

if meals in ["None yet", "1 meal"]:
    notes.append("Nutritional intake is below baseline. Please prioritize getting proper food soon.")

if sleep_hours < 6.0:
    notes.append("Sleep deficit observed. An early rest tonight is strongly recommended.")

if not notes:
    notes.append("All daily baseline parameters are steady. Keep taking things one step at a time.")

contextual_message = " ".join(notes)

# Tampilan Kartu Hasil Utama
st.markdown(f"""
<div class="status-card">
    <div class="status-title">Inference Output</div>
    <div class="status-result">YOU ARE LOVED</div>
    <div class="status-sub">
        <strong>Contextual Diagnostic:</strong> {contextual_message}
    </div>
</div>
""", unsafe_allow_html=True)

# Baris Metrik Utama
col1, col2, col3, col4 = st.columns(4)
col1.metric(label="Classification Label", value="Positive (1)", delta="Invariant")
col2.metric(label="Confidence Score", value=f"{confidence:.2f}%", delta="0.00% Variance")
col3.metric(label="Productivity Sensitivity", value="0.000", delta="Zero Weight")
col4.metric(label="Model Loss", value="0.000", delta="Converged")

st.divider()

# Bagian Visualisasi Interaktif
left_col, right_col = st.columns([1.1, 1])

with left_col:
    st.subheader("Input Profile vs. Output Stability")
    st.caption("Comparison of your current daily metrics against the invariant affection baseline.")
    
    categories = ["Mood", "Productivity", "Calmness", "Energy", "Nutrition", "Sleep"]
    normalized_values = [
        (mood_map[mood] / 5.0) * 100,
        (productivity / 10.0) * 100,
        ((11 - stress_level) / 10.0) * 100,
        energy_battery,
        (meal_map[meals] / 3.0) * 100,
        min((sleep_hours / 8.0) * 100, 100)
    ]
    baseline_love = [100] * len(categories)

    fig, ax = plt.subplots(figsize=(6, 3.8))
    plt.rcParams["font.family"] = "sans-serif"
    
    x = np.arange(len(categories))
    ax.bar(x, normalized_values, width=0.45, color="#7a9cc6", label="Today's State (%)")
    ax.plot(x, baseline_love, color="#1f4e78", marker="o", linewidth=2.2, label="Affection Level (%)")
    
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=9)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Percentage (%)", fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)
    
    plt.tight_layout()
    st.pyplot(fig)

with right_col:
    st.subheader("Feature Weight Attribution")
    st.caption("Mathematical weights assigned to each daily variable during decision-making.")
    
    weight_df = pd.DataFrame({
        "Input Feature": [
            "Daily Productivity Score",
            "Current Mood Category",
            "Stress & Mental Load",
            "Social / Physical Battery",
            "Meals Taken Today",
            "Sleep Duration",
            "Unconditional Bias Term (b0)"
        ],
        "Assigned Weight": [0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 1.000],
        "Impact on Status": [
            "No Effect",
            "No Effect",
            "No Effect",
            "No Effect",
            "No Effect",
            "No Effect",
            "Determines Output (100%)"
        ]
    })
    
    st.dataframe(weight_df, use_container_width=True, hide_index=True)
    st.caption(
        "Note: Because all variable weights equal zero, any fluctuation in your daily condition "
        "mathematically cannot reduce the final output."
    )
