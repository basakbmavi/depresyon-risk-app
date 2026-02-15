"""
Depression Risk Assessment Tool (Streamlit)
Depresyon Risk Değerlendirme Aracı (Streamlit)

Model bundles (place in the SAME folder as this app):
  - bundle_Student.joblib
  - bundle_Professional.joblib
  - bundle_Combined.joblib

Each bundle is expected to be a dict-like object containing:
  - "model"     : a fitted estimator / pipeline with predict_proba
  - "features"  : list of feature column names used in training
  - "threshold" : probability threshold (float) chosen on OOF/validation

Run:
  streamlit run app.py
"""

import streamlit as st
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go


# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="Depression Risk Assessment",
    page_icon="🧠",
    layout="centered",
)


# ============================================================
# CUSTOM CSS
# ============================================================
st.markdown(
    """
<style>
    .main-title {
        text-align: center;
        padding: 1rem 0 0.5rem 0;
    }
    .sub-title {
        text-align: center;
        color: #666;
        font-size: 1.05rem;
        margin-bottom: 2rem;
    }
    .risk-low    { background: #d4edda; border-left: 5px solid #28a745;
                   padding: 1rem; border-radius: 8px; }
    .risk-medium { background: #fff3cd; border-left: 5px solid #ffc107;
                   padding: 1rem; border-radius: 8px; }
    .risk-high   { background: #f8d7da; border-left: 5px solid #dc3545;
                   padding: 1rem; border-radius: 8px; }
    .disclaimer  { background: #f0f0f0; padding: 1rem; border-radius: 8px;
                   font-size: 0.85rem; color: #666; margin-top: 2rem; }
</style>
""",
    unsafe_allow_html=True,
)


# ============================================================
# LOAD BUNDLES
# ============================================================
@st.cache_resource
def load_bundles():
    """
    Loads joblib bundles. If you created bundles with NumPy 2.x and run with NumPy 1.x,
    you may see 'No module named numpy._core'. In that case, upgrade numpy in your env.
    """
    student = joblib.load("bundle_Student.joblib")
    professional = joblib.load("bundle_Professional.joblib")
    combined = joblib.load("bundle_Combined.joblib")
    return student, professional, combined


try:
    bundle_student, bundle_professional, bundle_combined = load_bundles()
except FileNotFoundError:
    st.error(
        "⚠️ Model bundle files not found.\n\n"
        "Please place these files in the same directory as this app:\n"
        "- bundle_Student.joblib\n"
        "- bundle_Professional.joblib\n"
        "- bundle_Combined.joblib"
    )
    st.stop()
except ModuleNotFoundError as e:
    st.error(
        "⚠️ Bundle loading failed due to a Python package mismatch.\n\n"
        f"Error: {e}\n\n"
        "If you see something like `No module named 'numpy._core'`, "
        "your environment is likely using NumPy 1.x but the bundle was saved with NumPy 2.x.\n"
        "Fix: upgrade packages (example):\n"
        "`pip install -U numpy pandas scikit-learn xgboost joblib`"
    )
    st.stop()
except Exception as e:
    st.error(f"⚠️ Unexpected error while loading bundles: {e}")
    st.stop()


# ============================================================
# GAUGE CHART
# ============================================================
def create_gauge(score_percent: float):
    """Plotly gauge chart for risk score (0–100%)."""
    if score_percent < 30:
        bar_color = "#28a745"
    elif score_percent < 60:
        bar_color = "#ffc107"
    else:
        bar_color = "#dc3545"

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score_percent,
            number={"suffix": "%", "font": {"size": 48}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 2},
                "bar": {"color": bar_color, "thickness": 0.75},
                "bgcolor": "white",
                "steps": [
                    {"range": [0, 30], "color": "#d4edda"},
                    {"range": [30, 60], "color": "#fff3cd"},
                    {"range": [60, 100], "color": "#f8d7da"},
                ],
                "threshold": {
                    "line": {"color": "#333", "width": 3},
                    "thickness": 0.8,
                    "value": score_percent,
                },
            },
        )
    )
    fig.update_layout(height=280, margin=dict(l=30, r=30, t=30, b=10))
    return fig


# ============================================================
# RECOMMENDATIONS
# ============================================================
def get_recommendations(score_percent: float, inputs: dict):
    """Context-aware recommendations based on risk score and key inputs."""
    recs = []

    if score_percent >= 60:
        recs.append(
            "🔴 **High risk detected (Yüksek risk tespit edildi)** — "
            "Please consider consulting a mental health professional. "
            "(Lütfen bir ruh sağlığı uzmanına danışmayı değerlendirin.)"
        )

    if inputs.get("sleep_hours", 7.5) <= 5.5:
        recs.append(
            "😴 **Sleep (Uyku):** Your sleep duration is low. "
            "Aim for 7–8 hours per night. "
            "(Uyku süreniz düşük. Gecelik 7–8 saat hedefleyin.)"
        )

    if inputs.get("financial_stress", 3) >= 4:
        recs.append(
            "💰 **Financial Stress (Finansal Stres):** "
            "Consider seeking counseling or campus/workplace support. "
            "(Finansal danışmanlık veya kampüs/işyeri desteği almayı düşünün.)"
        )

    pressure_val = inputs.get("pressure", 3)
    if pressure_val >= 4:
        recs.append(
            "📚 **Pressure (Baskı):** High pressure noted. "
            "Time management and social support may help. "
            "(Yüksek baskı tespit edildi. Zaman yönetimi ve sosyal destek faydalı olabilir.)"
        )

    if inputs.get("dietary_habits", 1) == 0:
        recs.append(
            "🥗 **Diet (Beslenme):** Unhealthy diet may affect mood. "
            "Try balanced meals and regular eating. "
            "(Sağlıksız beslenme ruh halini etkileyebilir. Dengeli öğünler ve düzenli beslenmeyi deneyin.)"
        )

    if inputs.get("suicidal_thoughts", 0) == 1:
        recs.append(
            "🆘 **Urgent (Acil):** If you are in immediate danger or crisis, "
            "call your local emergency number right now. "
            "In Türkiye, call **112**. In the USA, call/text **988**. "
            "(Kriz veya acil tehlike durumunda lütfen bulunduğunuz yerdeki acil hattı arayın. "
            "Türkiye’de **112**, ABD’de **988**.)"
        )

    if score_percent < 30 and not recs:
        recs.append(
            "✅ **Low risk (Düşük risk)** — Keep maintaining your healthy habits! "
            "(Sağlıklı alışkanlıklarınızı sürdürmeye devam edin!)"
        )

    if not recs:
        recs.append(
            "ℹ️ **Moderate risk (Orta risk)** — Monitor your well-being and consider preventive steps. "
            "(İyilik halinizi takip edin ve önleyici adımlar değerlendirin.)"
        )

    return recs


# ============================================================
# HELPERS
# ============================================================
def bundle_get(bundle: dict):
    """Extract model, features, threshold with defensive checks."""
    if not isinstance(bundle, dict):
        raise ValueError("Bundle must be a dict with keys: model, features, threshold.")
    if "model" not in bundle or "features" not in bundle or "threshold" not in bundle:
        raise ValueError("Bundle missing required keys: model, features, threshold.")
    return bundle["model"], list(bundle["features"]), float(bundle["threshold"])


def build_input_df(all_fields: dict, required_features: list):
    """Build model input dataframe in the exact feature order."""
    df = pd.DataFrame([all_fields])
    missing = [c for c in required_features if c not in df.columns]
    if missing:
        raise ValueError(
            "App input is missing required feature(s): "
            + ", ".join(missing)
            + "\n\nFix: add these fields to the input_data builder."
        )
    return df[required_features]


# ============================================================
# HEADER
# ============================================================
st.markdown('<h1 class="main-title">🧠 Depression Risk Assessment</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">Depresyon Risk Değerlendirme Aracı</p>', unsafe_allow_html=True)

# ============================================================
# STEP 1 — STATUS
# ============================================================
st.markdown("### 1️⃣ Status (Durum)")

status = st.selectbox(
    "Select your status (Durumunuzu seçin)",
    options=[
        "Student (Öğrenci)",
        "Working Professional (Çalışan)",
        "Student & Working (Öğrenci ve Çalışan)",
    ],
)

is_student = status.startswith("Student (Öğrenci)")
is_professional = status.startswith("Working Professional")
is_both = status.startswith("Student & Working")

st.markdown("---")

# ============================================================
# STEP 2 — BASE INPUTS
# ============================================================
st.markdown("### 2️⃣ Personal Information (Kişisel Bilgiler)")

col1, col2 = st.columns(2)

with col1:
    age = st.selectbox("Age (Yaş)", options=list(range(18, 66)), index=4)  # default 22

    gender = st.selectbox("Gender (Cinsiyet)", options=["Female (Kadın)", "Male (Erkek)"])
    gender_enc = 0 if gender.startswith("Female") else 1

with col2:
    degree = st.selectbox(
        "Education Level (Eğitim Düzeyi)",
        options=[
            "Secondary / High School (Lise)",
            "Bachelor's (Lisans)",
            "Master's (Yüksek Lisans)",
            "Doctorate (Doktora)",
        ],
    )
    # Keep values within the typical training range (0–3); map Doctorate to 3 to avoid unseen category explosion.
    degree_map = {
        "Secondary / High School (Lise)": 1,
        "Bachelor's (Lisans)": 2,
        "Master's (Yüksek Lisans)": 3,
        "Doctorate (Doktora)": 3,
    }
    degree_enc = degree_map[degree]

    sleep = st.selectbox(
        "Sleep Duration (Uyku Süresi)",
        options=[
            "Less than 5 hours (5 saatten az)",
            "5-6 hours (5-6 saat)",
            "6-7 hours (6-7 saat)",
            "7-8 hours (7-8 saat)",
            "8-9 hours (8-9 saat)",
            "More than 9 hours (9 saatten fazla)",
        ],
        index=3,
    )
    sleep_map = {
        "Less than 5 hours (5 saatten az)": 4.0,
        "5-6 hours (5-6 saat)": 5.5,
        "6-7 hours (6-7 saat)": 6.5,
        "7-8 hours (7-8 saat)": 7.5,
        "8-9 hours (8-9 saat)": 8.5,
        "More than 9 hours (9 saatten fazla)": 9.5,
    }
    sleep_hours = sleep_map[sleep]

st.markdown("---")
st.markdown("### 3️⃣ Lifestyle & Well-being (Yaşam Tarzı ve İyilik Hali)")

col3, col4 = st.columns(2)

with col3:
    dietary = st.selectbox(
        "Dietary Habits (Beslenme Alışkanlıkları)",
        options=["Unhealthy (Sağlıksız)", "Moderate (Orta)", "Healthy (Sağlıklı)"],
        index=1,
    )
    dietary_map = {"Unhealthy (Sağlıksız)": 0, "Moderate (Orta)": 1, "Healthy (Sağlıklı)": 2}
    dietary_enc = dietary_map[dietary]

    financial_stress_label = st.selectbox(
        "Financial Stress (Finansal Stres)",
        options=[
            "1 — Very Low (Çok Düşük)",
            "2 — Low (Düşük)",
            "3 — Moderate (Orta)",
            "4 — High (Yüksek)",
            "5 — Very High (Çok Yüksek)",
        ],
        index=2,
    )
    financial_stress = int(financial_stress_label[0])

with col4:
    work_study_hours = st.selectbox("Daily Work/Study Hours (Günlük Çalışma Saati)", options=list(range(0, 13)), index=6)

    family_history = st.selectbox(
        "Family History of Mental Illness (Ailede Ruhsal Hastalık Öyküsü)",
        options=["No (Hayır)", "Yes (Evet)"],
    )
    family_enc = 0 if family_history.startswith("No") else 1

suicidal = st.selectbox(
    "Have you ever had suicidal thoughts? (Hiç intihar düşünceniz oldu mu?)",
    options=["No (Hayır)", "Yes (Evet)"],
)
suicidal_enc = 0 if suicidal.startswith("No") else 1

# ============================================================
# STATUS-SPECIFIC INPUTS
# ============================================================
academic_pressure = None
study_satisfaction = None
cgpa = None

work_pressure = None
job_satisfaction = None

active_pressure = None
cgpa_missing = 1  # default: missing


if is_student:
    st.markdown("---")
    st.markdown("### 4️⃣ Academic Information (Akademik Bilgiler)")

    col5, col6 = st.columns(2)

    with col5:
        academic_pressure_label = st.selectbox(
            "Academic Pressure (Akademik Baskı)",
            options=[
                "1 — Very Low (Çok Düşük)",
                "2 — Low (Düşük)",
                "3 — Moderate (Orta)",
                "4 — High (Yüksek)",
                "5 — Very High (Çok Yüksek)",
            ],
            index=2,
        )
        academic_pressure = int(academic_pressure_label[0])

        study_satisfaction_label = st.selectbox(
            "Study Satisfaction (Eğitim Memnuniyeti)",
            options=[
                "1 — Very Low (Çok Düşük)",
                "2 — Low (Düşük)",
                "3 — Moderate (Orta)",
                "4 — High (Yüksek)",
                "5 — Very High (Çok Yüksek)",
            ],
            index=2,
        )
        study_satisfaction = int(study_satisfaction_label[0])

    with col6:
        cgpa_100 = st.selectbox("GPA / CGPA (Genel Not Ortalaması) — 0 to 100", options=list(range(0, 101)), index=70)
        # Notebook'ta 0–10 ölçek varsayımı vardı: /10
        cgpa = cgpa_100 / 10.0
        cgpa_missing = 0  # present

    # Student için pressure/satisfaction'ın genel karşılığı
    active_pressure = academic_pressure
    work_pressure = academic_pressure
    job_satisfaction = study_satisfaction

else:
    st.markdown("---")
    st.markdown("### 4️⃣ Work Information (İş Bilgileri)")

    col5, col6 = st.columns(2)

    with col5:
        work_pressure_label = st.selectbox(
            "Work/Study Pressure (İş/Çalışma Baskısı)",
            options=[
                "1 — Very Low (Çok Düşük)",
                "2 — Low (Düşük)",
                "3 — Moderate (Orta)",
                "4 — High (Yüksek)",
                "5 — Very High (Çok Yüksek)",
            ],
            index=2,
        )
        work_pressure = int(work_pressure_label[0])

        job_satisfaction_label = st.selectbox(
            "Job Satisfaction (İş Memnuniyeti)",
            options=[
                "1 — Very Low (Çok Düşük)",
                "2 — Low (Düşük)",
                "3 — Moderate (Orta)",
                "4 — High (Yüksek)",
                "5 — Very High (Çok Yüksek)",
            ],
            index=2,
        )
        job_satisfaction = int(job_satisfaction_label[0])

    with col6:
        has_cgpa = st.selectbox("Do you have a CGPA? (Not ortalamanız var mı?)", options=["No (Hayır)", "Yes (Evet)"])
        if has_cgpa.startswith("Yes"):
            cgpa_missing = 0
            cgpa_100 = st.selectbox("CGPA — 0 to 100 (Varsa)", options=list(range(0, 101)), index=70)
            cgpa = cgpa_100 / 10.0
        else:
            cgpa_missing = 1
            cgpa = np.nan

    # Non-student için pressure/satisfaction'ın genel karşılığı
    active_pressure = work_pressure
    academic_pressure = work_pressure  # bazı modeller Academic_Pressure bekleyebilir
    study_satisfaction = job_satisfaction  # bazı modeller Study_Satisfaction bekleyebilir


# ============================================================
# PREDICT
# ============================================================
st.markdown("---")

if st.button("🔍 Assess Risk (Riski Değerlendir)", use_container_width=True, type="primary"):
    # -------- model selection --------
    if is_student:
        chosen_bundle = bundle_student
        model_label = "Student (LR)"
        wp_enc = 0  # student
    elif is_professional:
        chosen_bundle = bundle_professional
        model_label = "Professional"
        wp_enc = 1
    else:
        chosen_bundle = bundle_combined
        model_label = "Combined"
        # Student & Working → treat as working in encoding (conservative)
        wp_enc = 1

    try:
        model, features, threshold = bundle_get(chosen_bundle)
    except Exception as e:
        st.error(f"Bundle format error: {e}")
        st.stop()

    # -------- build superset input dict --------
    # (We intentionally include many candidate columns so that whichever feature list is in the bundle can be satisfied.)
    input_fields = {
        # Core
        "Age_Clean": age,
        "Gender_Enc": gender_enc,
        "Degree_Clean_Enc": degree_enc,
        "Sleep_Hours": sleep_hours,
        "Dietary_Habits_Enc": dietary_enc,
        "Work_Study_Hours_Clean": work_study_hours,
        "Financial_Stress": financial_stress,
        "Family_History_of_Mental_Illness_Enc": family_enc,
        "Have_you_ever_had_suicidal_thoughts_Enc": suicidal_enc,

        # Pressure/Satisfaction (student + work variants)
        "Academic_Pressure": academic_pressure if academic_pressure is not None else np.nan,
        "Study_Satisfaction": study_satisfaction if study_satisfaction is not None else np.nan,
        "Work_Pressure": work_pressure if work_pressure is not None else np.nan,
        "Job_Satisfaction": job_satisfaction if job_satisfaction is not None else np.nan,
        "Active_Pressure": active_pressure if active_pressure is not None else np.nan,

        # CGPA variants
        "CGPA_Clean": cgpa if cgpa is not None else np.nan,
        "CGPA_Missing": int(cgpa_missing),

        # Status encoding
        "Working_Professional_or_Student_Enc": int(wp_enc),
    }

    # -------- build model input in correct feature order --------
    try:
        X = build_input_df(input_fields, features)
    except Exception as e:
        st.error(f"Input building error: {e}")
        st.stop()

    # -------- prediction --------
    try:
        proba = float(model.predict_proba(X)[:, 1][0])
    except Exception as e:
        st.error(
            "Prediction failed. Common causes:\n"
            "- Bundle expects a preprocessing pipeline that is not included\n"
            "- Feature scaling/encoding mismatch\n"
            "- Missing/NaN in required features\n\n"
            f"Error: {e}"
        )
        st.stop()

    score = round(proba * 100, 1)
    is_positive = int(proba >= threshold)

    # -------- results --------
    st.markdown("## Results (Sonuçlar)")
    st.plotly_chart(create_gauge(score), use_container_width=True)

    if score < 30:
        css_class = "risk-low"
        label = "🟢 Low Risk (Düşük Risk)"
    elif score < 60:
        css_class = "risk-medium"
        label = "🟡 Moderate Risk (Orta Risk)"
    else:
        css_class = "risk-high"
        label = "🔴 High Risk (Yüksek Risk)"

    st.markdown(
        f'<div class="{css_class}"><strong>{label}</strong><br>'
        f'Risk Score (Risk Skoru): <strong>{score}%</strong><br>'
        f'Model Threshold Decision (Eşik Kararı): <strong>{"ABOVE (Üstünde)" if is_positive else "BELOW (Altında)"}</strong>'
        f"</div>",
        unsafe_allow_html=True,
    )

    # Model info
    seg = chosen_bundle.get("segment", "")
    grp = chosen_bundle.get("group", "")
    st.caption(f"Model: {model_label}{(' | segment=' + seg) if seg else ''}{(' | group=' + grp) if grp else ''} | Threshold: {threshold:.3f}")

    # Recommendations
    st.markdown("### 💡 Recommendations (Öneriler)")
    rec_inputs = {
        "sleep_hours": sleep_hours,
        "financial_stress": financial_stress,
        "pressure": active_pressure if active_pressure is not None else 3,
        "dietary_habits": dietary_enc,
        "suicidal_thoughts": suicidal_enc,
    }
    for r in get_recommendations(score, rec_inputs):
        st.markdown(r)


# ============================================================
# DISCLAIMER
# ============================================================
st.markdown(
    '<div class="disclaimer">'
    "⚠️ <strong>Disclaimer (Yasal Uyarı):</strong> "
    "This tool is for educational and informational purposes only. "
    "It is NOT a clinical diagnostic tool. "
    "Please consult a qualified mental health professional for proper evaluation. "
    "<br><br>"
    "Bu araç yalnızca eğitim ve bilgilendirme amaçlıdır. "
    "Klinik bir tanı aracı DEĞİLDİR. "
    "Uygun değerlendirme için nitelikli bir ruh sağlığı uzmanına danışınız."
    "</div>",
    unsafe_allow_html=True,
)
