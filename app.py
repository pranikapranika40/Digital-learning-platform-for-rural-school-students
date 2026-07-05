from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


APP_DIR = Path(__file__).resolve().parent
MODEL_CANDIDATES = [
    APP_DIR / "artifacts" / "student_success_model.joblib",
    APP_DIR / "student_success_model.joblib",
]

DEVICE_MAP = {
    "none": 0,
    "shared_phone": 1,
    "basic_phone": 2,
    "tablet": 3,
    "laptop": 4,
}
INTERNET_MAP = {
    "none": 0,
    "weak": 1,
    "moderate": 2,
    "strong": 3,
}
SPACE_MAP = {
    "noisy": 0,
    "shared": 1,
    "quiet": 2,
}


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create the same feature set used in the notebook."""
    out = df.copy()
    out["device_access_score"] = out["device_access"].map(DEVICE_MAP).astype(float)
    out["internet_access_score"] = out["internet_access"].map(INTERNET_MAP).astype(float)
    out["learning_space_score"] = out["learning_space"].map(SPACE_MAP).astype(float)
    out["meal_support_flag"] = out["school_meal_support"].map({"no": 0, "yes": 1}).astype(float)
    out["language_support_flag"] = out["language_support"].map({"no": 0, "yes": 1}).astype(float)
    out["attendance_consistency"] = (out["attendance_rate"] / (out["recent_absences"] + 1)).round(2)
    out["study_routine_score"] = (
        (out["study_hours_per_day"] * out["homework_completion"] / 100.0)
        * (1 + out["practice_questions_per_week"] / 50.0)
    ).round(2)
    out["support_score"] = (
        out["parent_support_score"] + out["meal_support_flag"] + out["language_support_flag"]
    ).round(2)
    out["focus_index"] = (
        out["sleep_hours"] - 0.35 * out["screen_time_hours"] - 0.12 * out["commute_km"]
    ).round(2)
    out["engagement_score"] = (
        0.45 * out["attendance_rate"]
        + 0.35 * out["homework_completion"]
        + 0.20 * out["quiz_average"]
    ).round(2)
    return out


@st.cache_resource(show_spinner=False)
def load_bundle():
    for candidate in MODEL_CANDIDATES:
        if candidate.exists():
            return joblib.load(candidate)
    raise FileNotFoundError(
        "Model artifact not found. Run model.ipynb first to create "
        "`artifacts/student_success_model.joblib`."
    )


def build_recommendations(row: pd.Series) -> list[str]:
    tips = []

    if row["attendance_rate"] < 75:
        tips.append("Try to attend school regularly and inform a teacher when travel or home work is a problem.")
    if row["homework_completion"] < 60:
        tips.append("Set a 20-minute daily homework routine and finish one small task at a time.")
    if row["study_hours_per_day"] < 1.5:
        tips.append("Add one extra focused study session after school, even if it is only 20 to 30 minutes.")
    if row["quiz_average"] < 55:
        tips.append("Review mistakes from quizzes and ask for one-on-one help on the topics you missed.")
    if row["device_access"] in {"none", "shared_phone"}:
        tips.append("Use printed notes, offline worksheets, or shared community study time when devices are limited.")
    if row["internet_access"] in {"none", "weak"}:
        tips.append("Download or print learning materials when connectivity is available so you can study offline later.")
    if row["learning_space"] == "noisy":
        tips.append("Find a quieter corner or a library-like space for short study sessions.")
    if row["commute_km"] > 8:
        tips.append("Plan study time before or after the trip so travel does not take away from learning time.")
    if row["sleep_hours"] < 7:
        tips.append("Aim for enough sleep so you can stay alert in class and remember lessons better.")
    if row["screen_time_hours"] > 4:
        tips.append("Keep entertainment screen time low on school nights so your mind stays fresh for study.")

    if not tips:
        tips.append("Keep using your current routine and build a weekly review habit to stay steady.")
    return tips[:5]


def plot_probabilities(probabilities: pd.Series) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    colors = ["#c0392b", "#f39c12", "#2e86de"]
    ax.barh(probabilities.index, probabilities.values, color=colors[: len(probabilities)])
    ax.set_xlim(0, 1)
    ax.set_xlabel("Probability")
    ax.set_ylabel("")
    ax.set_title("Prediction confidence")
    for idx, value in enumerate(probabilities.values):
        ax.text(value + 0.01, idx, f"{value:.0%}", va="center", fontsize=10)
    st.pyplot(fig, clear_figure=True)


def main():
    st.set_page_config(
        page_title="Student Learning Support Platform",
        page_icon="📘",
        layout="wide",
    )

    st.markdown(
        """
        <style>
            html, body, [class*="css"] {
                color: #000000 !important;
            }
            .stApp {
                background: linear-gradient(135deg, #edf7ff 0%, #fff1f7 100%);
                color: #000000;
            }
            .block-container { padding-top: 1.2rem; }
            .hero {
                background: rgba(255, 255, 255, 0.82);
                border: 1px solid rgba(144, 202, 249, 0.35);
                border-radius: 18px;
                padding: 1.25rem 1.35rem;
                margin-bottom: 1rem;
                box-shadow: 0 12px 30px rgba(244, 143, 177, 0.12);
            }
            .result-box {
                border-radius: 18px;
                padding: 1rem 1.1rem;
                color: #000000;
                margin-bottom: 0.75rem;
                box-shadow: 0 12px 24px rgba(244, 143, 177, 0.14);
            }
            .result-needs { background: linear-gradient(135deg, #ffe0ea, #ffd6e7); }
            .result-track { background: linear-gradient(135deg, #dff1ff, #cfe8ff); }
            .result-advanced { background: linear-gradient(135deg, #e6dcff, #d8f0ff); }
            .small-note {
                color: #000000;
                font-size: 0.95rem;
            }
            .stApp, .stMarkdown, .stText, .stCaption, .stMetric, label, p, h1, h2, h3, h4, h5, h6 {
                color: #000000 !important;
            }
            [data-testid="stSidebar"] {
                background: linear-gradient(180deg, #eff8ff 0%, #fff0f6 100%);
            }
            .stButton > button {
                background: linear-gradient(135deg, #dff1ff, #ffd6e7);
                color: #000000;
                border: 0;
                border-radius: 999px;
                padding: 0.6rem 1.1rem;
                box-shadow: 0 10px 20px rgba(144, 202, 249, 0.14);
            }
            .stButton > button:hover {
                filter: brightness(0.98);
                border: 0;
                color: #000000;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="hero">
            <h1 style="margin-bottom:0.2rem;">Student Learning Support Platform</h1>
            <p style="margin:0;">
                Enter simple details about a student. The model will estimate whether the student
                is likely to need extra support, stay on track, or be ready for advanced work.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        bundle = load_bundle()
    except Exception as exc:
        st.error(str(exc))
        st.stop()

    feature_columns = bundle.get("feature_columns", [])
    target_names = bundle.get("target_names", ["Needs Support", "On Track", "Advanced"])
    pipeline = bundle["pipeline"]

    with st.form("student_profile_form"):
        st.subheader("Student profile")
        col1, col2, col3 = st.columns(3)

        with col1:
            grade_level = st.select_slider("Grade level", options=list(range(6, 13)), value=8)
            attendance_rate = st.slider("Attendance rate (%)", 35.0, 100.0, 82.0, 1.0)
            homework_completion = st.slider("Homework completion (%)", 0.0, 100.0, 68.0, 1.0)
            study_hours_per_day = st.slider("Study hours per day", 0.0, 6.0, 2.0, 0.5)
            quiz_average = st.slider("Quiz average (%)", 0.0, 100.0, 64.0, 1.0)

        with col2:
            recent_absences = st.slider("Recent absences", 0, 20, 3, 1)
            sleep_hours = st.slider("Sleep hours per night", 4.0, 10.0, 7.0, 0.5)
            screen_time_hours = st.slider("Screen time per day", 0.0, 8.0, 3.0, 0.5)
            practice_questions_per_week = st.slider("Practice questions per week", 0, 60, 18, 1)
            commute_km = st.slider("Distance to school (km)", 0.0, 20.0, 4.0, 0.5)

        with col3:
            parent_support_score = st.slider("Family support score", 0.0, 10.0, 6.0, 0.5)
            device_access = st.selectbox(
                "Device access",
                ["none", "shared_phone", "basic_phone", "tablet", "laptop"],
                index=2,
                format_func=lambda x: {
                    "none": "None",
                    "shared_phone": "Shared phone",
                    "basic_phone": "Basic phone",
                    "tablet": "Tablet",
                    "laptop": "Laptop",
                }[x],
            )
            internet_access = st.selectbox(
                "Internet access",
                ["none", "weak", "moderate", "strong"],
                index=2,
                format_func=lambda x: {
                    "none": "None",
                    "weak": "Weak",
                    "moderate": "Moderate",
                    "strong": "Strong",
                }[x],
            )
            learning_space = st.selectbox(
                "Study space",
                ["noisy", "shared", "quiet"],
                index=1,
                format_func=lambda x: {
                    "noisy": "Noisy",
                    "shared": "Shared",
                    "quiet": "Quiet",
                }[x],
            )
            school_meal_support = st.selectbox("School meal support", ["yes", "no"], index=0)
            language_support = st.selectbox("Language support available", ["yes", "no"], index=1)

        submitted = st.form_submit_button("Predict learning support level")

    if submitted:
        try:
            raw_input = pd.DataFrame(
                [
                    {
                        "grade_level": grade_level,
                        "attendance_rate": attendance_rate,
                        "homework_completion": homework_completion,
                        "study_hours_per_day": study_hours_per_day,
                        "quiz_average": quiz_average,
                        "recent_absences": recent_absences,
                        "sleep_hours": sleep_hours,
                        "screen_time_hours": screen_time_hours,
                        "practice_questions_per_week": practice_questions_per_week,
                        "commute_km": commute_km,
                        "parent_support_score": parent_support_score,
                        "device_access": device_access,
                        "internet_access": internet_access,
                        "learning_space": learning_space,
                        "school_meal_support": school_meal_support,
                        "language_support": language_support,
                    }
                ]
            )
            feature_frame = engineer_features(raw_input)
            if feature_columns:
                feature_frame = feature_frame[feature_columns]

            prediction = pipeline.predict(feature_frame)[0]
            probabilities = pipeline.predict_proba(feature_frame)[0]
            proba_series = pd.Series(probabilities, index=target_names).sort_values(ascending=False)
            confidence = float(proba_series.iloc[0])

            result_class = {
                "Needs Support": "result-needs",
                "On Track": "result-track",
                "Advanced": "result-advanced",
            }.get(prediction, "result-track")

            st.markdown(
                f"""
                <div class="result-box {result_class}">
                    <h2 style="margin-top:0;">Predicted outcome: {prediction}</h2>
                    <p style="margin-bottom:0;">Top confidence: {confidence:.0%}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            left, right = st.columns([1.05, 0.95])
            with left:
                st.metric("Confidence", f"{confidence:.0%}")
                st.metric("Attendance", f"{attendance_rate:.1f}%")
                st.metric("Quiz average", f"{quiz_average:.1f}%")
                st.caption("The model combines school attendance, study habits, home support, and access conditions.")
            with right:
                plot_probabilities(proba_series)

            st.subheader("Personalized next steps")
            for tip in build_recommendations(raw_input.iloc[0]):
                st.write(f"- {tip}")

            st.subheader("Why this result")
            st.write(
                "The model uses both raw student inputs and engineered learning features such as "
                "attendance consistency, study routine score, support score, focus index, and engagement score."
            )

            with st.expander("Show feature values used by the model"):
                st.dataframe(feature_frame.T.rename(columns={0: "value"}), use_container_width=True)
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
    else:
        st.info("Fill in the form and press Predict learning support level to see a student-friendly summary.")

    st.markdown(
        """
        <p class="small-note">
            This prototype is designed for educational guidance. It should support, not replace,
            teacher judgment or school assessment.
        </p>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
