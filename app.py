import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


DATA_PATH = "student_performance_dataset (1).csv"


@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def train_model(df: pd.DataFrame):
    x = df.drop(columns=["Pass"])
    y = df["Pass"]

    numeric_features = [
        "Study_Hours",
        "Attendance",
        "Previous_Marks",
        "Assignment_Score",
        "Sleep_Hours",
        "Extra_Coaching",
    ]
    categorical_features = ["Internet_Usage"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    random_state=42,
                    class_weight="balanced",
                ),
            ),
        ]
    )

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)

    metrics = {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions),
        "Recall": recall_score(y_test, predictions),
        "F1-score": f1_score(y_test, predictions),
    }

    return model, metrics


st.set_page_config(
    page_title="Student Performance Early Warning System",
    page_icon="🎓",
    layout="wide",
)

st.title("Student Performance Early Warning System")
st.write("Predict whether a student is at risk of failing based on academic and behavioral inputs.")

data = load_data()
model, model_metrics = train_model(data)

left, right = st.columns([1, 1])

with left:
    st.subheader("Student Details")

    study_hours = st.slider("Study Hours", 1, 9, 5)
    attendance = st.slider("Attendance (%)", 40, 99, 70)
    previous_marks = st.slider("Previous Marks", 30, 99, 65)
    assignment_score = st.slider("Assignment Score", 30, 99, 66)
    sleep_hours = st.slider("Sleep Hours", 4, 9, 7)
    internet_usage = st.selectbox("Internet Usage", ["Low", "Medium", "High"])
    extra_coaching = st.radio("Extra Coaching", [0, 1], format_func=lambda x: "Yes" if x else "No")

    input_data = pd.DataFrame(
        [
            {
                "Study_Hours": study_hours,
                "Attendance": attendance,
                "Previous_Marks": previous_marks,
                "Assignment_Score": assignment_score,
                "Sleep_Hours": sleep_hours,
                "Internet_Usage": internet_usage,
                "Extra_Coaching": extra_coaching,
            }
        ]
    )

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

with right:
    st.subheader("Prediction")

    if prediction == 1:
        st.success("Likely to Pass")
    else:
        st.error("At Risk of Failing")

    st.metric("Pass Probability", f"{probability * 100:.1f}%")

    if probability < 0.45:
        st.write("Recommended action: assign academic support and monitor attendance closely.")
    elif probability < 0.60:
        st.write("Recommended action: continue monitoring and improve weak academic indicators.")
    else:
        st.write("Recommended action: maintain current progress and reinforce good habits.")

st.divider()

st.subheader("Model Performance")
metric_columns = st.columns(4)
for column, (name, value) in zip(metric_columns, model_metrics.items()):
    column.metric(name, f"{value:.3f}")

st.subheader("Dataset Overview")
overview_left, overview_right = st.columns(2)

with overview_left:
    st.write("Pass / Fail Distribution")
    st.bar_chart(data["Pass"].value_counts().sort_index())

with overview_right:
    st.write("Average Feature Values by Result")
    st.dataframe(
        data.groupby("Pass")[
            [
                "Study_Hours",
                "Attendance",
                "Previous_Marks",
                "Assignment_Score",
                "Sleep_Hours",
                "Extra_Coaching",
            ]
        ]
        .mean()
        .round(2)
    )

