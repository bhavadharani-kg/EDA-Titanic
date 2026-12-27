
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st


# ==================================================
# 1. PROJECT PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "data" / "processed" / "titanic_cleaned.csv"
MODEL_FILE = BASE_DIR / "models" / "best_titanic_model.pkl"
RESULT_FILE = BASE_DIR / "reports" / "model_comparison.csv"


# ==================================================
# 2. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Titanic Survival Analysis",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================================================
# 3. CUSTOM DASHBOARD DESIGN
# ==================================================

st.markdown("""
<style>

.stApp {
    background-color: #0B1120;
    color: #F8FAFC;
}

section[data-testid="stSidebar"] {
    background-color: #111827;
}

h1, h2, h3 {
    color: #60A5FA !important;
}

p, label {
    color: #E2E8F0;
}

div[data-testid="stMetric"] {
    background-color: #17243A;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #263B5C;
}

div[data-testid="stMetricValue"] {
    color: #38BDF8;
}

.stButton > button {
    background-color: #2563EB;
    color: white;
    border-radius: 8px;
    border: none;
}

.stButton > button:hover {
    background-color: #1D4ED8;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 4. LOAD DATA
# ==================================================

@st.cache_data
def load_data():

    if not DATA_FILE.exists():
        return None

    return pd.read_csv(DATA_FILE)


# ==================================================
# 5. LOAD TRAINED MODEL
# ==================================================

@st.cache_resource
def load_model():

    if not MODEL_FILE.exists():
        return None

    return joblib.load(MODEL_FILE)


# ==================================================
# 6. LOAD MODEL COMPARISON
# ==================================================

@st.cache_data
def load_model_results():

    if not RESULT_FILE.exists():
        return None

    return pd.read_csv(RESULT_FILE)


df = load_data()
model = load_model()
results = load_model_results()


# ==================================================
# 7. CHECK DATA
# ==================================================

if df is None:

    st.error("Titanic cleaned dataset was not found.")

    st.info(
        "Required file: data/processed/titanic_cleaned.csv"
    )

    st.stop()


# ==================================================
# 8. SIDEBAR NAVIGATION
# ==================================================

st.sidebar.title("🚢 TITANIC ANALYTICS")

st.sidebar.write(
    "Survival Analysis and Prediction System"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "EDA Analysis",
        "Machine Learning",
        "Prediction",
        "About Project"
    ]
)


# ==================================================
# 9. DASHBOARD
# ==================================================

if page == "Dashboard":

    st.title("🚢 Titanic Survival Analysis")

    st.write(
        "Explore passenger information, survival patterns "
        "and historical Titanic data."
    )

    st.divider()

    total = len(df)

    survived = int(df["survived"].sum())

    not_survived = total - survived

    survival_rate = df["survived"].mean() * 100

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Passengers", total)

    col2.metric("Survived", survived)

    col3.metric("Did Not Survive", not_survived)

    col4.metric("Survival Rate", f"{survival_rate:.2f}%")

    st.divider()

    st.subheader("Passenger Survival Distribution")

    survival_counts = (
        df["survived"]
        .value_counts()
        .rename(index={
            0: "Did Not Survive",
            1: "Survived"
        })
        .rename_axis("Status")
        .reset_index(name="Count")
    )

    fig = px.pie(
        survival_counts,
        names="Status",
        values="Count",
        hole=0.5,
        title="Survival Distribution",
        color="Status",
        color_discrete_map={
            "Survived": "#22C55E",
            "Did Not Survive": "#EF4444"
        }
    )

    fig.update_layout(
        paper_bgcolor="#0B1120",
        plot_bgcolor="#0B1120",
        font_color="white"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )


# ==================================================
# 10. EXPLORATORY DATA ANALYSIS
# ==================================================

elif page == "EDA Analysis":

    st.title("📊 Exploratory Data Analysis")

    # Gender analysis

    st.subheader("Survival by Gender")

    gender_data = (
        df.groupby("sex", observed=True)["survived"]
        .mean()
        .mul(100)
        .reset_index()
    )

    gender_data.columns = [
        "Gender",
        "Survival Rate"
    ]

    fig1 = px.bar(
        gender_data,
        x="Gender",
        y="Survival Rate",
        color="Gender",
        text_auto=".2f",
        title="Survival Rate by Gender"
    )

    st.plotly_chart(fig1, use_container_width=True)

    # Passenger class analysis

    st.subheader("Survival by Passenger Class")

    class_data = (
        df.groupby("pclass", observed=True)["survived"]
        .mean()
        .mul(100)
        .reset_index()
    )

    class_data.columns = [
        "Passenger Class",
        "Survival Rate"
    ]

    fig2 = px.bar(
        class_data,
        x="Passenger Class",
        y="Survival Rate",
        color="Passenger Class",
        text_auto=".2f",
        title="Survival Rate by Passenger Class"
    )

    st.plotly_chart(fig2, use_container_width=True)

    # Age distribution

    st.subheader("Passenger Age Distribution")

    fig3 = px.histogram(
        df,
        x="age",
        color="sex",
        nbins=30,
        title="Passenger Age Distribution"
    )

    st.plotly_chart(fig3, use_container_width=True)

    # Age group analysis

    st.subheader("Survival by Age Group")

    age_data = df.copy()

    age_data["Age Group"] = pd.cut(
        age_data["age"],
        bins=[0, 12, 18, 35, 60, 100],
        labels=[
            "Child",
            "Teenager",
            "Young Adult",
            "Adult",
            "Senior"
        ],
        include_lowest=True
    )

    age_result = (
        age_data.groupby("Age Group", observed=True)["survived"]
        .mean()
        .mul(100)
        .reset_index()
    )

    age_result.columns = [
        "Age Group",
        "Survival Rate"
    ]

    fig4 = px.bar(
        age_result,
        x="Age Group",
        y="Survival Rate",
        text_auto=".2f",
        title="Survival Rate by Age Group"
    )

    st.plotly_chart(fig4, use_container_width=True)

    # Findings

    st.divider()

    st.subheader("Key Findings")

    female_rate = (
        df.loc[df["sex"] == "female", "survived"].mean() * 100
    )

    male_rate = (
        df.loc[df["sex"] == "male", "survived"].mean() * 100
    )

    st.success(
        f"Female survival rate: {female_rate:.2f}%"
    )

    st.info(
        f"Male survival rate: {male_rate:.2f}%"
    )

    st.write(
        "First-class passengers had a higher survival rate "
        "than third-class passengers."
    )

    st.write(
        "Survival rates varied across passenger age groups."
    )


# ==================================================
# 11. MACHINE LEARNING
# ==================================================

elif page == "Machine Learning":

    st.title("🤖 Machine Learning Analysis")

    st.write(
        "Comparison of three trained machine learning models."
    )

    if results is None:

        st.warning("Model comparison file was not found.")

    else:

        st.subheader("Model Performance")

        st.dataframe(
            results,
            use_container_width=True
        )

        if (
            "Accuracy" in results.columns
            and "Model" in results.columns
            and not results.empty
        ):

            fig5 = px.bar(
                results,
                x="Model",
                y="Accuracy",
                color="Model",
                text_auto=".2f",
                title="Model Accuracy Comparison"
            )

            st.plotly_chart(
                fig5,
                use_container_width=True
            )

            best = results.loc[
                results["Accuracy"].idxmax()
            ]

            st.success(
                f"Best Model: {best['Model']} "
                f"with {best['Accuracy']:.2f}% accuracy"
            )

    st.divider()

    st.subheader("Saved Prediction Model")

    if model is not None:

        st.success(
            "Trained machine learning model loaded successfully."
        )

    else:

        st.error(
            "Model file not found. Train the model first."
        )


# ==================================================
# 12. PASSENGER SURVIVAL PREDICTION
# ==================================================

elif page == "Prediction":

    st.title("🔮 Passenger Survival Prediction")

    st.write(
        "Enter passenger details to estimate the survival outcome."
    )

    if model is None:

        st.error(
            "Trained prediction model is not available."
        )

    else:

        with st.form("prediction_form"):

            col1, col2 = st.columns(2)

            with col1:

                pclass = st.selectbox(
                    "Passenger Class",
                    [1, 2, 3]
                )

                sex = st.selectbox(
                    "Gender",
                    ["male", "female"]
                )

                age = st.number_input(
                    "Age",
                    min_value=0.0,
                    max_value=100.0,
                    value=25.0
                )

                fare = st.number_input(
                    "Ticket Fare",
                    min_value=0.0,
                    max_value=600.0,
                    value=30.0
                )

            with col2:

                sibsp = st.number_input(
                    "Siblings / Spouses",
                    min_value=0,
                    max_value=10,
                    value=0
                )

                parch = st.number_input(
                    "Parents / Children",
                    min_value=0,
                    max_value=10,
                    value=0
                )

                embarked = st.selectbox(
                    "Embarkation Port",
                    ["S", "C", "Q"]
                )

                alone = st.selectbox(
                    "Travelling Alone?",
                    [True, False]
                )

            submitted = st.form_submit_button(
                "Predict Survival"
            )

        if submitted:

            passenger = pd.DataFrame([{
                "pclass": pclass,
                "sex": sex,
                "age": age,
                "sibsp": sibsp,
                "parch": parch,
                "fare": fare,
                "embarked": embarked,
                "alone": alone
            }])

            try:

                prediction = model.predict(passenger)[0]

                probability = model.predict_proba(
                    passenger
                )[0][1]

                st.divider()

                if prediction == 1:

                    st.success(
                        "Prediction: Passenger is likely to survive."
                    )

                else:

                    st.error(
                        "Prediction: Passenger is unlikely to survive."
                    )

                st.metric(
                    "Estimated Survival Probability",
                    f"{probability * 100:.2f}%"
                )

                st.progress(float(probability))

                st.caption(
                    "This is a machine learning estimate, "
                    "not a guarantee of survival."
                )

            except Exception as error:

                st.error("Prediction failed.")

                st.exception(error)


# ==================================================
# 13. ABOUT PROJECT
# ==================================================

elif page == "About Project":

    st.title("ℹ️ About Project")

    st.subheader(
        "Titanic Survival Analysis and Prediction System"
    )

    st.write("""
    This project uses Exploratory Data Analysis and
    Machine Learning to study the Titanic passenger dataset.

    The system analyzes passenger information and identifies
    factors associated with survival.
    """)

    st.subheader("Project Objectives")

    st.write("""
    - Load and understand the Titanic dataset.
    - Clean missing values and duplicate records.
    - Perform Exploratory Data Analysis.
    - Visualize passenger survival patterns.
    - Train and compare machine learning models.
    - Predict passenger survival outcomes.
    """)

    st.subheader("Technologies Used")

    st.write("""
    - Python
    - Pandas and NumPy
    - Matplotlib and Seaborn
    - Plotly
    - Scikit-learn
    - Streamlit
    - Joblib
    """)

    st.subheader("Machine Learning Models")

    st.write("""
    1. Logistic Regression
    2. Decision Tree
    3. Random Forest
    """)

    st.info(
        "Titanic Survival Analysis and Prediction System"
    )
