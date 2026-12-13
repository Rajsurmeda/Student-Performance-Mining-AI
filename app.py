# Streamlit dashboard entry point\n# Build this during Phase 3.\n


import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Student Performance Mining",
    page_icon="🎓",
    layout="wide"
)

st.markdown("""
<div style="
    background: linear-gradient(120deg, #11172f, #30245f, #7655e8);
    padding: 30px;
    border-radius: 22px;
    margin-bottom: 25px;
    color: white;
    box-shadow: 0 12px 30px rgba(70, 52, 150, 0.18);
">
    <div style="font-size:13px; color:#d7ceff; font-weight:600; letter-spacing:2px;">
        STUDENT ANALYTICS • AI POWERED
    </div>
    <h1 style="color:white; margin:10px 0 6px; font-size:30px;">
        Student Performance Intelligence
    </h1>
    <p style="color:#e3ddff; margin:0; font-size:14px;">
        Analyze study habits, attendance and academic patterns
        to identify students who may benefit from support.
    </p>
</div>
""", unsafe_allow_html=True)



# Place this immediately after st.set_page_config(...)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --navy: #10152b;
    --purple: #7655e8;
    --light-purple: #eeeaff;
    --text: #20243a;
    --muted: #737991;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #f7f8ff 0%, #f0edff 55%, #f9faff 100%);
    color: var(--text);
}

/* Main content */
.block-container {
    max-width: 1450px;
    padding: 2rem 3rem 3rem;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #10152b 0%, #1d2040 100%);
    border-right: 1px solid rgba(255,255,255,.08);
}

section[data-testid="stSidebar"] * {
    color: #f4f3ff !important;
}

section[data-testid="stSidebar"] [data-testid="stRadio"] label {
    background: rgba(255,255,255,.045);
    border-radius: 10px;
    padding: 10px 12px;
    margin: 4px 0;
    transition: .2s ease;
}

section[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: rgba(130,105,255,.25);
}

/* Metric cards */
[data-testid="stMetric"] {
    background: rgba(255,255,255,.92);
    border: 1px solid #e9e6fa;
    padding: 22px 20px;
    border-radius: 18px;
    box-shadow: 0 6px 24px rgba(38, 31, 83, .06);
    transition: transform .2s ease, box-shadow .2s ease;
}

[data-testid="stMetric"]:hover {
    transform: translateY(-4px);
    box-shadow: 0 12px 30px rgba(70, 52, 150, .12);
}

[data-testid="stMetricLabel"] {
    color: #777b91 !important;
    font-weight: 600;
}

[data-testid="stMetricValue"] {
    color: #171b35 !important;
    font-weight: 800;
}

/* Headings */
h1, h2, h3 {
    color: #171b35;
    letter-spacing: -0.6px;
    font-weight: 750;
}

/* Buttons */
.stButton > button, .stDownloadButton > button {
    background: linear-gradient(135deg, #7655e8, #5940c7);
    color: white;
    border: none;
    border-radius: 11px;
    padding: 10px 22px;
    font-weight: 650;
    transition: .2s ease;
}

.stButton > button:hover, .stDownloadButton > button:hover {
    background: linear-gradient(135deg, #6041d0, #4630ad);
    color: white;
    transform: translateY(-2px);
    box-shadow: 0 7px 18px rgba(100, 75, 210, .25);
}

/* Inputs */
.stTextInput input, .stNumberInput input,
.stSelectbox [data-baseweb="select"],
.stMultiSelect [data-baseweb="select"] {
    border-radius: 10px;
}

div[data-testid="stForm"] {
    background: white;
    border: 1px solid #e9e6fa;
    padding: 24px;
    border-radius: 18px;
    box-shadow: 0 6px 24px rgba(38, 31, 83, .05);
}

/* Charts and tables */
div[data-testid="stPlotlyChart"],
div[data-testid="stDataFrame"] {
    background: white;
    border: 1px solid #e9e6fa;
    border-radius: 16px;
    padding: 10px;
    box-shadow: 0 5px 20px rgba(38, 31, 83, .04);
}

/* Alerts */
div[data-testid="stAlert"] {
    border-radius: 13px;
}

/* Mobile and tablet */
@media (max-width: 768px) {
    .block-container {
        padding: 1rem 1rem 2rem;
    }

    h1 {
        font-size: 1.7rem !important;
    }

    h2 {
        font-size: 1.35rem !important;
    }

    [data-testid="stMetric"] {
        padding: 14px;
        border-radius: 13px;
    }

    [data-testid="stMetricValue"] {
        font-size: 1.5rem;
    }

    div[data-testid="stForm"] {
        padding: 15px;
    }
}

/* Hide Streamlit footer */
footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# ---------------- LOAD DATA ----------------

@st.cache_data
def load_data():
    df = pd.read_csv("data/student-mat.csv", sep=";")
    df["risk_low"] = (df["G3"] < 10).astype(int)
    return df

df = load_data()

X = df.drop(columns=["G1", "G2", "G3", "risk_low"])
y = df["risk_low"]

X_encoded = pd.get_dummies(
    X, drop_first=True, dtype=int
)

X_train, X_test, y_train, y_test = train_test_split(
    X_encoded,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

# ---------------- TRAIN MODELS ----------------

@st.cache_resource
def train_models(X_train, y_train):
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=5,
            random_state=42,
            class_weight="balanced"
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            random_state=42,
            class_weight="balanced"
        )
    }

    for model in models.values():
        model.fit(X_train, y_train)

    return models

models = train_models(X_train, y_train)

# ---------------- SIDEBAR ----------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Section",
    [
        "Dashboard Overview",
        "Student Risk Prediction",
        "Model Comparison",
        "Feature Importance",
        "Dataset Explorer"
    ]
)

# ---------------- OVERVIEW ----------------

if page == "Dashboard Overview":

    st.header("Dashboard Overview")

    total = len(df)
    at_risk = int(y.sum())
    safe = total - at_risk

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Students", total)
    c2.metric("At-Risk Students", at_risk)
    c3.metric("Low-Risk Students", safe)
    c4.metric("Features", X_encoded.shape[1])

    st.subheader("Academic Risk Distribution")

    risk_data = pd.DataFrame({
        "Category": ["Low Risk", "At Risk"],
        "Students": [safe, at_risk]
    })

    st.bar_chart(
        risk_data.set_index("Category")
    )

    st.subheader("Dataset Information")

    st.write("Dataset: UCI Student Performance - Mathematics")
    st.write("Total Records:", total)
    st.write("Original Features:", X.shape[1])
    st.write("Encoded Features:", X_encoded.shape[1])
    st.write("Missing Values:", int(df.isnull().sum().sum()))

# ---------------- PREDICTION ----------------


elif page == "Student Risk Prediction":

    st.markdown("""
    <div style="
        background: linear-gradient(120deg, #11172f, #30245f, #7655e8);
        padding: 28px;
        border-radius: 22px;
        margin-bottom: 25px;
        color: white;
    ">
        <div style="font-size:12px; letter-spacing:2px; color:#d7ceff;">
            AI-POWERED PREDICTION
        </div>
        <h1 style="color:white; margin:10px 0;">
            Student Risk Assessment
        </h1>
        <p style="color:#e3ddff; margin:0;">
            Analyze student academic patterns and identify
            students who may need additional support.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.info(
        "Fill in the student details below to generate an academic risk prediction."
    )

    with st.form("student_form"):

        user_data = {}

        st.subheader("🎓 Student Information")

        columns = st.columns(2)

        for i, col in enumerate(X.columns):

            with columns[i % 2]:

                if pd.api.types.is_numeric_dtype(X[col]):

                    user_data[col] = st.number_input(
                        col,
                        min_value=int(X[col].min()),
                        max_value=int(X[col].max()),
                        value=int(X[col].median()),
                        help=f"Enter student value for {col}"
                    )

                else:

                    options = sorted(
                        X[col].dropna().unique().tolist()
                    )

                    user_data[col] = st.selectbox(
                        col,
                        options
                    )

        st.divider()

        selected_model = st.selectbox(
            "🤖 Select Machine Learning Model",
            list(models.keys())
        )

        submitted = st.form_submit_button(
            "✨ Analyze Student Risk",
            use_container_width=True
        )

    if submitted:

        new_student = pd.DataFrame([user_data])

        new_encoded = pd.get_dummies(
            new_student,
            drop_first=True,
            dtype=int
        )

        new_encoded = new_encoded.reindex(
            columns=X_encoded.columns,
            fill_value=0
        )

        model = models[selected_model]

        prediction = model.predict(new_encoded)[0]

        probability = model.predict_proba(new_encoded)[0][1]

        st.markdown("---")

        st.subheader("📊 Prediction Results")

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "At-Risk Probability",
                f"{probability * 100:.1f}%"
            )

            st.progress(float(probability))

        with col2:

            st.metric(
                "Selected Model",
                selected_model
            )

        st.markdown("<br>", unsafe_allow_html=True)

        if prediction == 1:

            st.markdown(f"""
            <div style="
                background:linear-gradient(135deg,#fff0f0,#ffe2e2);
                border:1px solid #ffcccc;
                border-radius:18px;
                padding:25px;
            ">
                <h2 style="color:#b91c1c;">⚠️ At-Risk Student</h2>
                <p style="color:#7f1d1d;">
                    The model predicts that this student may be at
                    academic risk. Additional academic support,
                    attendance monitoring and study guidance may help.
                </p>
                <h3 style="color:#b91c1c;">
                    Risk Probability: """ + f"{probability * 100:.2f}%" + """
                </h3>
            </div>
            """, unsafe_allow_html=True)

        else:

            st.markdown(f"""
            <div style="
                background:linear-gradient(135deg,#ecfdf5,#d1fae5);
                border:1px solid #a7f3d0;
                border-radius:18px;
                padding:25px;
            ">
                <h2 style="color:#047857;">✅ Low-Risk Student</h2>
                <p style="color:#065f46;">
                    The model predicts a lower risk of poor academic
                    performance. Continued study habits and academic
                    engagement are encouraged.
                </p>
                <h3 style="color:#047857;">
                    Risk Probability: """ + f"{probability * 100:.2f}%" + """
                </h3>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        st.caption(
            "⚠️ This prediction is an estimate based on the trained "
            "machine learning model. It is not a guaranteed academic outcome."
        )



# ---------------- MODEL COMPARISON ----------------

elif page == "Model Comparison":

    st.markdown("""
    <div style="
        background: linear-gradient(120deg, #11172f, #30245f, #7655e8);
        padding: 28px;
        border-radius: 22px;
        margin-bottom: 25px;
    ">
        <div style="font-size:12px; letter-spacing:2px; color:#d7ceff;">
            MACHINE LEARNING • PERFORMANCE ANALYTICS
        </div>
        <h1 style="color:white; margin:10px 0;">
            Model Comparison Center
        </h1>
        <p style="color:#e3ddff; margin:0;">
            Evaluate and compare machine learning models
            using multiple performance metrics.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Calculate model metrics
    results = []

    for name, model in models.items():

        pred = model.predict(X_test)

        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(
                y_test, pred, zero_division=0
            ),
            "Recall": recall_score(
                y_test, pred, zero_division=0
            ),
            "F1 Score": f1_score(
                y_test, pred, zero_division=0
            )
        })

    results_df = pd.DataFrame(results)

    # Best model based on F1 score
    best_model_row = results_df.loc[
        results_df["F1 Score"].idxmax()
    ]

    st.markdown("### 🏆 Performance Highlights")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Best Model",
        best_model_row["Model"]
    )

    c2.metric(
        "Best Accuracy",
        f"{results_df['Accuracy'].max():.2%}"
    )

    c3.metric(
        "Best Recall",
        f"{results_df['Recall'].max():.2%}"
    )

    c4.metric(
        "Best F1 Score",
        f"{results_df['F1 Score'].max():.2%}"
    )

    st.markdown("---")

    # Model comparison table
    st.subheader("📋 Detailed Model Evaluation")

    st.dataframe(
        results_df.style.format({
            "Accuracy": "{:.2%}",
            "Precision": "{:.2%}",
            "Recall": "{:.2%}",
            "F1 Score": "{:.2%}"
        }).highlight_max(
            axis=0,
            subset=["Accuracy", "Precision", "Recall", "F1 Score"],
            color="#d9f7e8"
        ),
        use_container_width=True,
        hide_index=True
    )

    st.markdown("---")

    # Performance chart
    st.subheader("📊 Model Performance Comparison")

    chart_metrics = results_df.set_index("Model")[
        ["Accuracy", "Precision", "Recall", "F1 Score"]
    ]

    st.bar_chart(
        chart_metrics,
        y_label="Performance Score",
        height=400
    )

    st.markdown("---")

    # Confusion Matrix Heatmap
    st.subheader("🎯 Decision Tree Confusion Matrix")

    dt_pred = models["Decision Tree"].predict(X_test)

    cm = confusion_matrix(y_test, dt_pred)

    fig, ax = plt.subplots(figsize=(7, 5))

    im = ax.imshow(
        cm,
        cmap="Purples"
    )

    ax.set_title(
        "Confusion Matrix - Decision Tree",
        fontsize=14,
        fontweight="bold",
        pad=15
    )

    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels(["Low Risk", "At Risk"])
    ax.set_yticklabels(["Low Risk", "At Risk"])

    for i in range(2):
        for j in range(2):

            ax.text(
                j, i,
                str(cm[i, j]),
                ha="center",
                va="center",
                fontsize=16,
                fontweight="bold",
                color="black"
            )

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

    st.markdown("---")

    # Cross validation
    st.subheader("🔬 Decision Tree 5-Fold Cross Validation")

    cv_scores = cross_val_score(
        models["Decision Tree"],
        X_encoded,
        y,
        cv=5,
        scoring="f1"
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Average CV F1 Score",
        f"{cv_scores.mean():.3f}"
    )

    col2.metric(
        "CV Standard Deviation",
        f"{cv_scores.std():.3f}"
    )

    cv_df = pd.DataFrame({
        "Fold": [
            "Fold 1", "Fold 2", "Fold 3", "Fold 4", "Fold 5"
        ],
        "F1 Score": cv_scores
    })

    st.bar_chart(
        cv_df.set_index("Fold"),
        y_label="F1 Score"
    )

    st.info("""
    **Interpretation:**

    - Accuracy measures overall correct predictions.
    - Precision measures how many predicted at-risk students were actually at risk.
    - Recall measures how many actual at-risk students were identified.
    - F1 Score balances Precision and Recall.
    - Cross-validation evaluates model performance across multiple folds.
    """)

# ---------------- FEATURE IMPORTANCE ----------------

elif page == "Feature Importance":

    st.markdown("""
    <div style="
        background: linear-gradient(120deg, #11172f, #30245f, #7655e8);
        padding: 28px;
        border-radius: 22px;
        margin-bottom: 25px;
    ">
        <div style="font-size:12px; letter-spacing:2px; color:#d7ceff;">
            MACHINE LEARNING • MODEL EXPLAINABILITY
        </div>
        <h1 style="color:white; margin:10px 0;">
            Feature Importance Analytics
        </h1>
        <p style="color:#e3ddff; margin:0;">
            Discover which student attributes are most influential
            in the Decision Tree model.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Calculate feature importance
    importance = pd.Series(
        models["Decision Tree"].feature_importances_,
        index=X_encoded.columns
    ).sort_values(ascending=False)

    top10 = importance.head(10)

    # Metrics
    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Features Analyzed",
        len(importance)
    )

    col2.metric(
        "Top Feature",
        top10.index[0]
    )

    col3.metric(
        "Top Feature Importance",
        f"{top10.iloc[0] * 100:.2f}%"
    )

    st.markdown("---")

    # Chart section
    st.subheader("📊 Top 10 Important Student Factors")

    chart_data = top10.sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.barh(
        chart_data.index,
        chart_data.values * 100
    )

    ax.set_xlabel("Importance (%)", fontsize=11)
    ax.set_ylabel("Student Features", fontsize=11)
    ax.set_title(
        "Decision Tree Feature Importance",
        fontsize=15,
        fontweight="bold",
        pad=15
    )

    ax.grid(axis="x", linestyle="--", alpha=0.25)
    ax.set_axisbelow(True)

    for bar in bars:
        width = bar.get_width()

        ax.text(
            width + 0.3,
            bar.get_y() + bar.get_height() / 2,
            f"{width:.2f}%",
            va="center",
            fontsize=9
        )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

    st.markdown("---")

    # Detailed table
    st.subheader("📋 Feature Importance Ranking")

    importance_table = top10.reset_index()

    importance_table.columns = [
        "Feature",
        "Importance"
    ]

    importance_table["Importance (%)"] = (
        importance_table["Importance"] * 100
    ).round(2)

    importance_table["Rank"] = range(
        1, len(importance_table) + 1
    )

    importance_table = importance_table[
        ["Rank", "Feature", "Importance (%)"]
    ]

    st.dataframe(
        importance_table,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("---")

    # Insights
    st.subheader("💡 Model Insights")

    first_feature = top10.index[0]
    first_value = top10.iloc[0] * 100

    st.success(
        f"The Decision Tree model identifies **{first_feature}** "
        f"as its most important feature, with an importance score "
        f"of **{first_value:.2f}%**."
    )

    st.info("""
    **How to interpret this chart:**

    - Higher importance means the feature contributes more to the
      Decision Tree's splitting decisions.
    - Lower importance means the feature contributes less to the
      model's overall decisions.
    - Feature importance does not prove causation.
    - These are overall model insights, not a precise explanation
      for an individual student's prediction.
    """)


# ---------------- DATASET EXPLORER ----------------

elif page == "Dataset Explorer":

    st.markdown("""
    <div style="
        background: linear-gradient(120deg, #11172f, #30245f, #7655e8);
        padding: 28px;
        border-radius: 22px;
        margin-bottom: 25px;
    ">
        <div style="font-size:12px; letter-spacing:2px; color:#d7ceff;">
            DATA MINING • EXPLORATORY ANALYSIS
        </div>
        <h1 style="color:white; margin:10px 0;">
            Dataset Explorer
        </h1>
        <p style="color:#e3ddff; margin:0;">
            Explore student records, analyze data distributions
            and discover academic patterns.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Dataset Metrics
    total_students = len(df)
    total_features = df.shape[1]
    missing_values = int(df.isnull().sum().sum())
    duplicates = int(df.duplicated().sum())

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Students", total_students)
    c2.metric("Total Columns", total_features)
    c3.metric("Missing Values", missing_values)
    c4.metric("Duplicate Records", duplicates)

    st.markdown("---")

    # Dataset Filters
    st.subheader("🔎 Explore Student Records")

    search_text = st.text_input(
        "Search dataset",
        placeholder="Enter a value to search..."
    )

    filtered_df = df.copy()

    if search_text:
        mask = filtered_df.astype(str).apply(
            lambda column: column.str.contains(
                search_text,
                case=False,
                na=False
            )
        ).any(axis=1)

        filtered_df = filtered_df[mask]

    st.caption(
        f"Showing {len(filtered_df)} of {len(df)} student records"
    )

    st.dataframe(
        filtered_df,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "📥 Download Filtered Dataset",
        filtered_df.to_csv(index=False).encode("utf-8"),
        file_name="student_performance_filtered.csv",
        mime="text/csv",
        use_container_width=True
    )

    st.markdown("---")

    # Feature Analysis
    st.subheader("📈 Feature Distribution Analysis")

    feature = st.selectbox(
        "Select a feature to analyze",
        X.columns.tolist()
    )

    feature_data = df[feature]

    fig, ax = plt.subplots(figsize=(10, 5))

    if pd.api.types.is_numeric_dtype(feature_data):

        ax.hist(
            feature_data,
            bins=15,
            edgecolor="white"
        )

        ax.set_xlabel(feature)
        ax.set_ylabel("Number of Students")
        ax.set_title(
            f"Distribution of {feature}",
            fontsize=14,
            fontweight="bold"
        )

    else:

        counts = feature_data.value_counts().head(15)

        ax.bar(
            counts.index.astype(str),
            counts.values
        )

        ax.set_xlabel(feature)
        ax.set_ylabel("Number of Students")
        ax.set_title(
            f"Distribution of {feature}",
            fontsize=14,
            fontweight="bold"
        )

        plt.xticks(rotation=30, ha="right")

    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.set_axisbelow(True)

    plt.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

    st.markdown("---")

    # Risk distribution
    st.subheader("🎯 Academic Risk Distribution")

    risk_counts = df["risk_low"].value_counts().sort_index()

    risk_distribution = pd.DataFrame({
        "Risk Category": ["Low Risk", "At Risk"],
        "Students": [
            int(risk_counts.get(0, 0)),
            int(risk_counts.get(1, 0))
        ]
    })

    st.bar_chart(
        risk_distribution.set_index("Risk Category"),
        y_label="Number of Students"
    )

    st.info("""
    **Dataset Information**

    Dataset: UCI Student Performance - Mathematics

    Target: risk_low

    - 0 = Low Risk
    - 1 = At Risk

    At-risk label is defined as G3 < 10.
    G1, G2 and G3 are excluded from model input features
    to prevent target leakage.
    """)
