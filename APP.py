import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    mean_squared_error,
    r2_score
)

from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

st.set_page_config(page_title="ML App", layout="wide")
st.title("Machine Learning Model Selection App")

# ------------------------------
# Dataset Selection
# ------------------------------
data_option = st.sidebar.radio("Choose Data Source", ["Upload CSV", "Use Credit.csv"])

df = None

if data_option == "Upload CSV":
    uploaded_file = st.sidebar.file_uploader("Upload your CSV file", type=["csv"])
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
else:
    try:
        df = pd.read_csv("Credit.csv")
    except:
        st.sidebar.error("Credit.csv not found.")

# ------------------------------
# If dataset loaded
# ------------------------------
if df is not None:

    df = df.loc[:, ~df.columns.str.contains("Unnamed")]
    if "ID" in df.columns:
        df = df.drop(columns=["ID"])

    st.subheader("Dataset Preview")
    st.dataframe(df.head())
    st.write("Shape:", df.shape)

    # ------------------------------
    # Target Selection
    # ------------------------------
    target_column = st.sidebar.selectbox("Select Target Column", df.columns)

    feature_columns = st.sidebar.multiselect(
        "Select Feature Columns",
        [col for col in df.columns if col != target_column],
        default=[col for col in df.columns if col != target_column]
    )

    test_size = st.sidebar.slider("Test Size (%)", 10, 50, 20) / 100
    random_state = st.sidebar.number_input("Random State", value=42)

    model_option = st.sidebar.selectbox(
        "Select Model",
        ["Naive Bayes", "Logistic Regression", "Decision Tree", "KNN", "Linear Regression"]
    )

    # ------------------------------
    # Train Button
    # ------------------------------
    if st.sidebar.button("Train Model"):

        try:
            X = df[feature_columns].copy()
            y = df[target_column].copy()

            # Handle missing values
            X = X.fillna(X.mode().iloc[0])

            # Encode categorical features
            for col in X.columns:
                if X[col].dtype == "object":
                    le = LabelEncoder()
                    X[col] = le.fit_transform(X[col].astype(str))

            problem_type = "classification"

            # Detect regression automatically
            if y.dtype != "object" and y.nunique() > 20:
                problem_type = "regression"

            # Encode target if classification
            if problem_type == "classification" and y.dtype == "object":
                le_target = LabelEncoder()
                y = le_target.fit_transform(y.astype(str))

            X_train, X_test, y_train, y_test = train_test_split(
                X, y,
                test_size=test_size,
                random_state=int(random_state)
            )

            # ------------------------------
            # Model Selection Logic
            # ------------------------------
            if problem_type == "classification":

                st.success("Detected: Classification Problem")

                if model_option == "Naive Bayes":
                    model = GaussianNB()
                elif model_option == "Logistic Regression":
                    model = LogisticRegression(max_iter=1000)
                elif model_option == "Decision Tree":
                    model = DecisionTreeClassifier()
                elif model_option == "KNN":
                    model = KNeighborsClassifier()
                else:
                    st.error("Linear Regression is for regression problems.")
                    st.stop()

                model.fit(X_train, y_train)

                y_train_pred = model.predict(X_train)
                y_test_pred = model.predict(X_test)

                train_acc = accuracy_score(y_train, y_train_pred)
                test_acc = accuracy_score(y_test, y_test_pred)

                st.subheader("Accuracy")
                col1, col2 = st.columns(2)
                col1.metric("Training Accuracy", f"{train_acc:.4f}")
                col2.metric("Testing Accuracy", f"{test_acc:.4f}")

                # Confusion Matrix
                st.subheader("Confusion Matrix")
                cm = confusion_matrix(y_test, y_test_pred)

                fig, ax = plt.subplots()
                sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
                ax.set_xlabel("Predicted")
                ax.set_ylabel("Actual")
                st.pyplot(fig)

                st.text(classification_report(y_test, y_test_pred))

            else:

                st.success("Detected: Regression Problem")

                model = LinearRegression()
                model.fit(X_train, y_train)

                y_train_pred = model.predict(X_train)
                y_test_pred = model.predict(X_test)

                train_r2 = r2_score(y_train, y_train_pred)
                test_r2 = r2_score(y_test, y_test_pred)

                st.subheader("Regression Metrics")
                col1, col2 = st.columns(2)
                col1.metric("Training R2 Score", f"{train_r2:.4f}")
                col2.metric("Testing R2 Score", f"{test_r2:.4f}")

                mse = mean_squared_error(y_test, y_test_pred)
                st.write("Mean Squared Error:", round(mse, 4))

        except Exception as e:
            st.error(f"Model error: {e}")