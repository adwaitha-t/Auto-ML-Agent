
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import io

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    r2_score,
    mean_absolute_error
)

from sklearn.linear_model import LogisticRegression, LinearRegression

from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor
)

from sklearn.tree import (
    DecisionTreeClassifier,
    DecisionTreeRegressor
)


# =====================================
# 1. Streamlit Configuration
# =====================================

st.set_page_config(
    page_title="AutoML Agent",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 AutoML Agent")

st.write(
    "An AI-powered machine learning application "
    "that automatically trains, evaluates, and "
    "selects the best ML model."
)


# =====================================
# 2. Dataset Upload
# =====================================

uploaded_file = st.file_uploader(
    "Upload your CSV or Excel dataset",
    type=["csv", "xlsx"]
)

if uploaded_file is not None:

    try:
        if uploaded_file.name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)

    except Exception as e:
        st.error(f"Could not read dataset: {e}")
        st.stop()

    st.subheader("Dataset Preview")
    st.dataframe(df.head(), use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Rows", df.shape[0])

    with col2:
        st.metric("Columns", df.shape[1])

    st.subheader("Dataset Information")

    st.write("Missing values")
    st.dataframe(
        df.isnull().sum().to_frame("Missing Values")
    )

    # =====================================
    # 3. Select Target and Task
    # =====================================

    target = st.selectbox(
        "Select target column",
        df.columns
    )

    task = st.selectbox(
        "Select machine learning task",
        ["Classification", "Regression"]
    )

    # =====================================
    # 4. Run AutoML
    # =====================================

    if st.button("🚀 Run AutoML Agent"):

        with st.spinner("Running ML experiments..."):

            data = df.copy()

            # Remove rows with missing target
            data = data.dropna(subset=[target])

            # Limit dataset size for faster execution
            if len(data) > 20000:
                data = data.sample(
                    20000,
                    random_state=42
                )

            X = data.drop(columns=[target])
            y = data[target]

            # Remove empty columns
            X = X.dropna(axis=1, how="all")

            # Remove high-cardinality categorical columns
            categorical_columns = X.select_dtypes(
                include=["object", "category", "bool"]
            ).columns.tolist()

            for column in categorical_columns:
                if X[column].nunique() > 200:
                    X = X.drop(columns=[column])

            if X.shape[1] == 0:
                st.error("No usable feature columns.")
                st.stop()

            # Identify column types
            numeric_columns = X.select_dtypes(
                include=np.number
            ).columns.tolist()

            categorical_columns = X.select_dtypes(
                include=["object", "category", "bool"]
            ).columns.tolist()

            # =====================================
            # 5. Preprocessing
            # =====================================

            numeric_pipeline = Pipeline([
                (
                    "imputer",
                    SimpleImputer(strategy="median")
                ),
                (
                    "scaler",
                    StandardScaler()
                )
            ])

            categorical_pipeline = Pipeline([
                (
                    "imputer",
                    SimpleImputer(
                        strategy="most_frequent"
                    )
                ),
                (
                    "encoder",
                    OneHotEncoder(
                        handle_unknown="ignore"
                    )
                )
            ])

            transformers = []

            if numeric_columns:
                transformers.append(
                    (
                        "numeric",
                        numeric_pipeline,
                        numeric_columns
                    )
                )

            if categorical_columns:
                transformers.append(
                    (
                        "categorical",
                        categorical_pipeline,
                        categorical_columns
                    )
                )

            preprocessing = ColumnTransformer(
                transformers=transformers
            )

            # =====================================
            # 6. Train-Test Split
            # =====================================

            stratify = None

            if task == "Classification":

                if y.nunique() < 2:
                    st.error(
                        "Classification requires "
                        "at least two target classes."
                    )
                    st.stop()

                class_counts = y.value_counts()

                if class_counts.min() >= 2:
                    stratify = y

            try:
                X_train, X_test, y_train, y_test = (
                    train_test_split(
                        X,
                        y,
                        test_size=0.2,
                        random_state=42,
                        stratify=stratify
                    )
                )

            except Exception as e:
                st.error(f"Train-test split failed: {e}")
                st.stop()

            # =====================================
            # 7. Model Selection
            # =====================================

            if task == "Classification":

                models = {
                    "Logistic Regression":
                        LogisticRegression(
                            max_iter=1000
                        ),

                    "Random Forest":
                        RandomForestClassifier(
                            n_estimators=100,
                            random_state=42,
                            n_jobs=-1
                        ),

                    "Decision Tree":
                        DecisionTreeClassifier(
                            random_state=42
                        ),

                    "Gradient Boosting":
                        GradientBoostingClassifier(
                            random_state=42
                        )
                }

                primary_metric = "Accuracy"

            else:

                models = {
                    "Linear Regression":
                        LinearRegression(),

                    "Random Forest":
                        RandomForestRegressor(
                            n_estimators=100,
                            random_state=42,
                            n_jobs=-1
                        ),

                    "Decision Tree":
                        DecisionTreeRegressor(
                            random_state=42
                        ),

                    "Gradient Boosting":
                        GradientBoostingRegressor(
                            random_state=42
                        )
                }

                primary_metric = "R2 Score"

            # =====================================
            # 8. Train and Evaluate Models
            # =====================================

            results = []
            trained_models = {}

            progress = st.progress(0)

            for i, (name, model) in enumerate(
                models.items()
            ):

                pipeline = Pipeline([
                    (
                        "preprocessing",
                        preprocessing
                    ),
                    (
                        "model",
                        model
                    )
                ])

                try:
                    pipeline.fit(
                        X_train,
                        y_train
                    )

                    predictions = pipeline.predict(
                        X_test
                    )

                    if task == "Classification":

                        accuracy = accuracy_score(
                            y_test,
                            predictions
                        )

                        f1 = f1_score(
                            y_test,
                            predictions,
                            average="weighted",
                            zero_division=0
                        )

                        score = accuracy

                        results.append({
                            "Model": name,
                            "Accuracy": round(
                                accuracy, 4
                            ),
                            "F1 Score": round(
                                f1, 4
                            )
                        })

                    else:

                        r2 = r2_score(
                            y_test,
                            predictions
                        )

                        mae = mean_absolute_error(
                            y_test,
                            predictions
                        )

                        score = r2

                        results.append({
                            "Model": name,
                            "R2 Score": round(
                                r2, 4
                            ),
                            "MAE": round(
                                mae, 4
                            )
                        })

                    trained_models[name] = {
                        "pipeline": pipeline,
                        "score": score
                    }

                except Exception as e:
                    st.warning(
                        f"{name} failed: {e}"
                    )

                progress.progress(
                    (i + 1) / len(models)
                )

            if not trained_models:
                st.error(
                    "All models failed to train."
                )
                st.stop()

            # =====================================
            # 9. Agent Decision
            # =====================================

            best_model_name = max(
                trained_models,
                key=lambda name:
                    trained_models[name]["score"]
            )

            best_model = trained_models[
                best_model_name
            ]["pipeline"]

            best_score = trained_models[
                best_model_name
            ]["score"]

            st.success(
                f"Agent selected: {best_model_name}"
            )

            # =====================================
            # 10. Model Comparison
            # =====================================

            st.subheader("📊 Model Comparison")

            results_df = pd.DataFrame(results)

            st.dataframe(
                results_df,
                use_container_width=True
            )

            st.bar_chart(
                results_df.set_index("Model")[
                    primary_metric
                ]
            )

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Best Model",
                    best_model_name
                )

            with col2:
                st.metric(
                    primary_metric,
                    round(best_score, 4)
                )

            # =====================================
            # 11. Agent Analysis
            # =====================================

            st.subheader("🧠 Agent Analysis")

            if task == "Classification":

                if best_score >= 0.90:
                    recommendation = (
                        "The model achieved strong "
                        "accuracy on the test dataset."
                    )

                elif best_score >= 0.70:
                    recommendation = (
                        "The model achieved moderate "
                        "accuracy. Consider feature "
                        "engineering or hyperparameter tuning."
                    )

                else:
                    recommendation = (
                        "The model performance is low. "
                        "Consider improving data quality, "
                        "adding features, or tuning models."
                    )

                st.write(
                    f"The agent compared "
                    f"{len(trained_models)} models."
                )

                st.write(
                    f"Best model: {best_model_name}"
                )

                st.write(
                    f"Accuracy: {best_score:.4f}"
                )

                st.info(recommendation)

            else:

                if best_score >= 0.80:
                    recommendation = (
                        "The model explains a large "
                        "portion of target variance."
                    )

                elif best_score >= 0.50:
                    recommendation = (
                        "The model has moderate "
                        "predictive performance."
                    )

                else:
                    recommendation = (
                        "The model performance is low. "
                        "Review features, data quality, "
                        "and possible nonlinear relationships."
                    )

                st.write(
                    f"The agent compared "
                    f"{len(trained_models)} models."
                )

                st.write(
                    f"Best model: {best_model_name}"
                )

                st.write(
                    f"R2 Score: {best_score:.4f}"
                )

                st.info(recommendation)

            # =====================================
            # 12. Save Best Model
            # =====================================

            model_bytes = io.BytesIO()

            joblib.dump(
                {
                    "model": best_model,
                    "target": target,
                    "task": task,
                    "features": X.columns.tolist()
                },
                model_bytes
            )

            st.download_button(
                label="⬇️ Download Best Model",
                data=model_bytes.getvalue(),
                file_name="automl_best_model.pkl",
                mime="application/octet-stream"
            )

            st.success(
                "AutoML experiment completed!"
            )
