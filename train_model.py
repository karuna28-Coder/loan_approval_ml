import os
import joblib
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

DATASET_PATH = "loan-prediction-dataset.csv"
ARTIFACT_DIR = "artifacts"

os.makedirs(ARTIFACT_DIR, exist_ok=True)

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("Loan Approval Prediction")


# ============================================================
# 2. LOAD DATASET
# ============================================================

df = pd.read_csv(DATASET_PATH)

print("Dataset loaded successfully!")
print(f"Dataset shape: {df.shape}")

# Remove ID because it has no predictive value
df = df.drop(columns=["Loan_ID"])

X = df.drop(columns=["Loan_Status"])
y = df["Loan_Status"]


# ============================================================
# 3. TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")


# ============================================================
# 4. IDENTIFY FEATURES
# ============================================================

categorical_features = [
    "Gender",
    "Married",
    "Dependents",
    "Education",
    "Self_Employed",
    "Property_Area"
]

numerical_features = [
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term",
    "Credit_History"
]


# ============================================================
# 5. PREPROCESSING
# ============================================================

categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )
        )
    ]
)

numerical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("categorical", categorical_pipeline, categorical_features),
        ("numerical", numerical_pipeline, numerical_features)
    ]
)


# ============================================================
# 6. RANDOM FOREST MODEL
# ============================================================

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=300,
                max_depth=10,
                min_samples_split=5,
                random_state=42,
                class_weight="balanced"
            )
        )
    ]
)


# ============================================================
# 7. TRAIN MODEL
# ============================================================

with mlflow.start_run() as run:

    model.fit(X_train, y_train)

    print("Random Forest model trained successfully!")


    # ========================================================
    # 8. PREDICTION + ACCURACY
    # ========================================================

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    print(f"Accuracy: {accuracy:.4f}")


    # ========================================================
    # 9. CLASSIFICATION REPORT
    # ========================================================

    report = classification_report(
        y_test,
        y_pred,
        zero_division=0
    )

    print("\nClassification Report:")
    print(report)

    report_path = os.path.join(
        ARTIFACT_DIR,
        "classification_report.txt"
    )

    with open(report_path, "w") as f:
        f.write(report)


    # ========================================================
    # 10. CONFUSION MATRIX
    # ========================================================

    cm = confusion_matrix(y_test, y_pred)

    print("\nConfusion Matrix:")
    print(cm)

    cm_path = os.path.join(
        ARTIFACT_DIR,
        "confusion_matrix.csv"
    )

    pd.DataFrame(
        cm,
        index=["Actual N", "Actual Y"],
        columns=["Predicted N", "Predicted Y"]
    ).to_csv(cm_path)


    # ========================================================
    # 11. SAVE MODEL LOCALLY
    # ========================================================

    model_path = os.path.join(
        ARTIFACT_DIR,
        "loan_model.pkl"
    )

    joblib.dump(model, model_path)

    print(
        f"\nLocal model saved successfully: {model_path}"
    )


    # ========================================================
    # 12. MLFLOW LOGGING
    # ========================================================

    mlflow.log_param("model_type", "RandomForestClassifier")
    mlflow.log_param("n_estimators", 300)
    mlflow.log_param("max_depth", 10)
    mlflow.log_param("random_state", 42)

    mlflow.log_metric("accuracy", accuracy)

    mlflow.log_artifact(report_path)
    mlflow.log_artifact(cm_path)

    mlflow.sklearn.log_model(
    model,
    name="loan_approval_model",
    skops_trusted_types=["numpy.dtype"],
    pip_requirements=[
        "mlflow",
        "scikit-learn",
        "pandas",
        "numpy",
        "joblib",
        "skops"
    ]
)

    print("Model logged successfully!")

    print(f"MLflow Run ID: {run.info.run_id}")


print("\nExperiment completed successfully!")