# ============================================================
# 0. ENVIRONMENT
# ============================================================
import os
os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")

import time
import json
import warnings
import shutil

from pathlib import Path

import mlflow
import mlflow.sklearn

import pandas as pd
import numpy as np

import psycopg2
import matplotlib.pyplot as plt

from dotenv import load_dotenv

from mlflow.models.signature import infer_signature
from mlflow.tracking import MlflowClient

from sklearn.compose import ColumnTransformer

from sklearn.ensemble import RandomForestClassifier

from sklearn.impute import SimpleImputer

from sklearn.inspection import permutation_importance

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    roc_curve,
    precision_recall_curve,
)

from sklearn.model_selection import train_test_split

from sklearn.pipeline import Pipeline

from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
)

warnings.filterwarnings("ignore")


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

load_dotenv(PROJECT_ROOT / ".env")

ARTIFACT_DIR = PROJECT_ROOT / "train" / "artifacts"

ARTIFACT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI"
)

if not MLFLOW_TRACKING_URI:
    raise RuntimeError(
        "MLFLOW_TRACKING_URI is missing."
    )

mlflow.set_tracking_uri(
    MLFLOW_TRACKING_URI
)

EXPERIMENT_NAME = "sleepy-classifier"

REGISTERED_MODEL_NAME = "sleepy-classifier"

MODEL_ALIAS = "challenger"


# ============================================================
# POSTGRESQL CONFIGURATION
# ============================================================

RDS_HOST = os.getenv("RDS_HOST")

RDS_PORT = int(
    os.getenv("RDS_PORT", "5432")
)

RDS_DBNAME = os.getenv(
    "RDS_DBNAME",
    "sleepy",
)

RDS_USER = os.getenv(
    "RDS_USER",
    "postgres",
)

RDS_PASSWORD = os.getenv(
    "RDS_PASSWORD"
)

if not RDS_HOST:
    raise RuntimeError("RDS_HOST is missing.")

if not RDS_PASSWORD:
    raise RuntimeError("RDS_PASSWORD is missing.")


# ============================================================
# MODEL HYPERPARAMETERS
# ============================================================

N_ESTIMATORS = int(
    os.getenv("N_ESTIMATORS", "300")
)

MIN_SAMPLES_SPLIT = int(
    os.getenv("MIN_SAMPLES_SPLIT", "2")
)

MIN_SAMPLES_LEAF = int(
    os.getenv("MIN_SAMPLES_LEAF", "1")
)

RANDOM_STATE = int(
    os.getenv("RANDOM_STATE", "42")
)

TEST_SIZE = float(
    os.getenv("TEST_SIZE", "0.20")
)

if N_ESTIMATORS < 1:
    raise ValueError("N_ESTIMATORS must be >= 1.")

if MIN_SAMPLES_SPLIT < 2:
    raise ValueError("MIN_SAMPLES_SPLIT must be >= 2.")

if MIN_SAMPLES_LEAF < 1:
    raise ValueError("MIN_SAMPLES_LEAF must be >= 1.")

if not 0 < TEST_SIZE < 1:
    raise ValueError("TEST_SIZE must be between 0 and 1.")


# ============================================================
# 2. COLUMN RENAMING
# ============================================================

COLUMN_RENAME = {

    "SEQN": "respondent_sequence_number",

    "SLQ300": "sleep_time_work_days",
    "SLQ310": "wake_time_work_days",
    "SLD012": "sleep_hours_work_days",

    "SLQ320": "sleep_time_weekends",
    "SLQ330": "wake_time_weekends",
    "SLD013": "sleep_hours_weekends",

    "SLQ030": "snoring_frequency",
    "SLQ040": "snorting_stop_breathing_frequency",
    "SLQ050": "trouble_sleeping_told_to_doctor",
    "SLQ120": "overly_sleepy_during_day",

    "SDDSRVYR": "data_release_cycle",
    "RIDSTATR": "interview_examination_status",

    "RIAGENDR": "gender",
    "RIDAGEYR": "age_in_years_at_screening",
    "RIDAGEMN": "age_in_months_at_screening_0_to_24_mos",

    "RIDRETH1": "race_hispanic_origin",
    "RIDRETH3": "race_hispanic_origin_nh_asian",

    "RIDEXMON": "six_month_time_period",

    "DMDBORN4": "country_of_birth",
    "DMDYRUSZ": "length_of_time_in_us",
    "DMDEDUC2": "education_level_adults_20+",
    "DMDMARTZ": "marital_status",

    "RIDEXPRG": "pregnancy_status_at_exam",

    "SIALANG": "language_of_sp_interview",
    "SIAPROXY": "proxy_used_in_sp_interview",
    "SIAINTRP": "interpreter_used_in_sp_interview",

    "FIALANG": "language_of_family_interview",
    "FIAPROXY": "proxy_used_in_family_interview",
    "FIAINTRP": "interpreter_used_in_family_interview",

    "MIALANG": "language_of_mec_interview",
    "MIAPROXY": "proxy_used_in_mec_interview",
    "MIAINTRP": "interpreter_used_in_mec_interview",

    "AIALANGA": "language_of_acasi_interview",

    "WTINTPRP": "full_sample_interview_weight",
    "WTMECPRP": "full_sample_mec_exam_weight",

    "BMDSTATS": "body_measures_component_status_code",

    "BMXWT": "weight_kg",
    "BMIWT": "weight_comment",

    "BMXRECUM": "recumbent_length_cm",
    "BMIRECUM": "recumbent_length_comment",

    "BMXHEAD": "head_circumference_cm",
    "BMIHEAD": "head_circumference_comment",

    "BMXHT": "standing_height_cm",
    "BMIHT": "standing_height_comment",

    "BMXBMI": "body_mass_index_kg_per_sq_m",
    "BMDBMIC": "bmi_category_children_youth",

    "BMXLEG": "upper_leg_length_cm",
    "BMILEG": "upper_leg_length_comment",

    "BMXARML": "upper_arm_length_cm",
    "BMIARML": "upper_arm_length_comment",

    "BMXARMC": "arm_circumference_cm",
    "BMIARMC": "arm_circumference_comment",

    "BMXWAIST": "waist_circumference_cm",
    "BMIWAIST": "waist_circumference_comment",

    "BMXHIP": "hip_circumference_cm",
    "BMIHIP": "hip_circumference_comment",

    "DPQ010": "little_interest_in_doing_things",
    "DPQ020": "feeling_down_depressed_or_hopeless",
    "DPQ030": "trouble_sleeping_or_sleeping_too_much",
    "DPQ040": "feeling_tired_or_having_little_energy",
    "DPQ050": "poor_appetite_or_overeating",
    "DPQ060": "feeling_bad_about_yourself",
    "DPQ070": "trouble_concentrating_on_things",
    "DPQ080": "moving_or_speaking_slowly_or_too_fast",
    "DPQ090": "thoughts_you_would_be_better_off_dead",
    "DPQ100": "difficulty_these_problems_have_caused",
}


# ============================================================
# 3. LOAD TRAINING DATA
# ============================================================

def load_training_data():

    print("\nConnecting to PostgreSQL RDS...")

    connection = None

    try:

        connection = psycopg2.connect(
            host=RDS_HOST,
            port=RDS_PORT,
            dbname=RDS_DBNAME,
            user=RDS_USER,
            password=RDS_PASSWORD,
            connect_timeout=15,
        )

        df = pd.read_sql_query(
            """
            SELECT *
            FROM sleepy_gold.sleep_health;
            """,
            connection,
        )

        if df.empty:
            raise ValueError(
                "Training dataset is empty."
            )

        return df

    finally:

        if connection is not None:
            connection.close()


# ============================================================
# 4. DATA QUALITY ANALYSIS
# ============================================================

def analyze_data_quality(df):

    print("\nAnalyzing data quality...")

    quality_df = pd.DataFrame({

        "column": df.columns,

        "missing_count": df.isna().sum().values,

        "missing_percentage": (
            df.isna().mean().values * 100
        ),

        "unique_values": (
            df.nunique(dropna=True).values
        ),

        "data_type": (
            df.dtypes.astype(str).values
        ),

    })

    quality_df["status"] = np.where(

        quality_df["unique_values"] <= 1,

        "Constant column",

        np.where(
            quality_df["missing_percentage"] > 50,
            "High missing values",
            "OK",
        ),

    )

    quality_df.to_csv(
        ARTIFACT_DIR / "data_quality_report.csv",
        index=False,
    )

    print("\n========== DATA QUALITY ==========")

    print(
        quality_df.to_string(index=False)
    )

    return quality_df


# ============================================================
# 5. DATA PREPROCESSING
# ============================================================

def prepare_data(df):

    print("\nPreparing data...")

    df = df.copy()

    df = df.rename(
        columns=COLUMN_RENAME
    )

    # Replace known missing-value representations.
    # Do not globally replace 7 or 9:
    # these codes can be valid categories in NHANES.

    df = df.replace(
        [".", 77777, 99999],
        np.nan,
    )

    target = "trouble_sleeping_told_to_doctor"

    if target not in df.columns:

        raise KeyError(
            f"Target column '{target}' is missing."
        )

    # Data quality

    analyze_data_quality(df)

    # Remove columns with more than 50% missing values

    missing_rate = df.isna().mean()

    columns_to_drop = missing_rate[
        missing_rate > 0.50
    ].index.tolist()

    columns_to_drop = [
        col for col in columns_to_drop
        if col != target
    ]

    # Remove constant columns

    constant_columns = [

        col for col in df.columns

        if df[col].nunique(dropna=True) <= 1
        and col != target

    ]

    columns_to_drop = list(
        dict.fromkeys(
            columns_to_drop + constant_columns
        )
    )

    df = df.drop(
        columns=columns_to_drop,
        errors="ignore",
    )

    with open(
        ARTIFACT_DIR / "removed_columns.json",
        "w",
    ) as f:

        json.dump(
            columns_to_drop,
            f,
            indent=4,
        )

    print("\nRemoved columns:")
    print(columns_to_drop)

    # Remove rows with missing target

    df = df.dropna(
        subset=[target]
    )

    # Exclude technical columns

    excluded = [

        target,

        "respondent_sequence_number",

        "NOM_FICHIER",

        "DATE_INSERT",

    ]

    X = df.drop(
        columns=excluded,
        errors="ignore",
    )

    y = df[target]

    if y.nunique() < 2:

        raise ValueError(
            "Target must contain at least two classes."
        )

    if X.shape[1] == 0:

        raise ValueError(
            "No features available for training."
        )

    # Remove duplicated features

    duplicated_columns = X.columns[
        X.T.duplicated()
    ].tolist()

    if duplicated_columns:

        X = X.drop(
            columns=duplicated_columns
        )

    with open(
        ARTIFACT_DIR / "duplicated_columns.json",
        "w",
    ) as f:

        json.dump(
            duplicated_columns,
            f,
            indent=4,
        )

    # Feature detection

    numeric_features = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        exclude=["number"]
    ).columns.tolist()

    # Numeric pipeline

    numeric_pipeline = Pipeline(
        steps=[

            (
                "imputer",
                SimpleImputer(
                    strategy="median"
                ),
            ),

            (
                "scaler",
                StandardScaler(),
            ),

        ]
    )

    # Categorical pipeline

    categorical_pipeline = Pipeline(
        steps=[

            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                ),
            ),

            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                ),
            ),

        ]
    )

    transformers = []

    if numeric_features:

        transformers.append(
            (
                "numeric",
                numeric_pipeline,
                numeric_features,
            )
        )

    if categorical_features:

        transformers.append(
            (
                "categorical",
                categorical_pipeline,
                categorical_features,
            )
        )

    preprocessor = ColumnTransformer(
        transformers=transformers
    )

    # Train test split

    X_train, X_test, y_train, y_test = (
        train_test_split(

            X,
            y,

            test_size=TEST_SIZE,

            stratify=y,

            random_state=RANDOM_STATE,

        )
    )

    # Save dataset information

    dataset_info = {

        "total_rows": int(len(df)),

        "training_rows": int(len(X_train)),

        "testing_rows": int(len(X_test)),

        "number_of_features": int(X.shape[1]),

        "number_of_classes": int(y.nunique()),

        "classes": [
            str(c) for c in y.unique()
        ],

        "numeric_features": numeric_features,

        "categorical_features": categorical_features,

    }

    with open(
        ARTIFACT_DIR / "dataset_info.json",
        "w",
    ) as f:

        json.dump(
            dataset_info,
            f,
            indent=4,
        )

    print("\n========== DATASET INFORMATION ==========")

    print(
        json.dumps(
            dataset_info,
            indent=4,
        )
    )

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        preprocessor,
    )


# ============================================================
# 6. FEATURE IMPORTANCE ANALYSIS
# ============================================================

def analyze_features(model, X_test, y_test):

    print("\nAnalyzing feature importance...")

    result = permutation_importance(

        model,

        X_test,

        y_test,

        n_repeats=10,

        random_state=RANDOM_STATE,

        scoring="f1_weighted",

        n_jobs=-1,

    )

    importance_df = pd.DataFrame({

        "feature": X_test.columns,

        "importance_mean": result.importances_mean,

        "importance_std": result.importances_std,

    })

    importance_df = importance_df.sort_values(

        by="importance_mean",

        ascending=False,

    )

    # Feature classification

    importance_df["status"] = np.where(

        importance_df["importance_mean"] <= 0,

        "Potentially useless",

        np.where(

            importance_df["importance_mean"] < 0.005,

            "Low importance",

            "Useful",

        ),

    )

    # Save CSV

    importance_df.to_csv(

        ARTIFACT_DIR / "feature_importance.csv",

        index=False,

    )

    # Feature importance plot

    top_features = importance_df.head(20).sort_values(

        by="importance_mean",

        ascending=True,

    )

    fig, ax = plt.subplots(
        figsize=(10, 8)
    )

    ax.barh(

        top_features["feature"],

        top_features["importance_mean"],

        xerr=top_features["importance_std"],

    )

    ax.axvline(
        x=0,
        linestyle="--",
        linewidth=1,
    )

    ax.set_xlabel(
        "Decrease in weighted F1 score"
    )

    ax.set_title(
        "Top 20 Feature Importance - Sleepy"
    )

    plt.tight_layout()

    plt.savefig(

        ARTIFACT_DIR / "feature_importance.png",

        dpi=150,

    )

    plt.close(fig)

    # Feature selection report

    useless_features = importance_df[

        importance_df["status"] == "Potentially useless"

    ]["feature"].tolist()

    low_importance_features = importance_df[

        importance_df["status"] == "Low importance"

    ]["feature"].tolist()

    useful_features = importance_df[

        importance_df["status"] == "Useful"

    ]["feature"].tolist()

    report = {

        "total_features": int(len(importance_df)),

        "potentially_useless_features": useless_features,

        "low_importance_features": low_importance_features,

        "useful_features": useful_features,

    }

    with open(

        ARTIFACT_DIR / "feature_selection_report.json",

        "w",

    ) as f:

        json.dump(
            report,
            f,
            indent=4,
        )

    # Display

    print("\n========== FEATURE IMPORTANCE ==========")

    print(
        importance_df.to_string(index=False)
    )

    print("\nUseful features:")
    print(useful_features)

    print("\nLow importance features:")
    print(low_importance_features)

    print("\nPotentially useless features:")
    print(useless_features)

    return importance_df


# ============================================================
# 7. MODEL EVALUATION
# ============================================================

def evaluate_model(model, X_test, y_test):

    print("\nEvaluating model...")

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)

    classes = model.classes_

    n_classes = len(classes)

    # Basic metrics

    metrics = {

        "accuracy": accuracy_score(
            y_test,
            predictions,
        ),

        "precision_weighted": precision_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0,
        ),

        "precision_macro": precision_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0,
        ),

        "recall_weighted": recall_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0,
        ),

        "recall_macro": recall_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0,
        ),

        "f1_weighted": f1_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0,
        ),

        "f1_macro": f1_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0,
        ),

        "balanced_accuracy": balanced_accuracy_score(
            y_test,
            predictions,
        ),

    }

    # Confusion matrix

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=classes,
    )

    # ========================================================
    # BINARY CLASSIFICATION
    # ========================================================

    if n_classes == 2:

        tn, fp, fn, tp = cm.ravel()

        metrics["specificity"] = (

            tn / (tn + fp)

            if (tn + fp) > 0

            else 0.0

        )

        metrics["sensitivity"] = (

            tp / (tp + fn)

            if (tp + fn) > 0

            else 0.0

        )

        # ROC AUC

        metrics["roc_auc"] = roc_auc_score(

            y_test,

            probabilities[:, 1],

        )

        # PR AUC

        y_test_binary = (
            np.asarray(y_test) == classes[1]
        ).astype(int)

        metrics["pr_auc"] = average_precision_score(

            y_test_binary,

            probabilities[:, 1],

        )

        # ROC curve

        fpr, tpr, _ = roc_curve(

            y_test,

            probabilities[:, 1],

            pos_label=classes[1],

        )

        fig, ax = plt.subplots(
            figsize=(7, 6)
        )

        ax.plot(

            fpr,

            tpr,

            label=f"ROC-AUC = {metrics['roc_auc']:.4f}",

        )

        ax.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
        )

        ax.set_xlabel("False Positive Rate")

        ax.set_ylabel("True Positive Rate")

        ax.set_title("ROC Curve")

        ax.legend()

        plt.tight_layout()

        plt.savefig(
            ARTIFACT_DIR / "roc_curve.png",
            dpi=150,
        )

        plt.close(fig)

        # Precision Recall curve

        precision_values, recall_values, _ = (
            precision_recall_curve(

                y_test,

                probabilities[:, 1],

                pos_label=classes[1],

            )
        )

        fig, ax = plt.subplots(
            figsize=(7, 6)
        )

        ax.plot(

            recall_values,

            precision_values,

            label=f"PR-AUC = {metrics['pr_auc']:.4f}",

        )

        ax.set_xlabel("Recall")

        ax.set_ylabel("Precision")

        ax.set_title("Precision-Recall Curve")

        ax.legend()

        plt.tight_layout()

        plt.savefig(
            ARTIFACT_DIR / "pr_curve.png",
            dpi=150,
        )

        plt.close(fig)

    # ========================================================
    # MULTICLASS CLASSIFICATION
    # ========================================================

    else:

        # Encode labels using model class order

        y_test_encoded = pd.Categorical(

            y_test,

            categories=classes,

        ).codes

        if np.any(y_test_encoded < 0):

            raise ValueError(
                "Unknown class found in y_test."
            )

        # One-hot encoding

        y_test_bin = np.eye(
            n_classes
        )[y_test_encoded]

        # ROC AUC

        metrics["roc_auc"] = roc_auc_score(

            y_test_bin,

            probabilities,

            average="macro",

        )

        # PR AUC

        metrics["pr_auc"] = average_precision_score(

            y_test_bin,

            probabilities,

            average="macro",

        )

        # Per-class PR curves

        fig, ax = plt.subplots(
            figsize=(8, 6)
        )

        for i, class_label in enumerate(classes):

            precision_values, recall_values, _ = (
                precision_recall_curve(

                    y_test_bin[:, i],

                    probabilities[:, i],

                )
            )

            class_ap = average_precision_score(

                y_test_bin[:, i],

                probabilities[:, i],

            )

            ax.plot(

                recall_values,

                precision_values,

                label=(
                    f"Class {class_label} "
                    f"(AP={class_ap:.4f})"
                ),

            )

        ax.set_xlabel("Recall")

        ax.set_ylabel("Precision")

        ax.set_title(
            "Multiclass Precision-Recall Curve"
        )

        ax.legend()

        plt.tight_layout()

        plt.savefig(
            ARTIFACT_DIR / "pr_curve.png",
            dpi=150,
        )

        plt.close(fig)

    # ========================================================
    # CONFUSION MATRIX CSV
    # ========================================================

    cm_df = pd.DataFrame(

        cm,

        index=[
            f"Actual_{c}" for c in classes
        ],

        columns=[
            f"Predicted_{c}" for c in classes
        ],

    )

    cm_df.to_csv(
        ARTIFACT_DIR / "confusion_matrix.csv"
    )

    # ========================================================
    # CONFUSION MATRIX PNG
    # ========================================================

    fig, ax = plt.subplots(
        figsize=(8, 6)
    )

    ConfusionMatrixDisplay(

        confusion_matrix=cm,

        display_labels=classes,

    ).plot(

        ax=ax,

        cmap="Blues",

        values_format="d",

    )

    plt.title(
        "Sleepy - Confusion Matrix"
    )

    plt.tight_layout()

    plt.savefig(
        ARTIFACT_DIR / "confusion_matrix.png",
        dpi=150,
    )

    plt.close(fig)

    # ========================================================
    # CLASSIFICATION REPORT
    # ========================================================

    report = classification_report(

        y_test,

        predictions,

        output_dict=True,

        zero_division=0,

    )

    with open(

        ARTIFACT_DIR / "classification_report.json",

        "w",

    ) as f:

        json.dump(
            report,
            f,
            indent=4,
        )

    report_text = classification_report(

        y_test,

        predictions,

        zero_division=0,

    )

    with open(

        ARTIFACT_DIR / "classification_report.txt",

        "w",

    ) as f:

        f.write(report_text)

    # ========================================================
    # DISPLAY METRICS
    # ========================================================

    print("\n========== EVALUATION METRICS ==========")

    for name, value in metrics.items():

        print(
            f"{name}: {value:.4f}"
        )

    print("\n========== CLASSIFICATION REPORT ==========")

    print(report_text)

    print("\n========== CONFUSION MATRIX ==========")

    print(cm)

    return metrics


# ============================================================
# 8. MODEL TRAINING
# ============================================================

def main():

    start_time = time.time()

    # Reset artifacts

    if ARTIFACT_DIR.exists():

        shutil.rmtree(
            ARTIFACT_DIR
        )

    ARTIFACT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\n======================================")

    print("       SLEEPY MODEL TRAINING")

    print("======================================")

    print(
        f"MLflow URI: {MLFLOW_TRACKING_URI}"
    )

    print(
        f"Experiment: {EXPERIMENT_NAME}"
    )

    # MLflow experiment

    mlflow.set_experiment(
        EXPERIMENT_NAME
    )

    client = MlflowClient()

    # ========================================================
    # LOAD DATA
    # ========================================================

    df = load_training_data()

    print(
        f"\nDataset loaded: {df.shape[0]} rows, "
        f"{df.shape[1]} columns"
    )

    # ========================================================
    # PREPROCESSING
    # ========================================================

    (
        X_train,
        X_test,
        y_train,
        y_test,
        preprocessor,
    ) = prepare_data(df)

    # ========================================================
    # MODEL
    # ========================================================

    model = Pipeline(

        steps=[

            (
                "preprocessing",
                preprocessor,
            ),

            (
                "classifier",

                RandomForestClassifier(

                    n_estimators=N_ESTIMATORS,

                    min_samples_split=MIN_SAMPLES_SPLIT,

                    min_samples_leaf=MIN_SAMPLES_LEAF,

                    random_state=RANDOM_STATE,

                    n_jobs=-1,

                    class_weight="balanced",

                ),

            ),

        ]

    )

    # ========================================================
    # MLFLOW RUN
    # ========================================================

    with mlflow.start_run() as run:

        # ----------------------------------------------------
        # PARAMETERS
        # ----------------------------------------------------

        mlflow.log_params({

            "model_type": "RandomForestClassifier",

            "n_estimators": N_ESTIMATORS,

            "min_samples_split": MIN_SAMPLES_SPLIT,

            "min_samples_leaf": MIN_SAMPLES_LEAF,

            "random_state": RANDOM_STATE,

            "test_size": TEST_SIZE,

            "dataset_rows": len(df),

            "training_rows": len(X_train),

            "testing_rows": len(X_test),

            "number_of_features": len(X_train.columns),

            "number_of_classes": y_train.nunique(),

        })

        # ----------------------------------------------------
        # TRAINING
        # ----------------------------------------------------

        print("\nTraining Random Forest...")

        training_start = time.time()

        model.fit(
            X_train,
            y_train,
        )

        training_duration = (
            time.time() - training_start
        )

        mlflow.log_metric(
            "training_duration_seconds",
            training_duration,
        )

        print(
            f"\nTraining completed in "
            f"{training_duration:.2f} seconds."
        )

        # ----------------------------------------------------
        # FEATURE IMPORTANCE
        # ----------------------------------------------------

        feature_importance = analyze_features(

            model,

            X_test,

            y_test,

        )

        # Feature importance metrics

        mlflow.log_metrics({

            "number_of_features": float(
                len(X_train.columns)
            ),

            "number_of_useful_features": float(
                (
                    feature_importance["status"] == "Useful"
                ).sum()
            ),

            "number_of_low_importance_features": float(
                (
                    feature_importance["status"]
                    == "Low importance"
                ).sum()
            ),

            "number_of_potentially_useless_features": float(
                (
                    feature_importance["status"]
                    == "Potentially useless"
                ).sum()
            ),

        })

        # ----------------------------------------------------
        # EVALUATION
        # ----------------------------------------------------

        metrics = evaluate_model(

            model,

            X_test,

            y_test,

        )

        # Log evaluation metrics

        mlflow.log_metrics({

            key: float(value)

            for key, value in metrics.items()

        })

        # ----------------------------------------------------
        # LOG ARTIFACTS ONCE
        # ----------------------------------------------------

        print("\nUploading evaluation artifacts to MLflow...")

        mlflow.log_artifacts(

            str(ARTIFACT_DIR),

            artifact_path="evaluation",

        )

        print(
            "Evaluation artifacts uploaded successfully."
        )

        # ----------------------------------------------------
        # MODEL SIGNATURE
        # ----------------------------------------------------

        signature = infer_signature(

            X_train,

            model.predict(X_train),

        )

        input_example = X_train.head(5)

        # ----------------------------------------------------
        # REGISTER MODEL
        # ----------------------------------------------------

        print("\nRegistering model in MLflow...")

        model_info = mlflow.sklearn.log_model(

            sk_model=model,

            name="model",

            registered_model_name=REGISTERED_MODEL_NAME,

            signature=signature,

            input_example=input_example,

            skops_trusted_types=[

                "numpy.dtype",

                "sklearn.compose._column_transformer._RemainderColsList",

                "sklearn.tree._tree.Tree",

            ],

        )

        # ----------------------------------------------------
        # RETRIEVE MODEL VERSION
        # ----------------------------------------------------

        version = model_info.registered_model_version

        if version is None:

            versions = client.search_model_versions(

                f"name='{REGISTERED_MODEL_NAME}'"

            )

            run_versions = [

                v for v in versions

                if v.run_id == run.info.run_id

            ]

            if not run_versions:

                raise RuntimeError(
                    "Model registered but version not found."
                )

            version = max(

                run_versions,

                key=lambda v: int(v.version),

            ).version

        version = str(version)

        # ----------------------------------------------------
        # SET MODEL ALIAS
        # ----------------------------------------------------

        print(
            f"\nSetting model alias: {MODEL_ALIAS}"
        )

        client.set_registered_model_alias(

            name=REGISTERED_MODEL_NAME,

            alias=MODEL_ALIAS,

            version=version,

        )

        # ----------------------------------------------------
        # FINAL OUTPUT
        # ----------------------------------------------------

        print("\n======================================")

        print("       TRAINING COMPLETED")

        print("======================================")

        print(
            f"Run ID: {run.info.run_id}"
        )

        print(
            f"Registered model: {REGISTERED_MODEL_NAME}"
        )

        print(
            f"Model version: {version}"
        )

        print(
            f"Alias: {MODEL_ALIAS}"
        )

        print(
            f"Experiment: {EXPERIMENT_NAME}"
        )

        print("\nEvaluation artifacts saved in MLflow.")

    # ========================================================
    # EXECUTION TIME
    # ========================================================

    total_duration = time.time() - start_time

    print(
        f"\nTotal execution time: "
        f"{total_duration:.2f} seconds"
    )


# ============================================================
# 9. ENTRY POINT
# ============================================================

if __name__ == "__main__":

    try:

        main()

    except Exception as error:

        print("\n======================================")

        print("       TRAINING FAILED")

        print("======================================")

        print(
            f"Error: {type(error).__name__}: {error}"
        )

        raise
