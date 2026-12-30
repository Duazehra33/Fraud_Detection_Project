# ============================================================
# FRAUDGUARD — PAYSIM MOBILE-MONEY FRAUD DETECTION
# ============================================================

from pathlib import Path
from datetime import datetime
from html import escape
import importlib
import warnings

import joblib
import numpy as np
import pandas as pd
try:
    st = importlib.import_module("streamlit")
except ModuleNotFoundError as exc:
    if exc.name != "streamlit":
        raise
    raise RuntimeError(
        "Streamlit is required to run this app. Install it with: pip install streamlit"
    ) from exc
import plotly.express as px
import plotly.graph_objects as go
plt = importlib.import_module("matplotlib.pyplot")

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
IMAGE_DIR = ROOT / "images"

ARTIFACT_PATH = MODEL_DIR / "paysim_fraudguard_artifacts.joblib"
MODEL_VERSION = "paysim-fraudguard-2.1"

DATA_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

st.set_page_config(
    page_title="FraudGuard | PaySim Fraud Detection",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

PAYSIM_COLUMNS = [
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud",
    "isFlaggedFraud",
]

TARGET = "isFraud"

CATEGORICAL_FEATURES = [
    "type",
    "destination_prefix",
]

NUMERIC_FEATURES = [
    "step",
    "amount",
    "amount_log",
    "hour_of_day",
    "day_of_simulation",
    "destination_is_merchant",
]

FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES

TRANSACTION_TYPES = [
    "PAYMENT",
    "TRANSFER",
    "CASH_OUT",
    "CASH_IN",
    "DEBIT",
]


# ============================================================
# 2. THEME CONFIGURATION
# ============================================================

THEMES = {
    "Light": {
        "background": "#F4F7FB",
        "surface": "#FFFFFF",
        "surface2": "#EAF0F8",
        "text": "#17243D",
        "muted": "#68778F",
        "line": "#DCE5F0",
        "primary": "#3267E8",
        "secondary": "#16A6B8",
        "sidebar": "#12213D",
        "sidebar2": "#1D3765",
        "hero1": "#101B35",
        "hero2": "#245B91",
        "plot": "plotly_white",
    },
    "Dark": {
        "background": "#101827",
        "surface": "#182438",
        "surface2": "#22324A",
        "text": "#EDF3FC",
        "muted": "#A7B5CA",
        "line": "#30415B",
        "primary": "#79A5FF",
        "secondary": "#42D6D0",
        "sidebar": "#0B1220",
        "sidebar2": "#182438",
        "hero1": "#111D33",
        "hero2": "#263F69",
        "plot": "plotly_dark",
    },
    "Ocean Blue": {
        "background": "#EDF6FA",
        "surface": "#FFFFFF",
        "surface2": "#DCEEF5",
        "text": "#123047",
        "muted": "#557386",
        "line": "#CDE0E9",
        "primary": "#087EBA",
        "secondary": "#20B7B0",
        "sidebar": "#07334D",
        "sidebar2": "#0B5270",
        "hero1": "#06324B",
        "hero2": "#087EBA",
        "plot": "plotly_white",
    },
    "Emerald": {
        "background": "#F0F7F3",
        "surface": "#FFFFFF",
        "surface2": "#E0EFE6",
        "text": "#17382B",
        "muted": "#648071",
        "line": "#D3E5D9",
        "primary": "#16865D",
        "secondary": "#59B88B",
        "sidebar": "#103C2C",
        "sidebar2": "#1C6047",
        "hero1": "#103C2C",
        "hero2": "#23845E",
        "plot": "plotly_white",
    },
    "Purple": {
        "background": "#F6F3FB",
        "surface": "#FFFFFF",
        "surface2": "#EBE4F6",
        "text": "#2E2145",
        "muted": "#786A8C",
        "line": "#E0D7EE",
        "primary": "#7950C7",
        "secondary": "#B06CCB",
        "sidebar": "#2B1D45",
        "sidebar2": "#49316D",
        "hero1": "#2B1D45",
        "hero2": "#7950C7",
        "plot": "plotly_white",
    },
}


# ============================================================
# 3. SESSION STATE
# ============================================================

DEFAULT_STATE = {
    "history": [],
    "last_result": None,
    "last_input": None,
    "xai_result": None,
}

for key, value in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ============================================================
# 4. SIDEBAR AND APPLICATION STYLING
# ============================================================

with st.sidebar:
    st.title("FraudGuard")
    st.caption("PaySim Fraud Detection Control Center")
    st.divider()

    theme_name = st.selectbox(
        "Application color theme",
        list(THEMES.keys()),
    )

theme = THEMES[theme_name]

st.markdown(
    f"""
    <style>
    @import url(
        'https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap'
    );

    :root {{
        --bg: {theme['background']};
        --surface: {theme['surface']};
        --surface2: {theme['surface2']};
        --ink: {theme['text']};
        --muted: {theme['muted']};
        --line: {theme['line']};
        --primary: {theme['primary']};
        --secondary: {theme['secondary']};
    }}

    html, body, [class*="css"] {{
        font-family: 'DM Sans', sans-serif;
    }}

    .stApp {{
        background: var(--bg);
        color: var(--ink);
    }}

    .block-container {{
        max-width: 1500px;
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
    }}

    h1, h2, h3, h4 {{
        font-family: 'Manrope', sans-serif;
        color: var(--ink);
        letter-spacing: -.025em;
    }}

    [data-testid="stSidebar"] {{
        background: linear-gradient(
            180deg,
            {theme['sidebar']},
            {theme['sidebar2']}
        );
    }}

    [data-testid="stSidebar"] * {{
        color: #F4F7FF;
    }}

    .hero {{
        background: linear-gradient(
            120deg,
            {theme['hero1']},
            {theme['hero2']}
        );
        border-radius: 22px;
        padding: 34px 38px;
        color: white;
        min-height: 220px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        box-shadow: 0 16px 40px rgba(18,38,75,.13);
    }}

    .hero-kicker {{
        color: #B9D7FF;
        text-transform: uppercase;
        font-size: 11px;
        letter-spacing: 2px;
        font-weight: 800;
        margin-bottom: 12px;
    }}

    .hero-title {{
        color: white !important;
        font-family: 'Manrope', sans-serif;
        font-size: clamp(34px,4vw,49px);
        line-height: 1.08;
        margin: 0 0 12px;
        font-weight: 800;
    }}

    .hero-description {{
        color: #E0ECFC;
        font-size: 14px;
        line-height: 1.7;
        margin: 0;
        max-width: 760px;
    }}

    .section-heading {{
        margin: 24px 0 15px;
    }}

    .section-heading h2 {{
        font-size: 22px;
        font-weight: 800;
        margin: 0 0 5px;
    }}

    .section-heading p {{
        color: var(--muted);
        font-size: 13px;
        margin: 0;
        line-height: 1.6;
    }}

    .metric-card, .result-card {{
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 16px;
        padding: 19px;
        min-height: 120px;
        height: 100%;
        box-shadow: 0 5px 18px rgba(20,40,80,.035);
    }}

    .metric-label, .result-label {{
        color: var(--muted);
        font-size: 11px;
        font-weight: 800;
        letter-spacing: .7px;
        text-transform: uppercase;
        margin-bottom: 10px;
    }}

    .metric-value, .result-value {{
        color: var(--ink);
        font-family: 'Manrope', sans-serif;
        font-size: 27px;
        font-weight: 800;
        line-height: 1.2;
        margin-bottom: 7px;
        overflow-wrap: anywhere;
    }}

    .metric-note, .result-note {{
        color: var(--muted);
        font-size: 11px;
        line-height: 1.5;
    }}

    .result-card.fraud {{
        border-left: 5px solid #DF526B;
    }}

    .result-card.safe {{
        border-left: 5px solid #18A77B;
    }}

    .info-panel {{
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 14px;
        padding: 16px 18px;
        margin: 8px 0;
    }}

    .footer {{
        margin-top: 35px;
        padding: 22px;
        text-align: center;
        border-top: 1px solid var(--line);
        color: var(--muted);
        font-size: 12px;
        line-height: 1.8;
    }}

    .stButton > button,
    .stDownloadButton > button,
    .stFormSubmitButton > button {{
        border-radius: 10px;
        font-weight: 700;
        min-height: 42px;
    }}

    .stButton > button[kind="primary"],
    .stFormSubmitButton > button[kind="primary"] {{
        background: linear-gradient(
            100deg,
            var(--primary),
            var(--secondary)
        );
        border: 0;
        color: white;
    }}

    div[data-testid="stExpander"],
    div[data-testid="stDataFrame"] {{
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 12px;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 5. REUSABLE UI FUNCTIONS
# ============================================================

def section_title(title, description=""):
    st.markdown(
        f"""
        <div class="section-heading">
            <h2>{escape(str(title))}</h2>
            <p>{escape(str(description))}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def metric_card(label, value, note):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{escape(str(label))}</div>
            <div class="metric-value">{escape(str(value))}</div>
            <div class="metric-note">{escape(str(note))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def result_card(label, value, note, fraud=False):
    card_class = "fraud" if fraud else "safe"

    st.markdown(
        f"""
        <div class="result-card {card_class}">
            <div class="result-label">{escape(str(label))}</div>
            <div class="result-value">{escape(str(value))}</div>
            <div class="result-note">{escape(str(note))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def get_risk_level(probability):
    if probability < 0.20:
        return "Low"
    if probability < 0.50:
        return "Moderate"
    if probability < 0.75:
        return "High"
    return "Critical"


def find_dataset():
    candidates = [
        DATA_DIR / "PS_20174392719_1491204439457_log.csv",
        DATA_DIR / "transactions.csv",
        DATA_DIR / "paysim.csv",
        ROOT / "PS_20174392719_1491204439457_log.csv",
        ROOT / "transactions.csv",
        ROOT / "paysim.csv",
    ]

    for path in candidates:
        if path.is_file():
            return path

    return None


# ============================================================
# 6. PAYSIM FEATURE ENGINEERING
# ============================================================

def build_features(raw_df):
    """
    Generate PaySim-specific features.

    Excluded:
    - nameOrig and nameDest raw identifiers
    - oldbalanceOrg and newbalanceOrig
    - oldbalanceDest and newbalanceDest
    - isFraud target
    - isFlaggedFraud
    """

    frame = pd.DataFrame(index=raw_df.index)

    step = pd.to_numeric(
        raw_df["step"],
        errors="coerce"
    ).fillna(0).clip(lower=0)

    amount = pd.to_numeric(
        raw_df["amount"],
        errors="coerce"
    ).fillna(0).clip(lower=0)

    frame["step"] = step.astype(float)
    frame["amount"] = amount.astype(float)

    frame["amount_log"] = np.log1p(amount)

    frame["hour_of_day"] = (
        (step.astype(int) - 1) % 24
    ).astype(float)

    frame["day_of_simulation"] = (
        ((step.astype(int) - 1) // 24) + 1
    ).astype(float)

    frame["type"] = (
        raw_df["type"]
        .fillna("UNKNOWN")
        .astype(str)
        .str.upper()
    )

    destination = (
        raw_df["nameDest"]
        .fillna("UNKNOWN")
        .astype(str)
        .str[:1]
        .str.upper()
    )

    frame["destination_prefix"] = destination.replace(
        "",
        "UNKNOWN"
    )

    frame["destination_is_merchant"] = (
        destination == "M"
    ).astype(float)

    return frame[FEATURE_COLUMNS]


# ============================================================
# 7. DATASET INSPECTION AND CLASS-BALANCED SAMPLING
# ============================================================

def inspect_dataset(path):
    total_rows = 0
    fraud_rows = 0

    for chunk in pd.read_csv(
        path,
        usecols=[TARGET],
        chunksize=500_000
    ):
        labels = pd.to_numeric(
            chunk[TARGET],
            errors="coerce"
        )

        if labels.isna().any() or not labels.isin([0, 1]).all():
            raise ValueError(
                "The isFraud column must contain only numeric 0/1 labels "
                "with no missing values."
            )

        total_rows += len(chunk)
        fraud_rows += int((labels == 1).sum())

    return total_rows, fraud_rows


def sample_dataset(path, total_rows, fraud_rows, requested_rows):
    """
    Reproducible class-balanced reservoir sampling.

    Maintains an exact requested sample count whenever enough
    examples of each class exist.
    """

    target_rows = min(int(requested_rows), int(total_rows))

    if total_rows <= 0:
        raise ValueError("The PaySim dataset is empty.")

    genuine_total = total_rows - fraud_rows

    target_fraud = round(
        target_rows * fraud_rows / total_rows
    )

    if fraud_rows > 0:
        target_fraud = max(1, target_fraud)

    target_fraud = min(target_fraud, fraud_rows)

    target_genuine = min(
        target_rows - target_fraud,
        genuine_total
    )

    rng = np.random.default_rng(42)

    fraud_reservoir = pd.DataFrame()
    genuine_reservoir = pd.DataFrame()

    fraud_keys = np.array([])
    genuine_keys = np.array([])

    for chunk in pd.read_csv(
        path,
        usecols=PAYSIM_COLUMNS,
        chunksize=250_000
    ):
        labels = pd.to_numeric(
            chunk[TARGET],
            errors="coerce"
        )

        if labels.isna().any() or not labels.isin([0, 1]).all():
            raise ValueError(
                "The isFraud column must contain only numeric 0/1 labels "
                "with no missing values."
            )

        labels = labels.astype(int)
        fraud_part = chunk.loc[labels == 1].copy()
        genuine_part = chunk.loc[labels == 0].copy()

        if target_fraud and not fraud_part.empty:
            new_keys = rng.random(len(fraud_part))

            fraud_reservoir = pd.concat(
                [fraud_reservoir, fraud_part],
                ignore_index=True
            )

            fraud_keys = np.concatenate(
                [fraud_keys, new_keys]
            )

            if len(fraud_reservoir) > target_fraud:
                keep = np.argpartition(
                    fraud_keys,
                    target_fraud - 1
                )[:target_fraud]

                fraud_reservoir = (
                    fraud_reservoir.iloc[keep]
                    .reset_index(drop=True)
                )

                fraud_keys = fraud_keys[keep]

        if target_genuine and not genuine_part.empty:
            new_keys = rng.random(len(genuine_part))

            genuine_reservoir = pd.concat(
                [genuine_reservoir, genuine_part],
                ignore_index=True
            )

            genuine_keys = np.concatenate(
                [genuine_keys, new_keys]
            )

            if len(genuine_reservoir) > target_genuine:
                keep = np.argpartition(
                    genuine_keys,
                    target_genuine - 1
                )[:target_genuine]

                genuine_reservoir = (
                    genuine_reservoir.iloc[keep]
                    .reset_index(drop=True)
                )

                genuine_keys = genuine_keys[keep]

    sample = pd.concat(
        [fraud_reservoir, genuine_reservoir],
        ignore_index=True
    )

    if sample.empty:
        raise ValueError("No rows could be sampled from the PaySim dataset.")

    sample[TARGET] = pd.to_numeric(
        sample[TARGET],
        errors="coerce"
    ).fillna(0).astype(int)

    return sample.sample(
        frac=1,
        random_state=42
    ).reset_index(drop=True)


# ============================================================
# 8. PREPROCESSING
# ============================================================

def make_preprocessor():
    try:
        encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        )
    except TypeError:
        encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse=False
        )

    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                encoder,
                CATEGORICAL_FEATURES
            ),
            (
                "numeric",
                "passthrough",
                NUMERIC_FEATURES
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


# ============================================================
# 9. MODEL TRAINING AND EVALUATION
# ============================================================

def calculate_metrics(y_true, probabilities):
    predictions = (
        probabilities >= 0.50
    ).astype(int)

    return {
        "accuracy": float(
            accuracy_score(y_true, predictions)
        ),
        "precision": float(
            precision_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),
        "f1": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),
        "roc_auc": float(
            roc_auc_score(y_true, probabilities)
        ) if y_true.nunique() > 1 else 0.0,
        "pr_auc": float(
            average_precision_score(
                y_true,
                probabilities
            )
        ),
        "confusion_matrix": confusion_matrix(
            y_true,
            predictions,
            labels=[0, 1]
        ).tolist(),
        "test_fraud_count": int(
            (y_true == 1).sum()
        ),
        "test_rows": int(len(y_true)),
    }


def train_artifacts(dataset_path, sample_size):
    total_rows, total_fraud = inspect_dataset(
        dataset_path
    )

    if total_rows < 100 or total_fraud < 5:
        raise ValueError(
            "The PaySim dataset is too small or contains "
            "too few fraud examples."
        )

    sample = sample_dataset(
        dataset_path,
        total_rows,
        total_fraud,
        sample_size
    )

    y = sample[TARGET].astype(int)
    X = build_features(sample)

    class_counts = y.value_counts()
    if y.nunique() < 2 or int(class_counts.min()) < 2:
        raise ValueError(
            "The selected training sample must contain at least two "
            "genuine and two fraudulent transactions. Increase the sample size "
            "or check the isFraud labels."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y
    )

    preprocessor = make_preprocessor()

    X_train_t = preprocessor.fit_transform(
        X_train
    )

    X_test_t = preprocessor.transform(
        X_test
    )

    feature_names = list(
        preprocessor.get_feature_names_out()
    )

    # Main prediction model
    fraud_model = RandomForestClassifier(
        n_estimators=120,
        max_depth=16,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=42
    )

    fraud_model.fit(
        X_train_t,
        y_train
    )

    # Intrinsically interpretable companion model
    intrinsic_model = DecisionTreeClassifier(
        max_depth=4,
        min_samples_leaf=max(
            20,
            int(len(X_train) * 0.0005)
        ),
        class_weight="balanced",
        random_state=42
    )

    intrinsic_model.fit(
        X_train_t,
        y_train
    )

    # Random Forest evaluation
    rf_probabilities = fraud_model.predict_proba(
        X_test_t
    )[:, 1]

    rf_metrics = calculate_metrics(
        y_test,
        rf_probabilities
    )

    # Intrinsic Decision Tree evaluation
    tree_probabilities = intrinsic_model.predict_proba(
        X_test_t
    )[:, 1]

    tree_metrics = calculate_metrics(
        y_test,
        tree_probabilities
    )

    background = X_train.sample(
        n=min(100, len(X_train)),
        random_state=42
    ).reset_index(drop=True)

    preview = sample.sample(
        n=min(15_000, len(sample)),
        random_state=45
    ).reset_index(drop=True)

    artifact = {
        "preprocessor": preprocessor,
        "model": fraud_model,
        "intrinsic_model": intrinsic_model,
        "feature_names": feature_names,
        "metrics": rf_metrics,
        "tree_metrics": tree_metrics,
        "background": background,
        "preview": preview,
        "metadata": {
            "model_version": MODEL_VERSION,
            "dataset_path": str(dataset_path),
            "dataset_mtime": Path(dataset_path).stat().st_mtime,
            "sample_size": int(len(sample)),
            "requested_sample_size": int(sample_size),
            "total_rows": int(total_rows),
            "total_fraud": int(total_fraud),
            "trained_at": datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            ),
        }
    }

    joblib.dump(
        artifact,
        ARTIFACT_PATH,
        compress=3
    )

    return artifact


@st.cache_resource(show_spinner=False)
def load_or_train_artifact(
    dataset_path,
    dataset_mtime,
    sample_size
):
    if ARTIFACT_PATH.is_file():
        try:
            saved = joblib.load(ARTIFACT_PATH)
            metadata = saved.get("metadata", {})

            valid_artifact = (
                metadata.get("model_version") == MODEL_VERSION
                and metadata.get("dataset_path") == str(dataset_path)
                and metadata.get("dataset_mtime") == dataset_mtime
                and metadata.get("requested_sample_size")
                == int(sample_size)
                and "tree_metrics" in saved
                and "intrinsic_model" in saved
                and "preprocessor" in saved
                and "model" in saved
                and "feature_names" in saved
                and "background" in saved
                and "preview" in saved
            )

            if valid_artifact:
                return saved

        except Exception:
            pass

    return train_artifacts(
        dataset_path,
        sample_size
    )


# ============================================================
# 10. PREDICTION UTILITIES
# ============================================================

def create_input_row(
    step,
    transaction_type,
    amount,
    destination_prefix
):
    raw = pd.DataFrame([{
        "step": float(step),
        "type": transaction_type,
        "amount": float(amount),
        "nameOrig": "C_NEW_ACCOUNT",
        "nameDest": f"{destination_prefix}_RECIPIENT",
    }])

    return build_features(raw)


def predict_one(artifact, features, threshold):
    transformed = artifact["preprocessor"].transform(
        features
    )

    probability = float(
        artifact["model"].predict_proba(
            transformed
        )[0, 1]
    )

    fraud = probability >= threshold

    return {
        "timestamp": datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        ),
        "transaction_type": str(
            features.iloc[0]["type"]
        ),
        "step": int(
            features.iloc[0]["step"]
        ),
        "amount": float(
            features.iloc[0]["amount"]
        ),
        "probability": probability,
        "decision": (
            "Potential Fraud"
            if fraud
            else "Likely Genuine"
        ),
        "risk": get_risk_level(probability),
        "threshold": float(threshold),
    }


def dense_array(values):
    if hasattr(values, "toarray"):
        return values.toarray()

    return np.asarray(values)


# ============================================================
# 11. SHAP EXPLANATION
# ============================================================

def shap_local_explanation(artifact, query_features):
    import shap

    background = dense_array(
        artifact["preprocessor"].transform(
            artifact["background"]
        )
    )

    query = dense_array(
        artifact["preprocessor"].transform(
            query_features
        )
    )

    explainer = shap.TreeExplainer(
        artifact["model"],
        data=background,
        model_output="probability",
        feature_perturbation="interventional"
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        explanation = explainer(
            query,
            check_additivity=False
        )

    values = np.asarray(
        explanation.values
    )

    # Handle SHAP output from different package versions.
    if values.ndim == 3:
        if values.shape[-1] > 1:
            values = values[0, :, 1]
        else:
            values = values[0, :, 0]

    elif values.ndim == 2:
        values = values[0]

    values = values.reshape(-1)

    feature_names = artifact["feature_names"]

    if len(values) != len(feature_names):
        raise ValueError(
            "SHAP returned a different number of values "
            "than the transformed feature count."
        )

    base_value = np.asarray(
        explanation.base_values
    ).reshape(-1)

    base_value = float(base_value[-1])

    result = pd.DataFrame({
        "Feature": feature_names,
        "SHAP value": values,
        "Absolute impact": np.abs(values)
    })

    result = result.sort_values(
        "Absolute impact",
        ascending=False
    )

    return result, base_value


# ============================================================
# 12. LIME EXPLANATION
# ============================================================

def lime_local_explanation(artifact, query_features):
    from lime.lime_tabular import LimeTabularExplainer

    background = dense_array(
        artifact["preprocessor"].transform(
            artifact["background"]
        )
    )

    query = dense_array(
        artifact["preprocessor"].transform(
            query_features
        )
    )[0]

    explainer = LimeTabularExplainer(
        training_data=background,
        feature_names=artifact["feature_names"],
        class_names=["Genuine", "Fraud"],
        mode="classification",
        discretize_continuous=True,
        random_state=42
    )

    explanation = explainer.explain_instance(
        query,
        artifact["model"].predict_proba,
        labels=(1,),
        num_features=min(
            14,
            len(artifact["feature_names"])
        ),
        num_samples=2000
    )

    result = pd.DataFrame(
        explanation.as_list(label=1),
        columns=[
            "Feature condition",
            "LIME weight"
        ]
    )

    result["Absolute impact"] = (
        result["LIME weight"].abs()
    )

    return result.sort_values(
        "Absolute impact",
        ascending=False
    )


# ============================================================
# 13. INTRINSIC XAI — DECISION PATH
# ============================================================

def intrinsic_decision_path(artifact, query_features):
    transformed = dense_array(
        artifact["preprocessor"].transform(
            query_features
        )
    )

    model = artifact["intrinsic_model"]
    tree = model.tree_

    node_indicator = model.decision_path(
        transformed
    )

    leaf_id = model.apply(
        transformed
    )[0]

    node_ids = node_indicator.indices[
        node_indicator.indptr[0]:
        node_indicator.indptr[1]
    ]

    feature_names = artifact["feature_names"]

    rules = []

    for node_id in node_ids:
        if node_id == leaf_id:
            continue

        feature_index = tree.feature[node_id]

        if feature_index < 0:
            continue

        feature_name = feature_names[
            feature_index
        ]

        threshold = tree.threshold[node_id]

        value = transformed[
            0,
            feature_index
        ]

        operator = (
            "<="
            if value <= threshold
            else ">"
        )

        rules.append({
            "Feature": feature_name,
            "Transaction value": float(value),
            "Condition": (
                f"{value:.4g} {operator} {threshold:.4g}"
            ),
            "Threshold": float(threshold)
        })

    tree_probability = float(
        model.predict_proba(
            transformed
        )[0, 1]
    )

    return rules, tree_probability


# ============================================================
# 14. INTRINSIC XAI — TREE VISUALIZATION
# ============================================================

def show_intrinsic_tree(artifact):
    model = artifact["intrinsic_model"]
    feature_names = artifact["feature_names"]

    fig, ax = plt.subplots(
        figsize=(24, 12)
    )

    plot_tree(
        model,
        feature_names=feature_names,
        class_names=["Genuine", "Fraud"],
        filled=True,
        rounded=True,
        proportion=True,
        precision=3,
        fontsize=8,
        ax=ax
    )

    ax.set_title(
        "PaySim Intrinsic Decision Tree",
        fontsize=18,
        fontweight="bold"
    )

    fig.tight_layout()

    st.pyplot(
        fig,
        width="stretch"
    )

    plt.close(fig)


def intrinsic_feature_importance(artifact):
    model = artifact["intrinsic_model"]

    importance = pd.DataFrame({
        "Feature": artifact["feature_names"],
        "Importance": model.feature_importances_
    })

    importance = importance.sort_values(
        "Importance",
        ascending=False
    )

    return importance


# ============================================================
# 15. DATASET DISCOVERY
# ============================================================

dataset_path = find_dataset()

if dataset_path is None:
    st.caption("AI-POWERED TRANSACTION SECURITY")
    st.title("FraudGuard")
    st.write(
        "PaySim mobile-money fraud detection with machine learning "
        "and explainable AI."
    )

    section_title(
        "PaySim dataset not found",
        "Add the downloaded PaySim CSV to your project's data folder."
    )

    st.error(
        "The application could not find a PaySim CSV file."
    )

    st.markdown(
        "Download the dataset from "
        "[PaySim on Kaggle](https://www.kaggle.com/datasets/ealaxi/paysim1) "
        "and place the extracted CSV inside the data folder."
    )

    st.code(
        "FraudGuard/\n"
        "├── app.py\n"
        "├── data/\n"
        "│   └── PS_20174392719_1491204439457_log.csv\n"
        "├── models/\n"
        "└── images/",
        language="text"
    )

    st.stop()


# ============================================================
# 16. VALIDATE PAYSIM DATASET
# ============================================================

try:
    header = pd.read_csv(
        dataset_path,
        nrows=0
    )

    missing_columns = [
        column
        for column in PAYSIM_COLUMNS
        if column not in header.columns
    ]

except Exception as exc:
    st.error(
        f"Could not inspect the PaySim CSV: {exc}"
    )
    st.info(
        "Make sure the file is a readable comma-separated PaySim CSV "
        "and is not still open or being edited by another program."
    )
    st.stop()


if missing_columns:
    st.error(
        "This CSV does not match the expected PaySim schema. "
        "Missing columns: "
        + ", ".join(missing_columns)
    )
    st.stop()


# ============================================================
# 17. DETECTION SETTINGS AND MODEL TRAINING
# ============================================================

with st.sidebar:
    st.divider()

    st.subheader("Detection Settings")

    threshold = st.slider(
        "Fraud decision threshold",
        0.05,
        0.95,
        0.50,
        0.05,
        help=(
            "Lower values flag more transactions for review "
            "and may increase false positives."
        )
    )

    st.caption(
        f"Current threshold: {threshold:.0%}"
    )

    st.divider()

    st.subheader("Model Training")

    sample_size = st.selectbox(
        "Training sample size",
        [100_000, 200_000, 300_000, 500_000],
        index=1,
        format_func=lambda value: f"{value:,} rows"
    )

    st.caption(
        f"Dataset: {dataset_path.name}"
    )

    if st.button(
        "Retrain model",
        width="stretch"
    ):
        if ARTIFACT_PATH.exists():
            ARTIFACT_PATH.unlink()

        load_or_train_artifact.clear()
        st.rerun()

    if st.button(
        "Clear prediction history",
        width="stretch"
    ):
        st.session_state.history = []
        st.session_state.last_result = None
        st.session_state.last_input = None
        st.session_state.xai_result = None
        st.rerun()


try:
    dataset_mtime = dataset_path.stat().st_mtime

    with st.spinner(
        "Preparing PaySim data and loading or training models..."
    ):
        artifact = load_or_train_artifact(
            str(dataset_path),
            dataset_mtime,
            sample_size
        )

except Exception as exc:
    st.error(
        f"FraudGuard could not prepare the model: {exc}"
    )

    st.info(
        "Check the PaySim CSV, installed packages, "
        "and available system memory."
    )

    st.stop()


metadata = artifact["metadata"]
metrics = artifact["metrics"]
tree_metrics = artifact["tree_metrics"]
preview = artifact["preview"].copy()


# ============================================================
# 18. MAIN HEADER AND NAVIGATION
# ============================================================

header_col, logo_col = st.columns(
    [3.5, 1],
    gap="large",
    vertical_alignment="center"
)

with header_col:
    st.markdown(
        """
        <div class="hero">
            <div class="hero-kicker">
                AI-Powered Security and Explainability
            </div>
            <h1 class="hero-title">FraudGuard</h1>
            <p class="hero-description">
                Intelligent mobile-money fraud detection powered by the
                PaySim dataset. Explore transaction patterns, estimate
                fraud risk, and understand model decisions using SHAP,
                LIME, and intrinsic decision-tree analysis.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with logo_col:
    logo_path = IMAGE_DIR / "1.png"

    with st.container(border=True):
        if logo_path.is_file():
            st.image(
                str(logo_path),
                width=180
            )
        else:
            st.markdown("### FraudGuard")
            st.caption("Explainable Mobile-Money Security")


st.caption(
    f"Dataset: {dataset_path.name} | "
    f"{metadata['total_rows']:,} transactions | "
    f"Model trained: {metadata['trained_at']} | "
    f"Training sample: {metadata['sample_size']:,} rows"
)


(
    dashboard_tab,
    analyze_tab,
    xai_tab,
    insights_tab,
    data_tab,
    history_tab,
    academy_tab
) = st.tabs([
    "Dashboard",
    "Transaction Analysis",
    "Explainable AI (XAI)",
    "Model Insights",
    "Data Explorer",
    "Prediction History",
    "Fraud Academy"
])


# ============================================================
# 19. DASHBOARD
# ============================================================

with dashboard_tab:
    section_title(
        "Security Overview",
        "A visual summary of the PaySim dataset and fraud detection model."
    )

    fraud_rate = (
        metadata["total_fraud"]
        / metadata["total_rows"]
        * 100
    )

    kpi_cols = st.columns(4)

    kpis = [
        (
            "Total Transactions",
            f"{metadata['total_rows']:,}",
            "Full PaySim dataset"
        ),
        (
            "Fraud Transactions",
            f"{metadata['total_fraud']:,}",
            "Ground-truth fraud labels"
        ),
        (
            "Fraud Rate",
            f"{fraud_rate:.3f}%",
            "Fraudulent share of all records"
        ),
        (
            "Training Sample",
            f"{metadata['sample_size']:,}",
            "Rows used to train models"
        )
    ]

    for col, item in zip(kpi_cols, kpis):
        with col:
            metric_card(*item)

    section_title(
        "Transaction Patterns",
        "Charts are calculated from the representative PaySim training sample."
    )

    left, right = st.columns(2)

    with left:
        type_counts = (
            preview["type"]
            .value_counts()
            .rename_axis("Transaction Type")
            .reset_index(name="Transactions")
        )

        fig = px.bar(
            type_counts,
            x="Transaction Type",
            y="Transactions",
            color="Transaction Type",
            template=theme["plot"]
        )

        fig.update_layout(
            height=360,
            showlegend=False
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

    with right:
        fraud_by_type = (
            preview.groupby("type", as_index=False)[TARGET]
            .mean()
        )

        fraud_by_type["Fraud Rate (%)"] = (
            fraud_by_type[TARGET] * 100
        )

        fig = px.bar(
            fraud_by_type,
            x="type",
            y="Fraud Rate (%)",
            color="Fraud Rate (%)",
            template=theme["plot"]
        )

        fig.update_layout(
            height=360,
            xaxis_title="Transaction Type",
            yaxis_title="Fraud Rate (%)",
            coloraxis_showscale=False
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

    left, right = st.columns(2)

    with left:
        amount_plot = preview.copy()

        amount_plot["Log Transaction Amount"] = np.log10(
            amount_plot["amount"].clip(lower=0) + 1
        )

        amount_plot["Transaction Class"] = (
            amount_plot[TARGET].map({
                0: "Genuine",
                1: "Fraud"
            })
        )

        fig = px.histogram(
            amount_plot,
            x="Log Transaction Amount",
            color="Transaction Class",
            barmode="overlay",
            opacity=0.72,
            nbins=45,
            template=theme["plot"],
            color_discrete_map={
                "Genuine": "#3267E8",
                "Fraud": "#DF526B"
            }
        )

        fig.update_layout(height=360)

        st.plotly_chart(
            fig,
            width="stretch"
        )

    with right:
        hourly = (
            preview.assign(
                Hour=(
                    (preview["step"].astype(int) - 1) % 24
                )
            )
            .groupby("Hour", as_index=False)[TARGET]
            .mean()
        )

        hourly["Fraud Rate (%)"] = (
            hourly[TARGET] * 100
        )

        fig = px.line(
            hourly,
            x="Hour",
            y="Fraud Rate (%)",
            markers=True,
            template=theme["plot"]
        )

        fig.update_layout(
            height=360,
            xaxis=dict(dtick=2)
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

    st.info(
        "PaySim is a synthetic mobile-money simulation dataset. "
        "The dashboard uses a representative sample for charts, "
        "while total transaction and fraud counts are scanned "
        "from the full CSV."
    )


# ============================================================
# 20. TRANSACTION ANALYSIS
# ============================================================

with analyze_tab:
    section_title(
        "Analyze a Transaction",
        "Enter a PaySim transaction profile to estimate its fraud probability."
    )

    st.markdown(
        """
        <div class="info-panel">
            <strong>How to use:</strong>
            Select the transaction type, simulation step, transaction amount,
            and destination account category. FraudGuard will generate the
            same engineered PaySim features used during model training.
        </div>
        """,
        unsafe_allow_html=True
    )

    with st.form("transaction_analysis_form"):
        c1, c2, c3 = st.columns(3)

        with c1:
            transaction_type = st.selectbox(
                "Transaction type",
                TRANSACTION_TYPES
            )

            step_value = st.slider(
                "Simulation step",
                1,
                744,
                250,
                help="One PaySim step represents one hour."
            )

        with c2:
            amount_value = st.number_input(
                "Transaction amount",
                min_value=0.0,
                value=5000.0,
                step=500.0,
                format="%.2f"
            )

            destination_type = st.selectbox(
                "Destination account category",
                ["Customer (C)", "Merchant (M)"]
            )

        with c3:
            st.metric(
                "Simulation day",
                int((step_value - 1) // 24) + 1
            )

            st.metric(
                "Hour of day",
                int((step_value - 1) % 24)
            )

        submitted = st.form_submit_button(
            "Analyze Transaction",
            type="primary",
            width="stretch"
        )

    if submitted:
        destination_prefix = (
            "C"
            if destination_type.startswith("Customer")
            else "M"
        )

        input_features = create_input_row(
            step_value,
            transaction_type,
            amount_value,
            destination_prefix
        )

        result = predict_one(
            artifact,
            input_features,
            threshold
        )

        st.session_state.last_result = result
        st.session_state.last_input = input_features
        st.session_state.xai_result = None

        st.session_state.history.insert(
            0,
            result
        )

    if st.session_state.last_result is not None:
        result = st.session_state.last_result

        section_title(
            "Transaction Risk Assessment",
            "The model score is an estimate, not a final determination of fraud."
        )

        fraud = (
            result["decision"] == "Potential Fraud"
        )

        c1, c2, c3 = st.columns(3)

        with c1:
            result_card(
                "Model Decision",
                result["decision"],
                "Flagged for review" if fraud
                else "Below the selected threshold",
                fraud
            )

        with c2:
            result_card(
                "Fraud Probability",
                f"{result['probability']:.2%}",
                "Estimated probability of the fraud class",
                fraud
            )

        with c3:
            result_card(
                "Risk Category",
                result["risk"],
                f"Decision threshold: {result['threshold']:.0%}",
                fraud
            )

        gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=result["probability"] * 100,
                number={
                    "suffix": "%",
                    "font": {"size": 34}
                },
                title={
                    "text": "Estimated Fraud Probability"
                },
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#3267E8"},
                    "steps": [
                        {"range": [0, 20], "color": "#D9F1E7"},
                        {"range": [20, 50], "color": "#FFF0CC"},
                        {"range": [50, 75], "color": "#FBDCCB"},
                        {"range": [75, 100], "color": "#F6D5DC"}
                    ],
                    "threshold": {
                        "line": {
                            "color": "#DF526B",
                            "width": 4
                        },
                        "thickness": 0.8,
                        "value": result["threshold"] * 100
                    }
                }
            )
        )

        gauge.update_layout(
            height=310,
            template=theme["plot"]
        )

        st.plotly_chart(
            gauge,
            width="stretch"
        )

        details = pd.DataFrame([{
            "Transaction Type": result["transaction_type"],
            "Amount": result["amount"],
            "Simulation Step": result["step"],
            "Simulation Day": int(
                (result["step"] - 1) // 24
            ) + 1,
            "Hour of Day": int(
                (result["step"] - 1) % 24
            ),
            "Decision": result["decision"],
            "Fraud Probability": f"{result['probability']:.2%}"
        }])

        st.dataframe(
            details,
            width="stretch",
            hide_index=True
        )

        st.success(
            "Transaction analyzed. Open Explainable AI to inspect "
            "the SHAP, LIME, and intrinsic decision-tree explanations."
        )


# ============================================================
# 21. EXPLAINABLE AI STUDIO
# ============================================================

with xai_tab:
    section_title(
        "Explainable AI Studio",
        "Understand why FraudGuard assigned a fraud score to a transaction."
    )

    if st.session_state.last_input is None:
        st.info(
            "Analyze a transaction first. Then return here to "
            "generate its local explanations."
        )

    else:
        result = st.session_state.last_result

        st.markdown(
            f"""
            <div class="info-panel">
                <strong>Current explanation target:</strong>
                {escape(result["transaction_type"])}
                | Amount: {result["amount"]:,.2f}
                | Fraud probability: {result["probability"]:.2%}
            </div>
            """,
            unsafe_allow_html=True
        )

        if st.button(
            "Generate SHAP and LIME explanations",
            type="primary",
            width="stretch"
        ):
            explanation_output = {}

            with st.spinner(
                "Generating SHAP, LIME, and intrinsic explanations..."
            ):
                try:
                    (
                        explanation_output["shap"],
                        explanation_output["shap_base"]
                    ) = shap_local_explanation(
                        artifact,
                        st.session_state.last_input
                    )

                except Exception as exc:
                    explanation_output["shap_error"] = str(exc)

                try:
                    explanation_output["lime"] = (
                        lime_local_explanation(
                            artifact,
                            st.session_state.last_input
                        )
                    )

                except Exception as exc:
                    explanation_output["lime_error"] = str(exc)

                try:
                    (
                        explanation_output["rules"],
                        explanation_output["tree_probability"]
                    ) = intrinsic_decision_path(
                        artifact,
                        st.session_state.last_input
                    )

                except Exception as exc:
                    explanation_output["tree_error"] = str(exc)

            st.session_state.xai_result = explanation_output

        explanation_output = st.session_state.xai_result

        if explanation_output:
            shap_df = explanation_output.get("shap")
            lime_df = explanation_output.get("lime")

            left, right = st.columns(2)

            # SHAP
            with left:
                section_title(
                    "SHAP Feature Contributions",
                    "Positive values push the model output toward fraud; negative values push it away."
                )

                if shap_df is not None:
                    plot_df = (
                        shap_df.head(14)
                        .sort_values("SHAP value")
                    )

                    fig = px.bar(
                        plot_df,
                        x="SHAP value",
                        y="Feature",
                        orientation="h",
                        color="SHAP value",
                        color_continuous_scale=[
                            "#258B68",
                            "#E8EDF4",
                            "#D94D65"
                        ],
                        template=theme["plot"]
                    )

                    fig.add_vline(
                        x=0,
                        line_dash="dash",
                        line_color=theme["muted"]
                    )

                    fig.update_layout(
                        height=470,
                        coloraxis_showscale=False
                    )

                    st.plotly_chart(
                        fig,
                        width="stretch"
                    )

                    st.metric(
                        "SHAP Base Value",
                        f"{explanation_output['shap_base']:.4f}"
                    )

                    st.download_button(
                        "Download SHAP values",
                        shap_df.to_csv(index=False).encode("utf-8"),
                        "fraudguard_paysim_shap_values.csv",
                        "text/csv"
                    )

                else:
                    st.warning(
                        "SHAP could not be generated: "
                        + explanation_output.get(
                            "shap_error",
                            "Unknown error"
                        )
                    )

            # LIME
            with right:
                section_title(
                    "LIME Local Explanation",
                    "Positive weights support the fraud class; negative weights oppose it."
                )

                if lime_df is not None:
                    plot_df = (
                        lime_df.head(14)
                        .sort_values("LIME weight")
                    )

                    fig = px.bar(
                        plot_df,
                        x="LIME weight",
                        y="Feature condition",
                        orientation="h",
                        color="LIME weight",
                        color_continuous_scale=[
                            "#258B68",
                            "#E8EDF4",
                            "#D94D65"
                        ],
                        template=theme["plot"]
                    )

                    fig.add_vline(
                        x=0,
                        line_dash="dash",
                        line_color=theme["muted"]
                    )

                    fig.update_layout(
                        height=470,
                        coloraxis_showscale=False
                    )

                    st.plotly_chart(
                        fig,
                        width="stretch"
                    )

                    st.download_button(
                        "Download LIME values",
                        lime_df.to_csv(index=False).encode("utf-8"),
                        "fraudguard_paysim_lime_values.csv",
                        "text/csv"
                    )

                else:
                    st.warning(
                        "LIME could not be generated: "
                        + explanation_output.get(
                            "lime_error",
                            "Unknown error"
                        )
                    )

            # Intrinsic local decision path
            section_title(
                "Intrinsic XAI: Individual Decision Path",
                "The shallow decision tree explains its own prediction through transparent feature-split rules."
            )

            if "rules" in explanation_output:
                rule_cols = st.columns([1.3, 1])

                with rule_cols[0]:
                    if explanation_output["rules"]:
                        rule_table = pd.DataFrame(
                            explanation_output["rules"]
                        )

                        st.dataframe(
                            rule_table,
                            width="stretch",
                            hide_index=True
                        )

                    else:
                        st.info(
                            "The decision tree reached a leaf "
                            "without additional split conditions."
                        )

                with rule_cols[1]:
                    st.metric(
                        "Decision Tree Fraud Probability",
                        f"{explanation_output['tree_probability']:.2%}"
                    )

                    st.metric(
                        "Random Forest Fraud Probability",
                        f"{result['probability']:.2%}"
                    )

                    st.caption(
                        "The two models can produce different scores. "
                        "The decision tree is a separate interpretable model."
                    )

            else:
                st.warning(
                    "Decision-tree explanation could not be generated: "
                    + explanation_output.get(
                        "tree_error",
                        "Unknown error"
                    )
                )

            st.warning(
                "SHAP and LIME are post-hoc explanations of the Random Forest. "
                "The shallow decision tree is an intrinsically interpretable "
                "companion model. These explanations are decision-support "
                "tools and are not proof of fraud."
            )


# ============================================================
# 22. MODEL INSIGHTS
# ============================================================

with insights_tab:
    section_title(
        "Random Forest Performance",
        "Evaluation on the held-out test portion of the sampled PaySim data."
    )

    metric_cols = st.columns(6)

    metric_items = [
        ("Accuracy", metrics["accuracy"]),
        ("Precision", metrics["precision"]),
        ("Recall", metrics["recall"]),
        ("F1 Score", metrics["f1"]),
        ("ROC-AUC", metrics["roc_auc"]),
        ("PR-AUC", metrics["pr_auc"])
    ]

    for col, (label, value) in zip(
        metric_cols,
        metric_items
    ):
        with col:
            metric_card(
                label,
                f"{value:.3f}",
                "Random Forest test-set score"
            )

    left, right = st.columns(2)

    with left:
        cm = np.array(
            metrics["confusion_matrix"]
        )

        cm_df = pd.DataFrame(
            cm,
            index=[
                "Actual Genuine",
                "Actual Fraud"
            ],
            columns=[
                "Predicted Genuine",
                "Predicted Fraud"
            ]
        )

        fig = px.imshow(
            cm_df,
            text_auto=True,
            aspect="auto",
            color_continuous_scale="Blues",
            template=theme["plot"]
        )

        fig.update_layout(
            title="Random Forest Confusion Matrix",
            height=390
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

    with right:
        importance = pd.DataFrame({
            "Feature": artifact["feature_names"],
            "Importance": artifact["model"].feature_importances_
        }).sort_values(
            "Importance",
            ascending=False
        ).head(15)

        fig = px.bar(
            importance.sort_values("Importance"),
            x="Importance",
            y="Feature",
            orientation="h",
            template=theme["plot"]
        )

        fig.update_layout(
            title="Random Forest Native Feature Importance",
            height=390
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

    # --------------------------------------------------------
    # INTRINSIC XAI GLOBAL VISUALIZATIONS
    # --------------------------------------------------------

    section_title(
        "Intrinsic XAI: Decision Tree Analysis",
        "Explore the structure, important features, rules, and performance of the interpretable model."
    )

    st.markdown(
        """
        <div class="info-panel">
            <strong>What makes this intrinsic XAI?</strong>
            The decision tree is interpretable by design. Its prediction is
            generated through a sequence of visible feature conditions.
            Unlike SHAP and LIME, it does not need a separate explanation
            algorithm to describe its own decision process.
        </div>
        """,
        unsafe_allow_html=True
    )

    tree_metric_cols = st.columns(6)

    tree_metric_items = [
        ("Accuracy", tree_metrics["accuracy"]),
        ("Precision", tree_metrics["precision"]),
        ("Recall", tree_metrics["recall"]),
        ("F1 Score", tree_metrics["f1"]),
        ("ROC-AUC", tree_metrics["roc_auc"]),
        ("PR-AUC", tree_metrics["pr_auc"])
    ]

    for col, (label, value) in zip(
        tree_metric_cols,
        tree_metric_items
    ):
        with col:
            metric_card(
                f"Tree {label}",
                f"{value:.3f}",
                "Intrinsic tree test-set score"
            )

    section_title(
        "Decision Tree Structure",
        "Each node shows a feature condition and the class distribution at that node."
    )

    with st.expander(
        "View full intrinsic decision-tree visualization",
        expanded=True
    ):
        show_intrinsic_tree(artifact)

    left, right = st.columns(2)

    with left:
        section_title(
            "Intrinsic Feature Importance",
            "Features used most by the shallow decision tree."
        )

        tree_importance = intrinsic_feature_importance(
            artifact
        )

        tree_importance_plot = (
            tree_importance.head(15)
            .sort_values("Importance")
        )

        fig = px.bar(
            tree_importance_plot,
            x="Importance",
            y="Feature",
            orientation="h",
            template=theme["plot"]
        )

        fig.update_layout(
            height=430
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

    with right:
        section_title(
            "Intrinsic Tree Confusion Matrix",
            "Compare the tree's predicted classes against the actual PaySim labels."
        )

        tree_cm = np.array(
            tree_metrics["confusion_matrix"]
        )

        tree_cm_df = pd.DataFrame(
            tree_cm,
            index=[
                "Actual Genuine",
                "Actual Fraud"
            ],
            columns=[
                "Predicted Genuine",
                "Predicted Fraud"
            ]
        )

        fig = px.imshow(
            tree_cm_df,
            text_auto=True,
            aspect="auto",
            color_continuous_scale="Teal",
            template=theme["plot"]
        )

        fig.update_layout(
            height=430
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

    section_title(
        "Human-Readable Decision Rules",
        "The following rules describe how the shallow tree makes decisions."
    )

    rules_text = export_text(
        artifact["intrinsic_model"],
        feature_names=artifact["feature_names"],
        max_depth=4
    )

    with st.expander(
        "Read all intrinsic decision-tree rules"
    ):
        st.code(
            rules_text,
            language="text"
        )

        st.download_button(
            "Download intrinsic tree rules",
            rules_text,
            "fraudguard_paysim_intrinsic_rules.txt",
            "text/plain"
        )

    st.caption(
        f"Random Forest test set: {metrics['test_rows']:,} rows. "
        f"Fraud examples: {metrics['test_fraud_count']:,}. "
        "Metrics are sample-dependent. For imbalanced fraud detection, "
        "review recall, precision, PR-AUC, and confusion matrices together."
    )


# ============================================================
# 23. DATA EXPLORER
# ============================================================

with data_tab:
    section_title(
        "PaySim Data Explorer",
        "Inspect a representative sample of the original PaySim dataset."
    )

    display_cols = [
        "step",
        "type",
        "amount",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
        "isFraud",
        "isFlaggedFraud"
    ]

    available_display_cols = [
        column for column in display_cols if column in preview.columns
    ]

    st.dataframe(
        preview[available_display_cols].head(100),
        width="stretch",
        hide_index=True
    )

    st.download_button(
        "Download sampled PaySim records",
        preview.to_csv(index=False).encode("utf-8"),
        "fraudguard_paysim_sample.csv",
        "text/csv"
    )

    section_title(
        "Dataset Field Guide",
        "Meaning of the original PaySim dataset columns."
    )

    field_guide = pd.DataFrame([
        {
            "Field": "step",
            "Meaning": "Simulation time step; one step represents one hour."
        },
        {
            "Field": "type",
            "Meaning": "PAYMENT, TRANSFER, CASH_OUT, CASH_IN, or DEBIT."
        },
        {
            "Field": "amount",
            "Meaning": "Transaction amount in the simulation's local currency."
        },
        {
            "Field": "nameOrig / nameDest",
            "Meaning": "Anonymized origin and destination account identifiers."
        },
        {
            "Field": "oldbalanceOrg / newbalanceOrig",
            "Meaning": "Origin account balance before and after the transaction."
        },
        {
            "Field": "oldbalanceDest / newbalanceDest",
            "Meaning": "Destination account balance before and after the transaction."
        },
        {
            "Field": "isFraud",
            "Meaning": "Target label: 1 means fraud, 0 means genuine."
        },
        {
            "Field": "isFlaggedFraud",
            "Meaning": "Pre-existing rule-based flag, excluded from model inputs."
        }
    ])

    st.dataframe(
        field_guide,
        width="stretch",
        hide_index=True
    )

    st.info(
        "The model uses transaction type, amount, simulation time, "
        "and destination account category. Raw account IDs, balance "
        "fields, the target label, and the pre-existing fraud flag "
        "are not used as model inputs."
    )


# ============================================================
# 24. PREDICTION HISTORY
# ============================================================

with history_tab:
    section_title(
        "Prediction History",
        "Review, filter, and export transactions analyzed in this session."
    )

    if st.session_state.history:
        history_df = pd.DataFrame(
            st.session_state.history
        )

        search = st.text_input(
            "Search transaction type, decision, or risk",
            placeholder="Example: TRANSFER or High"
        )

        shown = history_df.copy()

        if search:
            mask = (
                shown.astype(str)
                .apply(
                    lambda col: col.str.contains(
                        search,
                        case=False,
                        na=False
                    )
                )
                .any(axis=1)
            )

            shown = shown[mask]

        display = shown.rename(
            columns={
                "timestamp": "Date and time",
                "transaction_type": "Transaction type",
                "step": "Simulation step",
                "amount": "Amount",
                "probability": "Fraud probability",
                "decision": "Model decision",
                "risk": "Risk category",
                "threshold": "Decision threshold"
            }
        )

        if not display.empty:
            display["Fraud probability"] = (
                display["Fraud probability"] * 100
            ).round(2).astype(str) + "%"

            display["Decision threshold"] = (
                display["Decision threshold"] * 100
            ).round(0).astype(int).astype(str) + "%"

        st.dataframe(
            display,
            width="stretch",
            hide_index=True
        )

        st.download_button(
            "Download prediction history",
            display.to_csv(index=False).encode("utf-8"),
            "fraudguard_prediction_history.csv",
            "text/csv"
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Transactions analyzed",
            len(history_df)
        )

        c2.metric(
            "Potential fraud",
            int(
                (
                    history_df["decision"]
                    == "Potential Fraud"
                ).sum()
            )
        )

        c3.metric(
            "Average fraud score",
            f"{history_df['probability'].mean():.2%}"
        )

        chart = (
            history_df["decision"]
            .value_counts()
            .rename_axis("Decision")
            .reset_index(name="Count")
        )

        fig = px.bar(
            chart,
            x="Decision",
            y="Count",
            color="Decision",
            template=theme["plot"],
            color_discrete_map={
                "Potential Fraud": "#DF526B",
                "Likely Genuine": "#18A77B"
            }
        )

        fig.update_layout(
            height=320,
            showlegend=False
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

    else:
        st.info(
            "No transactions have been analyzed in this session yet. "
            "Go to Transaction Analysis to create the first record."
        )


# ============================================================
# 25. FRAUD ACADEMY
# ============================================================

with academy_tab:
    section_title(
        "Fraud Awareness and Learning Center",
        "Learn how PaySim fraud detection and explainable AI work."
    )

    section_title(
        "Common PaySim Transaction Types"
    )

    transaction_type_descriptions = [
        (
            "PAYMENT",
            "A payment transaction made through the mobile-money system."
        ),
        (
            "TRANSFER",
            "Funds are moved from one account to another."
        ),
        (
            "CASH_OUT",
            "Funds are withdrawn from the mobile-money system."
        ),
        (
            "CASH_IN",
            "Funds are added to an account."
        ),
        (
            "DEBIT",
            "A debit transaction that reduces an account balance."
        )
    ]

    type_cols = st.columns(3)

    for index, (name, description) in enumerate(
        transaction_type_descriptions
    ):
        with type_cols[index % 3]:
            with st.container(border=True):
                st.markdown(f"**{name}**")
                st.caption(description)

    section_title(
        "How FraudGuard Works",
        "A simplified end-to-end machine-learning workflow."
    )

    workflow = [
        (
            "01",
            "Load PaySim data",
            "Read the transaction CSV in chunks."
        ),
        (
            "02",
            "Prepare features",
            "Create time, amount, transaction-type, and destination-category features."
        ),
        (
            "03",
            "Train models",
            "Train a Random Forest and an interpretable shallow decision tree."
        ),
        (
            "04",
            "Estimate fraud risk",
            "Generate a fraud probability and compare it with the selected threshold."
        ),
        (
            "05",
            "Explain the result",
            "Use SHAP and LIME for post-hoc explanations and tree paths for intrinsic XAI."
        ),
        (
            "06",
            "Review responsibly",
            "Treat predictions as decision support and investigate suspicious activity."
        )
    ]

    for number, title, description in workflow:
        with st.container(border=True):
            left, right = st.columns(
                [0.16, 0.84],
                vertical_alignment="center"
            )

            left.markdown(f"### {number}")
            right.markdown(f"**{title}**")
            right.caption(description)

    section_title(
        "SHAP, LIME, and Intrinsic XAI"
    )

    comparison = pd.DataFrame([
        {
            "Approach": "SHAP",
            "Category": "Post-hoc",
            "What it explains": "Feature contributions to a Random Forest prediction."
        },
        {
            "Approach": "LIME",
            "Category": "Post-hoc",
            "What it explains": "A locally fitted interpretable approximation around one transaction."
        },
        {
            "Approach": "Shallow Decision Tree",
            "Category": "Intrinsic",
            "What it explains": "A transparent model whose prediction follows readable feature-split rules."
        },
        {
            "Approach": "Random Forest Feature Importance",
            "Category": "Model-native",
            "What it explains": "A global summary of feature contributions to splits across the ensemble."
        }
    ])

    st.dataframe(
        comparison,
        width="stretch",
        hide_index=True
    )

    section_title(
        "Important Fraud Detection Concepts"
    )

    concepts = {
        "Precision": (
            "Among transactions flagged as fraud, "
            "the proportion that are actually fraudulent."
        ),
        "Recall": (
            "Among all fraudulent transactions, "
            "the proportion detected by the model."
        ),
        "False Positive": (
            "A genuine transaction incorrectly flagged as fraudulent."
        ),
        "False Negative": (
            "A fraudulent transaction incorrectly classified as genuine."
        ),
        "Class Imbalance": (
            "Fraud is rare compared with genuine activity, "
            "so accuracy alone can be misleading."
        ),
        "PR-AUC": (
            "Summarizes the precision-recall trade-off "
            "and is useful for imbalanced classification."
        ),
        "Decision Threshold": (
            "The probability cutoff used to convert a model score "
            "into a fraud or genuine decision."
        ),
        "Model Drift": (
            "A change in transaction patterns over time "
            "that can reduce model performance."
        )
    }

    for title, description in concepts.items():
        with st.expander(title):
            st.write(description)

    section_title(
        "Responsible Use"
    )

    st.markdown(
        "- Do not treat a model prediction as proof of fraud.\n"
        "- Review high-risk transactions with additional evidence.\n"
        "- Protect account information and never publish real customer identifiers.\n"
        "- Reassess model performance when transaction patterns change.\n"
        "- Remember that PaySim is synthetic and does not represent every real payment environment."
    )


# ============================================================
# 26. FOOTER
# ============================================================

st.markdown(
    """
    <div class="footer">
        <strong>FraudGuard</strong><br>
        Explainable Mobile-Money Fraud Detection Platform<br>
        PaySim Synthetic Dataset | Random Forest | SHAP | LIME |
        Intrinsic Decision Tree<br>
        Educational Prototype | Not a Production Payment System
    </div>
    """,
    unsafe_allow_html=True
)