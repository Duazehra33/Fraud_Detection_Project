
from pathlib import Path
from datetime import datetime
from html import escape

import joblib
import numpy as np
import pandas as pd

import importlib

try:
    st = importlib.import_module("streamlit")
except ImportError:
    raise ImportError(
        "Streamlit is not installed. Install it with: "
        "`python -m pip install streamlit`"
    )

try:
    px = importlib.import_module("plotly.express")
    go = importlib.import_module("plotly.graph_objects")
except ImportError:
    st.error(
        "Plotly is not installed. Install it with: "
        "`python -m pip install plotly`"
    )
    st.stop()

try:
    from PIL import Image, ImageOps
except ImportError:
    Image = None
    ImageOps = None


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "best_fraud_pipeline.joblib"
IMAGE_DIR = ROOT / "images"

st.set_page_config(
    page_title="FraudGuard | Credit Card Fraud Detection",
    page_icon="FG",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================
# 2. SESSION STATE
# =========================================================

if "history" not in st.session_state:
    st.session_state.history = []

if "last_result" not in st.session_state:
    st.session_state.last_result = None


# =========================================================
# 3. IMAGE FUNCTIONS
# =========================================================

def get_image_path(filename):
    path = IMAGE_DIR / filename
    return path if path.is_file() else None


def load_logo(path, max_size=(420, 300)):
    """Resize the logo without changing its proportions."""

    if Image is None:
        return str(path)

    with Image.open(path) as image:
        image = image.convert("RGBA")

        resampling = getattr(Image, "Resampling", Image)

        image.thumbnail(
            max_size,
            resampling.LANCZOS,
        )

        canvas = Image.new(
            "RGBA",
            max_size,
            (255, 255, 255, 0),
        )

        x = (max_size[0] - image.width) // 2
        y = (max_size[1] - image.height) // 2

        canvas.alpha_composite(image, (x, y))

        return canvas


def load_gallery_image(path, size=(1200, 700)):
    """Crop gallery images to consistent dimensions."""

    if Image is None or ImageOps is None:
        return str(path)

    with Image.open(path) as image:
        resampling = getattr(Image, "Resampling", Image)

        return ImageOps.fit(
            image.convert("RGB"),
            size,
            method=resampling.LANCZOS,
            centering=(0.5, 0.5),
        )


# =========================================================
# 4. CUSTOM CSS
# =========================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');

    :root {
        --navy: #101b35;
        --blue: #3267e8;
        --cyan: #21b6c7;
        --ink: #17243d;
        --muted: #68778f;
        --line: #e5ebf3;
        --background: #f5f7fb;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background: var(--background);
        color: var(--ink);
    }

    .block-container {
        max-width: 1440px;
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
    }

    /* SIDEBAR */

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #101b35, #17294a);
    }

    [data-testid="stSidebar"] * {
        color: #f5f7ff;
    }

    [data-testid="stSidebar"] input {
        color: #17243d;
    }

    /* GENERAL HEADINGS */

    h1, h2, h3, h4 {
        font-family: 'Manrope', sans-serif;
        color: var(--ink);
        letter-spacing: -0.035em;
    }

    /* HERO HEADER */

    .hero {
        background: linear-gradient(120deg, #101b35, #1d3765, #245b91);
        border-radius: 22px;
        padding: 34px 36px;
        color: white;
        min-height: 230px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        box-shadow: 0 16px 40px rgba(18, 38, 75, 0.12);
    }

    .hero-kicker {
        color: #9fc4ff;
        text-transform: uppercase;
        font-size: 11px;
        letter-spacing: 2px;
        font-weight: 800;
        margin-bottom: 12px;
    }

    .hero-title {
        color: #ffffff !important;
        font-family: 'Manrope', sans-serif;
        font-size: clamp(32px, 4vw, 48px);
        line-height: 1.08;
        margin: 0 0 12px 0;
        font-weight: 800;
    }

    .hero-description {
        color: #dce8fb;
        font-size: 14px;
        line-height: 1.7;
        margin: 0;
        max-width: 680px;
    }

    /* SECTION HEADINGS */

    .section-heading {
        margin: 24px 0 16px 0;
    }

    .section-heading h2 {
        font-size: 22px;
        font-weight: 800;
        margin: 0 0 5px 0;
    }

    .section-heading p {
        color: var(--muted);
        font-size: 13px;
        margin: 0;
        line-height: 1.6;
    }

    /* METRIC CARDS */

    .metric-card {
        background: #ffffff;
        border: 1px solid var(--line);
        border-radius: 16px;
        padding: 19px;
        min-height: 125px;
        height: 100%;
        box-shadow: 0 5px 18px rgba(20, 40, 80, 0.035);
    }

    .metric-label {
        color: #71809a;
        font-size: 12px;
        font-weight: 700;
        margin-bottom: 10px;
    }

    .metric-value {
        color: #152440;
        font-family: 'Manrope', sans-serif;
        font-size: 28px;
        font-weight: 800;
        line-height: 1.2;
        margin-bottom: 7px;
        overflow-wrap: anywhere;
    }

    .metric-note {
        color: #8793a7;
        font-size: 11px;
        line-height: 1.5;
    }

    /* RESULT CARDS */

    .result-card {
        border-radius: 17px;
        padding: 22px;
        border: 1px solid var(--line);
        min-height: 145px;
        height: 100%;
        background: white;
        box-shadow: 0 5px 18px rgba(20, 40, 80, 0.035);
    }

    .result-card.fraud {
        border-left: 5px solid #dc4c64;
        background: linear-gradient(135deg, #ffffff, #fff6f7);
    }

    .result-card.safe {
        border-left: 5px solid #16a779;
        background: linear-gradient(135deg, #ffffff, #f1fbf7);
    }

    .result-label {
        color: #75839a;
        font-size: 11px;
        font-weight: 800;
        letter-spacing: 1px;
        text-transform: uppercase;
        margin-bottom: 10px;
    }

    .result-value {
        color: #17243d;
        font-family: 'Manrope', sans-serif;
        font-size: 23px;
        font-weight: 800;
        margin-bottom: 8px;
        overflow-wrap: anywhere;
    }

    .result-note {
        color: #75839a;
        font-size: 12px;
        line-height: 1.5;
    }

    /* IMAGE GALLERY */

    .image-title {
        color: #17243d;
        font-family: 'Manrope', sans-serif;
        font-size: 16px;
        font-weight: 800;
        margin: 12px 0 5px 0;
    }

    .image-description {
        color: #68778f;
        font-size: 12px;
        line-height: 1.6;
        margin: 0;
    }

    /* FOOTER */

    .footer {
        margin-top: 35px;
        padding: 22px;
        text-align: center;
        border-top: 1px solid var(--line);
        color: #7b879a;
        font-size: 12px;
        line-height: 1.8;
    }

    /* TABS */

    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        border-bottom: 1px solid #e5ebf3;
    }

    .stTabs [data-baseweb="tab"] {
        height: 48px;
        padding: 0 18px;
        border-radius: 10px 10px 0 0;
        font-weight: 700;
    }

    /* BUTTONS */

    .stButton > button,
    .stDownloadButton > button,
    .stFormSubmitButton > button {
        border-radius: 10px;
        font-weight: 700;
        min-height: 43px;
    }

    .stButton > button[kind="primary"],
    .stFormSubmitButton > button[kind="primary"] {
        background: linear-gradient(100deg, #3267e8, #21a9c7);
        border: 0;
    }

    /* EXPANDERS AND TABLES */

    div[data-testid="stExpander"] {
        background: white;
        border: 1px solid var(--line);
        border-radius: 12px;
    }

    div[data-testid="stDataFrame"] {
        border: 1px solid var(--line);
        border-radius: 12px;
        overflow: hidden;
    }

    div[data-testid="stImage"] img {
        border-radius: 10px;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# 5. REUSABLE UI FUNCTIONS
# =========================================================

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


# =========================================================
# 6. MODEL LOADING AND VALIDATION
# =========================================================

@st.cache_resource
def load_model(model_path, modified_time):
    return joblib.load(model_path)


if not MODEL_PATH.is_file():
    st.error(
        "Trained model not found. Confirm that "
        "models/best_fraud_pipeline.joblib exists. "
        "Run your training script before launching the application."
    )
    st.stop()


try:
    model = load_model(
        str(MODEL_PATH),
        MODEL_PATH.stat().st_mtime,
    )

except Exception as error:
    st.error(f"Model loading failed: {error}")
    st.stop()


if not hasattr(model, "feature_names_in_"):
    st.error(
        "The saved model does not contain feature names. "
        "Retrain it using a pandas DataFrame."
    )
    st.stop()


if not hasattr(model, "predict_proba"):
    st.error(
        "The loaded model does not support probability predictions."
    )
    st.stop()


if not hasattr(model, "classes_"):
    st.error(
        "The loaded model does not expose its trained class labels."
    )
    st.stop()


expected_features = list(model.feature_names_in_)

if "Time" not in expected_features or "Amount" not in expected_features:
    st.error(
        "The saved model must contain both Time and Amount features. "
        "Check the features used during model training."
    )
    st.stop()


model_classes = list(model.classes_)

fraud_class_index = next(
    (
        index
        for index, label in enumerate(model_classes)
        if str(label) == "1"
    ),
    None,
)

if fraud_class_index is None:
    st.error(
        "The saved model does not contain fraud class 1. "
        "Check the target labels used during training."
    )
    st.stop()


input_features = [
    feature
    for feature in expected_features
    if feature != "Amount_log1p"
]

pca_features = [
    feature
    for feature in input_features
    if feature.startswith("V") and feature[1:].isdigit()
]

other_features = [
    feature
    for feature in input_features
    if feature not in {"Time", "Amount"}
    and feature not in pca_features
]


# =========================================================
# 7. PREDICTION FUNCTION
# =========================================================

def make_prediction(
    amount,
    transaction_time,
    feature_values,
    threshold,
):
    values = {
        feature: 0.0
        for feature in input_features
    }

    values.update(feature_values)

    values["Time"] = float(transaction_time)
    values["Amount"] = float(amount)

    row_data = {
        feature: float(values.get(feature, 0.0))
        for feature in input_features
    }

    row = pd.DataFrame(
        [row_data],
        columns=input_features,
    )

    if "Amount_log1p" in expected_features:
        row["Amount_log1p"] = np.log1p(
            max(float(amount), 0.0)
        )

    row = row.reindex(columns=expected_features)

    numeric_values = row.to_numpy(dtype=float)

    if not np.isfinite(numeric_values).all():
        raise ValueError(
            "Input values must contain valid finite numbers."
        )

    probabilities = model.predict_proba(row)[0]

    probability = float(
        probabilities[fraud_class_index]
    )

    probability = float(
        np.clip(probability, 0.0, 1.0)
    )

    is_fraud = probability >= float(threshold)

    return {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "amount": float(amount),
        "probability": probability,
        "decision": (
            "Potential Fraud"
            if is_fraud
            else "Likely Genuine"
        ),
        "risk": get_risk_level(probability),
        "threshold": float(threshold),
    }


# =========================================================
# 8. SIDEBAR
# =========================================================

with st.sidebar:

    st.title("FraudGuard")

    st.caption("Fraud Detection Control Center")

    st.divider()

    st.subheader("Detection Settings")

    threshold = st.slider(
        "Fraud Detection Threshold",
        min_value=0.05,
        max_value=0.95,
        value=0.50,
        step=0.05,
        help="Lower values flag more transactions for review.",
    )

    st.caption(f"Current threshold: {threshold:.0%}")

    st.divider()

    st.markdown("### Model Overview")

    st.write("**Model Type:** Classification Pipeline")
    st.write(f"**Input Features:** {len(expected_features)}")
    st.write("**Target Class:** Fraud (1)")
    st.write("**Model Format:** Joblib")

    st.divider()

    st.markdown("### Session Controls")

    if st.button(
        "Clear Prediction History",
        use_container_width=True,
    ):
        st.session_state.history = []
        st.session_state.last_result = None
        st.rerun()

    st.divider()

    st.caption("Educational machine-learning prototype")


# =========================================================
# 9. MAIN HEADER AND LOGO
# =========================================================

header_col, logo_col = st.columns(
    [3.5, 1],
    gap="large",
    vertical_alignment="center",
)
with header_col:
    st.markdown(
        '<div class="hero">'
        '<div class="hero-kicker">AI-Powered Security System</div>'
        '<h1 class="hero-title">FraudGuard</h1>'
        '<p class="hero-description">'
        'Intelligent Credit Card Fraud Detection. '
        'Analyze transactions, identify suspicious activity, '
        'and estimate financial risk using machine learning.'
        '</p>'
        '</div>',
        unsafe_allow_html=True
    )


with logo_col:

    logo_path = get_image_path("1.png")

    with st.container(border=True):

        if logo_path:

            st.image(
                load_logo(logo_path, max_size=(420, 300)),
                width=180,
            )

        else:

            st.markdown("### FraudGuard")
            st.caption("Transaction Security Platform")


# =========================================================
# 10. NAVIGATION
# =========================================================

dashboard_tab, analyze_tab, history_tab, academy_tab = st.tabs(
    [
        "Dashboard",
        "Transaction Analysis",
        "Prediction History",
        "Fraud Academy",
    ]
)


# =========================================================
# 11. DASHBOARD
# =========================================================

with dashboard_tab:

    section_title(
        "Security Overview",
        "A live summary of transactions analyzed during this session.",
    )

    history = st.session_state.history

    total = len(history)

    flagged = sum(
        item["decision"] == "Potential Fraud"
        for item in history
    )

    genuine = total - flagged

    average_risk = (
        float(
            np.mean([
                item["probability"]
                for item in history
            ])
        ) * 100
        if total
        else 0.0
    )

    metric_columns = st.columns(4)

    metric_data = [
        ("Transactions Analyzed", total, "Current session"),
        ("Flagged Transactions", flagged, "Require further review"),
        ("Likely Genuine", genuine, "Below selected threshold"),
        ("Average Fraud Score", f"{average_risk:.1f}%", "Estimated probability"),
    ]

    for column, data in zip(metric_columns, metric_data):

        with column:
            metric_card(
                data[0],
                data[1],
                data[2],
            )

    st.write("")

    chart_left, chart_right = st.columns(
        [1.35, 1],
        gap="large",
    )

    with chart_left:

        section_title(
            "Transaction Risk Trends",
            "Estimated fraud probability for each prediction.",
        )

        if history:

            trend_df = pd.DataFrame(
                {
                    "Transaction": [
                        f"TXN {i + 1}"
                        for i in range(total)
                    ],
                    "Fraud Probability": [
                        item["probability"] * 100
                        for item in history
                    ],
                }
            )

            trend_fig = px.line(
                trend_df,
                x="Transaction",
                y="Fraud Probability",
                markers=True,
                template="plotly_white",
            )

            trend_fig.update_traces(
                line=dict(
                    width=3,
                    color="#3267e8",
                ),
                marker=dict(size=8),
            )

            trend_fig.update_layout(
                height=330,
                margin=dict(l=10, r=10, t=20, b=10),
                yaxis=dict(
                    range=[0, 100],
                    ticksuffix="%",
                ),
            )

            st.plotly_chart(
                trend_fig,
                use_container_width=True,
            )

        else:

            st.info(
                "No prediction activity yet. Analyze a transaction "
                "to populate this chart."
            )

    with chart_right:

        section_title(
            "Detection Distribution",
            "Breakdown of model decisions in this session.",
        )

        if total:

            distribution_df = pd.DataFrame(
                {
                    "Decision": [
                        "Potential Fraud",
                        "Likely Genuine",
                    ],
                    "Transactions": [
                        flagged,
                        genuine,
                    ],
                }
            )

            distribution_fig = px.pie(
                distribution_df,
                names="Decision",
                values="Transactions",
                hole=0.62,
                color="Decision",
                color_discrete_map={
                    "Potential Fraud": "#df526b",
                    "Likely Genuine": "#18a77b",
                },
                template="plotly_white",
            )

            distribution_fig.update_layout(
                height=330,
                margin=dict(l=10, r=10, t=20, b=10),
                legend=dict(
                    orientation="h",
                    y=-0.08,
                ),
            )

            st.plotly_chart(
                distribution_fig,
                use_container_width=True,
            )

        else:

            st.info(
                "Your detection distribution will appear here."
            )

    section_title(
        "Fraud Risk Classification",
        "Risk bands used to explain the model's estimated probability.",
    )

    risk_columns = st.columns(4)

    risk_cards = [
        ("Low Risk", "0–19%", "Lower estimated probability"),
        ("Moderate Risk", "20–49%", "Monitor the transaction"),
        ("High Risk", "50–74%", "Further review recommended"),
        ("Critical Risk", "75–100%", "Priority investigation"),
    ]

    for column, data in zip(risk_columns, risk_cards):

        with column:
            metric_card(
                data[0],
                data[1],
                data[2],
            )

    st.caption(
        "Dashboard statistics are based only on predictions made "
        "in this session. They are not model evaluation metrics."
    )


# =========================================================
# 12. TRANSACTION ANALYSIS
# =========================================================

with analyze_tab:

    section_title(
        "Transaction Risk Analyzer",
        "Enter transaction attributes to estimate the probability of fraud.",
    )

    st.info(
        "V1–V28 are anonymized PCA features from the original credit-card "
        "dataset. They are not card numbers or personal details. For a "
        "meaningful result, enter feature values from a real dataset record. "
        "Features not entered are initialized to zero."
    )

    with st.form(
        "fraud_detection_form",
        clear_on_submit=False,
    ):

        section_title(
            "Basic Transaction Information",
            "Provide the transaction amount and elapsed time value.",
        )

        basic_left, basic_right = st.columns(2)

        with basic_left:

            amount = st.number_input(
                "Transaction Amount",
                min_value=0.0,
                max_value=1000000.0,
                value=50.0,
                step=10.0,
                format="%.2f",
            )

        with basic_right:

            transaction_time = st.number_input(
                "Transaction Time",
                min_value=0.0,
                max_value=10000000.0,
                value=0.0,
                step=100.0,
                help="Use the Time value format from the training dataset.",
            )

        st.divider()

        section_title(
            "Advanced Transaction Features",
            "Configure the anonymized features used by the trained model.",
        )

        feature_values = {}

        if pca_features:

            with st.expander(
                "Configure PCA Features (V1–V28)",
                expanded=False,
            ):

                pca_columns = st.columns(4)

                for index, feature in enumerate(pca_features):

                    with pca_columns[index % 4]:

                        feature_values[feature] = st.number_input(
                            feature,
                            value=0.0,
                            format="%.6f",
                            key=f"input_{feature}",
                        )

        if other_features:

            with st.expander(
                "Other Model Features",
                expanded=False,
            ):

                st.caption(
                    "These features are initialized to zero unless you "
                    "provide a value. Use the same scale as your training data."
                )

                other_columns = st.columns(3)

                for index, feature in enumerate(other_features):

                    with other_columns[index % 3]:

                        feature_values[feature] = st.number_input(
                            feature,
                            value=0.0,
                            format="%.6f",
                            key=f"other_{feature}",
                        )

        submitted = st.form_submit_button(
            "Analyze Transaction",
            use_container_width=True,
            type="primary",
        )

    if submitted:

        try:

            result = make_prediction(
                amount=amount,
                transaction_time=transaction_time,
                feature_values=feature_values,
                threshold=threshold,
            )

            st.session_state.last_result = result
            st.session_state.history.append(result)

        except Exception as error:

            st.error(f"Prediction failed: {error}")

    result = st.session_state.last_result

    if result:

        st.write("")

        section_title(
            "Analysis Results",
            "The trained model has evaluated the submitted transaction.",
        )

        is_fraud = result["decision"] == "Potential Fraud"

        result_left, result_right = st.columns(2)

        with result_left:

            result_card(
                "Model Classification",
                result["decision"],
                f'{result["risk"]} risk based on the estimated probability',
                fraud=is_fraud,
            )

        with result_right:

            result_card(
                "Estimated Fraud Probability",
                f'{result["probability"]:.2%}',
                "Probability assigned to the fraud class",
                fraud=is_fraud,
            )

        st.write("")

        probability_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=result["probability"] * 100,
                number={
                    "suffix": "%",
                    "font": {"size": 32},
                },
                title={
                    "text": "Fraud Probability",
                },
                gauge={
                    "axis": {
                        "range": [0, 100],
                        "ticksuffix": "%",
                    },
                    "bar": {
                        "color": "#3267e8",
                    },
                    "steps": [
                        {
                            "range": [0, 20],
                            "color": "#dff5eb",
                        },
                        {
                            "range": [20, 50],
                            "color": "#fff2d7",
                        },
                        {
                            "range": [50, 75],
                            "color": "#ffe5d7",
                        },
                        {
                            "range": [75, 100],
                            "color": "#fbe0e5",
                        },
                    ],
                    "threshold": {
                        "line": {
                            "color": "#df526b",
                            "width": 4,
                        },
                        "thickness": 0.8,
                        "value": result["threshold"] * 100,
                    },
                },
            )
        )

        probability_gauge.update_layout(
            height=280,
            margin=dict(l=25, r=25, t=55, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
        )

        st.plotly_chart(
            probability_gauge,
            use_container_width=True,
        )

        detail_columns = st.columns(3)

        detail_columns[0].metric(
            "Transaction Amount",
            f'{result["amount"]:,.2f}',
        )

        detail_columns[1].metric(
            "Detection Threshold",
            f'{result["threshold"]:.0%}',
        )

        detail_columns[2].metric(
            "Risk Classification",
            result["risk"],
        )

        if is_fraud:

            st.error(
                "The estimated fraud probability meets or exceeds "
                "the selected threshold. Further investigation is recommended."
            )

        else:

            st.success(
                "The estimated fraud probability is below the selected "
                "threshold. The model has not flagged this transaction."
            )

        section_title(
            "Understanding Your Result",
            "What the model's decision means.",
        )

        if is_fraud:

            st.write(
                "The model assigned a fraud probability at or above your "
                "selected threshold. In a real payment system, this result "
                "could trigger additional verification or human review."
            )

        else:

            st.write(
                "The estimated fraud probability is below the selected "
                "threshold. This transaction was not flagged by the model, "
                "but this does not guarantee that it is genuine."
            )

        st.caption(
            f'Analysis completed: {result["time"]}. '
            "A model prediction is not proof of fraud or proof of legitimacy."
        )


# =========================================================
# 13. PREDICTION HISTORY
# =========================================================

with history_tab:

    section_title(
        "Prediction History",
        "Review and export transactions analyzed during this session.",
    )

    history = st.session_state.history

    if history:

        history_df = pd.DataFrame(history)

        display_df = history_df.rename(
            columns={
                "time": "Date and Time",
                "amount": "Transaction Amount",
                "probability": "Fraud Probability",
                "decision": "Model Decision",
                "risk": "Risk Level",
                "threshold": "Detection Threshold",
            }
        )

        display_df["Fraud Probability"] = (
            display_df["Fraud Probability"] * 100
        ).round(2).astype(str) + "%"

        display_df["Detection Threshold"] = (
            display_df["Detection Threshold"] * 100
        ).round(0).astype(int).astype(str) + "%"

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True,
        )

        st.download_button(
            "Download Prediction History",
            data=display_df.to_csv(index=False).encode("utf-8"),
            file_name="fraudguard_prediction_history.csv",
            mime="text/csv",
            use_container_width=True,
        )

        st.write("")

        history_left, history_right = st.columns(2)

        history_left.metric(
            "Total Predictions",
            len(history),
        )

        history_right.metric(
            "Flagged Transactions",
            sum(
                item["decision"] == "Potential Fraud"
                for item in history
            ),
        )

        history_chart_df = pd.DataFrame(
            {
                "Decision": [
                    "Potential Fraud",
                    "Likely Genuine",
                ],
                "Count": [
                    sum(
                        item["decision"] == "Potential Fraud"
                        for item in history
                    ),
                    sum(
                        item["decision"] == "Likely Genuine"
                        for item in history
                    ),
                ],
            }
        )

        history_chart = px.bar(
            history_chart_df,
            x="Decision",
            y="Count",
            color="Decision",
            color_discrete_map={
                "Potential Fraud": "#df526b",
                "Likely Genuine": "#18a77b",
            },
            template="plotly_white",
        )

        history_chart.update_layout(
            height=300,
            showlegend=False,
            margin=dict(l=10, r=10, t=20, b=10),
        )

        st.plotly_chart(
            history_chart,
            use_container_width=True,
        )

    else:

        st.info(
            "No prediction records are available yet. Analyze your first "
            "transaction to create session history."
        )


# =========================================================
# 14. FRAUD ACADEMY
# =========================================================

with academy_tab:

    section_title(
        "Fraud Awareness and Learning Center",
        "Learn about payment fraud patterns and how machine learning supports detection.",
    )

    section_title(
        "Understanding Credit Card Fraud",
        "A quick introduction.",
    )

    st.write(
        "Credit card fraud involves unauthorized use of payment information. "
        "Fraud detection systems examine transaction patterns to identify "
        "potentially suspicious activity and help reduce financial losses."
    )

    section_title(
        "Common Types of Payment Fraud",
        "Examples of activity that payment security systems may investigate.",
    )

    fraud_type_columns = st.columns(3)

    fraud_types = [
        (
            "Card Information Theft",
            "Unauthorized use of stolen card details or compromised payment credentials.",
        ),
        (
            "Online Payment Fraud",
            "Unauthorized purchases made through compromised online payment information.",
        ),
        (
            "Suspicious Transactions",
            "Transactions that show unusual patterns compared with expected activity.",
        ),
    ]

    for column, item in zip(fraud_type_columns, fraud_types):

        with column:

            with st.container(border=True):

                st.markdown(f"**{item[0]}**")
                st.caption(item[1])

    section_title(
        "How the Machine Learning System Works",
        "A simplified view of the fraud detection workflow.",
    )

    workflow = [
        ("01", "Data Collection", "Transaction records are collected."),
        ("02", "Data Preparation", "Data quality and input features are prepared."),
        ("03", "Model Training", "Algorithms learn patterns from historical examples."),
        ("04", "Fraud Prediction", "The trained model estimates fraud probability."),
        ("05", "Risk Assessment", "A threshold helps flag transactions for review."),
    ]

    for number, title, description in workflow:

        with st.container(border=True):

            step_col, text_col = st.columns(
                [0.16, 0.84],
                vertical_alignment="center",
            )

            with step_col:
                st.markdown(f"### {number}")

            with text_col:
                st.markdown(f"**{title}**")
                st.caption(description)

    section_title(
        "Essential Machine Learning Concepts",
        "Understand the terms used when evaluating fraud detection systems.",
    )

    concepts = {
        "Precision": (
            "Precision measures how many transactions classified as "
            "fraudulent were actually fraudulent."
        ),
        "Recall": (
            "Recall measures how many actual fraudulent transactions "
            "were successfully detected."
        ),
        "False Positive": (
            "A genuine transaction incorrectly classified as fraudulent."
        ),
        "False Negative": (
            "A fraudulent transaction incorrectly classified as genuine."
        ),
        "Classification Threshold": (
            "A lower threshold may identify more possible fraud but can "
            "generate more false alarms. A higher threshold may reduce "
            "false alarms but can miss additional fraudulent transactions."
        ),
    }

    for concept, explanation in concepts.items():

        with st.expander(concept):
            st.write(explanation)

    section_title(
        "Essential Payment Safety Practices",
        "Simple steps that help protect payment information.",
    )

    safety_tips = [
        "Never share your PIN, OTP, or confidential payment credentials.",
        "Use trusted websites and secure payment platforms.",
        "Enable transaction alerts and notifications.",
        "Regularly review your payment account activity.",
        "Report unauthorized transactions to your bank immediately.",
    ]

    for tip in safety_tips:
        st.markdown(f"- {tip}")

    # -----------------------------------------------------
    # VISUAL GALLERY
    # -----------------------------------------------------

    section_title(
        "FraudGuard Visual Gallery",
        "Visual concepts related to secure payments and intelligent detection.",
    )

    gallery_items = [
        (
            "2.png",
            "Secure Payments",
            "Protecting digital transactions through safer payment practices.",
        ),
        (
            "3.png",
            "Data Protection",
            "Keeping sensitive payment information secure.",
        ),
        (
            "4.png",
            "Fraud Investigation",
            "Reviewing suspicious activity and identifying unusual patterns.",
        ),
        (
            "5.png",
            "AI-Powered Detection",
            "Using machine learning to estimate transaction risk.",
        ),
    ]

    gallery_columns = st.columns(2, gap="large")

    for index, (filename, title, description) in enumerate(gallery_items):

        with gallery_columns[index % 2]:

            with st.container(border=True):

                image_path = get_image_path(filename)

                if image_path:

                    try:

                        gallery_image = load_gallery_image(image_path)

                        st.image(
                            gallery_image,
                            use_container_width=True,
                        )

                    except Exception:

                        st.warning(
                            f"Could not display image: {filename}"
                        )

                else:

                    st.warning(
                        f"Image {filename} was not found in the images folder."
                    )

                st.markdown(
                    f"""
                    <div class="image-title">{escape(title)}</div>
                    <p class="image-description">
                        {escape(description)}
                    </p>
                    """,
                    unsafe_allow_html=True,
                )


# =========================================================
# 15. FOOTER
# =========================================================

st.markdown(
    """
    <div class="footer">
        <strong>FraudGuard</strong><br>
        AI-Powered Credit Card Fraud Detection Platform<br>
        End-to-End Machine Learning Project<br>
        Educational Prototype | Not a Production Banking System
    </div>
    """,
    unsafe_allow_html=True,
)
