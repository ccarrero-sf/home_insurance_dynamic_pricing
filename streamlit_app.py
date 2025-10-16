
import math
from typing import Dict, List, Any

import pandas as pd
import streamlit as st

from snowflake.snowpark.context import get_active_session
from snowflake.snowpark import functions as F
from snowflake.snowpark import Session
from snowflake.snowpark.types import DecimalType, DoubleType, FloatType
from snowflake.ml.registry import Registry


# ------------------------------
# Helpers
# ------------------------------

@st.cache_resource(show_spinner=False)
def get_session() -> Session:
    return get_active_session()


@st.cache_resource(show_spinner=False)
def get_registry(_session: Session, database_name: str, schema_name: str) -> Registry:
    return Registry(session=_session, database_name=database_name, schema_name=schema_name)


def compute_engineered_features(base_inputs: Dict[str, Any]) -> Dict[str, Any]:
    # Categorical passthrough
    product = "HOME"
    region = str(base_inputs["REGION"]).upper()
    channel = str(base_inputs["CHANNEL"]).upper()
    credit_tier = str(base_inputs["CREDIT_TIER"]).upper()
    occupancy = str(base_inputs["OCCUPANCY"]).upper()

    # Numeric base
    month = int(base_inputs["MONTH"])  # 1-12
    age = int(base_inputs["AGE"])  # 18-85
    tenure_years = float(base_inputs["TENURE_YEARS"])  # >=0
    prior_claims_3y = int(base_inputs["PRIOR_CLAIMS_3Y"])  # >=0
    home_age = float(base_inputs["HOME_AGE"])  # >=0
    home_value = float(base_inputs["HOME_VALUE"])  # >=0
    safety_features = int(base_inputs["SAFETY_FEATURES"])  # >=0
    coverage_limit = float(base_inputs["COVERAGE_LIMIT"])  # >0
    deductible = float(base_inputs["DEDUCTIBLE"])  # >0

    loyalty_flag = 1 if tenure_years >= 3 else 0

    # Engineered features (mirror notebook logic)
    month_sin = math.sin(2 * math.pi * month / 12.0)
    month_cos = math.cos(2 * math.pi * month / 12.0)
    exposure = 1.0
    age_risk = max(0.0, min(2.0, (85.0 - float(age)) / 50.0))
    credit_risk_map = {"A": 0.0, "B": 0.2, "C": 0.5, "D": 0.9}
    credit_risk = credit_risk_map.get(credit_tier, 0.5)
    home_sev_proxy = float(home_value) * (1.0 + 0.01 * float(home_age))
    home_value_x_sfty = float(home_value) / (1.0 + float(max(0, safety_features)))
    is_home = 1

    # Expected loss components (mirror notebook synthetic generation)
    winter_flag = 1.0 if month in (12, 1, 2) else 0.0
    credit_c = 1.0 if credit_tier == "C" else 0.0
    credit_d = 1.0 if credit_tier == "D" else 0.0
    region_ne = 1.0 if region == "NORTHEAST" else 0.0
    region_se = 1.0 if region == "SOUTHEAST" else 0.0
    channel_online = 1.0 if channel == "ONLINE" else 0.0

    log_lambda = (
        -1.2
        + 0.015 * (85 - age)
        + 0.25 * credit_d
        + 0.12 * credit_c
        + 0.05 * prior_claims_3y
        + 0.1 * region_ne
        + 0.08 * region_se
        + 0.03 * channel_online
        + 0.02 * winter_flag
        + 0.002 * float(home_age)
        - 0.06 * float(safety_features)
        - 0.03 * float(loyalty_flag)
    )
    lam = math.exp(log_lambda)

    log_mu = (
        8.5
        + 0.000002 * float(home_value)
        + 0.3 * (float(coverage_limit) / 1_000_000.0)
        - 0.0004 * float(deductible)
        + 0.05 * float(prior_claims_3y)
        + 0.05 * credit_d
    )
    mu = math.exp(log_mu)
    expected_loss = lam * mu

    # Company margin and geography factors (mirror notebook)
    margin = (1.10 if channel == "AGENT" else 1.07) * (0.97 if loyalty_flag == 1 else 1.0)
    geo_factor = (
        1.05 if region == "NORTHEAST" else
        1.04 if region == "SOUTHEAST" else
        1.00 if region == "MIDWEST" else
        1.03 if region == "SOUTHWEST" else 1.02
    )
    premium = max(200.0, expected_loss * margin * geo_factor)

    return {
        # identifiers
        "POLICY_ID": "UI_0000001",
        # categorical
        "PRODUCT": product,
        "REGION": region,
        "CHANNEL": channel,
        "CREDIT_TIER": credit_tier,
        "OCCUPANCY": occupancy,
        # numeric raw
        "MONTH": float(month),
        "AGE": float(age),
        "TENURE_YEARS": float(tenure_years),
        "PRIOR_CLAIMS_3Y": float(prior_claims_3y),
        "LOYALTY_FLAG": float(loyalty_flag),
        "HOME_AGE": float(home_age),
        "HOME_VALUE": float(home_value),
        "SAFETY_FEATURES": float(safety_features),
        "COVERAGE_LIMIT": float(coverage_limit),
        "DEDUCTIBLE": float(deductible),
        # engineered
        "MONTH_SIN": float(month_sin),
        "MONTH_COS": float(month_cos),
        "EXPOSURE": float(exposure),
        "AGE_RISK": float(age_risk),
        "CREDIT_RISK": float(credit_risk),
        "HOME_SEV_PROXY": float(home_sev_proxy),
        "HOME_VALUE_X_SFTY": float(home_value_x_sfty),
        "IS_HOME": float(is_home),
        "EXPECTED_LOSS": float(expected_loss),
        # target (included to satisfy model signature validation; ignored by pipeline)
        "PREMIUM": float(premium),
    }


def build_single_row_df(session: Session, features: Dict[str, Any]) -> Any:
    ordered_cols: List[str] = [
        # identifiers
        "POLICY_ID",
        # categorical
        "PRODUCT", "REGION", "CHANNEL", "CREDIT_TIER", "OCCUPANCY",
        # numeric
        "MONTH", "AGE", "TENURE_YEARS", "PRIOR_CLAIMS_3Y", "LOYALTY_FLAG",
        "HOME_AGE", "HOME_VALUE", "SAFETY_FEATURES", "COVERAGE_LIMIT", "DEDUCTIBLE",
        # engineered
        "MONTH_SIN", "MONTH_COS", "EXPOSURE", "AGE_RISK", "CREDIT_RISK",
        "HOME_SEV_PROXY", "HOME_VALUE_X_SFTY", "IS_HOME", "EXPECTED_LOSS",
        # target
        "PREMIUM",
    ]
    row = {c: features[c] for c in ordered_cols}
    pdf = pd.DataFrame([row])
    df = session.create_dataframe(pdf)

    # Ensure correct dtypes to satisfy model signature validation
    int_cols = [
        "MONTH", "AGE", "PRIOR_CLAIMS_3Y", "LOYALTY_FLAG", "SAFETY_FEATURES", "IS_HOME"
    ]
    float_cols = [
        "TENURE_YEARS", "HOME_AGE", "HOME_VALUE", "COVERAGE_LIMIT", "DEDUCTIBLE",
        "MONTH_SIN", "MONTH_COS", "EXPOSURE", "AGE_RISK", "CREDIT_RISK",
        "HOME_SEV_PROXY", "HOME_VALUE_X_SFTY", "EXPECTED_LOSS", "PREMIUM"
    ]

    for col in int_cols:
        if col in df.schema.names:
            df = df.with_column(col, F.col(col).cast("INTEGER"))
    for col in float_cols:
        if col in df.schema.names:
            df = df.with_column(col, F.col(col).cast("DOUBLE"))
    return df.select(*ordered_cols)


def _resolve_model(reg: Registry, model_name: str):
    try:
        return reg.get_model(model_name)
    except Exception:
        pass
    try:
        return reg.get_model(model_name.upper())
    except Exception:
        pass
    try:
        return reg.get_model(model_name.lower())
    except Exception:
        return None


def _extract_version_names(versions_df: pd.DataFrame) -> List[str]:
    for col in ["name", "version_name", "VERSION_NAME", "VERSION", "NAME"]:
        if col in versions_df.columns:
            vals = list(versions_df[col])
            return [str(v) for v in vals]
    return []


def model_versions_with_metrics(reg: Registry, model_name: str) -> pd.DataFrame:
    model = _resolve_model(reg, model_name)
    if model is None:
        return pd.DataFrame(columns=[
            "model", "version", "is_default", "mae_test", "rmse_test", "r2_te", "mape_test"
        ])

    versions_df = model.show_versions()  # pandas DataFrame
    records = []
    default_name = None
    try:
        default_name = model.default.version_name
    except Exception:
        default_name = None

    for version_name in _extract_version_names(versions_df):
        mv = model.version(version_name)
        def metric(m: str) -> Any:
            try:
                return mv.get_metric(m)
            except Exception:
                return None
        records.append({
            "model": model_name,
            "version": version_name,
            "is_default": version_name == default_name,
            "mae_test": metric("mae_test"),
            "rmse_test": metric("rmse_test"),
            "r2_te": metric("r2_te"),
            "mape_test": metric("mape_test"),
        })
    return pd.DataFrame.from_records(records)


def run_predictions_for_versions(reg: Registry, model_name: str, versions: List[str], input_df) -> pd.DataFrame:
    rows = []
    for v in versions:
        mv = reg.get_model(model_name).version(v)
        try:
            res = mv.run(input_df, function_name="predict")
            # Avoid SQL identifier issues by resolving the prediction column in pandas
            pdf = res.to_pandas()
            pred_col = None
            for c in list(pdf.columns):
                norm = str(c).strip('"').lower()
                if norm == "output_feature_0":
                    pred_col = c
                    break
            if pred_col is None and len(pdf.columns) == 1:
                pred_col = pdf.columns[0]
            if pred_col is None:
                raise ValueError(f"Prediction column not found. Columns: {list(pdf.columns)}")
            val = float(pdf[pred_col].iloc[0])
            rows.append({"model": model_name, "version": v, "prediction": val})
        except Exception as e:
            rows.append({"model": model_name, "version": v, "prediction": None, "error": str(e)})
    return pd.DataFrame(rows)


# ------------------------------
# UI
# ------------------------------

st.set_page_config(page_title="Insurance Dynamic Pricing (Snowflake Streamlit)", layout="wide")
st.title("Insurance Dynamic Pricing")
st.caption("Explore registered models, view metrics, and generate predictions from user-selected parameters.")

session = get_session()
db_default = session.get_current_database()
sc_default = session.get_current_schema()

coldb, colsc, colm = st.columns(3)
with coldb:
    registry_db = st.text_input("Registry database", value=db_default)
with colsc:
    registry_schema = st.text_input("Registry schema", value="INSURANCE_PRICING_DEMO")
with colm:
    model_name = st.text_input("Model name", value="XGBoost")

reg = get_registry(session, registry_db, registry_schema)

with st.expander("Models and performance metrics", expanded=True):
    # Show metrics for selected model; else list all models.
    df_metrics = model_versions_with_metrics(reg, model_name)
    if df_metrics.empty:
        st.info("No metrics for 'XGBoost'. Showing all models registered (names only).")
        try:
            all_models = reg.show_models()
            st.dataframe(all_models)
        except Exception:
            st.write("No models found in registry.")
    else:
        st.dataframe(df_metrics.sort_values(["model", "is_default"], ascending=[True, False]), use_container_width=True)


st.subheader("Prediction inputs")

with st.form("inputs_form"):
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        region = st.selectbox("Region", ["NORTHEAST", "SOUTHEAST", "MIDWEST", "SOUTHWEST", "WEST"], index=0)
        channel = st.selectbox("Channel", ["AGENT", "ONLINE", "PARTNER"], index=0)
        credit_tier = st.selectbox("Credit tier", ["A", "B", "C", "D"], index=1)
        occupancy = st.selectbox("Occupancy", ["PRIMARY", "SECONDARY", "RENTAL"], index=0)

    with col2:
        age = st.slider("Age", min_value=18, max_value=85, value=45, step=1)
        month = st.slider("Month", min_value=1, max_value=12, value=6, step=1)
        tenure_years = st.slider("Tenure (years)", min_value=0.0, max_value=30.0, value=5.0, step=0.5)
        prior_claims_3y = st.slider("Prior claims (3y)", min_value=0, max_value=5, value=0, step=1)

    with col3:
        home_age = st.slider("Home age", min_value=0, max_value=120, value=30, step=1)
        home_value = st.number_input("Home value", min_value=50000.0, max_value=2_000_000.0, value=300_000.0, step=10_000.0, format="%0.0f")
        safety_features = st.slider("Safety features (count)", min_value=0, max_value=3, value=1, step=1)

    with col4:
        coverage_limit = st.number_input("Coverage limit", min_value=50_000.0, max_value=2_000_000.0, value=300_000.0, step=10_000.0, format="%0.0f")
        deductible = st.number_input("Deductible", min_value=100.0, max_value=5000.0, value=500.0, step=50.0, format="%0.0f")

    # Resolve versions list for picker (default to default version)
    available_versions: List[str] = []
    default_version: str = ""
    try:
        m = _resolve_model(reg, model_name)
        if m is not None:
            versions_df = m.show_versions()
            available_versions = _extract_version_names(versions_df)
            try:
                default_version = m.default.name
            except Exception:
                default_version = available_versions[0] if available_versions else ""
        else:
            available_versions = []
            default_version = ""
    except Exception:
        available_versions = []
        default_version = ""

    selected_versions = st.multiselect(
        "Select model versions to run",
        options=available_versions,
        default=[default_version] if default_version else []
    )

    submitted = st.form_submit_button("Predict")

if submitted:
    base_inputs = {
        "REGION": region,
        "CHANNEL": channel,
        "CREDIT_TIER": credit_tier,
        "OCCUPANCY": occupancy,
        "MONTH": month,
        "AGE": age,
        "TENURE_YEARS": tenure_years,
        "PRIOR_CLAIMS_3Y": prior_claims_3y,
        "HOME_AGE": home_age,
        "HOME_VALUE": home_value,
        "SAFETY_FEATURES": safety_features,
        "COVERAGE_LIMIT": coverage_limit,
        "DEDUCTIBLE": deductible,
    }

    features = compute_engineered_features(base_inputs)

    with st.expander("Computed features", expanded=False):
        st.json(features)

    input_df = build_single_row_df(session, features)

    if not selected_versions:
        st.warning("Please select at least one model version.")
    else:
        results_df = run_predictions_for_versions(reg, model_name, selected_versions, input_df)
        # Include the computed PREMIUM from inputs for comparison
        results_df["PREMIUM"] = features["PREMIUM"]
        st.subheader("Predictions")
        st.dataframe(results_df, use_container_width=True)


