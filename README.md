# Insurance Dynamic Pricing - End-to-End ML with Snowflake

This repository contains a Jupyter notebook (`INSURANCE_DYNAMIC_PRICING.ipynb`) and a companion Streamlit app (`streamlit_app.py`) that demonstrate an end-to-end machine learning workflow for dynamic pricing in a home insurance context, fully powered by Snowflake Snowpark, Feature Store, and Model Registry.

![App screenshot](img/app.png)

## What the notebook does

The notebook walks through the full lifecycle:

1. Data generation and staging
   - Creates large synthetic home-insurance policy data with realistic risk drivers.
   - Writes three versioned raw tables (`INSURANCE_RAW_V1/2/3`) and a master table (`INSURANCE_RAW`).

2. Feature engineering with Snowpark and Feature Store
   - Builds engineered features (seasonality, risk indices, interaction terms).
   - Registers an `Entity` for policies and a `FeatureView` (`FV_INSURANCE_PRICING`, version `V_1`) that keeps features fresh as new rows land in `INSURANCE_RAW`.

3. Dataset materialization
   - Generates training datasets from the Feature View (e.g., `INS_PRICING_TRAIN` `V_1`, `V2`, `V3`).

4. Modeling and evaluation (XGBoost)
   - Trains an `XGBRegressor` wrapped in an sklearn `Pipeline` with preprocessing.
   - Reports metrics (MAE, RMSE, R2, MedAE, MAPE, Bias) on train/test splits.
   - Optionally runs hyperparameter tuning using Snowflake ML `tune.Tuner` (Bayesian search).

5. Model registration and governance
   - Logs models and metrics to Snowflake ML Model Registry (`XGBoost` with versions like `V1`, `V1_hpo`, `V2`, ...).
   - Compares versions by metrics and promotes the best version as default.

6. Batch inference and predictions table
   - Runs inference against the Feature View dataframe using the default model.
   - Upserts predictions into a persistent `PREDICTIONS` table with iteration-specific columns (`RAW1_PREDICTION`, `RAW2_PREDICTION`, `RAW3_PREDICTION`).

7. Continuous learning loop
   - Appends new data to `INSURANCE_RAW`, regenerates datasets, retrains models, re-registers, promotes best, and re-infers.

## Streamlit app (`streamlit_app.py`)

The app connects to the Snowflake Model Registry in your active session to:
- Display all registered versions of a selected model (default `XGBoost`) with key metrics.
- Let a user enter policy parameters, compute engineered features (mirrors the notebook logic), and generate predictions from one or more model versions.

## Requirements

Environment is defined in `environment.yml`. Ensure your Snowflake account/session has:
- A warehouse (e.g., `COMPUTE_WH`).
- Privileges to create schema `INSURANCE_PRICING_DEMO` (or update the schema name in the notebook).
- Snowflake ML and Streamlit features enabled in your account.

## How to run

1. Create a database to hold your schema (CC_INSURANCE as example)

2. Run the notebook
   - Click on Notebooks - > Import .ipynb file and select `INSURANCE_DYNAMIC_PRICING.ipynb`
   - Execute cells top-to-bottom.

3. Launch the Streamlit app (from within Snowflake or locally if configured)
   ```bash
   streamlit run streamlit_app.py
   ```

## Key artifacts created
- Tables: `INSURANCE_RAW_V1`, `INSURANCE_RAW_V2`, `INSURANCE_RAW_V3`, `INSURANCE_RAW`, `PREDICTIONS`.
- Feature Store: `Entity` (`POLICY_ENT`), `FeatureView` (`FV_INSURANCE_PRICING` `V_1`).
- Datasets: `INS_PRICING_TRAIN` (`V_1`, `V2`, `V3`).
- Registry: Model `XGBoost` with multiple versions, metrics stored and default version promoted.

## Notes
- The notebook uses Snowpark to generate data, engineer features, and run inference in-database.
- Training runs locally against pandas materializations of Feature Store datasets.
- The app expects the Model Registry to contain the `XGBoost` model with versions created by the notebook.