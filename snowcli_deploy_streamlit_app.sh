#!/usr/bin/env bash
set -euo pipefail

# Deploy a Streamlit app to Snowflake using SnowCLI.
# It uploads the app files to a stage and creates/updates the Streamlit app object.

# Configurable via environment variables or defaults below.
CONNECTION=${CONNECTION:-talent_keypair}
DB=${DB:-CC_INSURANCE}
SCHEMA=${SCHEMA:-PUBLIC}
STAGE=${STAGE:-NOTEBOOKS}
APP_NAME=${APP_NAME:-INSURANCE_PRICING_UI}
PREFIX=${PREFIX:-streamlit_app/}   # path inside stage, must end with '/'
WAREHOUSE=${WAREHOUSE:-COMPUTE_WH}

# Local app entry file path and its name inside the stage
LOCAL_APP_FILE=${LOCAL_APP_FILE:-/Users/ccarrero/Documents/FCTO/Demos/end_2_end_ml_with_observability_dp/streamlit_app.py}
MAIN_FILE=${MAIN_FILE:-streamlit_app.py}
LOCAL_ENV_FILE=${LOCAL_ENV_FILE:-/Users/ccarrero/Documents/FCTO/Demos/end_2_end_ml_with_observability_dp/environment.yml}

if [[ ! -f "$LOCAL_APP_FILE" ]]; then
  echo "File not found: $LOCAL_APP_FILE" >&2
  exit 1
fi

if [[ ! -f "$LOCAL_ENV_FILE" ]]; then
  echo "File not found: $LOCAL_ENV_FILE" >&2
  exit 1
fi

echo "➡️  Ensuring stage ${DB}.${SCHEMA}.${STAGE} exists..."
snow sql --connection "$CONNECTION" -q "CREATE STAGE IF NOT EXISTS ${DB}.${SCHEMA}.${STAGE}"

# Absolute path resolution (handles ~, relative paths, etc.)
ABS_PATH=$(python3 - "$LOCAL_APP_FILE" <<'PY'
import os, sys
print(os.path.abspath(sys.argv[1]))
PY
)

ABS_ENV_PATH=$(python3 - "$LOCAL_ENV_FILE" <<'PY'
import os, sys
print(os.path.abspath(sys.argv[1]))
PY
)

echo "➡️  Uploading app files to @${DB}.${SCHEMA}.${STAGE}/${PREFIX}"
snow sql --connection "$CONNECTION" -q "PUT 'file://$ABS_PATH' @${DB}.${SCHEMA}.${STAGE}/${PREFIX} AUTO_COMPRESS=FALSE OVERWRITE=TRUE"
snow sql --connection "$CONNECTION" -q "PUT 'file://$ABS_ENV_PATH' @${DB}.${SCHEMA}.${STAGE}/${PREFIX} AUTO_COMPRESS=FALSE OVERWRITE=TRUE"

echo "➡️  Creating/Updating Streamlit app ${DB}.${SCHEMA}.${APP_NAME}"
snow sql --connection "$CONNECTION" -q "CREATE OR REPLACE STREAMLIT ${DB}.${SCHEMA}.${APP_NAME} FROM '@${DB}.${SCHEMA}.${STAGE}/${PREFIX}' MAIN_FILE = '${MAIN_FILE}' QUERY_WAREHOUSE = ${WAREHOUSE}"

echo "➡️  Fetching Streamlit app URL"
snow streamlit get-url "$APP_NAME" \
  --connection "$CONNECTION" \
  --database "$DB" \
  --schema "$SCHEMA"

echo "✅ Deployment complete"


