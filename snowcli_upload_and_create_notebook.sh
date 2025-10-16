#!/usr/bin/env bash
set -euo pipefail

# One-shot script: upload a local .ipynb to a stage and create a Snowflake Notebook from it
# Uses a SnowCLI connection profile (e.g., connections.talent_keypair_dev)

CONNECTION=${CONNECTION:-talent_keypair}
DB=${DB:-CC_INSURANCE}
SCHEMA=${SCHEMA:-PUBLIC}
STAGE=${STAGE:-NOTEBOOKS}
PREFIX=${PREFIX:-notebooks/}
LOCAL_NOTEBOOK_PATH=${1:-/Users/ccarrero/Documents/FCTO/Demos/end_2_end_ml_with_observability_dp/INSURANCE_DYNAMIC_PRICING.ipynb}
NOTEBOOK_NAME=${NOTEBOOK_NAME:-INSURANCE_DYNAMIC_PRICING}

if [[ ! -f "$LOCAL_NOTEBOOK_PATH" ]]; then
  echo "File not found: $LOCAL_NOTEBOOK_PATH" >&2
  exit 1
fi

echo "➡️  Ensuring stage ${DB}.${SCHEMA}.${STAGE} exists..."
snow sql --connection "$CONNECTION" -q "CREATE STAGE IF NOT EXISTS ${DB}.${SCHEMA}.${STAGE}"

ABS_PATH=$(python3 - "$LOCAL_NOTEBOOK_PATH" <<'PY'
import os, sys
print(os.path.abspath(sys.argv[1]))
PY
)

echo "➡️  Uploading notebook to @${DB}.${SCHEMA}.${STAGE}/${PREFIX}"
snow sql --connection "$CONNECTION" -q "PUT 'file://$ABS_PATH' @${DB}.${SCHEMA}.${STAGE}/${PREFIX} AUTO_COMPRESS=FALSE OVERWRITE=TRUE"

STAGED_FILE="@${DB}.${SCHEMA}.${STAGE}/${PREFIX}$(basename "$LOCAL_NOTEBOOK_PATH")"

echo "➡️  Creating Snowflake Notebook ${NOTEBOOK_NAME} from ${STAGED_FILE}"
snow notebook create "$NOTEBOOK_NAME" \
  -f "$STAGED_FILE" \
  --connection "$CONNECTION" \
  --database "$DB" \
  --schema "$SCHEMA"

echo "➡️  Fetching Notebook URL"
snow notebook get-url "$NOTEBOOK_NAME" \
  --connection "$CONNECTION" \
  --database "$DB" \
  --schema "$SCHEMA"

echo "✅ Done"


