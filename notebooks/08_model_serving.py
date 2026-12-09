# Databricks notebook source
# MAGIC %md
# MAGIC # 08 · Model Serving: real-time endpoint for the champion model
# MAGIC **AI-Powered Field Service Prioritization** (synthetic data)
# MAGIC
# MAGIC Publishes the `champion` version as a REST endpoint, so another system (a dispatch app, a
# MAGIC planning tool) could score an order the moment it is created. The endpoint scales to zero
# MAGIC when idle, which keeps it within Free Edition limits. The test checks that the endpoint
# MAGIC returns the same probabilities as the batch scoring in notebook 05.

# COMMAND ----------

# MAGIC %pip install -U -q databricks-sdk mlflow scikit-learn==1.9.1

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import time

import mlflow
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import EndpointCoreConfigInput, ServedEntityInput

MODEL_NAME = "workspace.field_service.suspension_order_prioritizer"
ENDPOINT = "suspension-prioritizer"

mlflow.set_registry_uri("databricks-uc")
version = mlflow.MlflowClient().get_model_version_by_alias(MODEL_NAME, "champion").version
w = WorkspaceClient()

entity = ServedEntityInput(entity_name=MODEL_NAME, entity_version=version,
                           workload_size="Small", scale_to_zero_enabled=True)

if ENDPOINT in {e.name for e in w.serving_endpoints.list()}:
    w.serving_endpoints.update_config(name=ENDPOINT, served_entities=[entity])
else:
    w.serving_endpoints.create(name=ENDPOINT, config=EndpointCoreConfigInput(name=ENDPOINT, served_entities=[entity]))
print(f"Deploying {MODEL_NAME} version {version} to endpoint '{ENDPOINT}' (first deploy takes 10 to 20 minutes)")

# COMMAND ----------

# Wait until the endpoint is ready
for _ in range(80):
    st = w.serving_endpoints.get(ENDPOINT).state
    print(time.strftime("%H:%M:%S"), "ready:", st.ready, "| config:", st.config_update)
    if str(st.ready).endswith("READY") and str(st.config_update).endswith("NOT_UPDATING"):
        break
    time.sleep(30)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Test: score five orders of the latest plan and compare with the batch scores

# COMMAND ----------

import pandas as pd

model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@champion")
cols = list(model.feature_names_in_)

sample = spark.sql("""
    SELECT f.*, s.score AS batch_score
    FROM workspace.field_service.gold_order_features f
    JOIN workspace.field_service.gold_order_scores s USING (order_id)
    WHERE s.created_date = (SELECT MAX(created_date) FROM workspace.field_service.gold_order_scores)
    ORDER BY s.week_rank
    LIMIT 5
""").toPandas()

X = sample[cols].copy()
cat_cols = list(model.named_steps["prep"].transformers_[1][2])   # decimals from Delta arrive as object dtype
num = [c for c in cols if c not in cat_cols]
X[num] = X[num].astype(float)
records = X.astype(object).where(pd.notnull(X), None).to_dict("records")   # JSON has no NaN

resp = w.serving_endpoints.query(name=ENDPOINT, dataframe_records=records)
p_endpoint = [p[1] if isinstance(p, list) else p.get("1", p) for p in resp.predictions]

check = pd.DataFrame({"order_id": sample.order_id,
                      "p_endpoint": p_endpoint,
                      "p_batch": sample.batch_score}).round(4)
check["match"] = (check.p_endpoint - check.p_batch).abs() < 1e-3
display(check)
assert check["match"].all(), "Endpoint and batch scores differ"
print("Endpoint scores match the batch scores")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Cost control
# MAGIC The endpoint scales to zero when idle. To remove it completely, uncomment and run:

# COMMAND ----------

# w.serving_endpoints.delete(ENDPOINT)
