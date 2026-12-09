# Databricks notebook source
# MAGIC %md
# MAGIC # 05 · Weekly batch scoring with explanations
# MAGIC **AI-Powered Field Service Prioritization** (synthetic data)
# MAGIC
# MAGIC Loads the `champion` model from Unity Catalog, scores every order in each weekly plan of
# MAGIC the test period, ranks them, and stores the three main reasons behind each score.
# MAGIC The reasons come straight from the model (coefficient × feature value), so the dashboard
# MAGIC and the GenAI assistant can explain a priority without inventing anything.

# COMMAND ----------

# MAGIC %pip install -U -q mlflow scikit-learn==1.9.1

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import mlflow
import numpy as np
import pandas as pd
from scipy import sparse

CATALOG, SCHEMA = "workspace", "field_service"
T = lambda name: f"{CATALOG}.{SCHEMA}.{name}"
MODEL_NAME = T("suspension_order_prioritizer")
K = 120
SCORE_FROM = "2025-07-01"          # weeks the model never saw during training

mlflow.set_registry_uri("databricks-uc")
model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@champion")
prep, clf = model.named_steps["prep"], model.named_steps["clf"]
NUM = list(prep.transformers_[0][2])
CAT = list(prep.transformers_[1][2])
print(f"Loaded {MODEL_NAME}@champion: {type(clf).__name__}, {len(NUM) + len(CAT)} input features")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1 · Score each weekly plan
# MAGIC At planning time nobody knows which customers will pay first, so every order is scored.

# COMMAND ----------

df = spark.sql(f"""
    SELECT f.*, a.route_id
    FROM {T('gold_order_features')} f
    JOIN {T('silver_accounts')} a USING (account_id)
    WHERE f.created_date >= '{SCORE_FROM}'
""").toPandas()
df[NUM] = df[NUM].astype(float)

df["score"] = model.predict_proba(df[NUM + CAT])[:, 1]
df["week_rank"] = df.groupby("created_date")["score"].rank(ascending=False, method="first").astype(int)
df["in_weekly_plan"] = df["week_rank"] <= K
df["priority_tier"] = pd.cut(df["score"], [-1, 0.30, 0.50, 2], labels=["C · verify access first", "B · medium", "A · high"]).astype(str)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2 · Top reasons per order
# MAGIC For a logistic regression, each feature's contribution to the log-odds is its coefficient
# MAGIC times its (standardized) value. Negative contributions lower the chance of execution.

# COMMAND ----------

LABELS = {
    "n_incidents_6m": "read incidents in the last 6 months",
    "n_incidents_12m": "read incidents in the last 12 months",
    "incident_rate_6m": "share of reads with incidents (6 months)",
    "last_read_incident": "last meter read had an incident",
    "days_since_last_incident": "days since the last read incident",
    "n_meter_buried_6m": "times the meter was reported buried (6 months)",
    "n_meter_not_found_6m": "times the meter was not found (6 months)",
    "n_blocked_by_vehicle_6m": "times the meter was blocked by a vehicle (6 months)",
    "n_no_access_6m": "times there was no access to the meter (6 months)",
    "n_dog_6m": "times a dog prevented access (6 months)",
    "prior_visits": "previous suspension visits",
    "prior_failures": "previous failed suspension visits",
    "prior_failure_rate": "share of previous visits that failed",
    "last_visit_failed": "the last suspension visit failed",
    "meter_age_years": "meter age in years",
    "replaced_before_order": "meter was replaced and relocated",
    "debt_amount_usd": "outstanding debt (USD)",
    "days_past_due": "days past due",
    "tenure_years": "years as a customer",
    "has_active_payment_plan": "has an active payment plan",
    "n_reads_6m": "meter reads in the last 6 months",
}

FLAGS = {"last_read_incident", "last_visit_failed", "replaced_before_order", "has_active_payment_plan"}

def readable(feature: str, row: pd.Series) -> str:
    kind, name = feature.split("__", 1)
    if kind == "cat":
        col = next(c for c in CAT if name.startswith(c + "_"))
        return f"{col.replace('_', ' ')}: {name[len(col) + 1:].replace('_', ' ')}"
    value = row[name]
    if pd.isna(value):
        shown = "n/a"
    elif name in FLAGS:
        shown = "yes" if value else "no"
    elif "rate" in name:
        shown = f"{value:.0%}"
    else:
        shown = f"{value:,.0f}"
    return f"{LABELS.get(name, name)}: {shown}"

MIN_EFFECT = 0.10                                         # ignore tiny effects (log-odds)

if hasattr(clf, "coef_"):
    Xt = prep.transform(df[NUM + CAT])
    Xt = Xt.toarray() if sparse.issparse(Xt) else Xt
    contrib = Xt * clf.coef_[0]
    contrib = contrib - contrib.mean(axis=0)               # relative to the average order
    names = prep.get_feature_names_out()
    order = np.argsort(contrib, axis=1)                      # most negative first
    reasons = []
    for i, row in df.iterrows():
        idx = order[i]
        # a category counts as a reason only if this order actually has it
        valid = lambda j: not names[j].startswith("cat__") or Xt[i, j] > 0
        neg = [j for j in idx if contrib[i, j] < -MIN_EFFECT and valid(j)][:3]
        pos = [j for j in idx[::-1] if contrib[i, j] > MIN_EFFECT and valid(j)][:3]
        reasons.append({
            "risk_reasons": [readable(names[j], row) for j in neg],
            "favorable_reasons": [readable(names[j], row) for j in pos],
        })
    df["risk_reasons"] = [r["risk_reasons"] for r in reasons]
    df["favorable_reasons"] = [r["favorable_reasons"] for r in reasons]
else:
    df["risk_reasons"] = [[] for _ in range(len(df))]
    df["favorable_reasons"] = [[] for _ in range(len(df))]
    print("Champion is not linear: reasons skipped (use SHAP for tree models)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3 · Save the scored plans

# COMMAND ----------

cols = ["order_id", "account_id", "created_date", "municipality", "route_id", "meter_location",
        "debt_amount_usd", "days_past_due", "n_incidents_6m", "prior_failures",
        "score", "week_rank", "in_weekly_plan", "priority_tier", "risk_reasons", "favorable_reasons"]
out = spark.createDataFrame(df[cols])
out.write.mode("overwrite").option("overwriteSchema", True).saveAsTable(T("gold_order_scores"))
spark.sql(f"COMMENT ON TABLE {T('gold_order_scores')} IS "
          "'Weekly scored suspension plans with model-based reasons (synthetic data)'")
print(f"gold_order_scores: {out.count():,} scored orders across {df.created_date.nunique()} weekly plans")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4 · A supervisor's view of the latest week

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT week_rank, order_id, municipality, route_id, meter_location,
# MAGIC        ROUND(score, 3) AS p_executed, priority_tier, risk_reasons
# MAGIC FROM workspace.field_service.gold_order_scores
# MAGIC WHERE created_date = (SELECT MAX(created_date) FROM workspace.field_service.gold_order_scores)
# MAGIC ORDER BY week_rank
# MAGIC LIMIT 20

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5 · Global view: which factors weigh most in the model

# COMMAND ----------

if hasattr(clf, "coef_"):
    weights = (pd.DataFrame({"feature": prep.get_feature_names_out(), "coefficient": clf.coef_[0]})
                 .assign(effect=lambda d: np.where(d.coefficient > 0, "raises execution", "lowers execution"),
                         abs_coef=lambda d: d.coefficient.abs())
                 .sort_values("abs_coef", ascending=False).drop(columns="abs_coef"))
    spark.createDataFrame(weights).write.mode("overwrite").option("overwriteSchema", True) \
         .saveAsTable(T("gold_model_coefficients"))
    display(weights.head(15))
