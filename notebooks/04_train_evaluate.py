# Databricks notebook source
# MAGIC %md
# MAGIC # 04 · Train, evaluate and register the model
# MAGIC **AI-Powered Field Service Prioritization** (synthetic data)
# MAGIC
# MAGIC * **Question:** which suspension orders in this week's plan are most likely to be executed?
# MAGIC * **Split by time:** train before Apr 2025, validate Apr to Jun 2025 (model selection),
# MAGIC   test Jul to Dec 2025 (reporting only; never used to choose a model or a champion version).
# MAGIC * **Business metric:** Precision@K and Recall@K per weekly plan, where K is crew capacity.
# MAGIC * **Baselines:** current practice (highest debt first) and a simple incident rule.
# MAGIC * Every run is tracked in MLflow and the final model is registered in Unity Catalog.

# COMMAND ----------

# MAGIC %pip install -U -q mlflow scikit-learn==1.9.1

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CATALOG, SCHEMA = "workspace", "field_service"
T = lambda name: f"{CATALOG}.{SCHEMA}.{name}"
MODEL_NAME = T("suspension_order_prioritizer")
K = 120                                   # orders the crews can attempt per week
VAL_START, TEST_START = pd.Timestamp("2025-04-01"), pd.Timestamp("2025-07-01")

user = spark.sql("SELECT current_user()").first()[0]
mlflow.set_experiment(f"/Users/{user}/field-service-prioritization/suspension_prioritization")
mlflow.set_registry_uri("databricks-uc")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1 · Training set: features joined to labels, dispatched orders only

# COMMAND ----------

df = spark.sql(f"""
    SELECT f.*, l.is_executed
    FROM {T('gold_order_features')} f
    JOIN {T('gold_order_labels')} l USING (order_id)
    WHERE l.is_dispatched
""").toPandas()
df["created_date"] = pd.to_datetime(df["created_date"])

# account_type is left out: it is derived from property_type (commercial in both), so it only duplicated a signal
CAT = ["municipality", "property_type", "meter_location"]
NUM = [c for c in df.columns if c not in CAT + ["order_id", "account_id", "created_date", "is_executed", "account_type"]]
df[NUM] = df[NUM].astype(float)

train = df[df.created_date < VAL_START]
val = df[(df.created_date >= VAL_START) & (df.created_date < TEST_START)]
test = df[df.created_date >= TEST_START]
print(f"train {len(train):,} | val {len(val):,} | test {len(test):,} | features {len(NUM) + len(CAT)}")
print(f"execution rate  train {train.is_executed.mean():.1%} | val {val.is_executed.mean():.1%} | test {test.is_executed.mean():.1%}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2 · Business metrics

# COMMAND ----------

def weekly_metrics(frame: pd.DataFrame, score: np.ndarray, k: int = K) -> dict:
    """Precision@K and Recall@K averaged over weekly plans, plus executed visits per week."""
    d = frame[["created_date", "is_executed"]].assign(score=score)
    top = d.sort_values("score", ascending=False).groupby("created_date").head(k)
    hits = top.groupby("created_date").is_executed.sum()
    total = d.groupby("created_date").is_executed.sum()
    sizes = top.groupby("created_date").size()
    return {
        f"precision_at_{k}": float((hits / sizes).mean()),
        f"recall_at_{k}": float((hits / total).mean()),
        "executed_per_week": float(hits.mean()),
        "auc": float(roc_auc_score(d.is_executed, d.score)) if d.score.nunique() > 1 else 0.5,
    }

def rule_score(frame):
    """Simple, explainable rule: fewer recent incidents and failed visits first."""
    return -(frame.n_incidents_6m + 2 * frame.prior_failures + frame.last_read_incident)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3 · Baselines and candidate models on the validation period

# COMMAND ----------

def preprocessor(scale: bool):
    num = [("impute", SimpleImputer(strategy="median"))] + ([("scale", StandardScaler())] if scale else [])
    return ColumnTransformer([
        ("num", Pipeline(num), NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
    ])

candidates = {
    "logistic_regression": Pipeline([("prep", preprocessor(True)),
                                     ("clf", LogisticRegression(max_iter=2000, C=0.5))]),
    "gradient_boosting":   Pipeline([("prep", preprocessor(False)),
                                     ("clf", HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                                                            max_leaf_nodes=31, random_state=0))]),
}

results = {}
with mlflow.start_run(run_name="baselines_validation"):
    for name, s in {"debt_first": val.debt_amount_usd.values, "incident_rule": rule_score(val).values}.items():
        m = weekly_metrics(val, s)
        mlflow.log_metrics({f"{name}_{k}": v for k, v in m.items()})
        results[name] = m

for name, pipe in candidates.items():
    with mlflow.start_run(run_name=f"{name}_validation"):
        pipe.fit(train[NUM + CAT], train.is_executed)
        m = weekly_metrics(val, pipe.predict_proba(val[NUM + CAT])[:, 1])
        mlflow.log_params({"model": name, "k": K, "train_rows": len(train)})
        mlflow.log_metrics(m)
        results[name] = m

display(pd.DataFrame(results).T.round(3))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4 · Retrain the best model on train + validation, evaluate once on test, register

# COMMAND ----------

best = max(candidates, key=lambda n: results[n][f"precision_at_{K}"])
print(f"Selected model: {best}")
trainval = pd.concat([train, val])
final = candidates[best].fit(trainval[NUM + CAT], trainval.is_executed)

test_scores = final.predict_proba(test[NUM + CAT])[:, 1]
test_results = {
    "debt_first (current practice)": weekly_metrics(test, test.debt_amount_usd.values),
    "incident_rule": weekly_metrics(test, rule_score(test).values),
    best: weekly_metrics(test, test_scores),
}

with mlflow.start_run(run_name=f"{best}_final") as run:
    mlflow.log_params({"model": best, "k": K, "train_rows": len(trainval),
                       "train_end": str(TEST_START.date()), "data": "synthetic"})
    mlflow.log_metrics({f"test_{k}": v for k, v in test_results[best].items()})
    mlflow.log_metrics({f"test_debt_first_{k}": v for k, v in test_results["debt_first (current practice)"].items()})
    # pyfunc_predict_fn makes the served model return probabilities [p_fail, p_executed], not 0/1 labels
    sig = infer_signature(test[NUM + CAT].head(100), final.predict_proba(test[NUM + CAT].head(100)))
    info = mlflow.sklearn.log_model(final, name="model", signature=sig,
                                    input_example=test[NUM + CAT].head(5),
                                    pyfunc_predict_fn="predict_proba",
                                    registered_model_name=MODEL_NAME)

# Champion / challenger, decided on the validation period only (the test period is never used to choose).
# Both configurations are fitted on the training period and compared on validation with the same metric.
from sklearn.base import clone

client = mlflow.MlflowClient()
new_version = info.registered_model_version
new_prec = results[best][f"precision_at_{K}"]          # best candidate, fitted on train, scored on validation
# Promote without comparing only when no champion exists yet (first registration).
# Any other error stops the notebook instead of promoting an untested version.
champ, old_prec = None, None
if "champion" in client.get_registered_model(MODEL_NAME).aliases:
    champ = client.get_model_version_by_alias(MODEL_NAME, "champion")
    old_model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@champion")
    old_cols = list(old_model.feature_names_in_)
    old_refit = clone(old_model).fit(train[old_cols], train.is_executed)
    old_prec = weekly_metrics(val, old_refit.predict_proba(val[old_cols])[:, 1])[f"precision_at_{K}"]

if champ is None or new_prec >= old_prec - 0.005:
    client.set_registered_model_alias(MODEL_NAME, "champion", new_version)
    if champ is not None and champ.version != new_version:
        client.set_registered_model_alias(MODEL_NAME, "previous", champ.version)
    decision = f"version {new_version} promoted to champion"
else:
    client.set_registered_model_alias(MODEL_NAME, "challenger", new_version)
    decision = f"version {new_version} kept as challenger; champion stays version {champ.version}"

print(f"Precision@{K} on validation | current champion: {old_prec} | new version {new_version}: {new_prec:.3f}")
print(decision)
display(pd.DataFrame(test_results).T.round(3))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5 · Impact simulation at different crew capacities (test period)

# COMMAND ----------

rows = []
for k in [60, 90, 120, 150, 180]:
    base = weekly_metrics(test, test.debt_amount_usd.values, k)["executed_per_week"]
    model = weekly_metrics(test, test_scores, k)["executed_per_week"]
    rows.append({"weekly_capacity": k,
                 "executed_debt_first": round(base, 1),
                 "executed_model": round(model, 1),
                 "extra_executed_per_week": round(model - base, 1),
                 "failed_visits_avoided_pct": round(100 * (model - base) / (k - base), 1)})
impact = pd.DataFrame(rows)
spark.createDataFrame(impact).write.mode("overwrite").option("overwriteSchema", True) \
     .saveAsTable(T("gold_impact_simulation"))
display(impact)
