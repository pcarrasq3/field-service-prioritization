# Databricks notebook source
# MAGIC %md
# MAGIC # 04b · Detailed evaluation of the champion on the test period
# MAGIC **AI-Powered Field Service Prioritization** (synthetic data)
# MAGIC
# MAGIC Notebook 04 reports averages. This notebook adds what a reviewer needs to check or challenge them:
# MAGIC
# MAGIC * how many orders and weekly plans the test period has, and how many were executable;
# MAGIC * the exact metric definition;
# MAGIC * results week by week, not only the average;
# MAGIC * 95% bootstrap confidence intervals, resampling whole weeks;
# MAGIC * results at 60, 90 and 120 orders per week, plus a dense capacity grid for the what-if page of the dashboard.
# MAGIC
# MAGIC It loads the registered `@champion`, so it does not retrain or register anything.
# MAGIC
# MAGIC **Precision@K** for one weekly plan = executed orders among the K orders ranked highest / K.
# MAGIC The reported value is the average over all weekly plans in the test period.
# MAGIC **Recall@K** = executed orders among the top K / all executed orders in that weekly plan.

# COMMAND ----------

# MAGIC %pip install -U -q mlflow scikit-learn==1.9.1

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import mlflow
import numpy as np
import pandas as pd

CATALOG, SCHEMA = "workspace", "field_service"
T = lambda name: f"{CATALOG}.{SCHEMA}.{name}"
MODEL_NAME = T("suspension_order_prioritizer")
TEST_START = pd.Timestamp("2025-07-01")
CAPACITIES = [60, 90, 120]
N_BOOT, SEED = 2000, 42

mlflow.set_registry_uri("databricks-uc")
model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@champion")
champion_version = mlflow.MlflowClient().get_model_version_by_alias(MODEL_NAME, "champion").version
cols = list(model.feature_names_in_)
CAT = ["municipality", "property_type", "meter_location"]
num_cols = [c for c in cols if c not in CAT]

test = spark.sql(f"""
    SELECT f.*, l.is_executed
    FROM {T('gold_order_features')} f
    JOIN {T('gold_order_labels')} l USING (order_id)
    WHERE l.is_dispatched AND f.created_date >= '{TEST_START.date()}'
""").toPandas()
test["created_date"] = pd.to_datetime(test["created_date"])
test[num_cols] = test[num_cols].astype(float)
test["is_executed"] = test["is_executed"].astype(int)

scores = {
    "Highest debt first (current practice)": test.debt_amount_usd.values,
    "Fewest recent incidents (rule)": -(test.n_incidents_6m + 2 * test.prior_failures + test.last_read_incident).values,
    "Model (champion)": model.predict_proba(test[cols])[:, 1],
}
print(f"Champion version: {champion_version}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1 · Size of the test period

# COMMAND ----------

per_week = test.groupby("created_date").agg(orders=("order_id", "size"), executable=("is_executed", "sum"))
overview = pd.DataFrame([{
    "test_period": f"{test.created_date.min().date()} to {test.created_date.max().date()}",
    "weekly_plans": len(per_week),
    "orders": len(test),
    "executable_orders": int(test.is_executed.sum()),
    "not_executable_orders": int((1 - test.is_executed).sum()),
    "execution_rate_pct": round(100 * test.is_executed.mean(), 1),
    "orders_per_week_min": int(per_week.orders.min()),
    "orders_per_week_max": int(per_week.orders.max()),
    "champion_version": int(champion_version),
}])
display(overview.T)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2 · Week by week results

# COMMAND ----------

rows = []
for method, s in scores.items():
    d = test[["created_date", "is_executed"]].assign(score=s)
    for k in CAPACITIES:
        for week, g in d.groupby("created_date"):
            top = g.nlargest(k, "score")
            rows.append({"plan_week": week.date(), "capacity": k, "method": method,
                         "orders_in_plan": len(g), "executable_in_plan": int(g.is_executed.sum()),
                         "executed": int(top.is_executed.sum()),
                         "precision": top.is_executed.mean(),
                         "recall": top.is_executed.sum() / max(g.is_executed.sum(), 1)})
weekly = pd.DataFrame(rows)
weekly["failed"] = weekly.capacity - weekly.executed

wide = weekly.pivot_table(index=["capacity", "plan_week"], columns="method", values="precision")
wins = (wide["Model (champion)"] > wide["Highest debt first (current practice)"]).groupby("capacity").agg(["sum", "size"])
print("Weeks where the model beats current practice:")
display(wins.rename(columns={"sum": "weeks_model_better", "size": "weeks"}))
display(weekly.groupby(["capacity", "method"]).precision.describe()[["mean", "std", "min", "50%", "max"]].round(3))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3 · 95% confidence intervals (bootstrap over weekly plans)

# COMMAND ----------

rng = np.random.default_rng(SEED)
weeks = np.array(sorted(weekly.plan_week.unique()))
boot_idx = rng.integers(0, len(weeks), size=(N_BOOT, len(weeks)))

def ci(values: np.ndarray) -> tuple:
    """Mean of the weekly values and 95% percentile interval, resampling weeks with replacement."""
    means = values[boot_idx].mean(axis=1)
    return values.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)

summary = []
for k in CAPACITIES:
    w = weekly[weekly.capacity == k]
    by = {m: w[w.method == m].set_index("plan_week").loc[weeks] for m in scores}
    base = by["Highest debt first (current practice)"]
    for m, g in by.items():
        p, p_lo, p_hi = ci(g.precision.values)
        e, e_lo, e_hi = ci(g.executed.values.astype(float))
        r, _, _ = ci(g.recall.values)
        row = {"capacity": k, "method": m,
               "precision": p, "precision_ci_low": p_lo, "precision_ci_high": p_hi,
               "recall": r, "executed_per_week": e, "executed_ci_low": e_lo, "executed_ci_high": e_hi,
               "failed_per_week": k - e}
        if m != "Highest debt first (current practice)":
            ratio = g.executed.values[boot_idx].sum(axis=1) / base.executed.values[boot_idx].sum(axis=1)
            fail_cut = 1 - (k - g.executed.values[boot_idx].mean(axis=1)) / (k - base.executed.values[boot_idx].mean(axis=1))
            row.update({
                "lift_executed_pct": 100 * (g.executed.sum() / base.executed.sum() - 1),
                "lift_ci_low": 100 * (np.percentile(ratio, 2.5) - 1),
                "lift_ci_high": 100 * (np.percentile(ratio, 97.5) - 1),
                "failed_avoided_pct": 100 * (1 - (k - g.executed.mean()) / (k - base.executed.mean())),
                "failed_avoided_ci_low": 100 * np.percentile(fail_cut, 2.5),
                "failed_avoided_ci_high": 100 * np.percentile(fail_cut, 97.5),
            })
        summary.append(row)
summary = pd.DataFrame(summary).round(4)
display(summary)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4 · Dense capacity grid for the what-if analysis

# COMMAND ----------

grid = []
for k in range(30, 241, 10):
    res = {}
    for m, s in [("debt", scores["Highest debt first (current practice)"]), ("model", scores["Model (champion)"])]:
        top = test[["created_date", "is_executed"]].assign(score=s).sort_values("score", ascending=False) \
                  .groupby("created_date").head(k)
        res[m] = top.groupby("created_date").is_executed.sum().mean()
    grid.append({"weekly_capacity": k,
                 "executed_debt_first": round(res["debt"], 1),
                 "executed_model": round(res["model"], 1),
                 "failed_debt_first": round(k - res["debt"], 1),
                 "failed_model": round(k - res["model"], 1),
                 "extra_executed_per_week": round(res["model"] - res["debt"], 1),
                 "lift_executed_pct": round(100 * (res["model"] / res["debt"] - 1), 1),
                 "failed_visits_avoided_pct": round(100 * (res["model"] - res["debt"]) / (k - res["debt"]), 1)})
whatif = pd.DataFrame(grid)
display(whatif)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5 · Save for the dashboard and the README

# COMMAND ----------

def save(frame: pd.DataFrame, name: str):
    spark.createDataFrame(frame).write.mode("overwrite").option("overwriteSchema", True).saveAsTable(T(name))

weekly["plan_week"] = pd.to_datetime(weekly["plan_week"])
save(overview.astype({"test_period": str}), "gold_eval_overview")
save(weekly, "gold_eval_weekly")
save(summary, "gold_eval_summary")
save(whatif, "gold_capacity_whatif")
print("Saved gold_eval_overview, gold_eval_weekly, gold_eval_summary and gold_capacity_whatif")
