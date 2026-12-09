"""
Sanity check for the synthetic dataset (not the final pipeline).

Confirms that:
  * the reading history carries a learnable signal about visit success,
  * the signal is realistic (a model helps, but is far from perfect),
  * a temporal split and point-in-time features avoid leakage.

Positive class = order EXECUTED. Orders cancelled because the customer paid are excluded.
Features only use information available on the order's created_date (planning time).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

DATA = Path(sys.argv[1] if len(sys.argv) > 1 else "../data")
SPLIT_DATE = pd.Timestamp("2025-07-01")
WEEKLY_CAPACITY = 120          # orders the crews can attempt per week (K)

acc = pd.read_csv(DATA / "accounts.csv")
met = pd.read_csv(DATA / "meters.csv", parse_dates=["meter_replaced_date"])
rd = pd.read_csv(DATA / "meter_reads.csv", parse_dates=["read_date"])
od = pd.read_csv(DATA / "suspension_orders.csv", parse_dates=["created_date", "scheduled_date"])

od = od[od.outcome != "CANCELLED_PAID"].copy()
od["y"] = (od.outcome == "EXECUTED").astype(int)
od = od.merge(acc, on="account_id").merge(met, on="account_id")

# --- point-in-time features from meter reads (180 days before created_date) ---
rd = rd.merge(met[["meter_id", "account_id"]], on="meter_id")
j = od[["order_id", "account_id", "created_date"]].merge(rd, on="account_id")
j = j[(j.read_date < j.created_date) & (j.read_date >= j.created_date - pd.Timedelta(days=180))]
j["incident"] = j.read_code != "REGULAR_READ"
agg = j.groupby("order_id").agg(n_reads_6m=("read_id", "count"), n_incidents_6m=("incident", "sum"))
by_code = pd.crosstab(j.order_id, j.read_code).add_prefix("n_")
last = j.sort_values("read_date").groupby("order_id").tail(1).set_index("order_id")
od = od.set_index("order_id").join(agg).join(by_code).join(
    (last.read_code != "REGULAR_READ").rename("last_read_incident")).reset_index()

# --- prior visit history (only visits already completed before planning) ---
hist = od[["account_id", "scheduled_date", "y"]].rename(columns={"scheduled_date": "h_date", "y": "h_y"})
p = od[["order_id", "account_id", "created_date"]].merge(hist, on="account_id")
p = p[p.h_date < p.created_date]
prior = p.groupby("order_id").agg(prior_visits=("h_y", "count"), prior_failures=("h_y", lambda s: (1 - s).sum()))
od = od.set_index("order_id").join(prior).reset_index()
od[["prior_visits", "prior_failures"]] = od[["prior_visits", "prior_failures"]].fillna(0)

od["meter_age"] = od.created_date.dt.year - od.meter_install_year
od["replaced_before"] = (od.meter_replaced_date < od.created_date).astype(int)
cat = ["municipality", "property_type", "meter_location"]
for c in cat:
    od[c] = od[c].astype("category")

num = ["n_reads_6m", "n_incidents_6m", "last_read_incident", "prior_visits", "prior_failures",
       "meter_age", "replaced_before", "debt_amount_usd", "days_past_due", "tenure_years"]
num += [c for c in od if c.startswith("n_") and c not in num and c != "n_REGULAR_READ"]
od[num] = od[num].fillna(0).astype(float)
X_cols = num + cat

train = od[od.created_date < SPLIT_DATE]
test = od[od.created_date >= SPLIT_DATE].copy()
model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, categorical_features="from_dtype",
                                       random_state=0).fit(train[X_cols], train.y)
test["score"] = model.predict_proba(test[X_cols])[:, 1]


def weekly_precision_at_k(df, col, k=WEEKLY_CAPACITY):
    r = df.sort_values(col, ascending=False).groupby("created_date").head(k)
    return r.y.mean(), r.groupby("created_date").y.sum().mean()


base_rate = test.y.mean()
p_debt, n_debt = weekly_precision_at_k(test, "debt_amount_usd")            # current practice
test["rule"] = -(test.n_incidents_6m + 2 * test.prior_failures)            # simple rule
p_rule, n_rule = weekly_precision_at_k(test, "rule")
p_ml, n_ml = weekly_precision_at_k(test, "score")

print(f"train orders: {len(train):,} | test orders: {len(test):,} | weeks in test: {test.created_date.nunique()}")
print(f"base execution rate (test): {base_rate:.1%}")
print(f"AUC model: {roc_auc_score(test.y, test.score):.3f}")
print(f"Precision@{WEEKLY_CAPACITY}/week  | debt-first: {p_debt:.1%}  rule: {p_rule:.1%}  model: {p_ml:.1%}")
print(f"Executed visits/week       | debt-first: {n_debt:.1f}  rule: {n_rule:.1f}  model: {n_ml:.1f}")
print(f"Avg orders per week in test: {test.groupby('created_date').size().mean():.0f}")
