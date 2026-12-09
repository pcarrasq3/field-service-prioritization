# Databricks notebook source
# MAGIC %md
# MAGIC # 09 · Supervisor dashboard (AI/BI)
# MAGIC **AI-Powered Field Service Prioritization** (synthetic data)
# MAGIC
# MAGIC Builds the supervisor dashboard as code, so it can be versioned in Git and rebuilt in any
# MAGIC workspace. Five pages: Executive Overview, Priority Management, Route Intelligence,
# MAGIC Model Explainability and What-if Analysis (crew capacity). Run notebooks 04b and 05 first.

# COMMAND ----------

# MAGIC %pip install -U -q databricks-sdk

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import json

from databricks.sdk import WorkspaceClient
from databricks.sdk.service.dashboards import Dashboard

S = "workspace.field_service"
LATEST = f"(SELECT MAX(created_date) FROM {S}.gold_order_scores)"
w = WorkspaceClient()
user = spark.sql("SELECT current_user()").first()[0]
PARENT = f"/Users/{user}/field-service-prioritization"
NAME = "Field Service Prioritization - Supervisor Dashboard"
warehouse_id = next(iter(w.warehouses.list())).id

def ds(name, title, sql):
    return {"name": name, "displayName": title, "queryLines": [sql]}

MODEL, DEBT = "'Model (champion)'", "'Highest debt first (current practice)'"
# Plain-language names for the model weights (same wording as the reasons in notebook 05)
LABELS = {
    "n_incidents_6m": "read incidents, last 6 months", "n_incidents_12m": "read incidents, last 12 months",
    "incident_rate_6m": "share of reads with incidents", "last_read_incident": "last read had an incident",
    "days_since_last_incident": "days since last read incident", "n_meter_buried_6m": "meter reported buried",
    "n_meter_not_found_6m": "meter not found", "n_blocked_by_vehicle_6m": "meter blocked by a vehicle",
    "n_no_access_6m": "no access to the meter", "n_dog_6m": "dog prevented access",
    "prior_visits": "previous suspension visits", "prior_failures": "previous failed visits",
    "prior_failure_rate": "share of previous visits that failed", "last_visit_failed": "last visit failed",
    "meter_age_years": "meter age (years)", "replaced_before_order": "meter replaced and relocated",
    "debt_amount_usd": "outstanding debt", "days_past_due": "days past due", "tenure_years": "years as a customer",
    "has_active_payment_plan": "active payment plan", "n_reads_6m": "meter reads, last 6 months",
}
FEATURE = ("CASE feature " + " ".join(f"WHEN 'num__{k}' THEN '{v}'" for k, v in LABELS.items()) +
           " ELSE replace(regexp_replace(feature, '^cat__(municipality|property_type|meter_location)_(.*)$', "
           "'$1: $2'), '_', ' ') END")

datasets = [
    # Executive overview: test period results at 120 orders per week (from notebook 04b)
    ds("exec", "Test period results at 120 orders per week", f"""
        SELECT ROUND(MAX(CASE WHEN method = {MODEL} THEN executed_per_week END), 1) AS executed_model,
               ROUND(MAX(CASE WHEN method = {DEBT} THEN executed_per_week END), 1) AS executed_debt_first,
               CONCAT('+', ROUND(MAX(lift_executed_pct) FILTER (WHERE method = {MODEL}), 1), '%') AS lift_executed,
               CONCAT(ROUND(MAX(failed_avoided_pct) FILTER (WHERE method = {MODEL}), 1), '%') AS failed_avoided,
               CONCAT(ROUND(100 * MAX(CASE WHEN method = {MODEL} THEN precision END), 1), '% vs ',
                      ROUND(100 * MAX(CASE WHEN method = {DEBT} THEN precision END), 1), '%') AS precision_vs
        FROM {S}.gold_eval_summary WHERE capacity = 120"""),
    ds("weeks_won", "Weeks where the model beats current practice", f"""
        WITH w AS (
          SELECT plan_week,
                 MAX(CASE WHEN method = {MODEL} THEN executed END) AS m,
                 MAX(CASE WHEN method = {DEBT} THEN executed END) AS d
          FROM {S}.gold_eval_weekly WHERE capacity = 120 GROUP BY plan_week)
        SELECT CONCAT(SUM(CASE WHEN m > d THEN 1 ELSE 0 END), ' of ', COUNT(*)) AS weeks_won FROM w"""),
    ds("weekly", "Executed visits per week, test period, 120 orders", f"""
        SELECT plan_week,
               MAX(CASE WHEN method = {MODEL} THEN executed END) AS model_priority,
               MAX(CASE WHEN method = {DEBT} THEN executed END) AS highest_debt_first
        FROM {S}.gold_eval_weekly WHERE capacity = 120 GROUP BY plan_week ORDER BY plan_week"""),

    # Priority management: latest weekly plan
    ds("kpi", "Latest plan KPIs", f"""
        SELECT COUNT(*) AS orders_in_plan,
               SUM(CAST(in_weekly_plan AS INT)) AS crew_capacity,
               SUM(CASE WHEN priority_tier LIKE 'A%' THEN 1 ELSE 0 END) AS tier_a,
               SUM(CASE WHEN priority_tier LIKE 'C%' THEN 1 ELSE 0 END) AS verify_access_first,
               ROUND(AVG(CASE WHEN in_weekly_plan THEN score END), 3) AS avg_p_in_capacity
        FROM {S}.gold_order_scores WHERE created_date = {LATEST}"""),
    ds("tiers", "Latest plan by tier", f"""
        SELECT priority_tier, COUNT(*) AS orders, SUM(CAST(in_weekly_plan AS INT)) AS in_capacity
        FROM {S}.gold_order_scores WHERE created_date = {LATEST}
        GROUP BY priority_tier ORDER BY priority_tier"""),
    ds("orders", "Ranked orders, latest plan", f"""
        SELECT week_rank, order_id, priority_tier, ROUND(score, 3) AS p_executed,
               CASE WHEN in_weekly_plan THEN 'Yes' ELSE 'No' END AS within_capacity,
               municipality, route_id, meter_location,
               array_join(risk_reasons, '; ') AS risk_reasons,
               array_join(favorable_reasons, '; ') AS favorable_reasons
        FROM {S}.gold_order_scores WHERE created_date = {LATEST} ORDER BY week_rank"""),

    # Route intelligence
    ds("routes", "Routes that need access verification", f"""
        SELECT route_id, municipality,
               SUM(CASE WHEN priority_tier LIKE 'C%' THEN 1 ELSE 0 END) AS verify_access_orders,
               COUNT(*) AS orders, ROUND(AVG(score), 3) AS avg_p_executed
        FROM {S}.gold_order_scores WHERE created_date = {LATEST}
        GROUP BY route_id, municipality ORDER BY verify_access_orders DESC, avg_p_executed LIMIT 15"""),
    ds("routes_top", "Top 10 routes by tier C orders", f"""
        SELECT route_id, SUM(CASE WHEN priority_tier LIKE 'C%' THEN 1 ELSE 0 END) AS verify_access_orders,
               COUNT(*) AS orders
        FROM {S}.gold_order_scores WHERE created_date = {LATEST}
        GROUP BY route_id ORDER BY verify_access_orders DESC LIMIT 10"""),
    ds("muni", "Access risk by municipality, test period", f"""
        SELECT municipality, COUNT(*) AS orders,
               SUM(CASE WHEN priority_tier LIKE 'C%' THEN 1 ELSE 0 END) AS verify_access_orders,
               ROUND(100 * AVG(CASE WHEN priority_tier LIKE 'C%' THEN 1 ELSE 0 END), 1) AS tier_c_pct
        FROM {S}.gold_order_scores GROUP BY municipality ORDER BY tier_c_pct DESC"""),

    # Model explainability
    ds("coef", "Model weights", f"""
        SELECT {FEATURE} AS factor, ROUND(coefficient, 3) AS weight, effect
        FROM {S}.gold_model_coefficients ORDER BY ABS(coefficient) DESC LIMIT 12"""),
    ds("reasons", "Most frequent risk reasons, latest plan", f"""
        SELECT split(r, ':')[0] AS risk_factor, COUNT(*) AS orders
        FROM {S}.gold_order_scores LATERAL VIEW explode(risk_reasons) t AS r
        WHERE created_date = {LATEST}
        GROUP BY split(r, ':')[0] ORDER BY orders DESC LIMIT 10"""),

    # What-if analysis (dense capacity grid from notebook 04b)
    ds("whatif", "What-if by weekly capacity", f"""
        SELECT g.weekly_capacity, g.executed_model, g.executed_debt_first,
               g.extra_executed_per_week, g.failed_model, g.failed_debt_first,
               CONCAT('+', g.lift_executed_pct, '%') AS lift_executed,
               CONCAT(g.failed_visits_avoided_pct, '%') AS failed_avoided,
               (SELECT MIN(h.weekly_capacity) FROM {S}.gold_capacity_whatif h
                 WHERE h.executed_model >= g.executed_debt_first) AS visits_model_needs
        FROM {S}.gold_capacity_whatif g ORDER BY g.weekly_capacity"""),
    ds("whatif_curve", "Capacity curve", f"""
        SELECT weekly_capacity, executed_model, executed_debt_first, failed_model, failed_debt_first
        FROM {S}.gold_capacity_whatif ORDER BY weekly_capacity"""),
]

def q(dataset, cols, name="main_query"):
    return [{"name": name, "query": {"datasetName": dataset, "disaggregated": True,
             "fields": [{"name": c, "expression": f"`{c}`"} for c in cols]}}]

def counter(name, dataset, col, title):
    return {"name": name, "queries": q(dataset, [col]),
            "spec": {"version": 2, "widgetType": "counter",
                     "encodings": {"value": {"fieldName": col, "displayName": title}},
                     "frame": {"showTitle": True, "title": title}}}

def bar(name, dataset, x, ys, title, x_title, y_title, x_type="categorical"):
    return {"name": name, "queries": q(dataset, [x] + [c for c, _ in ys]),
            "spec": {"version": 3, "widgetType": "bar", "mark": {"layout": "group"},   # side by side, not stacked
                     "encodings": {"x": {"fieldName": x, "scale": {"type": x_type}, "displayName": x_title},
                                   "y": {"scale": {"type": "quantitative"}, "displayName": y_title,
                                         "axis": {"title": y_title},
                                         "fields": [{"fieldName": c, "displayName": d} for c, d in ys]}},
                     "frame": {"showTitle": True, "title": title}}}

def hbar(name, dataset, cat, val, title, cat_title, val_title):
    """Horizontal bars, longest first: easier to read long factor or route names."""
    return {"name": name, "queries": q(dataset, [cat, val]),
            "spec": {"version": 3, "widgetType": "bar",
                     "encodings": {"y": {"fieldName": cat, "displayName": cat_title,
                                         "scale": {"type": "categorical", "sort": {"by": "x-reversed"}}},
                                   "x": {"fieldName": val, "displayName": val_title,
                                         "scale": {"type": "quantitative"}}},
                     "frame": {"showTitle": True, "title": title}}}

def line(name, dataset, x, ys, title, x_type="temporal", x_title="Plan week", y_title="Executed visits"):
    return {"name": name, "queries": q(dataset, [x] + [c for c, _ in ys]),
            "spec": {"version": 3, "widgetType": "line",
                     "encodings": {"x": {"fieldName": x, "scale": {"type": x_type}, "displayName": x_title},
                                   "y": {"scale": {"type": "quantitative"}, "displayName": y_title,
                                         "axis": {"title": y_title},
                                         "fields": [{"fieldName": c, "displayName": d} for c, d in ys]}},
                     "frame": {"showTitle": True, "title": title}}}

def table(name, dataset, cols, title):
    return {"name": name, "queries": q(dataset, [c for c, _ in cols]),
            "spec": {"version": 2, "widgetType": "table",
                     "encodings": {"columns": [{"fieldName": c, "displayName": d} for c, d in cols]},
                     "frame": {"showTitle": True, "title": title}}}

def capacity_filter(name, dataset, col, title, default):
    """Single-select filter; it filters every widget on the page that uses the same dataset."""
    qname = f"{name}_{dataset}"
    return {"name": name,
            "queries": [{"name": qname, "query": {"datasetName": dataset, "disaggregated": False,
                         "fields": [{"name": col, "expression": f"`{col}`"}]}}],
            "spec": {"version": 2, "widgetType": "filter-single-select",
                     "encodings": {"fields": [{"fieldName": col, "displayName": title, "queryName": qname}]},
                     "selection": {"defaultSelection": {"values": {"dataType": "INTEGER",
                                                                   "values": [{"value": str(default)}]}}},
                     "frame": {"showTitle": True, "title": title}}}

def text(name, md):
    return {"name": name, "multilineTextboxSpec": {"lines": [md]}}

def at(widget, x, y, w_, h):
    return {"widget": widget, "position": {"x": x, "y": y, "width": w_, "height": h}}

DISCLAIMER = ("All records are **synthetic**. The operational problem is inspired by real field experience, "
              "but every figure here comes from a simulation, not from a real utility. "
              "The model ranks visits; it never decides who is suspended.")

overview = [
    at(text("ov_intro", "## Executive overview\nTest period: 26 weekly plans (Jul to Dec 2025) never seen in "
                        "training, with crews able to attempt 120 orders per week.\n\n" + DISCLAIMER), 0, 0, 6, 2),
    at(counter("ov_c1", "exec", "executed_model", "Executed visits per week, model priority"), 0, 2, 2, 2),
    at(counter("ov_c2", "exec", "executed_debt_first", "Executed visits per week, highest debt first"), 2, 2, 2, 2),
    at(counter("ov_c3", "exec", "lift_executed", "More executed suspensions, same crews"), 4, 2, 2, 2),
    at(counter("ov_c4", "exec", "failed_avoided", "Failed visits avoided"), 0, 4, 2, 2),
    at(counter("ov_c5", "exec", "precision_vs", "Precision@120, model vs current practice"), 2, 4, 2, 2),
    at(counter("ov_c6", "weeks_won", "weeks_won", "Weeks where the model beats current practice"), 4, 4, 2, 2),
    at(line("ov_line", "weekly", "plan_week", [("model_priority", "Model priority"),
                                               ("highest_debt_first", "Highest debt first (current)")],
            "Executed visits per week with the same 120-order capacity"), 0, 6, 6, 6),
    at(text("ov_note", "Precision@120 is the share of the 120 top-ranked orders in each weekly plan that were "
                       "executed, averaged over the 26 plans. The 95% confidence intervals (bootstrap over weeks) "
                       "are in the README and in notebook 04b."), 0, 12, 6, 1),
]

priority = [
    at(text("pr_intro", "## Priority management\nLatest weekly plan ranked by the probability that the visit can "
                        "be executed. **A** high (0.5 or more), **B** medium (0.3 to 0.5), **C** verify access "
                        "before sending a crew (below 0.3)."), 0, 0, 6, 2),
    at(counter("pr_c1", "kpi", "orders_in_plan", "Orders pending in the latest plan"), 0, 2, 2, 2),
    at(counter("pr_c2", "kpi", "tier_a", "Tier A: high probability"), 2, 2, 2, 2),
    at(counter("pr_c3", "kpi", "verify_access_first", "Tier C: verify access first"), 4, 2, 2, 2),
    at(bar("pr_tiers", "tiers", "priority_tier", [("orders", "Orders"), ("in_capacity", "Within capacity")],
           "Latest plan by priority tier", "Tier", "Orders"), 0, 4, 2, 6),
    at(table("pr_orders", "orders", [("week_rank", "Rank"), ("order_id", "Order"), ("priority_tier", "Tier"),
                                     ("p_executed", "Probability"), ("within_capacity", "Within capacity"),
                                     ("municipality", "Municipality"), ("route_id", "Route"),
                                     ("meter_location", "Meter location")],
             "Ranked orders in the latest plan"), 2, 4, 4, 10),
]

routes = [
    at(text("rt_intro", "## Route intelligence\nRoutes that concentrate tier C orders are good candidates for an "
                        "access check (a call, a notice or a coordinated visit) before the crew goes out."), 0, 0, 6, 2),
    at(hbar("rt_top", "routes_top", "route_id", "verify_access_orders",
            "Top 10 routes by tier C orders, latest plan", "Route", "Tier C orders"), 0, 2, 3, 6),
    at(bar("rt_muni", "muni", "municipality", [("tier_c_pct", "Tier C share (%)")],
           "Share of tier C orders by municipality, test period", "Municipality", "% of orders"), 3, 2, 3, 6),
    at(table("rt_tbl", "routes", [("route_id", "Route"), ("municipality", "Municipality"),
                                  ("verify_access_orders", "Tier C orders"), ("orders", "Orders"),
                                  ("avg_p_executed", "Avg. probability")],
             "Routes to send an access verification first"), 0, 8, 6, 6),
]

explain = [
    at(text("ex_intro", "## Model explainability\nThe champion is a logistic regression, so every score can be "
                        "traced back to its inputs. Weights are on standardized features: a negative weight "
                        "lowers the chance of execution. Each order shows up to three risk and three favorable "
                        "reasons, measured against the average order and ignoring very small effects."), 0, 0, 6, 2),
    at(hbar("ex_coef", "coef", "factor", "weight", "Model weights, 12 largest", "Factor", "Weight (log-odds)"),
       0, 2, 3, 7),
    at(hbar("ex_reasons", "reasons", "risk_factor", "orders",
            "Most frequent risk reasons in the latest plan", "Risk factor", "Orders"), 3, 2, 3, 7),
    at(table("ex_orders", "orders", [("week_rank", "Rank"), ("order_id", "Order"), ("priority_tier", "Tier"),
                                     ("p_executed", "Probability"), ("risk_reasons", "Risk reasons"),
                                     ("favorable_reasons", "Favorable reasons")],
             "Why each order got its score"), 0, 9, 6, 8),
]

whatif = [
    at(text("wi_intro", "## What-if analysis\nChoose how many orders the crews can attempt per week and compare "
                        "the expected result of ranking by the model with ranking by debt. Averages over the 26 "
                        "weekly plans of the test period; synthetic data."), 0, 0, 4, 2),
    at(capacity_filter("wi_cap", "whatif", "weekly_capacity", "Weekly crew capacity (orders)", 120), 4, 0, 2, 2),
    at(counter("wi_c1", "whatif", "executed_model", "Executed visits per week, model priority"), 0, 2, 2, 2),
    at(counter("wi_c2", "whatif", "executed_debt_first", "Executed visits per week, highest debt first"), 2, 2, 2, 2),
    at(counter("wi_c3", "whatif", "extra_executed_per_week", "Extra executed visits per week"), 4, 2, 2, 2),
    at(counter("wi_c4", "whatif", "lift_executed", "More executed suspensions"), 0, 4, 2, 2),
    at(counter("wi_c5", "whatif", "failed_avoided", "Failed visits avoided"), 2, 4, 2, 2),
    at(counter("wi_c6", "whatif", "visits_model_needs",
               "Visits the model needs to match current practice"), 4, 4, 2, 2),
    at(line("wi_exec", "whatif_curve", "weekly_capacity", [("executed_model", "Model priority"),
                                                           ("executed_debt_first", "Highest debt first")],
            "Executed visits per week by crew capacity", x_type="quantitative",
            x_title="Orders the crews can attempt per week"), 0, 6, 3, 6),
    at(line("wi_fail", "whatif_curve", "weekly_capacity", [("failed_model", "Model priority"),
                                                           ("failed_debt_first", "Highest debt first")],
            "Failed visits per week by crew capacity", x_type="quantitative",
            x_title="Orders the crews can attempt per week", y_title="Failed visits"), 3, 6, 3, 6),
]

pages = [
    {"name": "overview", "displayName": "Executive Overview", "layout": overview},
    {"name": "priority", "displayName": "Priority Management", "layout": priority},
    {"name": "routes", "displayName": "Route Intelligence", "layout": routes},
    {"name": "explain", "displayName": "Model Explainability", "layout": explain},
    {"name": "whatif", "displayName": "What-if Analysis", "layout": whatif},
]
serialized = json.dumps({"datasets": datasets, "pages": pages})

existing = [d for d in w.lakeview.list() if d.display_name == NAME]
if existing:
    dash = w.lakeview.update(existing[0].dashboard_id,
                             dashboard=Dashboard(display_name=NAME, serialized_dashboard=serialized,
                                                 warehouse_id=warehouse_id))
else:
    dash = w.lakeview.create(dashboard=Dashboard(display_name=NAME, parent_path=PARENT,
                                                 serialized_dashboard=serialized, warehouse_id=warehouse_id))
w.lakeview.publish(dash.dashboard_id, warehouse_id=warehouse_id, embed_credentials=True)
print("Dashboard:", f"{w.config.host}/dashboardsv3/{dash.dashboard_id}/published")
