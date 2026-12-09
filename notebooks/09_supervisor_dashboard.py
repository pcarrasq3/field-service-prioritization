# Databricks notebook source
# MAGIC %md
# MAGIC # 09 · Supervisor dashboard (AI/BI)
# MAGIC **AI-Powered Field Service Prioritization** (synthetic data)
# MAGIC
# MAGIC Builds the supervisor dashboard as code, so it can be versioned in Git and rebuilt in any
# MAGIC workspace: weekly plan by tier, impact versus current practice, risky routes and the ranked
# MAGIC order list with the model's reasons.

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

datasets = [
    ds("kpi", "Latest plan KPIs", f"""
        SELECT COUNT(*) AS orders_in_plan,
               SUM(CAST(in_weekly_plan AS INT)) AS crew_capacity,
               SUM(CASE WHEN priority_tier LIKE 'C%' THEN 1 ELSE 0 END) AS verify_access_first,
               ROUND(AVG(CASE WHEN in_weekly_plan THEN score END), 3) AS avg_p_in_capacity
        FROM {S}.gold_order_scores WHERE created_date = {LATEST}"""),
    ds("tiers", "Latest plan by tier", f"""
        SELECT priority_tier, COUNT(*) AS orders, SUM(CAST(in_weekly_plan AS INT)) AS in_capacity
        FROM {S}.gold_order_scores WHERE created_date = {LATEST}
        GROUP BY priority_tier ORDER BY priority_tier"""),
    ds("backtest", "Executed visits per week: model vs current practice", f"""
        WITH r AS (
          SELECT s.created_date, s.week_rank, l.is_executed,
                 ROW_NUMBER() OVER (PARTITION BY s.created_date ORDER BY s.debt_amount_usd DESC) AS debt_rank
          FROM {S}.gold_order_scores s JOIN {S}.gold_order_labels l USING (order_id))
        SELECT created_date AS plan_week,
               SUM(CASE WHEN week_rank <= 120 THEN COALESCE(is_executed, 0) END) AS model_priority,
               SUM(CASE WHEN debt_rank <= 120 THEN COALESCE(is_executed, 0) END) AS highest_debt_first
        FROM r GROUP BY created_date ORDER BY created_date"""),
    ds("impact", "Impact by crew capacity", f"""
        SELECT weekly_capacity, executed_debt_first, executed_model, failed_visits_avoided_pct
        FROM {S}.gold_impact_simulation ORDER BY weekly_capacity"""),
    ds("routes", "Routes that need access verification", f"""
        SELECT route_id, municipality,
               SUM(CASE WHEN priority_tier LIKE 'C%' THEN 1 ELSE 0 END) AS verify_access_orders,
               COUNT(*) AS orders, ROUND(AVG(score), 3) AS avg_p_executed
        FROM {S}.gold_order_scores WHERE created_date = {LATEST}
        GROUP BY route_id, municipality ORDER BY verify_access_orders DESC LIMIT 15"""),
    ds("orders", "Ranked orders, latest plan", f"""
        SELECT week_rank, order_id, priority_tier, ROUND(score, 3) AS p_executed, municipality, route_id,
               meter_location, array_join(risk_reasons, '; ') AS risk_reasons,
               array_join(favorable_reasons, '; ') AS favorable_reasons
        FROM {S}.gold_order_scores WHERE created_date = {LATEST} ORDER BY week_rank"""),
]

def q(dataset, cols):
    return [{"name": "main_query", "query": {"datasetName": dataset, "disaggregated": True,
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
                                         "fields": [{"fieldName": c, "displayName": d} for c, d in ys]}},
                     "frame": {"showTitle": True, "title": title}}}

def line(name, dataset, x, ys, title, x_type="temporal", x_title="Plan week"):
    return {"name": name, "queries": q(dataset, [x] + [c for c, _ in ys]),
            "spec": {"version": 3, "widgetType": "line",
                     "encodings": {"x": {"fieldName": x, "scale": {"type": x_type}, "displayName": x_title},
                                   "y": {"scale": {"type": "quantitative"}, "displayName": "Executed visits",
                                         "fields": [{"fieldName": c, "displayName": d} for c, d in ys]}},
                     "frame": {"showTitle": True, "title": title}}}

def table(name, dataset, cols, title):
    return {"name": name, "queries": q(dataset, [c for c, _ in cols]),
            "spec": {"version": 2, "widgetType": "table",
                     "encodings": {"columns": [{"fieldName": c, "displayName": d} for c, d in cols]},
                     "frame": {"showTitle": True, "title": title}}}

def text(name, md):
    return {"name": name, "multilineTextboxSpec": {"lines": [md]}}

def at(widget, x, y, w_, h):
    return {"widget": widget, "position": {"x": x, "y": y, "width": w_, "height": h}}

layout = [
    at(text("intro", "## Weekly suspension plan, prioritized by the probability of execution\n"
                     "All data is **synthetic**. The model ranks visits; it never decides who is suspended. "
                     "Crew capacity: 120 orders per week."), 0, 0, 6, 2),
    at(counter("c1", "kpi", "orders_in_plan", "Orders in the latest plan"), 0, 2, 2, 2),
    at(counter("c2", "kpi", "verify_access_first", "Tier C: verify access first"), 2, 2, 2, 2),
    at(counter("c3", "kpi", "avg_p_in_capacity", "Avg. probability, orders within capacity"), 4, 2, 2, 2),
    at(line("bt", "backtest", "plan_week", [("model_priority", "Model priority"),
                                            ("highest_debt_first", "Highest debt first (current)")],
            "Executed visits per week with the same 120-order capacity (test period)"), 0, 4, 4, 5),
    at(bar("tiers_bar", "tiers", "priority_tier", [("orders", "Orders"), ("in_capacity", "Within capacity")],
           "Latest plan by priority tier", "Tier", "Orders"), 4, 4, 2, 5),
    at(line("impact_line", "impact", "weekly_capacity", [("executed_model", "Model priority"),
                                                        ("executed_debt_first", "Highest debt first")],
            "Executed visits per week by crew capacity", x_type="quantitative",
            x_title="Orders the crews can attempt per week"), 0, 9, 3, 5),
    at(table("routes_tbl", "routes", [("route_id", "Route"), ("municipality", "Municipality"),
                                      ("verify_access_orders", "Tier C orders"), ("orders", "Orders"),
                                      ("avg_p_executed", "Avg. probability")],
             "Routes to send an access verification first"), 3, 9, 3, 5),
    at(table("orders_tbl", "orders", [("week_rank", "Rank"), ("order_id", "Order"), ("priority_tier", "Tier"),
                                      ("p_executed", "Probability"), ("municipality", "Municipality"),
                                      ("route_id", "Route"), ("meter_location", "Meter location"),
                                      ("risk_reasons", "Risk reasons"), ("favorable_reasons", "Favorable reasons")],
             "Ranked orders in the latest plan, with the model's reasons"), 0, 14, 6, 8),
]

serialized = json.dumps({"datasets": datasets,
                         "pages": [{"name": "plan", "displayName": "Weekly plan", "layout": layout}]})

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
