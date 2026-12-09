# Databricks notebook source
# MAGIC %md
# MAGIC # 02 · Silver cleaning and data quality
# MAGIC **AI-Powered Field Service Prioritization** (synthetic data)
# MAGIC
# MAGIC Turns the bronze copies into clean, typed and deduplicated silver tables, adds a few
# MAGIC helper columns, enforces Delta constraints and records every data quality check in a
# MAGIC table so the results are auditable.

# COMMAND ----------

CATALOG, SCHEMA = "workspace", "field_service"
T = lambda name: f"{CATALOG}.{SCHEMA}.{name}"

from pyspark.sql import functions as F
from pyspark.sql.window import Window

def dedupe(df, key):
    """Keep one row per key, the most recently ingested."""
    w = Window.partitionBy(key).orderBy(F.col("_ingested_at").desc())
    return df.withColumn("_rn", F.row_number().over(w)).filter("_rn = 1").drop("_rn")

def save(df, name, comment):
    df.write.mode("overwrite").option("overwriteSchema", True).saveAsTable(T(name))
    spark.sql(f"COMMENT ON TABLE {T(name)} IS '{comment}'")
    print(f"{T(name)}: {spark.table(T(name)).count():,} rows")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1 · Build the silver tables

# COMMAND ----------

accounts = (dedupe(spark.table(T("bronze_accounts")), "account_id")
    .select(
        F.trim("account_id").alias("account_id"),
        F.trim("municipality").alias("municipality"),
        F.trim("route_id").alias("route_id"),
        F.lower(F.trim("account_type")).alias("account_type"),
        F.lower(F.trim("property_type")).alias("property_type"),
        F.col("tenure_years").cast("int"),
        F.col("avg_monthly_bill_usd").cast("decimal(10,2)"),
        F.col("has_active_payment_plan").cast("boolean")))
save(accounts, "silver_accounts", "Clean customer accounts (synthetic)")

meters = (dedupe(spark.table(T("bronze_meters")), "meter_id")
    .select(
        "meter_id", "account_id",
        F.lower(F.trim("meter_location")).alias("meter_location"),
        F.col("meter_install_year").cast("int"),
        F.col("meter_diameter_in").cast("decimal(4,3)"),
        F.to_date("meter_replaced_date").alias("meter_replaced_date")))
save(meters, "silver_meters", "Clean meters, one per account (synthetic)")

reads = (dedupe(spark.table(T("bronze_meter_reads")), "read_id")
    .select(
        "read_id", "meter_id",
        F.to_date("read_date").alias("read_date"),
        F.upper(F.trim("read_code")).alias("read_code"),
        F.col("is_estimated").cast("boolean"),
        F.col("consumption_m3").cast("decimal(10,1)"))
    .withColumn("is_incident", F.col("read_code") != "REGULAR_READ")
    .withColumn("read_month", F.trunc("read_date", "month")))
save(reads, "silver_meter_reads", "Clean monthly meter reads with incident flag (synthetic)")

orders = (dedupe(spark.table(T("bronze_suspension_orders")), "order_id")
    .select(
        "order_id", "account_id",
        F.to_date("created_date").alias("created_date"),
        F.to_date("scheduled_date").alias("scheduled_date"),
        F.col("debt_amount_usd").cast("decimal(12,2)"),
        F.col("days_past_due").cast("int"),
        "crew_id",
        F.upper(F.trim("outcome")).alias("outcome"),
        F.upper(F.trim("failure_reason")).alias("failure_reason"))
    .withColumn("is_dispatched", F.col("outcome") != "CANCELLED_PAID")
    # label only exists for dispatched orders; cancelled ones stay null and are excluded from training
    .withColumn("is_executed", F.when(F.col("is_dispatched"), (F.col("outcome") == "EXECUTED").cast("int"))))
save(orders, "silver_suspension_orders", "Clean suspension orders with dispatch flag and label (synthetic)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2 · Delta constraints
# MAGIC Constraints make the table reject bad rows on any future write, not only today's.

# COMMAND ----------

constraints = {
    "silver_accounts":          {"valid_tenure": "tenure_years >= 0"},
    "silver_meter_reads":       {"valid_code": "read_code IN ('REGULAR_READ','METER_BURIED','METER_NOT_FOUND',"
                                               "'BLOCKED_BY_VEHICLE','NO_ACCESS','DOG')"},
    "silver_suspension_orders": {"valid_outcome": "outcome IN ('EXECUTED','NOT_EXECUTED','CANCELLED_PAID')",
                                 "visit_after_plan": "scheduled_date >= created_date",
                                 "positive_debt": "debt_amount_usd > 0"},
}
for table, checks in constraints.items():
    for name, expr in checks.items():
        spark.sql(f"ALTER TABLE {T(table)} DROP CONSTRAINT IF EXISTS {name}")
        spark.sql(f"ALTER TABLE {T(table)} ADD CONSTRAINT {name} CHECK ({expr})")
        print(f"{table}.{name}: OK")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3 · Data quality checks, stored as a table

# COMMAND ----------

checks = {
    "accounts_null_keys":        f"SELECT COUNT(*) FROM {T('silver_accounts')} WHERE account_id IS NULL",
    "meters_one_per_account":    f"SELECT COUNT(*) FROM (SELECT account_id FROM {T('silver_meters')} GROUP BY account_id HAVING COUNT(*) > 1) d",
    "meters_orphan_accounts":    f"SELECT COUNT(*) FROM {T('silver_meters')} m LEFT ANTI JOIN {T('silver_accounts')} a USING (account_id)",
    "reads_orphan_meters":       f"SELECT COUNT(*) FROM {T('silver_meter_reads')} r LEFT ANTI JOIN {T('silver_meters')} m USING (meter_id)",
    "orders_orphan_accounts":    f"SELECT COUNT(*) FROM {T('silver_suspension_orders')} o LEFT ANTI JOIN {T('silver_accounts')} a USING (account_id)",
    "orders_reason_mismatch":    f"SELECT COUNT(*) FROM {T('silver_suspension_orders')} WHERE (outcome = 'NOT_EXECUTED') <> (failure_reason IS NOT NULL)",
    "reads_duplicate_month":     f"SELECT COUNT(*) FROM (SELECT meter_id, read_month FROM {T('silver_meter_reads')} GROUP BY 1,2 HAVING COUNT(*) > 1) d",
}
results = [(name, spark.sql(q).first()[0]) for name, q in checks.items()]
dq = (spark.createDataFrame(results, "check_name string, failing_rows long")
      .withColumn("passed", F.col("failing_rows") == 0)
      .withColumn("checked_at", F.current_timestamp()))
dq.write.mode("append").saveAsTable(T("silver_dq_results"))
display(dq)
assert dq.filter("NOT passed").count() == 0, "Some data quality checks failed, review the table above"

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4 · Business view: incident rate by meter location

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT m.meter_location,
# MAGIC        COUNT(*)                                  AS reads,
# MAGIC        ROUND(100 * AVG(CAST(r.is_incident AS INT)), 1) AS incident_rate_pct
# MAGIC FROM workspace.field_service.silver_meter_reads r
# MAGIC JOIN workspace.field_service.silver_meters m USING (meter_id)
# MAGIC GROUP BY m.meter_location
# MAGIC ORDER BY incident_rate_pct DESC
