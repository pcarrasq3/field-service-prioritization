# Databricks notebook source
# MAGIC %md
# MAGIC # 03 · Gold point-in-time features
# MAGIC **AI-Powered Field Service Prioritization** (synthetic data)
# MAGIC
# MAGIC Builds one feature row per suspension order using **only information available on the
# MAGIC day the order entered the weekly plan** (`created_date`). This is what prevents data
# MAGIC leakage: the model never sees reads or visit outcomes from the future.
# MAGIC
# MAGIC Outputs
# MAGIC * `gold_order_features`: feature table with a primary key on `order_id`. In Unity Catalog,
# MAGIC   a Delta table with a primary key can be used directly as a feature table.
# MAGIC * `gold_order_labels`: the label (`is_executed`) kept apart from the features.

# COMMAND ----------

CATALOG, SCHEMA = "workspace", "field_service"
T = lambda name: f"{CATALOG}.{SCHEMA}.{name}"

from pyspark.sql import functions as F
from pyspark.sql.window import Window

orders = spark.table(T("silver_suspension_orders"))
reads = spark.table(T("silver_meter_reads"))
meters = spark.table(T("silver_meters"))
accounts = spark.table(T("silver_accounts"))

INCIDENT_CODES = ["METER_BURIED", "METER_NOT_FOUND", "BLOCKED_BY_VEHICLE", "NO_ACCESS", "DOG"]

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1 · Reading history before each order

# COMMAND ----------

o = orders.select("order_id", "account_id", "created_date")
r = reads.join(meters.select("meter_id", "account_id"), "meter_id")

# only reads strictly before the planning date, within the last 12 months
hist = (o.join(r, "account_id")
         .filter((F.col("read_date") < F.col("created_date")) &
                 (F.col("read_date") >= F.date_sub("created_date", 365)))
         .withColumn("in_6m", F.col("read_date") >= F.date_sub("created_date", 180)))

inc = F.col("is_incident").cast("int")
read_feats = hist.groupBy("order_id").agg(
    F.sum(F.col("in_6m").cast("int")).alias("n_reads_6m"),
    F.sum(F.when(F.col("in_6m"), inc).otherwise(0)).alias("n_incidents_6m"),
    F.sum(inc).alias("n_incidents_12m"),
    F.max(F.when(F.col("is_incident"), F.col("read_date"))).alias("_last_incident_date"),
    F.max_by("is_incident", "read_date").cast("int").alias("last_read_incident"),
    *[F.sum(F.when(F.col("in_6m") & (F.col("read_code") == c), 1).otherwise(0)).alias(f"n_{c.lower()}_6m")
      for c in INCIDENT_CODES])

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2 · Previous visits to the same account
# MAGIC A previous visit counts only if it happened before the new order was planned,
# MAGIC because only then is its outcome known.

# COMMAND ----------

prev = (orders.filter("is_dispatched")
              .select("account_id", F.col("scheduled_date").alias("prev_date"),
                      F.col("is_executed").alias("prev_executed")))
visit_feats = (o.join(prev, "account_id")
                .filter(F.col("prev_date") < F.col("created_date"))
                .groupBy("order_id").agg(
                    F.count("*").alias("prior_visits"),
                    F.sum(1 - F.col("prev_executed")).alias("prior_failures"),
                    F.max_by(1 - F.col("prev_executed"), "prev_date").alias("last_visit_failed")))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3 · Assemble the feature table

# COMMAND ----------

features = (orders.select("order_id", "account_id", "created_date", "debt_amount_usd", "days_past_due")
    .join(accounts.select("account_id", "municipality", "account_type", "property_type",
                          "tenure_years", "has_active_payment_plan"), "account_id")
    .join(meters.select("account_id", "meter_location", "meter_install_year", "meter_replaced_date"), "account_id")
    .join(read_feats, "order_id", "left")
    .join(visit_feats, "order_id", "left")
    .withColumn("meter_age_years", F.year("created_date") - F.col("meter_install_year"))
    .withColumn("replaced_before_order",
                F.coalesce((F.col("meter_replaced_date") < F.col("created_date")).cast("int"), F.lit(0)))
    .withColumn("days_since_last_incident",
                F.coalesce(F.datediff("created_date", "_last_incident_date"), F.lit(999)))
    .withColumn("incident_rate_6m",
                F.when(F.col("n_reads_6m") > 0, F.col("n_incidents_6m") / F.col("n_reads_6m")))
    .withColumn("prior_failure_rate",
                F.when(F.col("prior_visits") > 0, F.col("prior_failures") / F.col("prior_visits")))
    .withColumn("has_active_payment_plan", F.col("has_active_payment_plan").cast("int"))
    .drop("meter_install_year", "meter_replaced_date", "_last_incident_date")
    .fillna(0, subset=["n_reads_6m", "n_incidents_6m", "n_incidents_12m", "last_read_incident",
                       "prior_visits", "prior_failures", "last_visit_failed"]
                      + [f"n_{c.lower()}_6m" for c in INCIDENT_CODES]))

spark.sql(f"DROP TABLE IF EXISTS {T('gold_order_features')}")
features.write.saveAsTable(T("gold_order_features"))
spark.sql(f"ALTER TABLE {T('gold_order_features')} ALTER COLUMN order_id SET NOT NULL")
spark.sql(f"ALTER TABLE {T('gold_order_features')} ADD CONSTRAINT pk_order PRIMARY KEY (order_id)")
spark.sql(f"COMMENT ON TABLE {T('gold_order_features')} IS "
          "'Point-in-time features per suspension order, computed as of created_date (synthetic data)'")

labels = orders.select("order_id", "created_date", "is_dispatched", "is_executed")
labels.write.mode("overwrite").option("overwriteSchema", True).saveAsTable(T("gold_order_labels"))

print(f"gold_order_features: {spark.table(T('gold_order_features')).count():,} rows, "
      f"{len(spark.table(T('gold_order_features')).columns)} columns")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4 · Leakage and sanity checks

# COMMAND ----------

f = spark.table(T("gold_order_features"))
assert f.count() == orders.count(), "Every order must have exactly one feature row"
assert f.groupBy("order_id").count().filter("count > 1").count() == 0, "Duplicate order_id"
# monthly reads fall on day 2 to 26, so a 180-day window holds at most 7 of them
assert f.filter("n_reads_6m > 7").count() == 0, "Too many reads in the 6-month window, check the date filter"
print("Checks passed")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5 · Does the history separate executed from failed visits?

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT CASE WHEN f.n_incidents_6m = 0 THEN '0 incidents'
# MAGIC             WHEN f.n_incidents_6m = 1 THEN '1 incident'
# MAGIC             WHEN f.n_incidents_6m = 2 THEN '2 incidents'
# MAGIC             ELSE '3+ incidents' END                  AS incidents_last_6_months,
# MAGIC        COUNT(*)                                       AS dispatched_orders,
# MAGIC        ROUND(100 * AVG(l.is_executed), 1)             AS execution_rate_pct
# MAGIC FROM workspace.field_service.gold_order_features f
# MAGIC JOIN workspace.field_service.gold_order_labels   l USING (order_id)
# MAGIC WHERE l.is_dispatched
# MAGIC GROUP BY 1
# MAGIC ORDER BY 1
