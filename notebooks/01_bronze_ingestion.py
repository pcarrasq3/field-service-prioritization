# Databricks notebook source
# MAGIC %md
# MAGIC # 01 · Bronze ingestion
# MAGIC **AI-Powered Field Service Prioritization** (synthetic data)
# MAGIC
# MAGIC Loads the four raw CSV files from a Unity Catalog volume into Delta tables, unchanged,
# MAGIC plus two audit columns. Bronze keeps an exact copy of the source so every later step
# MAGIC can be traced back and rebuilt.
# MAGIC
# MAGIC **Run order:** run Step 1, upload the CSVs to the volume it creates, then run the rest.

# COMMAND ----------

CATALOG = "workspace"
SCHEMA = "field_service"
VOLUME = "raw"

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1 · Create the schema and the volume

# COMMAND ----------

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA} "
          "COMMENT 'Field service prioritization portfolio project. All data is synthetic.'")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {CATALOG}.{SCHEMA}.{VOLUME} "
          "COMMENT 'Raw synthetic CSV files'")
print(f"Upload the CSV files to: /Volumes/{CATALOG}/{SCHEMA}/{VOLUME}/")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2 · Check the files are in the volume

# COMMAND ----------

VOLUME_PATH = f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}"
FILES = ["accounts", "meters", "meter_reads", "suspension_orders"]

present = {f.name for f in dbutils.fs.ls(VOLUME_PATH)}
missing = [f"{n}.csv" for n in FILES if f"{n}.csv" not in present]
assert not missing, f"Missing files in the volume: {missing}"
display(dbutils.fs.ls(VOLUME_PATH))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3 · Write the bronze Delta tables

# COMMAND ----------

from pyspark.sql import functions as F

for name in FILES:
    df = (spark.read
          .option("header", True)
          .option("inferSchema", True)
          .csv(f"{VOLUME_PATH}/{name}.csv")
          .withColumn("_source_file", F.col("_metadata.file_path"))
          .withColumn("_ingested_at", F.current_timestamp()))

    table = f"{CATALOG}.{SCHEMA}.bronze_{name}"
    df.write.mode("overwrite").option("overwriteSchema", True).saveAsTable(table)
    spark.sql(f"COMMENT ON TABLE {table} IS 'Bronze copy of {name}.csv (synthetic data)'")
    print(f"{table}: {spark.table(table).count():,} rows")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4 · Quick checks

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT outcome, COUNT(*) AS orders, ROUND(100 * COUNT(*) / SUM(COUNT(*)) OVER (), 1) AS pct
# MAGIC FROM workspace.field_service.bronze_suspension_orders
# MAGIC GROUP BY outcome
# MAGIC ORDER BY orders DESC

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT read_code, COUNT(*) AS reads
# MAGIC FROM workspace.field_service.bronze_meter_reads
# MAGIC GROUP BY read_code
# MAGIC ORDER BY reads DESC
