# Databricks notebook source
# MAGIC %md
# MAGIC # 06 · GenAI foundations: data tools and knowledge base
# MAGIC **AI-Powered Field Service Prioritization** (synthetic data)
# MAGIC
# MAGIC The supervisor assistant will answer from two grounded sources, never from memory:
# MAGIC 1. **Tools over the data:** SQL functions in Unity Catalog that read `gold_order_scores`.
# MAGIC    An agent can call them to look up an order, summarize a weekly plan or find risky routes.
# MAGIC 2. **A knowledge base:** short field procedure documents (fictional), indexed with
# MAGIC    Vector Search so the assistant can retrieve what to do in each situation.
# MAGIC
# MAGIC Free Edition allows one Vector Search endpoint with one unit and no Direct Vector Access,
# MAGIC so this notebook uses one endpoint and a Delta Sync index with managed embeddings.

# COMMAND ----------

# MAGIC %pip install -U -q databricks-vectorsearch databricks-sdk

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

CATALOG, SCHEMA = "workspace", "field_service"
T = lambda name: f"{CATALOG}.{SCHEMA}.{name}"
VS_ENDPOINT = "field-service-vs"
VS_INDEX = T("kb_chunks_index")
EMBEDDING_CANDIDATES = ["databricks-gte-large-en", "databricks-bge-large-en"]

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1 · Which model endpoints does this workspace offer?
# MAGIC Free Edition does not offer every model, so we check before building on one.

# COMMAND ----------

from databricks.sdk import WorkspaceClient

w = WorkspaceClient()
available = sorted(e.name for e in w.serving_endpoints.list())
print("\n".join(available))

EMBEDDING_MODEL = next((m for m in EMBEDDING_CANDIDATES if m in available), None)
assert EMBEDDING_MODEL, f"No embedding endpoint among {EMBEDDING_CANDIDATES}. Share this list to choose another."
print(f"\nEmbedding model: {EMBEDDING_MODEL}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2 · Tools over the data (Unity Catalog SQL functions)
# MAGIC Each function has a clear comment: the agent reads it to decide when to call the tool.

# COMMAND ----------

spark.sql(f"""
CREATE OR REPLACE FUNCTION {T('get_order_priority')}(order_id_in STRING COMMENT 'Suspension order id, e.g. SO0024629')
RETURNS TABLE (order_id STRING, plan_date DATE, municipality STRING, route_id STRING, meter_location STRING,
               p_executed DOUBLE, week_rank INT, priority_tier STRING, risk_reasons STRING, favorable_reasons STRING)
COMMENT 'Returns the model priority of one suspension order: probability of execution, rank in its weekly plan, tier and the reasons behind the score. Use it to explain why an order has its priority.'
RETURN SELECT order_id, created_date, municipality, route_id, meter_location,
              ROUND(score, 3), CAST(week_rank AS INT), priority_tier,
              array_join(risk_reasons, '; '), array_join(favorable_reasons, '; ')
       FROM {T('gold_order_scores')}
       WHERE order_id = upper(trim(order_id_in))
""")

spark.sql(f"""
CREATE OR REPLACE FUNCTION {T('get_weekly_plan_summary')}(plan_date STRING DEFAULT NULL COMMENT 'Monday of the weekly plan as YYYY-MM-DD; NULL means the latest plan')
RETURNS TABLE (plan_date DATE, priority_tier STRING, orders BIGINT, in_capacity BIGINT, avg_p_executed DOUBLE)
COMMENT 'Summarizes a weekly suspension plan by priority tier: number of orders, how many fall inside crew capacity and the average probability of execution. Use it for questions about the plan as a whole.'
RETURN SELECT created_date, priority_tier, COUNT(*), SUM(CAST(in_weekly_plan AS INT)), ROUND(AVG(score), 3)
       FROM {T('gold_order_scores')}
       WHERE created_date = COALESCE(CAST(plan_date AS DATE), (SELECT MAX(created_date) FROM {T('gold_order_scores')}))
       GROUP BY created_date, priority_tier
""")

spark.sql(f"""
CREATE OR REPLACE FUNCTION {T('get_risky_routes')}(
    plan_date STRING DEFAULT NULL COMMENT 'Monday of the weekly plan as YYYY-MM-DD; NULL means the latest plan',
    municipality_in STRING DEFAULT NULL COMMENT 'Bayamon, Toa Baja or Catano; NULL means all')
RETURNS TABLE (route_id STRING, municipality STRING, orders BIGINT, verify_access_orders BIGINT, avg_p_executed DOUBLE)
COMMENT 'Lists the routes with the most orders that need access verification (tier C) in a weekly plan, optionally for one municipality. Use it to decide where to send a field verification before the suspension visit.'
RETURN SELECT route_id, municipality, COUNT(*),
              SUM(CASE WHEN priority_tier LIKE 'C%' THEN 1 ELSE 0 END), ROUND(AVG(score), 3)
       FROM {T('gold_order_scores')}
       WHERE created_date = COALESCE(CAST(plan_date AS DATE), (SELECT MAX(created_date) FROM {T('gold_order_scores')}))
         AND (municipality_in IS NULL OR lower(municipality) = lower(municipality_in))
       GROUP BY route_id, municipality
       ORDER BY 4 DESC, 5 ASC
       LIMIT 10
""")
print("Functions created")

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT * FROM workspace.field_service.get_order_priority('SO0024629')

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT * FROM workspace.field_service.get_weekly_plan_summary(NULL) ORDER BY priority_tier

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT * FROM workspace.field_service.get_risky_routes(NULL, 'Bayamon')

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3 · Knowledge base: fictional field procedures
# MAGIC Written for this project. One section per row keeps chunks short and self-contained.

# COMMAND ----------

DOCS = [
    ("PRC-01", "Priority tiers", "How to read the weekly plan",
     "Every suspension order in the weekly plan has a priority tier from the model. Tier A means a high "
     "probability that the crew can execute the suspension. Tier B is medium. Tier C means the order is likely "
     "to fail for access reasons, so access should be verified before the suspension visit. Crews attempt orders "
     "in rank order until weekly capacity is reached. A supervisor may move an order up or down, but must record "
     "the reason in the plan notes."),
    ("PRC-02", "Buried meter", "What to do when a meter is reported buried",
     "If meter readers or a previous visit reported the meter buried, assign the order to a crew that carries a "
     "probe and a shovel. The crew should look for the curb box using the meter number and the property layout. "
     "If the meter is not uncovered within fifteen minutes, close the visit as not executed with the code "
     "METER_BURIED and request a meter excavation work order. Do not schedule a second suspension visit until the "
     "excavation is completed."),
    ("PRC-03", "Blocked by a vehicle", "Meters in carports or blocked by parked vehicles",
     "Meters inside carports are often blocked by a parked vehicle. Schedule these orders early in the morning or "
     "mid-morning on weekdays, when vehicles are more likely to be away. If the meter is blocked, the crew may ask "
     "the occupant to move the vehicle but must never touch the vehicle. Close the visit with the code "
     "BLOCKED_BY_VEHICLE and suggest a different time slot for the next attempt."),
    ("PRC-04", "No access", "Locked gates and meters inside the property",
     "When the meter is behind a locked gate or inside the property, the crew cannot enter without the occupant. "
     "Orders with repeated NO_ACCESS codes should receive an access verification visit or a phone call to agree on "
     "a time before the suspension is attempted. Repeated no access over three or more visits should be escalated "
     "to the field supervisor to evaluate relocating the meter outside the property line."),
    ("PRC-05", "Dog on premises", "Safety when a dog prevents access",
     "Crew safety comes first. If a dog is loose on the premises, the crew must not enter and must close the visit "
     "with the code DOG. The next attempt should be coordinated with the occupant by phone. Supervisors should not "
     "assign these orders to crews working alone."),
    ("PRC-06", "Meter or address not found", "Location problems",
     "If the meter cannot be located, check the meter number against the route sheet and look for the curb box near "
     "the property line. If the address itself cannot be found, close the visit with ADDRESS_NOT_FOUND and send the "
     "account to the data quality team to correct the address and the route assignment before the next plan."),
    ("PRC-07", "Payment before the visit", "Cancelling an order when the customer pays",
     "If the customer pays the balance or enrolls in a payment plan before the visit, the order is cancelled and "
     "removed from the crew's route. Crews should confirm the account status in the mobile app before starting any "
     "suspension, because payments can post on the same day."),
    ("PRC-08", "Access verification visit", "When and how to verify access first",
     "An access verification visit is a short stop, without suspension, to confirm that the meter can be reached. "
     "It is recommended for tier C orders and for any order whose last visit failed. The verifier records the meter "
     "location, any obstacle and the best time to return. Verified orders can be moved up in the next weekly plan."),
    ("MDL-01", "About the prioritization model", "What the model does and does not do",
     "The prioritization model estimates the probability that a suspension visit will be executed, using only "
     "information known on the day the plan is built: meter reading incidents, previous visit outcomes, meter "
     "location and age, and account attributes. It does not decide who is suspended; it only orders the visits. "
     "All data in this project is synthetic. The model was tested on six months it never saw during training."),
]

rows = [(f"{doc_id}-{i}", doc_id, title, section, content)
        for i, (doc_id, title, section, content) in enumerate(DOCS, start=1)]
kb = spark.createDataFrame(rows, "chunk_id string, doc_id string, title string, section string, content string")

spark.sql(f"DROP TABLE IF EXISTS {T('kb_chunks')}")
kb.write.saveAsTable(T("kb_chunks"))
spark.sql(f"ALTER TABLE {T('kb_chunks')} SET TBLPROPERTIES (delta.enableChangeDataFeed = true)")
spark.sql(f"COMMENT ON TABLE {T('kb_chunks')} IS 'Fictional field procedure chunks for the supervisor assistant'")
display(spark.table(T("kb_chunks")))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4 · Vector Search endpoint and Delta Sync index
# MAGIC Creating the endpoint takes several minutes the first time.

# COMMAND ----------

import time
from databricks.vector_search.client import VectorSearchClient

vsc = VectorSearchClient(disable_notice=True)

if VS_ENDPOINT not in [e["name"] for e in vsc.list_endpoints().get("endpoints", [])]:
    vsc.create_endpoint(name=VS_ENDPOINT, endpoint_type="STANDARD")

while True:
    state = vsc.get_endpoint(VS_ENDPOINT)["endpoint_status"]["state"]
    print(f"endpoint {VS_ENDPOINT}: {state}")
    if state == "ONLINE":
        break
    assert state not in ("OFFLINE", "FAILED"), "Endpoint failed, check the Compute > Vector Search page"
    time.sleep(30)

# COMMAND ----------

existing = [i["name"] for i in vsc.list_indexes(VS_ENDPOINT).get("vector_indexes", [])]
if VS_INDEX in existing:
    index = vsc.get_index(VS_ENDPOINT, VS_INDEX)
    index.sync()
else:
    index = vsc.create_delta_sync_index(
        endpoint_name=VS_ENDPOINT,
        index_name=VS_INDEX,
        source_table_name=T("kb_chunks"),
        pipeline_type="TRIGGERED",
        primary_key="chunk_id",
        embedding_source_column="content",
        embedding_model_endpoint_name=EMBEDDING_MODEL,
    )

while not index.describe().get("status", {}).get("ready", False):
    print("index:", index.describe().get("status", {}).get("detailed_state"))
    time.sleep(30)
print("Index ready")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5 · Retrieval test

# COMMAND ----------

for q in ["The meter was covered with dirt, what should the crew do?",
          "What does tier C mean?",
          "A dog would not let the crew in"]:
    hits = index.similarity_search(query_text=q, columns=["chunk_id", "title"], num_results=2)
    print(q, "->", [(r[0], r[1]) for r in hits["result"]["data_array"]])
