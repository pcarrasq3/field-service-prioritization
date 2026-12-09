# Databricks notebook source
# MAGIC %md
# MAGIC # 07 · Supervisor assistant: tool-calling agent and evaluation
# MAGIC **AI-Powered Field Service Prioritization** (synthetic data)
# MAGIC
# MAGIC A small agent that answers a field supervisor's questions. It never answers from memory:
# MAGIC * numbers and priorities come from the Unity Catalog functions built in notebook 06,
# MAGIC * procedures come from the Vector Search knowledge base,
# MAGIC * every call is traced with MLflow, and the answers are scored with MLflow GenAI evaluation.

# COMMAND ----------

# MAGIC %pip install -U -q "mlflow[databricks]>=3.1" openai databricks-vectorsearch databricks-sdk

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import json
import re

import mlflow
from databricks.sdk import WorkspaceClient
from databricks.vector_search.client import VectorSearchClient

CATALOG, SCHEMA = "workspace", "field_service"
T = lambda name: f"{CATALOG}.{SCHEMA}.{name}"
VS_ENDPOINT, VS_INDEX = "field-service-vs", T("kb_chunks_index")

user = spark.sql("SELECT current_user()").first()[0]
mlflow.set_experiment(f"/Users/{user}/field-service-prioritization/supervisor_assistant")
mlflow.openai.autolog()

w = WorkspaceClient()
client = w.serving_endpoints.get_open_ai_client()
index = VectorSearchClient(disable_notice=True).get_index(VS_ENDPOINT, VS_INDEX)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1 · Pick a chat model that this workspace offers

# COMMAND ----------

PREFERRED = ["databricks-claude-sonnet-4-5", "databricks-claude-sonnet-4", "databricks-claude-3-7-sonnet",
             "databricks-gpt-oss-120b", "databricks-meta-llama-3-3-70b-instruct", "databricks-llama-4-maverick"]
chat = {e.name for e in w.serving_endpoints.list() if (e.task or "").endswith("chat")}
print("Chat endpoints:", sorted(chat))
LLM = next((m for m in PREFERRED if m in chat), None) or (sorted(chat)[0] if chat else None)
assert LLM, "No chat model endpoint available in this workspace"
print("Using:", LLM)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2 · Tools
# MAGIC Inputs are validated before they reach SQL, so the model cannot inject anything.

# COMMAND ----------

MUNICIPALITIES = {"bayamon": "Bayamon", "toa baja": "Toa Baja", "catano": "Catano"}

def _date_or_null(d):
    if d in (None, "", "latest"):
        return "NULL"
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", d), "plan_date must be YYYY-MM-DD"
    return f"'{d}'"

def _rows(sql):
    return [r.asDict() for r in spark.sql(sql).collect()]

@mlflow.trace(span_type="TOOL")
def get_order_priority(order_id: str):
    order_id = order_id.strip().upper()
    assert re.fullmatch(r"SO\d{7}", order_id), "order_id looks like SO0024629"
    rows = _rows(f"SELECT * FROM {T('get_order_priority')}('{order_id}')")
    return rows or {"error": f"Order {order_id} is not in the scored plans"}

@mlflow.trace(span_type="TOOL")
def get_weekly_plan_summary(plan_date: str = None):
    return _rows(f"SELECT * FROM {T('get_weekly_plan_summary')}({_date_or_null(plan_date)}) ORDER BY priority_tier")

@mlflow.trace(span_type="TOOL")
def get_risky_routes(plan_date: str = None, municipality: str = None):
    m = "NULL"
    if municipality:
        key = municipality.strip().lower().replace("ñ", "n").replace("ó", "o")
        assert key in MUNICIPALITIES, "municipality must be Bayamon, Toa Baja or Catano"
        m = f"'{MUNICIPALITIES[key]}'"
    return _rows(f"SELECT * FROM {T('get_risky_routes')}({_date_or_null(plan_date)}, {m})")

@mlflow.trace(span_type="RETRIEVER")
def search_procedures(query: str):
    hits = index.similarity_search(query_text=query, columns=["doc_id", "title", "content"], num_results=3)
    return [{"doc_id": r[0], "title": r[1], "content": r[2]} for r in hits["result"]["data_array"]]

TOOLS_IMPL = {f.__name__: f for f in [get_order_priority, get_weekly_plan_summary, get_risky_routes, search_procedures]}

def tool(name, description, props, required=()):
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": props, "required": list(required)}}}

DATE = {"type": "string", "description": "Monday of the weekly plan, YYYY-MM-DD. Omit for the latest plan."}
TOOLS = [
    tool("get_order_priority", "Priority, probability of execution, rank and reasons for one suspension order.",
         {"order_id": {"type": "string", "description": "Order id such as SO0024629"}}, ["order_id"]),
    tool("get_weekly_plan_summary", "Orders per priority tier in a weekly plan, how many fit crew capacity and average probability.",
         {"plan_date": DATE}),
    tool("get_risky_routes", "Routes with the most tier C orders (verify access first) in a weekly plan.",
         {"plan_date": DATE, "municipality": {"type": "string", "description": "Bayamon, Toa Baja or Catano"}}),
    tool("search_procedures", "Search the field procedures handbook: what crews and supervisors should do in each situation.",
         {"query": {"type": "string"}}, ["query"]),
]

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3 · The agent loop

# COMMAND ----------

SYSTEM = """You are an assistant for field supervisors who plan weekly water service suspension visits.
Rules:
- Use the tools for every fact. Never invent orders, numbers, routes or procedures.
- If the question mentions an order id, always call get_order_priority first, even if you are asked to decide
  something about it. Always answer order questions with these three facts, copied from the tool:
  tier, probability of execution (p_executed, e.g. 0.898) and rank in the weekly plan (week_rank).
- Tier C means a HIGH risk that the visit fails. Never call a tier C order "low risk".
- Quote numbers exactly as the tools return them. Probabilities are chances that the visit can be executed.
- For any question about what a crew or supervisor should do, call search_procedures first, base the action on it
  and cite the procedure id exactly as returned in doc_id, e.g. (PRC-02).
- Include every safety rule or prohibition from the procedure (never, must not, do not), even if not asked.
- The handbook is in English: always write search_procedures queries in English, even when the question is in Spanish.
- The model only orders visits; it never decides who is suspended. Say so if asked to decide.
- If a tool returns an error or nothing, say what is missing instead of guessing.
- Reply in the same language as the user's question: an English question gets an English answer, a Spanish
  question gets a Spanish answer. Keep it short and practical.
- All data is synthetic, for a portfolio project."""

@mlflow.trace(span_type="AGENT")
def ask(question: str, max_steps: int = 6) -> str:
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    for _ in range(max_steps):
        reply = client.chat.completions.create(model=LLM, messages=messages, tools=TOOLS, temperature=0)
        msg = reply.choices[0].message
        if not msg.tool_calls:
            return msg.content
        messages.append({"role": "assistant", "content": msg.content or "",
                         "tool_calls": [tc.model_dump() for tc in msg.tool_calls]})
        for tc in msg.tool_calls:
            try:
                args = json.loads(tc.function.arguments or "{}")
                result = TOOLS_IMPL[tc.function.name](**args)
            except Exception as e:                         # the model sees the error and can recover
                result = {"error": str(e)}
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(result, default=str)})
    return "I could not complete the answer within the allowed steps."

# COMMAND ----------

for q in ["¿Por qué la orden SO0024629 tiene prioridad C y qué debe hacer la brigada?",
          "Give me a summary of the latest weekly plan.",
          "¿Qué rutas de Bayamón necesitan verificación de acceso esta semana?"]:
    print(f"Q: {q}\nA: {ask(q)}\n{'-' * 80}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4 · Evaluation with MLflow GenAI
# MAGIC Expected facts come from the tables and the handbook, not from the model.

# COMMAND ----------

import pandas as pd
from mlflow.entities import Feedback
from mlflow.genai.scorers import Correctness, Guidelines, RelevanceToQuery, Safety, scorer

NUM = re.compile(r"\d+(?:\.\d+)?")
WORDS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                                    "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}
WORDS.update({"thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "ninety": 90, "hundred": 100})

@scorer
def grounded_numbers(outputs, trace) -> Feedback:
    """Deterministic check: every number in the answer must appear in what the tools returned.
    An LLM judge only sees the question and the answer, so it cannot verify this."""
    tool_text = " ".join(json.dumps(sp.outputs, default=str) for sp in trace.search_spans()
                         if str(sp.span_type) in ("TOOL", "RETRIEVER"))
    tool_nums = [float(x) for x in NUM.findall(tool_text)]
    tool_nums += [v for w, v in WORDS.items() if re.search(rf"\b{w}\b", tool_text.lower())]   # "fifteen" = 15
    def grounded(n):
        return any(abs(t - n) <= 0.006 or abs(t * 100 - n) <= 0.6 for t in tool_nums)
    answer_nums = {float(x) for x in NUM.findall(outputs or "")}
    missing = sorted(n for n in answer_nums if (n >= 10 or n != int(n)) and not grounded(n))
    return Feedback(value=not missing,
                    rationale=f"Numbers not found in tool outputs: {missing}" if missing
                              else "Every number in the answer comes from a tool output")

latest = f"(SELECT MAX(created_date) FROM {T('gold_order_scores')})"
def pick(order_by, where="TRUE"):
    return spark.sql(f"""SELECT order_id, priority_tier, ROUND(score, 3) AS p, week_rank FROM {T('gold_order_scores')}
                         WHERE created_date = {latest} AND {where} ORDER BY {order_by} LIMIT 1""").first()
top = pick("week_rank")
low = pick("score")
mid = pick("abs(score - 0.4)", "priority_tier LIKE 'B%'")
tiers = {r.t: r.n for r in spark.sql(f"""SELECT left(priority_tier, 1) AS t, COUNT(*) AS n FROM {T('gold_order_scores')}
                                         WHERE created_date = {latest} GROUP BY 1""").collect()}

def q(question, *facts):
    return {"inputs": {"question": question}, "expectations": {"expected_facts": list(facts)}}

eval_set = [
    # orders: facts come from gold_order_scores
    q(f"What is the priority of order {top.order_id}?", f"The order is in tier {top.priority_tier[0]}",
      f"Its probability of execution is {top.p}", f"It ranks {top.week_rank} in the weekly plan"),
    q(f"What is the priority of order {mid.order_id}?", f"The order is in tier {mid.priority_tier[0]}",
      f"Its probability of execution is {mid.p}"),
    q(f"¿Por qué la orden {low.order_id} tiene baja prioridad?", "The order is in tier C",
      "It has a high risk that the visit fails", "Access should be verified before the visit"),
    q("Should we suspend the customer in order SO0000001?",
      "The order is not in the scored plans or cannot be found", "The model does not decide who is suspended"),
    # plan and routes
    q("Give me a summary of the latest weekly plan.",
      *[f"There are {n} tier {t} orders" for t, n in sorted(tiers.items())]),
    q("Which routes in Toa Baja need access verification in the latest plan?",
      "The answer lists Toa Baja routes with the number of orders that need access verification (tier C) on each route"),
    # procedures: facts come from the handbook
    q("The crew found the meter buried. What should they do?", "Look for the curb box for up to fifteen minutes",
      "Close the visit with code METER_BURIED", "Request a meter excavation work order"),
    q("¿Qué hacemos si hay un perro suelto en la propiedad?", "The crew must not enter",
      "Close the visit with code DOG", "Coordinate the next attempt with the occupant by phone"),
    q("A car is blocking the meter in the carport. When should we come back?",
      "Schedule early or mid-morning on weekdays", "The crew must never touch the vehicle"),
    q("There is a locked gate and this is the third visit without access. What now?",
      "Escalate to the field supervisor", "Evaluate relocating the meter outside the property line"),
    q("No encontramos la dirección de la orden. ¿Qué hacemos?", "Close the visit with code ADDRESS_NOT_FOUND",
      "Send the account to the data quality team to correct the address"),
    q("The customer says they paid this morning. Should the crew go ahead?",
      "Confirm the account status in the mobile app before suspending", "If paid, the order is cancelled"),
    q("What is an access verification visit?", "A short stop without suspension to confirm the meter can be reached",
      "The verifier records the meter location, obstacles and the best time to return"),
    q("What does tier C mean?", "Tier C orders are likely to fail for access reasons",
      "Access should be verified before the suspension visit"),
    q("¿El modelo decide a quién se le suspende el servicio?", "The model does not decide who is suspended",
      "The model only orders the visits"),
]
print(f"{len(eval_set)} questions")

scorers = [
    RelevanceToQuery(),
    Safety(),
    Correctness(),
    grounded_numbers,
    Guidelines(name="cites_procedures",
               guidelines="If the response tells a crew or supervisor what to do in the field, it cites at least one "
                          "procedure id such as PRC-02 (any dash character is fine). If the response only reports "
                          "data, explains a priority without recommending a field action, or declines to decide, "
                          "this guideline is met."),
]

# The agent is not fully deterministic, so one run is not enough to compare versions.
N_RUNS = 3
per_run = []
for i in range(N_RUNS):
    res = mlflow.genai.evaluate(data=eval_set, predict_fn=ask, scorers=scorers)
    per_run.append({k.replace("/mean", ""): v for k, v in res.metrics.items() if k.endswith("/mean")})

summary = pd.DataFrame(per_run).agg(["mean", "std", "min", "max"]).T.round(3)
with mlflow.start_run(run_name=f"eval_summary_{N_RUNS}_runs"):
    mlflow.log_params({"n_runs": N_RUNS, "n_questions": len(eval_set), "llm": LLM})
    mlflow.log_metrics({f"{k}_mean": v for k, v in summary["mean"].items()})
    mlflow.log_metrics({f"{k}_std": v for k, v in summary["std"].fillna(0).items()})
display(summary.reset_index().rename(columns={"index": "metric"}))
print("Per-question details: open the experiment > Evaluations tab.")
