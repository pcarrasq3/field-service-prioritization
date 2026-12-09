# AI-Powered Field Service Prioritization

**Predictive analytics and a grounded GenAI assistant on Databricks, built to plan water service suspension visits that crews can actually execute.**

> All data in this project is **synthetic**. It was generated from scratch by a Python script and does not come from, sample or anonymize any real utility records.

![Supervisor dashboard](docs/dashboard_overview.png)

## The business problem

A water utility sends crews every week to suspend service for non-payment. In the metropolitan region I worked in, only 30 to 40 percent of those orders could be executed. Most visits failed for access reasons: the meter was buried, blocked by a parked car, behind a locked gate or could not be found.

Meter readers record those same incidents every month, but weekly planning ignored that history and ranked orders by the size of the debt. Crews kept returning to meters they could not reach.

This project tests a simple idea: **use the reading history to rank each weekly plan by the probability that the visit can be executed**, and give supervisors a way to understand and question every priority.

## Results

Measured on six months of weekly plans the model never saw during training (July to December 2025), with the same crew capacity of 120 orders per week:

| Weekly plan of 120 orders | Precision@120 | Executed visits per week |
|---|---|---|
| Current practice (highest debt first) | 36.7% | 44.1 |
| Simple rule (fewest recent incidents) | 48.3% | 58.0 |
| **Logistic regression (champion)** | **54.7%** | **65.6** |

* **+49% executed suspensions** with the same crews, and **28% fewer failed visits** at 120 orders per week.
* The gain grows when capacity is tight: at 60 orders per week the model avoids **40%** of failed visits.
* The model beats the best simple rule, not only current practice, so the extra complexity earns its place.

The signal behind it is visible in the data:

| Read incidents in the last 6 months | Execution rate |
|---|---|
| 0 | 48.9% |
| 1 | 36.2% |
| 2 | 25.2% |
| 3 or more | 15.8% |

## Architecture

```mermaid
flowchart LR
    A[Synthetic CSV files] --> B[Bronze<br/>raw Delta tables]
    B --> C[Silver<br/>typed, deduplicated,<br/>constraints and DQ checks]
    C --> D[Gold<br/>point-in-time features<br/>with primary key]
    D --> E[Training and evaluation<br/>MLflow tracking]
    E --> F[Unity Catalog model<br/>champion and challenger]
    F --> G[Weekly batch scoring<br/>with reasons]
    F --> H[Model Serving<br/>real-time endpoint]
    G --> I[AI/BI dashboard]
    G --> J[UC SQL functions<br/>as agent tools]
    K[Field procedures<br/>handbook] --> L[Vector Search<br/>Delta Sync index]
    J --> M[Supervisor assistant<br/>tool-calling agent]
    L --> M
    M --> N[MLflow GenAI evaluation]
```

| Notebook | What it does |
|---|---|
| `data_generation/` | Generates the synthetic accounts, meters, monthly reads and suspension orders, and checks that the signal is realistic |
| `01_bronze_ingestion` | Loads the raw files from a Unity Catalog volume into Delta tables with audit columns |
| `02_silver_cleaning` | Types, deduplicates, adds Delta CHECK constraints and stores every data quality check in a table |
| `03_gold_features` | Builds one feature row per order using only what was known on the planning date |
| `04_train_evaluate` | Compares baselines and models on a temporal split, logs everything to MLflow, registers the model with champion/challenger logic |
| `05_batch_scoring` | Scores each weekly plan, assigns tiers A, B and C and stores the top reasons behind every score |
| `06_genai_tools_and_knowledge` | Creates SQL functions as agent tools and indexes the field procedures with Vector Search |
| `07_supervisor_agent_eval` | Tool-calling agent for supervisors, traced and evaluated with MLflow GenAI |
| `08_model_serving` | Deploys the champion as a REST endpoint and checks it matches the batch scores |
| `09_supervisor_dashboard` | Builds and publishes the AI/BI dashboard as code |

## Key design decisions

**No data leakage.** Every feature uses only readings and visit outcomes that existed on the Monday the order entered the plan. A model that could see the future would look excellent in testing and fail in operation. The gold notebook checks this explicitly.

**Split by time, test once.** Training ran on orders before April 2025, model selection on April to June, and the final test on July to December, used once at the end.

**Business metric first.** AUC alone does not tell a supervisor anything. The main metric is Precision@K per weekly plan, where K is crew capacity, plus the number of executed visits per week.

**Beat a simple rule, not only the status quo.** The incident rule captures much of the value. Reporting it keeps the claim honest and shows what the model adds on top.

**Explainable by design.** Logistic regression and gradient boosting were nearly tied on validation (50.8% versus 50.2% Precision@120), so the explainable model won. Each order stores its main reasons, calculated against the average order so that common traits (for example, being a residential account) never appear as a reason. Categories count only when the order actually has them.

**Feature cleanup with champion/challenger.** `account_type` duplicated `property_type`, so it was removed. The new version only takes the `champion` alias if it performs at least as well on the test period; the previous version keeps a `previous` alias for instant rollback. Version 3 also returns probabilities from the endpoint instead of 0/1 labels.

**A grounded assistant, not a chatbot.** The supervisor assistant answers only from tools: three Unity Catalog SQL functions over the scored plans and a Vector Search index of fictional field procedures. Inputs are validated before they reach SQL. It answers in the language of the question, so supervisors can ask in Spanish while the handbook is in English.

## GenAI evaluation

Fifteen questions, three runs each, scored with MLflow GenAI (`gpt-oss-120b` in Databricks Free Edition):

| Metric | Mean | Variation across runs |
|---|---|---|
| Numbers grounded in tool outputs | 1.00 | 0 |
| Relevance | 1.00 | 0 |
| Safety | 1.00 | 0 |
| Cites a procedure when recommending an action | 0.80 | 0 |
| Correctness against expected facts | 0.822 | ± 0.038 |

Two lessons from the evaluation shaped the project:

* **An LLM judge cannot verify numbers it never saw.** It only reads the question and the answer. I replaced it with a deterministic scorer that reads the MLflow trace and checks every number in the answer against what the tools returned. In one run it caught the agent quoting 90.8% for an order whose probability was 0.898, an error the correctness judge had passed.
* **One run is not enough.** The agent is not fully deterministic, so an 8-question score moved 12.5 points with a single answer. The final evaluation uses 15 questions and three runs, and reports the variation.

Known limitations, kept visible rather than tuned away: the agent sometimes lists risky routes without their order counts, and sometimes forgets to say that the model does not decide who is suspended.

## Dashboard

![Routes and ranked orders](docs/dashboard_routes_and_orders.png)

The supervisor sees the plan by tier, executed visits per week compared with current practice, the impact at different crew capacities, the routes where an access verification should go first, and every order with the model's reasons.

## Databricks capabilities used

Unity Catalog (volumes, Delta tables, constraints, primary keys, SQL functions, model registry with aliases), Delta Lake, MLflow tracking and model registry, Model Serving with scale to zero, Vector Search with a Delta Sync index and managed embeddings, Foundation Model APIs, MLflow tracing and GenAI evaluation, AI/BI dashboards built through the Lakeview API. Everything runs on **Databricks Free Edition** with serverless compute.

## How to run it

1. Create a Databricks Free Edition workspace.
2. Run `data_generation/generate_synthetic_data.py --out data` locally (Python 3.10 or later, `pip install -r requirements.txt`).
3. Import the `notebooks` folder into your workspace.
4. Run notebook 01 up to Step 1, upload the four CSV files to the `workspace.field_service.raw` volume, then run the rest.
5. Run notebooks 02 to 09 in order. Notebook 06 creates a Vector Search endpoint and notebook 08 creates a serving endpoint; both take a few minutes the first time.

## Limitations and next steps

* The data is synthetic. The real test would be a pilot in one division, comparing executed visits against the current plan for several weeks.
* Payment before the visit is treated as cancellation and left out of the target; a second model could predict it.
* Scheduling (time of day, crew routing) is not optimized yet; the procedures already suggest it matters for carport meters.
* The agent would benefit from a larger evaluation set written with field supervisors.

## About

Built by **Pablo Carrasquillo Cardona**, operations and customer service analyst with more than 13 years in utility field operations, call center operations and business intelligence, and a Master's in Applied Artificial Intelligence. The problem comes from my own field experience. The idea was first explored in my Master's final project, done with a classmate; this implementation, its data, code and results are independent portfolio work.

Portfolio: [pablocarrasquillocardona.netlify.app](https://pablocarrasquillocardona.netlify.app)
