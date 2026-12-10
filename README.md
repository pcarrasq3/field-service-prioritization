# AI-Powered Field Service Prioritization

**Predictive machine learning and a grounded GenAI assistant on Databricks for planning water service suspension visits: which orders to send first, which routes to verify before the crew goes out, and what changes when crew capacity changes.**

> **About the data**
> * The operational problem is inspired by my professional experience in utility field operations.
> * Every record, feature and result in this repository is **synthetic**. A Python script generated the data from scratch; nothing comes from, samples or anonymizes real utility records.
> * The improvements reported below come exclusively from this simulation. They are not savings or productivity gains measured in a real operation.

![Supervisor dashboard](docs/dashboard_overview.png)

## The business problem

A water utility sends crews every week to suspend service for non-payment. In the metropolitan region I worked in, only 30 to 40 percent of those orders could be executed. Most visits failed for access reasons: the meter was buried, blocked by a parked car, behind a locked gate or could not be found.

Meter readers record those same incidents every month, but weekly planning ignored that history and ranked orders by the size of the debt. Crews kept returning to meters they could not reach.

This project tests a simple idea: **use the reading history to rank each weekly plan by the probability that the visit can be executed**, and give supervisors a way to understand and question every priority.

## Results

### Test period

| | |
|---|---|
| Weekly plans evaluated | 26 (July 7 to December 29, 2025) |
| Dispatched orders | 7,544 (at least 262 per week, always more than crew capacity) |
| Executable orders | 2,819 (37.4%) |
| Not executable orders | 4,725 (62.6%) |

The model never saw this period during training, and the choice between logistic regression and gradient boosting was made on the validation period. See the note on champion promotion under Key design decisions.

### Metric

**Precision@K** for one weekly plan is the number of executed orders among the K orders ranked highest, divided by K, where K is the number of orders the crews can attempt that week. The value reported is the average over the 26 weekly plans. **Recall@K** is the share of all executable orders in the plan that fall inside the top K. The 95% confidence intervals come from a bootstrap that resamples whole weeks (2,000 resamples), so they reflect week to week variation.

### Results at 120 orders per week

| Ranking | Precision@120 (95% CI) | Executed visits per week (95% CI) |
|---|---|---|
| Current practice (highest debt first) | 36.7% (35.1 to 38.4) | 44.1 (42.1 to 46.1) |
| Simple rule (fewest recent incidents) | 48.2% (46.3 to 50.1) | 57.8 (55.6 to 60.2) |
| **Logistic regression (champion)** | **54.7% (53.0 to 56.4)** | **65.6 (63.7 to 67.6)** |

* With the same crews, the model executes **48.9% more suspensions** (95% CI 43.8 to 54.2) and avoids **28.4% of failed visits** (26.3 to 30.5).
* The model beats current practice in **all 26 weeks**. Its worst week (45.8%) matches the best week of the debt ranking.
* It also beats the best simple rule, so the extra complexity earns its place.

### Results by crew capacity

| Orders per week | Precision, debt first | Precision, model | More executed suspensions (95% CI) | Failed visits avoided (95% CI) |
|---|---|---|---|---|
| 60 | 36.0% | 61.3% | +70.4% (62.4 to 79.6) | 39.5% (36.8 to 42.2) |
| 90 | 36.8% | 57.6% | +56.6% (50.7 to 62.7) | 32.9% (30.6 to 35.3) |
| 120 | 36.7% | 54.7% | +48.9% (43.8 to 54.2) | 28.4% (26.3 to 30.5) |

The tighter the capacity, the more the ranking matters. Seen the other way, the model needs about **80 visits** to execute what the debt ranking executes with 120. Week by week results and the full capacity grid (30 to 240 orders) are in notebook `04b` and in the tables `gold_eval_weekly` and `gold_capacity_whatif`.

> These figures describe an experiment on synthetic data. They show that the method works when the access signal exists in the history, not what a real utility would gain.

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
| `04b_test_evaluation_details` | Test period size, week by week results, bootstrap confidence intervals and the capacity grid for the what-if analysis |
| `05_batch_scoring` | Scores each weekly plan, assigns tiers A, B and C and stores the top reasons behind every score |
| `06_genai_tools_and_knowledge` | Creates SQL functions as agent tools and indexes the field procedures with Vector Search |
| `07_supervisor_agent_eval` | Tool-calling agent for supervisors, traced and evaluated with MLflow GenAI |
| `08_model_serving` | Deploys the champion as a REST endpoint and checks it matches the batch scores |
| `09_supervisor_dashboard` | Builds and publishes the five-page AI/BI dashboard as code |

## Key design decisions

**No data leakage.** Every feature uses only readings and visit outcomes that existed on the Monday the order entered the plan. A model that could see the future would look excellent in testing and fail in operation. The gold notebook checks this explicitly.

**Split by time.** Training ran on orders before April 2025, model selection on April to June, and the final evaluation on July to December.

**Business metric first.** AUC alone does not tell a supervisor anything. The main metric is Precision@K per weekly plan, where K is crew capacity, plus the number of executed visits per week.

**Beat a simple rule, not only the status quo.** The incident rule captures much of the value. Reporting it keeps the claim honest and shows what the model adds on top.

**Explainable by design.** Logistic regression and gradient boosting were nearly tied on validation (50.8% versus 50.2% Precision@120), so the explainable model won. Each order stores its main reasons, calculated against the average order so that common traits (for example, being a residential account) never appear as a reason. Categories count only when the order actually has them.

**Feature cleanup with champion/challenger.** `account_type` duplicated `property_type`, so it was removed. Version 3 was promoted by comparing it with version 2 on the test period. Both scored 54.7% Precision@120, so that choice did not raise the reported result, but it did use the test period in a selection step. The promotion logic in notebook 04 now fits both versions on the training period and compares them on the validation period, so the test period is no longer used to decide which version becomes `champion`. Notebook 04 was then rerun with that logic: it registered version 4, the same configuration retrained on the same data, which passed the validation comparison and is now `champion`, with version 3 kept as `previous` for instant rollback. The test results above did not change. The serving endpoint still serves version 3, which has the same configuration. Since version 3, the endpoint returns probabilities instead of 0/1 labels.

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

The supervisor dashboard is built as code through the Lakeview API, so it can be versioned and rebuilt in any workspace. It has five pages:

| Page | What the supervisor gets |
|---|---|
| Executive Overview | Executed and failed visits against current practice, Precision@120, and the week by week comparison |
| Priority Management | The latest weekly plan split into tiers A, B and C, and every order ranked by its probability of execution |
| Route Intelligence | Routes and municipalities that concentrate tier C orders, where an access check should come before the crew |
| Model Explainability | The model weights in plain language, the most frequent risk reasons, and the reasons behind every order |
| What-if Analysis | A capacity selector from 30 to 240 orders per week that recalculates the expected result of both rankings |

The what-if page turns the model from a prediction into a planning tool: a supervisor can see what happens if a crew is added or lost before deciding.

![What-if analysis](docs/dashboard_whatif.png)

![Model explainability](docs/dashboard_explainability.png)

![Route intelligence](docs/dashboard_routes.png)

## Databricks capabilities used

Unity Catalog (volumes, Delta tables, constraints, primary keys, SQL functions, model registry with aliases), Delta Lake, MLflow tracking and model registry, Model Serving with scale to zero, Vector Search with a Delta Sync index and managed embeddings, Foundation Model APIs, MLflow tracing and GenAI evaluation, AI/BI dashboards built through the Lakeview API. Everything runs on **Databricks Free Edition** with serverless compute.

## How to run it

1. Create a Databricks Free Edition workspace.
2. Run `data_generation/generate_synthetic_data.py --out data` locally (Python 3.10 or later, `pip install -r requirements.txt`).
3. Import the `notebooks` folder into your workspace.
4. Run notebook 01 up to Step 1, upload the four CSV files to the `workspace.field_service.raw` volume, then run the rest.
5. Run notebooks 02 to 09 in order, with 04b right after 04. Notebook 06 creates a Vector Search endpoint and notebook 08 creates a serving endpoint; both take a few minutes the first time.
6. The notebooks that load the model pin `scikit-learn==1.9.1`, the version the registered model was trained with.

## Limitations and next steps

* The data is synthetic. The real test would be a pilot in one division, comparing executed visits against the current plan for several weeks.
* Payment before the visit is treated as cancellation and left out of the target; a second model could predict it.
* Scheduling (time of day, crew routing) is not optimized yet; the procedures already suggest it matters for carport meters.
* The agent would benefit from a larger evaluation set written with field supervisors.

## About

Built by **Pablo Carrasquillo Cardona**, operations and customer service analyst with more than 13 years in utility field operations, call center operations and business intelligence, and a Master's in Applied Artificial Intelligence. The problem comes from my own field experience. The idea was first explored in my Master's final project, done with a classmate; this implementation, its data, code and results are independent portfolio work.

Portfolio: [pablocarrasquillocardona.netlify.app](https://pablocarrasquillocardona.netlify.app)
