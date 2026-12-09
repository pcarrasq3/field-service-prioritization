# Data Dictionary

> **All data in this project is synthetic.** It was generated from scratch by
> `data_generation/generate_synthetic_data.py` (seed 42). It does not derive from,
> sample or anonymize any real utility records. Municipality names only provide a
> realistic geography.

## Scenario

A water utility dispatches crews to suspend service for non-payment. In the
simulated region only about 36% of dispatched orders can be executed, because
meters are buried, blocked by vehicles, behind locked gates or cannot be located.
Monthly meter readers record the same kinds of incidents, but weekly planning
ignores that history. The project tests whether using it improves prioritization.

## Tables

### accounts.csv (20,000 rows)

| Column | Type | Description |
|---|---|---|
| account_id | string | Account key (ACC000001) |
| municipality | string | Bayamon, Toa Baja or Catano |
| route_id | string | Meter-reading route (e.g. BAY-R07) |
| account_type | string | residential / commercial |
| property_type | string | house, walkup_apartment, condominium, commercial |
| tenure_years | int | Years as a customer |
| avg_monthly_bill_usd | float | Average monthly bill |
| has_active_payment_plan | bool | Customer has an active payment plan |

### meters.csv (20,000 rows, one per account)

| Column | Type | Description |
|---|---|---|
| meter_id | string | Meter key |
| account_id | string | FK to accounts |
| meter_location | string | sidewalk, carport, inside_gate, green_area |
| meter_install_year | int | Installation year |
| meter_diameter_in | float | Meter size in inches |
| meter_replaced_date | date | Date the meter was replaced and relocated (null if never) |

### meter_reads.csv (480,000 rows, 24 monthly reads per meter, Jan 2024 to Dec 2025)

| Column | Type | Description |
|---|---|---|
| read_id | string | Read key |
| meter_id | string | FK to meters |
| read_date | date | Date of the reading visit |
| read_code | string | REGULAR_READ or an incident: METER_BURIED, METER_NOT_FOUND, BLOCKED_BY_VEHICLE, NO_ACCESS, DOG |
| is_estimated | bool | Consumption was estimated because of an incident |
| consumption_m3 | float | Billed consumption |

### suspension_orders.csv (about 24,900 rows, weekly batches Jul 2024 to Dec 2025)

| Column | Type | Description |
|---|---|---|
| order_id | string | Order key |
| account_id | string | FK to accounts |
| created_date | date | Monday the order entered the weekly plan (**planning cutoff for features**) |
| scheduled_date | date | Date of the field visit |
| debt_amount_usd | float | Outstanding balance |
| days_past_due | int | Age of the debt |
| crew_id | string | Field crew assigned |
| outcome | string | EXECUTED, NOT_EXECUTED, CANCELLED_PAID |
| failure_reason | string | Reason when NOT_EXECUTED (incident codes above plus ADDRESS_NOT_FOUND) |

## Modeling rules

* **Target:** `outcome == EXECUTED` among dispatched orders. `CANCELLED_PAID` orders are excluded.
* **No leakage:** features may only use reads dated before `created_date` and prior
  visits whose `scheduled_date` is before `created_date`. `outcome`, `failure_reason`
  and `crew_id` of the order itself are never features.
* **Split by time:** train on orders created before 2025-07-01, test on later orders.
* **Business metric:** Precision@K per weekly batch, where K is crew capacity.

## Baseline check (validate_signal.py)

| Weekly plan of 120 orders | Precision@120 | Executed visits per week |
|---|---|---|
| Current practice (highest debt first) | 36.7% | 44.1 |
| Simple rule (fewest recent incidents) | 47.8% | 57.4 |
| Gradient boosting, quick check | 52.9% | 63.5 |

Test AUC of the quick model is about 0.70. These numbers only confirm the signal
is realistic and learnable; the real pipeline is built in Databricks.
