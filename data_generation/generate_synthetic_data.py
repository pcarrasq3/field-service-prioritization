"""
Synthetic data generator for the AI-Powered Field Service Prioritization project.

ALL DATA PRODUCED BY THIS SCRIPT IS FICTITIOUS. It is generated from scratch with
random processes and does not derive from, sample, or anonymize any real utility
records. Municipality names are used only to give the scenario a realistic
geography.

Business scenario
-----------------
A water utility sends crews to suspend service for non-payment. Many visits fail
because the meter cannot be reached: it is buried, blocked by a parked vehicle,
behind a locked gate, or cannot be located. The monthly meter-reading history
already records these same incidents, but weekly suspension planning ignores it.

Each meter has a hidden "accessibility risk" that drives both:
  1. the incident codes recorded by meter readers every month, and
  2. the probability that a suspension visit fails.
The hidden risk is never exported. A model can only learn it indirectly from the
reading history, meter attributes and past visit outcomes, which is exactly the
hypothesis the project tests.

Usage
-----
    python generate_synthetic_data.py --out ../data --seed 42

Outputs (CSV): accounts, meters, meter_reads, suspension_orders
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
N_ACCOUNTS = 20_000
READ_START = "2024-01-01"
READ_MONTHS = 24                     # Jan 2024 to Dec 2025
ORDER_START = "2024-07-01"           # leaves 6 months of reading history
ORDER_END = "2025-12-31"
TARGET_EXECUTION_RATE = 0.36         # share of dispatched (not cancelled) orders executed
N_CREWS = 12

MUNICIPALITIES = {                   # name: (share of accounts, number of routes)
    "Bayamon": (0.55, 22),
    "Toa Baja": (0.28, 12),
    "Catano": (0.17, 8),
}

# Where the meter sits, how common it is, and how much it adds to access risk
METER_LOCATIONS = {
    "sidewalk":       (0.55, 0.00),
    "carport":        (0.20, 0.55),
    "inside_gate":    (0.12, 0.85),
    "green_area":     (0.13, 1.00),
}

# Incident types each location tends to produce (relative weights)
INCIDENT_PROFILE = {
    "sidewalk":    {"METER_BURIED": 3, "METER_NOT_FOUND": 3, "BLOCKED_BY_VEHICLE": 2, "NO_ACCESS": 1, "DOG": 0.5},
    "carport":     {"METER_BURIED": 1, "METER_NOT_FOUND": 1, "BLOCKED_BY_VEHICLE": 7, "NO_ACCESS": 2, "DOG": 1},
    "inside_gate": {"METER_BURIED": 1, "METER_NOT_FOUND": 1, "BLOCKED_BY_VEHICLE": 1, "NO_ACCESS": 6, "DOG": 3},
    "green_area":  {"METER_BURIED": 6, "METER_NOT_FOUND": 4, "BLOCKED_BY_VEHICLE": 0.5, "NO_ACCESS": 1, "DOG": 1},
}

PROPERTY_TYPES = {"house": 0.68, "walkup_apartment": 0.14, "condominium": 0.08, "commercial": 0.10}


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def weighted_choice(rng, options: dict, size: int):
    keys = list(options)
    w = np.array([options[k] if not isinstance(options[k], tuple) else options[k][0] for k in keys], float)
    return rng.choice(keys, size=size, p=w / w.sum())


# ---------------------------------------------------------------------------
# 1. Accounts and routes
# ---------------------------------------------------------------------------
def build_accounts(rng) -> tuple[pd.DataFrame, pd.DataFrame]:
    routes = []
    for muni, (_, n_routes) in MUNICIPALITIES.items():
        prefix = muni[:3].upper()
        for i in range(1, n_routes + 1):
            routes.append({
                "route_id": f"{prefix}-R{i:02d}",
                "municipality": muni,
                "route_risk": rng.normal(0, 0.45),          # hidden
                "address_quality": rng.beta(8, 1.5),        # hidden, share of clean addresses
            })
    routes = pd.DataFrame(routes)

    muni = weighted_choice(rng, MUNICIPALITIES, N_ACCOUNTS)
    route_id = np.empty(N_ACCOUNTS, dtype=object)
    for m in MUNICIPALITIES:
        idx = np.where(muni == m)[0]
        route_id[idx] = rng.choice(routes.loc[routes.municipality == m, "route_id"], size=len(idx))

    property_type = weighted_choice(rng, PROPERTY_TYPES, N_ACCOUNTS)
    account_type = np.where(property_type == "commercial", "commercial", "residential")
    base_bill = np.where(account_type == "commercial",
                         rng.lognormal(4.6, 0.6, N_ACCOUNTS),
                         rng.lognormal(3.6, 0.45, N_ACCOUNTS))

    accounts = pd.DataFrame({
        "account_id": [f"ACC{i:06d}" for i in range(1, N_ACCOUNTS + 1)],
        "municipality": muni,
        "route_id": route_id,
        "account_type": account_type,
        "property_type": property_type,
        "tenure_years": rng.integers(0, 35, N_ACCOUNTS),
        "avg_monthly_bill_usd": base_bill.round(2),
        "has_active_payment_plan": rng.random(N_ACCOUNTS) < 0.09,
        # hidden: tendency to fall behind on payments
        "_delinquency_propensity": rng.beta(1.2, 9, N_ACCOUNTS),
    })
    return accounts, routes


# ---------------------------------------------------------------------------
# 2. Meters and hidden accessibility risk
# ---------------------------------------------------------------------------
def build_meters(rng, accounts: pd.DataFrame, routes: pd.DataFrame) -> pd.DataFrame:
    n = len(accounts)
    location = weighted_choice(rng, METER_LOCATIONS, n)
    # Condominiums and commercial meters are more often in technical rooms or behind gates
    multi = accounts.property_type.isin(["condominium", "commercial"]).to_numpy()
    location = np.where(multi & (rng.random(n) < 0.35), "inside_gate", location)

    install_year = rng.integers(1990, 2024, n)
    age = 2024 - install_year
    loc_effect = np.array([METER_LOCATIONS[l][1] for l in location])
    route_risk = accounts.route_id.map(routes.set_index("route_id").route_risk).to_numpy()

    access_risk = route_risk + loc_effect + 0.025 * (age - 15) + rng.normal(0, 0.55, n)

    # ~6% of meters get replaced and relocated during the period, which lowers risk afterwards
    replaced = rng.random(n) < 0.06
    replace_dates = pd.to_datetime(READ_START) + pd.to_timedelta(rng.integers(90, 700, n), unit="D")

    return pd.DataFrame({
        "meter_id": [f"MTR{i:07d}" for i in rng.permutation(np.arange(1_000_000, 1_000_000 + n))],
        "account_id": accounts.account_id,
        "meter_location": location,
        "meter_install_year": install_year,
        "meter_diameter_in": np.where(accounts.account_type == "commercial",
                                      rng.choice([0.75, 1.0, 2.0], n, p=[0.3, 0.5, 0.2]), 0.625),
        "meter_replaced_date": pd.Series(replace_dates).where(replaced).dt.date,
        "_access_risk": access_risk,                          # hidden
    })


def risk_at(meters: pd.DataFrame, dates: pd.Series, meter_idx: np.ndarray) -> np.ndarray:
    """Hidden access risk for each meter at a given date (drops after replacement)."""
    base = meters._access_risk.to_numpy()[meter_idx]
    rep = pd.to_datetime(meters.meter_replaced_date).to_numpy()[meter_idx]
    after = (~pd.isna(rep)) & (dates.to_numpy() >= rep)
    return np.where(after, base - 1.6, base)


# ---------------------------------------------------------------------------
# 3. Monthly meter reads
# ---------------------------------------------------------------------------
def build_reads(rng, accounts, meters) -> pd.DataFrame:
    months = pd.date_range(READ_START, periods=READ_MONTHS, freq="MS")
    n = len(meters)
    frames = []
    loc = meters.meter_location.to_numpy()
    bill = accounts.avg_monthly_bill_usd.to_numpy()

    for m in months:
        read_date = m + pd.to_timedelta(rng.integers(2, 26, n), unit="D")
        risk = risk_at(meters, pd.Series(read_date), np.arange(n))
        rainy = 0.35 if m.month in (8, 9, 10, 11) else 0.0   # vegetation and mud bury meters
        p_inc = sigmoid(-2.0 + risk + rainy * (loc == "green_area"))
        incident = rng.random(n) < p_inc

        codes = np.full(n, "REGULAR_READ", dtype=object)
        for l, profile in INCIDENT_PROFILE.items():
            idx = np.where(incident & (loc == l))[0]
            if len(idx):
                keys = list(profile)
                w = np.array([profile[k] for k in keys], float)
                codes[idx] = rng.choice(keys, size=len(idx), p=w / w.sum())

        consumption = np.maximum(0, rng.normal(bill / 2.2, bill / 9)).round(1)
        frames.append(pd.DataFrame({
            "meter_id": meters.meter_id,
            "read_date": read_date.date,
            "read_code": codes,
            "is_estimated": incident,
            "consumption_m3": consumption,
        }))

    reads = pd.concat(frames, ignore_index=True)
    reads.insert(0, "read_id", [f"RD{i:08d}" for i in range(1, len(reads) + 1)])
    return reads


# ---------------------------------------------------------------------------
# 4. Suspension orders and visit outcomes
# ---------------------------------------------------------------------------
def build_orders(rng, accounts, meters, routes) -> pd.DataFrame:
    weeks = pd.date_range(ORDER_START, ORDER_END, freq="W-MON")
    prop = accounts._delinquency_propensity.to_numpy()
    rows = []
    last_order_week = np.full(len(accounts), -99)

    for w_i, week in enumerate(weeks):
        # an account can receive a new order only after an 8-week cooldown
        eligible = (w_i - last_order_week) >= 8
        p = prop * 0.16 * eligible
        idx = np.where(rng.random(len(accounts)) < p)[0]
        last_order_week[idx] = w_i
        for i in idx:
            rows.append((i, week))

    idx = np.array([r[0] for r in rows])
    created = pd.Series([r[1] for r in rows])
    n = len(idx)
    acc = accounts.iloc[idx].reset_index(drop=True)

    days_past_due = rng.integers(60, 420, n)
    months_owed = days_past_due / 30
    debt = (acc.avg_monthly_bill_usd.to_numpy() * months_owed * rng.uniform(0.7, 1.15, n)).round(2)
    scheduled = created + pd.to_timedelta(rng.integers(1, 12, n), unit="D")
    crew = rng.integers(1, N_CREWS + 1, n)
    crew_effect = rng.normal(0, 0.25, N_CREWS + 1)[crew]

    # Outcome A: customer pays or enrolls in a plan before the visit (order cancelled)
    p_paid = sigmoid(-2.2 + 0.9 * acc.has_active_payment_plan.to_numpy()
                     - 0.004 * (days_past_due - 120) + 0.25 * (acc.account_type == "commercial"))
    paid = rng.random(n) < p_paid

    # Outcome B: crew reaches the property but cannot execute
    risk = risk_at(meters, scheduled, idx)
    addr_q = acc.route_id.map(routes.set_index("route_id").address_quality).to_numpy()
    bad_address = rng.random(n) > addr_q * 1.02
    logit = 1.35 * risk + crew_effect + 0.9 * bad_address + rng.normal(0, 0.45, n)

    # calibrate intercept so the execution rate of dispatched orders hits the target
    lo, hi = -10.0, 10.0
    for _ in range(60):
        mid = (lo + hi) / 2
        rate = 1 - sigmoid(mid + logit[~paid]).mean()
        lo, hi = (mid, hi) if rate > TARGET_EXECUTION_RATE else (lo, mid)
    failed = rng.random(n) < sigmoid(lo + logit)

    # failure reason follows the meter's incident profile, or address problems
    loc = meters.meter_location.to_numpy()[idx]
    reason = np.full(n, None, dtype=object)
    for l, profile in INCIDENT_PROFILE.items():
        sel = np.where(failed & ~paid & (loc == l))[0]
        if len(sel):
            keys = list(profile)
            wts = np.array([profile[k] for k in keys], float)
            reason[sel] = rng.choice(keys, size=len(sel), p=wts / wts.sum())
    addr_fail = failed & ~paid & bad_address & (rng.random(n) < 0.7)
    reason[addr_fail] = "ADDRESS_NOT_FOUND"

    outcome = np.where(paid, "CANCELLED_PAID", np.where(failed, "NOT_EXECUTED", "EXECUTED"))
    reason = np.where(outcome == "NOT_EXECUTED", reason, None)

    orders = pd.DataFrame({
        "order_id": [f"SO{i:07d}" for i in range(1, n + 1)],
        "account_id": acc.account_id,
        "created_date": created.dt.date,
        "scheduled_date": scheduled.dt.date,
        "debt_amount_usd": debt,
        "days_past_due": days_past_due,
        "crew_id": [f"CREW-{c:02d}" for c in crew],
        "outcome": outcome,
        "failure_reason": reason,
    }).sort_values(["created_date", "order_id"]).reset_index(drop=True)
    return orders


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../data")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    accounts, routes = build_accounts(rng)
    meters = build_meters(rng, accounts, routes)
    reads = build_reads(rng, accounts, meters)
    orders = build_orders(rng, accounts, meters, routes)

    # hidden columns (prefixed with "_") never leave the generator
    accounts.drop(columns=[c for c in accounts if c.startswith("_")]).to_csv(out / "accounts.csv", index=False)
    meters.drop(columns=[c for c in meters if c.startswith("_")]).to_csv(out / "meters.csv", index=False)
    reads.to_csv(out / "meter_reads.csv", index=False)
    orders.to_csv(out / "suspension_orders.csv", index=False)

    dispatched = orders[orders.outcome != "CANCELLED_PAID"]
    print(f"accounts: {len(accounts):,} | meters: {len(meters):,} | reads: {len(reads):,} | orders: {len(orders):,}")
    print(f"execution rate of dispatched orders: {(dispatched.outcome == 'EXECUTED').mean():.1%}")
    print(orders.outcome.value_counts(normalize=True).round(3).to_string())
    print(orders.failure_reason.value_counts(normalize=True).round(3).to_string())
    print(f"read incident rate: {(reads.read_code != 'REGULAR_READ').mean():.1%}")


if __name__ == "__main__":
    main()
