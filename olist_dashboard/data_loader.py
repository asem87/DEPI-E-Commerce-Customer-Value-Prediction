"""
Loads the CLEAN tables saved by Olist_Data_Cleaning_and_ML_DL.ipynb (data/processed/*.csv)
and exposes the same numbers as ProjectSqlQuereies.ipynb, written in pandas so the
dashboard filters (date / state / category) can be applied on the fly.

Same business rule as the SQL notebook: revenue = payment_value of DELIVERED orders.
"""
import json

import numpy as np
import pandas as pd

from config import DATA_DIR, MODEL_DIR

DELAY_ORDER = ["Early (7+ days)", "On time", "1-3 days late", "4-7 days late", "8+ days late"]
SEGMENT_ORDER = ["Repeat customers", "High-value one-time", "New (last 90 days)",
                 "Active one-time", "Lapsed one-time"]


# --------------------------------------------------------------------------- loading
def load_data():
    ts = lambda s: pd.to_datetime(s, errors="coerce")
    orders = pd.read_csv(DATA_DIR / "orders.csv")
    for c in ["order_purchase_timestamp", "order_delivered_customer_date", "order_estimated_delivery_date"]:
        orders[c] = ts(orders[c])
    customers = pd.read_csv(DATA_DIR / "customers.csv", dtype={"customer_zip_code_prefix": str})
    items = pd.read_csv(DATA_DIR / "order_items.csv")
    payments = pd.read_csv(DATA_DIR / "order_payments.csv")
    reviews = pd.read_csv(DATA_DIR / "order_reviews.csv")
    products = pd.read_csv(DATA_DIR / "products.csv")
    trans = pd.read_csv(DATA_DIR / "category_translation.csv", encoding="utf-8-sig")

    # ---- one row per delivered order
    o = orders[orders["order_status"] == "delivered"].merge(
        customers[["customer_id", "customer_unique_id", "customer_state"]], on="customer_id", how="inner")
    pay_total = payments.groupby("order_id")["payment_value"].sum().rename("payment_value")
    o = o.merge(pay_total, on="order_id", how="inner")
    o = o.merge(reviews[["order_id", "review_score"]], on="order_id", how="left")

    diff = (o["order_delivered_customer_date"] - o["order_estimated_delivery_date"]).dt.total_seconds() / 86400
    o["delay_days"] = diff
    o["delay_bucket"] = pd.cut(diff, bins=[-np.inf, -7, 0, 3, 7, np.inf], labels=DELAY_ORDER, right=True)
    o["month"] = o["order_purchase_timestamp"].dt.to_period("M").dt.to_timestamp()
    o["purchase_date"] = o["order_purchase_timestamp"].dt.normalize()
    o = o[["order_id", "customer_unique_id", "customer_state", "purchase_date", "month",
           "payment_value", "review_score", "delay_days", "delay_bucket"]]

    # ---- one row per order item, with English category name
    cat = products[["product_id", "product_category_name"]].merge(
        trans, on="product_category_name", how="left")
    cat["category"] = cat["product_category_name_english"].fillna(cat["product_category_name"]).fillna("unknown")
    it = items.merge(cat[["product_id", "category"]], on="product_id", how="left")
    it["category"] = it["category"].fillna("unknown")
    it = it[["order_id", "category", "price", "freight_value"]]

    # ---- payments (several rows per order)
    pay = payments[["order_id", "payment_type", "payment_installments", "payment_value"]]

    return {"orders": o, "items": it, "payments": pay}


def load_model_outputs():
    """Files written by train_model.py (returns None if it has not been run yet)."""
    need = ["metrics.csv", "roc_curve.csv", "feature_importance.csv",
            "confusion_matrix.json", "customer_scores.csv"]
    if not all((MODEL_DIR / f).exists() for f in need):
        return None
    scores = pd.read_csv(MODEL_DIR / "customer_scores.csv", parse_dates=["order_purchase_timestamp"])
    scores["first_order_date"] = scores["order_purchase_timestamp"].dt.normalize()
    return {
        "metrics": pd.read_csv(MODEL_DIR / "metrics.csv"),
        "roc": pd.read_csv(MODEL_DIR / "roc_curve.csv"),
        "importance": pd.read_csv(MODEL_DIR / "feature_importance.csv"),
        "cm": json.loads((MODEL_DIR / "confusion_matrix.json").read_text()),
        "scores": scores,
    }


# --------------------------------------------------------------------------- filtering
def apply_filters(data, start=None, end=None, states=None, categories=None):
    """Returns (orders, items, payments) restricted to the selected filters."""
    o, it, pay = data["orders"], data["items"], data["payments"]
    m = pd.Series(True, index=o.index)
    if start:
        m &= o["purchase_date"] >= pd.to_datetime(start)
    if end:
        m &= o["purchase_date"] <= pd.to_datetime(end)
    if states:
        m &= o["customer_state"].isin(states)
    if categories:   # keep orders that contain at least one item of the chosen categories
        ids = it.loc[it["category"].isin(categories), "order_id"].unique()
        m &= o["order_id"].isin(ids)
    o = o[m]
    it = it[it["order_id"].isin(o["order_id"])]
    if categories:
        it = it[it["category"].isin(categories)]
    pay = pay[pay["order_id"].isin(o["order_id"])]
    return o, it, pay


# --------------------------------------------------------------------------- metrics
def kpis(o):
    n_orders = o["order_id"].nunique()
    per_customer = o.groupby("customer_unique_id")["order_id"].nunique()
    n_cust = len(per_customer)
    revenue = o["payment_value"].sum()
    return {
        "revenue": revenue,
        "orders": n_orders,
        "customers": n_cust,
        "aov": revenue / n_orders if n_orders else 0,
        "repeat_rate": (per_customer > 1).mean() if n_cust else 0,
        "review": o["review_score"].mean() if o["review_score"].notna().any() else np.nan,
    }


def monthly(o):
    return (o.groupby("month").agg(revenue=("payment_value", "sum"), orders=("order_id", "nunique"))
              .reset_index().sort_values("month"))


def top_categories(it, n=10):
    return (it.groupby("category")["price"].sum().sort_values(ascending=False).head(n)
              .rename("revenue").reset_index().sort_values("revenue"))


def by_state(o):
    return (o.groupby("customer_state").agg(revenue=("payment_value", "sum"),
                                            customers=("customer_unique_id", "nunique"))
              .reset_index().sort_values("revenue", ascending=False))


def review_by_delay(o):
    d = o.dropna(subset=["review_score", "delay_bucket"])
    g = d.groupby("delay_bucket", observed=False).agg(avg_review=("review_score", "mean"),
                                                      orders=("order_id", "count")).reset_index()
    return g


def payment_types(pay):
    return pay.groupby("payment_type").size().rename("payments").reset_index().sort_values("payments", ascending=False)


def installments(pay):
    p = pay[pay["payment_type"] == "credit_card"].copy()
    p["bucket"] = np.where(p["payment_installments"] >= 10, "10+", p["payment_installments"].astype(int).astype(str))
    order = [str(i) for i in range(1, 10)] + ["10+"]
    g = p.groupby("bucket").size().reindex(order, fill_value=0).rename("payments").reset_index()
    return g


def segments(o):
    """Rule-based customer segments (frequency / recency / monetary)."""
    if o.empty:
        return pd.DataFrame(columns=["segment", "customers", "revenue"])
    ref = o["purchase_date"].max() + pd.Timedelta(days=1)
    c = o.groupby("customer_unique_id").agg(freq=("order_id", "nunique"),
                                            monetary=("payment_value", "sum"),
                                            last=("purchase_date", "max")).reset_index()
    c["recency"] = (ref - c["last"]).dt.days
    hi = c["monetary"].quantile(0.8)
    conditions = [c["freq"] >= 2, c["monetary"] >= hi, c["recency"] <= 90, c["recency"] <= 270]
    c["segment"] = np.select(conditions, SEGMENT_ORDER[:4], default=SEGMENT_ORDER[4])
    g = c.groupby("segment").agg(customers=("customer_unique_id", "count"), revenue=("monetary", "sum"))
    return g.reindex(SEGMENT_ORDER, fill_value=0).reset_index()
