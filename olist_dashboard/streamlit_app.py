from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import data_loader as dl
from config import DATA_DIR, MODEL_DIR

st.set_page_config(page_title="Olist Project Hub", page_icon="🛒", layout="wide")

TEAL, AMBER, SLATE, MUTED, GRID = "#0F5B66", "#E07A1F", "#1E2B37", "#6B7785", "#E6EBF0"
SEQ = [TEAL, AMBER, "#5B8E7D", "#B5446E", "#7A8FA6", "#C9A227"]


def style(fig, height=340, legend=False):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), showlegend=legend,
                      colorway=SEQ, font=dict(color=SLATE, size=12))
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID)
    return fig


def money(v):
    for div, s in ((1e6, "M"), (1e3, "K")):
        if abs(v) >= div:
            return f"R$ {v / div:,.2f}{s}"
    return f"R$ {v:,.2f}"


@st.cache_data(show_spinner="Loading cleaned data...")
def _get_data(path):
    return dl.load_data()


@st.cache_data(show_spinner="Loading model outputs...")
def _get_model(path):
    return dl.load_model_outputs()


@st.cache_data(show_spinner=False)
def _read_table(name, path):
    return pd.read_csv(Path(path) / name)


def get_data():
    return _get_data(str(DATA_DIR))


def get_model():
    return _get_model(str(MODEL_DIR))


def read_table(name):
    return _read_table(name, str(DATA_DIR))


HERE = Path(__file__).resolve().parent

MY_DATA_DIR = Path(r"E:\Road 5\Graduation Project\olist_dashboard\data\processed")
MY_MODEL_DIR = Path(r"E:\Road 5\Graduation Project\olist_dashboard\models")
REQUIRED = ["orders.csv", "customers.csv", "order_items.csv", "order_payments.csv",
            "order_reviews.csv", "products.csv", "category_translation.csv"]


def find_dir(default, mine, tail, marker):
    """First folder (near this file or the working dir) that really contains `marker`."""
    cands = [default, mine, HERE / tail, Path.cwd() / tail, Path.cwd() / "olist_dashboard" / tail, HERE.parent / tail]
    for c in cands:
        if (Path(c) / marker).exists():
            return Path(c)
    return Path(default)


def need_data():
    missing = [f for f in REQUIRED if not (DATA_DIR / f).exists()]
    if missing:
        st.error(f"Cleaned data problem in `{DATA_DIR}`. Missing files: {', '.join(missing)}\n\n"
                 "غيّر المسار من الـ sidebar (Paths) لو الفولدر في مكان تاني.")
        st.stop()


def need_model():
    m = get_model()
    if m is None:
        st.error(f"نتايج الموديل مش موجودة في `{MODEL_DIR}`.\n\nشغّل: `python train_model.py` وبعدين اعمل Rerun.")
        st.stop()
    return m


# sidebar
st.sidebar.title("🛒 Olist Project Hub")
with st.sidebar.expander("Paths"):
    DATA_DIR = Path(st.text_input("Cleaned data folder", str(find_dir(MY_DATA_DIR, DATA_DIR, "data/processed", "orders.csv"))))
    MODEL_DIR = Path(st.text_input("Models folder", str(find_dir(MY_MODEL_DIR, MODEL_DIR, "models", "metrics.csv"))))
dl.DATA_DIR, dl.MODEL_DIR = DATA_DIR, MODEL_DIR   # data_loader reads these module globals
page = st.sidebar.radio("Navigate", ["🏠 Overview", "🗂️ Cleaned data", "📊 Dashboard",
                                     "🤖 Models", "🎯 Customer scores"])

# global filters (used by Dashboard + Customer scores)
start = end = states = cats = None
if page in ("📊 Dashboard", "🎯 Customer scores"):
    need_data()
    D = get_data()
    O = D["orders"]
    mn, mx = O["purchase_date"].min().date(), O["purchase_date"].max().date()
    st.sidebar.markdown("---")
    st.sidebar.subheader("Filters")
    rng = st.sidebar.date_input("Purchase date", value=(mn, mx), min_value=mn, max_value=mx)
    start, end = (rng[0], rng[1]) if isinstance(rng, (tuple, list)) and len(rng) == 2 else (mn, mx)
    states = st.sidebar.multiselect("State", sorted(O["customer_state"].dropna().unique()))
    if page == "📊 Dashboard":
        cats = st.sidebar.multiselect("Product category", sorted(D["items"]["category"].dropna().unique()))


# Overview
if page == "🏠 Overview":
    st.title("E-Commerce Customer Value & Repeat-Purchase Prediction")
    st.caption("Brazilian e-commerce (Olist) · Delivered orders only · Revenue = order payment value")

    if all((DATA_DIR / f).exists() for f in REQUIRED):
        k = dl.kpis(get_data()["orders"])
        st.subheader("Snapshot")
        a, b, c, d, e, f = st.columns(6)
        a.metric("Total revenue", money(k["revenue"]))
        b.metric("Orders", f"{k['orders']:,}")
        c.metric("Unique customers", f"{k['customers']:,}")
        d.metric("Avg order value", money(k["aov"]))
        e.metric("Repeat rate", f"{k['repeat_rate']:.1%}")
        f.metric("Avg review", "-" if pd.isna(k["review"]) else f"{k['review']:.2f} / 5")

    st.subheader("Project Structure")
    st.markdown("""
├── README.md \n
├── data/            # raw and processed data (or download instructions) \n
├── sql/             # schema + KPI queries \n
├── notebooks/       # cleaning, EDA, modeling \n
├── src/             # reusable Python code \n
├── dashboard/       # Dash app \n
├── docs/            # diagrams, reports, presentations \n
└── requirements.txt
""")

# Cleaned data
elif page == "🗂️ Cleaned data":
    st.title("Cleaned tables")
    need_data()
    files = sorted(p.name for p in DATA_DIR.glob("*.csv"))
    if not files:
        st.warning("مفيش ملفات CSV في data/processed.")
        st.stop()

    name = st.selectbox("Table", files)
    df = read_table(name)
    a, b, c = st.columns(3)
    a.metric("Rows", f"{len(df):,}")
    b.metric("Columns", f"{df.shape[1]}")
    c.metric("Missing cells", f"{int(df.isna().sum().sum()):,}")

    t1, t2, t3 = st.tabs(["Preview", "Columns", "Summary stats"])
    with t1:
        q = st.text_input("Search (any text column)")
        view = df
        if q:
            mask = df.astype(str).apply(lambda s: s.str.contains(q, case=False, na=False)).any(axis=1)
            view = df[mask]
            st.caption(f"{len(view):,} matching rows")
        st.dataframe(view.head(1000), width="stretch", hide_index=True)
        
    with t2:
        info = pd.DataFrame({"dtype": df.dtypes.astype(str), "missing": df.isna().sum(),
                             "missing %": (df.isna().mean() * 100).round(2),
                             "unique": df.nunique()})
        st.dataframe(info, width="stretch")
    with t3:
        st.dataframe(df.describe(include="all").T, width="stretch")

# Dashboard
elif page == "📊 Dashboard":
    st.title("Sales, customers, delivery & payment")
    o, it, pay = dl.apply_filters(D, start, end, states or None, cats or None)
    if o.empty:
        st.warning("No data for the selected filters")
        st.stop()

    k = dl.kpis(o)
    cols = st.columns(6)
    vals = [("Total revenue", money(k["revenue"])), ("Orders", f"{k['orders']:,}"),
            ("Unique customers", f"{k['customers']:,}"), ("Avg order value", money(k["aov"])),
            ("Repeat-customer rate", f"{k['repeat_rate']:.1%}"),
            ("Avg review", "-" if pd.isna(k["review"]) else f"{k['review']:.2f} / 5")]
    for col, (l, v) in zip(cols, vals):
        col.metric(l, v)

    st.header("Sales")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Monthly revenue and orders")
        mo = dl.monthly(o)
        f = make_subplots(specs=[[{"secondary_y": True}]])
        f.add_bar(x=mo["month"], y=mo["revenue"], name="Revenue (R$)", marker_color=TEAL, secondary_y=False)
        f.add_scatter(x=mo["month"], y=mo["orders"], name="Orders", mode="lines+markers",
                      line=dict(color=AMBER, width=2.5), secondary_y=True)
        f.update_yaxes(title_text="Revenue (R$)", secondary_y=False)
        f.update_yaxes(title_text="Orders", secondary_y=True, showgrid=False)
        style(f, legend=True).update_layout(legend=dict(orientation="h", y=1.12, x=0))
        st.plotly_chart(f, width="stretch")
    with c2:
        st.subheader("Top 10 categories by revenue")
        st.caption("Item price only (freight excluded)")
        tc = dl.top_categories(it)
        f = style(go.Figure(go.Bar(x=tc["revenue"], y=tc["category"], orientation="h", marker_color=TEAL)))
        st.plotly_chart(f, width="stretch")

    st.subheader("Revenue by state")
    st.caption("Bar length = revenue, colour = unique customers")
    stt = dl.by_state(o)
    f = go.Figure(go.Bar(x=stt["customer_state"], y=stt["revenue"], marker=dict(
        color=stt["customers"], colorscale=[[0, "#BFD9DD"], [1, TEAL]],
        colorbar=dict(title="Customers", thickness=10))))
    f.update_yaxes(title="Revenue (R$)")
    st.plotly_chart(style(f, height=320), width="stretch")

    st.header("Customers")
    st.caption("One-time buyers are split by spend and recency; anyone with 2+ orders is a repeat customer")
    sg = dl.segments(o)
    tot = sg["revenue"].sum() or 1
    f = go.Figure(go.Bar(x=sg["segment"], y=sg["customers"], marker_color=SEQ[:len(sg)],
                         text=[f"{c:,}<br>{r / tot:.0%} of revenue" for c, r in zip(sg["customers"], sg["revenue"])],
                         textposition="outside", cliponaxis=False))
    f.update_yaxes(title="Customers")
    style(f, height=380).update_layout(margin=dict(t=40))
    st.plotly_chart(f, width="stretch")

    st.header("Delivery and payment")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Review score by delivery delay")
        st.caption("Delay = actual delivery date minus estimated delivery date")
        rd = dl.review_by_delay(o)
        f = go.Figure(go.Bar(x=rd["delay_bucket"].astype(str), y=rd["avg_review"], marker_color=TEAL,
                             text=[f"{v:.2f}" if pd.notna(v) else "" for v in rd["avg_review"]],
                             textposition="outside"))
        f.update_yaxes(title="Average review score", range=[0, 5.2])
        st.plotly_chart(style(f), width="stretch")
    with c2:
        st.subheader("Payment types")
        pt = dl.payment_types(pay)
        f = go.Figure(go.Pie(labels=pt["payment_type"], values=pt["payments"], hole=0.55,
                             marker=dict(colors=SEQ), textinfo="label+percent", sort=False))
        st.plotly_chart(style(f), width="stretch")

    st.subheader("Credit-card installments")
    ins = dl.installments(pay)
    f = go.Figure(go.Bar(x=ins["bucket"], y=ins["payments"], marker_color=AMBER))
    f.update_xaxes(title="Number of installments")
    f.update_yaxes(title="Credit-card payments")
    st.plotly_chart(style(f, height=300), width="stretch")

# Models
elif page == "🤖 Models":
    st.title("Repeat-purchase model")
    st.write("بيتوقع هل العميل هيعمل أوردر تاني خلال 180 يوم من أول أوردر، باستخدام معلومات أول أوردر بس.")
    M = need_model()

    st.subheader("Model comparison (test set)")
    st.dataframe(M["metrics"].round(3), width="stretch", hide_index=True)

    best = M["cm"]["model"]
    cm = np.array(M["cm"]["matrix"])
    labels = M["cm"]["labels"]
    tn, fp, fn, tp = cm.ravel()
    c1, c2 = st.columns(2)
    with c1:
        st.subheader(f"Confusion matrix: {best}")
        f = go.Figure(go.Heatmap(z=cm, x=labels, y=labels, colorscale=[[0, "#F1F5F8"], [1, TEAL]],
                                 text=cm, texttemplate="%{text:,}", showscale=False))
        f.update_xaxes(title="Predicted")
        f.update_yaxes(title="Actual", autorange="reversed")
        st.plotly_chart(style(f), width="stretch")
        a, b = st.columns(2)
        a.metric("Recall (repeat caught)", f"{tp / max(tp + fn, 1):.1%}")
        b.metric("Precision", f"{tp / max(tp + fp, 1):.1%}")
    with c2:
        st.subheader("ROC curve")
        f = go.Figure()
        for i, (n, g) in enumerate(M["roc"].groupby("model", sort=False)):
            f.add_scatter(x=g["fpr"], y=g["tpr"], mode="lines", name=n, line=dict(color=SEQ[i], width=2.5))
        f.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random guess",
                      line=dict(color=MUTED, dash="dash", width=1))
        f.update_xaxes(title="False positive rate")
        f.update_yaxes(title="True positive rate")
        style(f, legend=True).update_layout(legend=dict(x=0.55, y=0.08))
        st.plotly_chart(f, width="stretch")

    st.subheader("What drives the prediction")
    imp = M["importance"].head(10).sort_values("importance")
    f = go.Figure(go.Bar(x=imp["importance"], y=imp["feature"], orientation="h", marker_color=TEAL))
    f.update_xaxes(title="Importance (Random Forest, grouped by feature)")
    st.plotly_chart(style(f), width="stretch")

# Customer scores
elif page == "🎯 Customer scores":
    st.title("Customers ranked by repeat-purchase probability")
    M = need_model()
    s = M["scores"]

    c1, c2, c3 = st.columns([2, 2, 1])
    pmin = c1.slider("Minimum probability", 0.0, 1.0, 0.0, 0.05)
    bands = c2.multiselect("Risk band", ["Low", "Medium", "High"], default=["Low", "Medium", "High"])
    top_n = c3.number_input("Max rows", 100, 50000, 1000, step=100)

    m = s["first_order_date"].between(pd.to_datetime(start), pd.to_datetime(end))
    if states:
        m &= s["customer_state"].isin(states)
    m &= s["repeat_probability"] >= pmin
    t = s[m].copy()
    t["band"] = pd.cut(t["repeat_probability"], [-0.01, 0.33, 0.66, 1.0],
                       labels=["Low", "Medium", "High"]).astype(str)
    t = t[t["band"].isin(bands)].sort_values("repeat_probability", ascending=False)

    a, b, c = st.columns(3)
    a.metric("Customers matching", f"{len(t):,}")
    b.metric("Avg probability", f"{t['repeat_probability'].mean():.3f}" if len(t) else "-")
    c.metric("Scored by", str(s["scored_by"].iloc[0]) if "scored_by" in s else "-")

    if len(t):
        bc = t["band"].value_counts().reindex(["Low", "Medium", "High"], fill_value=0)
        f = go.Figure(go.Bar(x=bc.index, y=bc.values, marker_color=[MUTED, AMBER, TEAL]))
        f.update_yaxes(title="Customers")
        st.plotly_chart(style(f, height=240), width="stretch")

    show = t.head(int(top_n))[["customer_unique_id", "customer_state", "first_order_date",
                               "payment_value", "repeat_probability", "band"]].copy()
    show["first_order_date"] = show["first_order_date"].dt.strftime("%Y-%m-%d")
    st.dataframe(show, width="stretch", hide_index=True, column_config={
        "customer_unique_id": "Customer", "customer_state": "State", "first_order_date": "First order",
        "payment_value": st.column_config.NumberColumn("First order value (R$)", format="%.2f"),
        "repeat_probability": st.column_config.ProgressColumn("Repeat probability", min_value=0, max_value=1,
                                                              format="%.3f"),
        "band": "Risk band"})
    st.download_button(" Download filtered scores (CSV)", t.to_csv(index=False).encode("utf-8"),
                       file_name="customer_scores_filtered.csv")