"""
Olist E-Commerce Customer Dashboard (Plotly Dash)

"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, dash_table, dcc, html
from plotly.subplots import make_subplots

import data_loader as dl

DATA = dl.load_data()
MODEL = dl.load_model_outputs()

ORDERS = DATA["orders"]
STATES = sorted(ORDERS["customer_state"].dropna().unique())
CATEGORIES = sorted(DATA["items"]["category"].dropna().unique())
MIN_DATE, MAX_DATE = ORDERS["purchase_date"].min().date(), ORDERS["purchase_date"].max().date()

#look & feel
TEAL, AMBER, SLATE, MUTED, GRID = "#0F5B66", "#E07A1F", "#1E2B37", "#6B7785", "#E6EBF0"
SEQ = [TEAL, AMBER, "#5B8E7D", "#B5446E", "#7A8FA6", "#C9A227"]
FONT = "Segoe UI, system-ui, -apple-system, Helvetica, Arial, sans-serif"


def style(fig, height=340, legend=False):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), showlegend=legend,
                      paper_bgcolor="white", plot_bgcolor="white",
                      font=dict(family=FONT, color=SLATE, size=12), colorway=SEQ,
                      hoverlabel=dict(font_family=FONT))
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID)
    return fig


def empty_fig(msg="No data for the selected filters"):
    fig = go.Figure()
    fig.add_annotation(text=msg, showarrow=False, font=dict(size=14, color=MUTED))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return style(fig)


def money(v):
    for div, s in ((1e6, "M"), (1e3, "K")):
        if abs(v) >= div:
            return f"R$ {v / div:,.2f}{s}"
    return f"R$ {v:,.2f}"


# layout pieces
def kpi_card(card_id, label):
    return html.Div([html.Div(label, className="kpi-label"),
                     html.Div("-", id=card_id, className="kpi-value")], className="kpi")


def card(title, graph_id, note=None):
    kids = [html.H3(title), dcc.Graph(id=graph_id, config={"displaylogo": False})]
    if note:
        kids.insert(1, html.P(note, className="note"))
    return html.Div(kids, className="card")


def model_section():
    if MODEL is None:
        return html.Div([html.H2("Repeat-purchase model"),
                         html.Div("Model results not found. Run  python train_model.py  once, then restart the app.",
                                  className="warn")], className="section")

    m = MODEL["metrics"]
    fig_metrics = dash_table.DataTable(
        data=m.round(3).to_dict("records"), columns=[{"name": c, "id": c} for c in m.columns],
        style_header={"fontWeight": "600", "backgroundColor": "#F1F5F8", "border": "none"},
        style_cell={"fontFamily": FONT, "padding": "8px 10px", "border": "none",
                    "borderBottom": f"1px solid {GRID}", "textAlign": "left"},
        style_data_conditional=[{"if": {"row_index": 0}, "fontWeight": "600", "color": TEAL}])

    imp = MODEL["importance"].head(10).sort_values("importance")
    fig_imp = go.Figure(go.Bar(x=imp["importance"], y=imp["feature"], orientation="h", marker_color=TEAL))
    fig_imp.update_xaxes(title="Importance (Random Forest, grouped by feature)")
    style(fig_imp)

    cm = np.array(MODEL["cm"]["matrix"])
    labels = MODEL["cm"]["labels"]
    fig_cm = go.Figure(go.Heatmap(z=cm, x=labels, y=labels, colorscale=[[0, "#F1F5F8"], [1, TEAL]],
                                  text=cm, texttemplate="%{text:,}", showscale=False))
    fig_cm.update_xaxes(title="Predicted")
    fig_cm.update_yaxes(title="Actual", autorange="reversed")
    style(fig_cm)

    fig_roc = go.Figure()
    for i, (name, g) in enumerate(MODEL["roc"].groupby("model", sort=False)):
        fig_roc.add_scatter(x=g["fpr"], y=g["tpr"], mode="lines", name=name, line=dict(color=SEQ[i], width=2.5))
    fig_roc.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random guess",
                        line=dict(color=MUTED, dash="dash", width=1))
    fig_roc.update_xaxes(title="False positive rate")
    fig_roc.update_yaxes(title="True positive rate")
    style(fig_roc, legend=True)
    fig_roc.update_layout(legend=dict(x=0.55, y=0.08))

    return html.Div([
        html.H2("Repeat-purchase model"),
        html.P("Predicts whether a customer places a second order within 180 days of their first one, "
               "using only information from the first order.", className="lead"),
        html.Div([html.Div([html.H3("Model comparison (test set)"), fig_metrics], className="card"),
                  html.Div([html.H3(f"Confusion matrix: {MODEL['cm']['model']}"),
                            dcc.Graph(figure=fig_cm, config={"displayModeBar": False})], className="card")],
                 className="grid2"),
        html.Div([html.Div([html.H3("What drives the prediction"),
                            dcc.Graph(figure=fig_imp, config={"displayModeBar": False})], className="card"),
                  html.Div([html.H3("ROC curve"),
                            dcc.Graph(figure=fig_roc, config={"displayModeBar": False})], className="card")],
                 className="grid2"),
        html.Div([
            html.H3("Customers ranked by repeat-purchase probability"),
            html.P("Follows the state and date filters above. The date refers to the customer's first order.",
                   className="note"),
            html.Div([html.Label("Minimum probability"),
                      dcc.Slider(id="prob-min", min=0, max=1, step=0.05, value=0.0,
                                 marks={0: "0", 0.25: "0.25", 0.5: "0.5", 0.75: "0.75", 1: "1"})],
                     className="slider-wrap"),
            dash_table.DataTable(
                id="score-table", page_size=12, sort_action="native", page_action="native",
                columns=[{"name": "Customer", "id": "customer_unique_id"},
                         {"name": "State", "id": "customer_state"},
                         {"name": "First order", "id": "first_order_date"},
                         {"name": "First order value (R$)", "id": "payment_value", "type": "numeric"},
                         {"name": "Repeat probability", "id": "repeat_probability", "type": "numeric"},
                         {"name": "Risk band", "id": "band"}],
                style_header={"fontWeight": "600", "backgroundColor": "#F1F5F8", "border": "none"},
                style_cell={"fontFamily": FONT, "padding": "8px 10px", "border": "none",
                            "borderBottom": f"1px solid {GRID}", "textAlign": "left",
                            "maxWidth": 260, "overflow": "hidden", "textOverflow": "ellipsis"},
                style_data_conditional=[
                    {"if": {"filter_query": '{band} = "High"'}, "color": TEAL, "fontWeight": "600"},
                    {"if": {"filter_query": '{band} = "Low"'}, "color": MUTED}]),
        ], className="card"),
    ], className="section")


app = Dash(__name__, title="E-Commerce Customer Value & Purchase Prediction")
server = app.server   

app.layout = html.Div([
    html.Header([
        html.Div([
            html.H1("E-Commerce Customer Value & Purchase Prediction"),
            html.P("Who our customers are, what they are worth, and who is likely to buy again."),
        ]),
        html.Div([
            html.Span("Brazilian e-commerce (Olist)"),
            html.Span("Delivered orders only"),
            html.Span("Revenue = order payment value"),
        ], className="hero-meta"),
    ], className="hero"),

    html.Div([
        html.Div([html.Label("Purchase date"),
                  dcc.DatePickerRange(id="f-date", min_date_allowed=MIN_DATE, max_date_allowed=MAX_DATE,
                                      start_date=MIN_DATE, end_date=MAX_DATE, display_format="YYYY-MM-DD")]),
        html.Div([html.Label("State"),
                  dcc.Dropdown(id="f-state", options=STATES, multi=True, placeholder="All states")]),
        html.Div([html.Label("Product category"),
                  dcc.Dropdown(id="f-cat", options=CATEGORIES, multi=True, placeholder="All categories")]),
    ], className="filters"),

    html.Div([kpi_card("k-rev", "Total revenue"), kpi_card("k-orders", "Orders"),
              kpi_card("k-cust", "Unique customers"), kpi_card("k-aov", "Average order value"),
              kpi_card("k-repeat", "Repeat-customer rate"), kpi_card("k-review", "Average review score")],
             className="kpis"),

    html.Div([
        html.H2("Sales"),
        html.Div([card("Monthly revenue and orders", "g-monthly"),
                  card("Top 10 categories by revenue", "g-cats",
                       "Item price only (freight excluded)")], className="grid2"),
        html.Div([card("Revenue by state", "g-state", "Bar length = revenue, colour = unique customers")],
                 className="grid1"),
    ], className="section"),

    html.Div([
        html.H2("Customers"),
        html.Div([card("Customer segments", "g-seg",
                       "One-time buyers are split by spend and recency; anyone with 2+ orders is a repeat customer")],
                 className="grid1"),
    ], className="section"),

    html.Div([
        html.H2("Delivery and payment"),
        html.Div([card("Average review score by delivery delay", "g-delay",
                       "Delay = actual delivery date minus estimated delivery date"),
                  card("Payment types", "g-pay")], className="grid2"),
        html.Div([card("Credit-card installments", "g-inst")], className="grid1"),
    ], className="section"),

    model_section(),
], className="page")


# callbacks
@app.callback(
    [Output("k-rev", "children"), Output("k-orders", "children"), Output("k-cust", "children"),
     Output("k-aov", "children"), Output("k-repeat", "children"), Output("k-review", "children"),
     Output("g-monthly", "figure"), Output("g-cats", "figure"), Output("g-state", "figure"),
     Output("g-seg", "figure"), Output("g-delay", "figure"), Output("g-pay", "figure"),
     Output("g-inst", "figure")],
    [Input("f-date", "start_date"), Input("f-date", "end_date"),
     Input("f-state", "value"), Input("f-cat", "value")])
def update_main(start, end, states, cats):
    o, it, pay = dl.apply_filters(DATA, start, end, states, cats)
    if o.empty:
        e = empty_fig()
        return ("-",) * 6 + (e,) * 7

    k = dl.kpis(o)
    cards = (money(k["revenue"]), f"{k['orders']:,}", f"{k['customers']:,}", money(k["aov"]),
             f"{k['repeat_rate']:.1%}", "-" if pd.isna(k["review"]) else f"{k['review']:.2f} / 5")

    # monthly revenue (bars) + orders (line)
    mo = dl.monthly(o)
    f1 = make_subplots(specs=[[{"secondary_y": True}]])
    f1.add_bar(x=mo["month"], y=mo["revenue"], name="Revenue (R$)", marker_color=TEAL, secondary_y=False)
    f1.add_scatter(x=mo["month"], y=mo["orders"], name="Orders", mode="lines+markers",
                   line=dict(color=AMBER, width=2.5), secondary_y=True)
    f1.update_yaxes(title_text="Revenue (R$)", secondary_y=False)
    f1.update_yaxes(title_text="Orders", secondary_y=True, showgrid=False)
    style(f1, legend=True)
    f1.update_layout(legend=dict(orientation="h", y=1.12, x=0))

    # top categories
    tc = dl.top_categories(it)
    f2 = style(go.Figure(go.Bar(x=tc["revenue"], y=tc["category"], orientation="h", marker_color=TEAL)))
    f2.update_layout(margin=dict(l=150))

    # states
    st = dl.by_state(o)
    f3 = go.Figure(go.Bar(x=st["customer_state"], y=st["revenue"], marker=dict(
        color=st["customers"], colorscale=[[0, "#BFD9DD"], [1, TEAL]],
        colorbar=dict(title="Customers", thickness=10)),
        hovertemplate="%{x}<br>Revenue R$ %{y:,.0f}<br>Customers %{marker.color:,}<extra></extra>"))
    f3.update_yaxes(title="Revenue (R$)")
    style(f3, height=320)

    # segments
    sg = dl.segments(o)
    total_rev = sg["revenue"].sum() or 1
    f4 = go.Figure(go.Bar(
        x=sg["segment"], y=sg["customers"], marker_color=SEQ[: len(sg)],
        text=[f"{c:,}<br>{r / total_rev:.0%} of revenue" for c, r in zip(sg["customers"], sg["revenue"])],
        textposition="outside", cliponaxis=False))
    f4.update_yaxes(title="Customers")
    style(f4, height=360)
    f4.update_layout(margin=dict(t=40))

    # review score by delay bucket
    rd = dl.review_by_delay(o)
    f5 = go.Figure(go.Bar(x=rd["delay_bucket"].astype(str), y=rd["avg_review"], marker_color=TEAL,
                          text=[f"{v:.2f}" if pd.notna(v) else "" for v in rd["avg_review"]],
                          textposition="outside", customdata=rd["orders"],
                          hovertemplate="%{x}<br>Avg score %{y:.2f}<br>Orders %{customdata:,}<extra></extra>"))
    f5.update_yaxes(title="Average review score", range=[0, 5.2])
    style(f5)

    # payment types
    pt = dl.payment_types(pay)
    f6 = go.Figure(go.Pie(labels=pt["payment_type"], values=pt["payments"], hole=0.55,
                          marker=dict(colors=SEQ), textinfo="label+percent", sort=False))
    style(f6)

    # installments
    ins = dl.installments(pay)
    f7 = go.Figure(go.Bar(x=ins["bucket"], y=ins["payments"], marker_color=AMBER))
    f7.update_xaxes(title="Number of installments")
    f7.update_yaxes(title="Credit-card payments")
    style(f7, height=300)

    return cards + (f1, f2, f3, f4, f5, f6, f7)


if MODEL is not None:
    @app.callback(Output("score-table", "data"),
                  [Input("f-date", "start_date"), Input("f-date", "end_date"),
                   Input("f-state", "value"), Input("prob-min", "value")])
    def update_table(start, end, states, pmin):
        s = MODEL["scores"]
        m = s["first_order_date"].between(pd.to_datetime(start), pd.to_datetime(end))
        if states:
            m &= s["customer_state"].isin(states)
        m &= s["repeat_probability"] >= (pmin or 0)
        t = s[m].sort_values("repeat_probability", ascending=False).head(500).copy()
        t["first_order_date"] = t["first_order_date"].dt.strftime("%Y-%m-%d")
        t["payment_value"] = t["payment_value"].round(2)
        t["repeat_probability"] = t["repeat_probability"].round(3)
        t["band"] = pd.cut(t["repeat_probability"], [-0.01, 0.33, 0.66, 1.0],
                           labels=["Low", "Medium", "High"]).astype(str)
        return t[["customer_unique_id", "customer_state", "first_order_date", "payment_value",
                  "repeat_probability", "band"]].to_dict("records")


if __name__ == "__main__":
    app.run(debug=True)
