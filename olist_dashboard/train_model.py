
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import DATA_DIR, MODEL_DIR, RANDOM_STATE, REPEAT_WINDOW_DAYS

try:
    from xgboost import XGBClassifier
except ImportError:          # the script still works without it
    XGBClassifier = None


def load_tables():
    orders = pd.read_csv(DATA_DIR / "orders.csv", parse_dates=["order_purchase_timestamp"])
    customers = pd.read_csv(DATA_DIR / "customers.csv", dtype={"customer_zip_code_prefix": str})
    items = pd.read_csv(DATA_DIR / "order_items.csv")
    payments = pd.read_csv(DATA_DIR / "order_payments.csv")
    return orders, customers, items, payments


def build_dataset(orders, customers, items, payments):
    delivered = orders[(orders["order_status"] == "delivered")
                       & orders["order_purchase_timestamp"].notna()].copy()
    delivered = delivered.merge(
        customers[["customer_id", "customer_unique_id", "customer_city", "customer_state"]],
        on="customer_id", how="left").dropna(subset=["customer_unique_id"])
    delivered = delivered.sort_values(["customer_unique_id", "order_purchase_timestamp"])

    first = delivered.drop_duplicates("customer_unique_id", keep="first").copy()
    last_date = delivered["order_purchase_timestamp"].max()
    window = pd.Timedelta(days=REPEAT_WINDOW_DAYS)

    # repeat = has another order inside 180 days after the first one
    first_date = first.set_index("customer_unique_id")["order_purchase_timestamp"]
    d = delivered.join(first_date.rename("first_date"), on="customer_unique_id")
    later = d[(d["order_purchase_timestamp"] > d["first_date"])
              & (d["order_purchase_timestamp"] <= d["first_date"] + window)]
    repeat_ids = set(later["customer_unique_id"])
    first["repeat_purchase"] = first["customer_unique_id"].isin(repeat_ids).astype(int)
    # customers whose 180-day window is not finished yet cannot be labelled
    first["is_labeled"] = first["order_purchase_timestamp"] <= last_date - window

    first["purchase_month"] = first["order_purchase_timestamp"].dt.month
    first["purchase_day"] = first["order_purchase_timestamp"].dt.day_of_week
    first["purchase_hour"] = first["order_purchase_timestamp"].dt.hour

    item_f = items.groupby("order_id").agg(item_count=("order_item_id", "count"),
                                           total_price=("price", "sum"),
                                           total_freight=("freight_value", "sum")).reset_index()
    pay_f = payments.groupby("order_id").agg(payment_value=("payment_value", "sum"),
                                             payment_installments=("payment_installments", "max")).reset_index()
    first = first.merge(item_f, on="order_id", how="left").merge(pay_f, on="order_id", how="left")
    return first


FEATURES = ["customer_state", "customer_city", "purchase_month", "purchase_day", "purchase_hour",
            "item_count", "total_price", "total_freight", "payment_value", "payment_installments"]
CAT_COLS = ["customer_state", "customer_city"]


def metrics_row(name, y_true, pred, proba):
    return {"Model": name,
            "Accuracy": accuracy_score(y_true, pred),
            "Precision": precision_score(y_true, pred, zero_division=0),
            "Recall": recall_score(y_true, pred, zero_division=0),
            "F1-score": f1_score(y_true, pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y_true, proba)}


def make_lr():
    return LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)


def make_rf():
    return RandomForestClassifier(n_estimators=100, class_weight="balanced",
                                  random_state=RANDOM_STATE, n_jobs=-1)


def make_xgb(y):
    spw = (y == 0).sum() / max((y == 1).sum(), 1)
    return XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.05, subsample=0.8,
                         colsample_bytree=0.8, scale_pos_weight=spw, eval_metric="logloss",
                         random_state=RANDOM_STATE, n_jobs=-1)


def encode(feats, columns):
    """One-hot encode and align to `columns`; float32 keeps memory about 4x lower than object/bool."""
    X = pd.get_dummies(feats, columns=CAT_COLS, dtype=np.float32)
    return X.reindex(columns=columns, fill_value=0).astype(pd.SparseDtype(np.float32, 0))


def main(with_ann=False, top_cities=0):
    MODEL_DIR.mkdir(exist_ok=True)
    first = build_dataset(*load_tables())
    labeled = first["is_labeled"].to_numpy()

    data = first[FEATURES + ["repeat_purchase"]].copy()
    for c in CAT_COLS:
        data[c] = data[c].fillna("unknown")
    num = data.select_dtypes(include=np.number).columns
    # medians from labelled customers only (same as the notebook)
    data[num] = data[num].fillna(data.loc[labeled, num].median())

    if top_cities:   # optional: keep the N biggest cities, group the rest (saves memory)
        keep = data["customer_city"].value_counts().head(top_cities).index
        data.loc[~data["customer_city"].isin(keep), "customer_city"] = "other"

    # dummy columns are built from labelled customers only (same as the notebook);
    # not-yet-labelled customers are encoded later, in chunks, with the same columns
    feats = data.drop(columns="repeat_purchase")
    X = pd.get_dummies(feats[labeled], columns=CAT_COLS, drop_first=True, dtype=np.float32, sparse=True)
    X = X.astype(pd.SparseDtype(np.float32, 0))
    feature_names = X.columns
    X = X.sparse.to_coo().tocsr()
    y = data.loc[labeled, "repeat_purchase"]

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)

    scaler = StandardScaler(with_mean=False).fit(X_tr)
    probas = {}

    lr = make_lr().fit(scaler.transform(X_tr), y_tr)
    probas["Logistic Regression"] = lr.predict_proba(scaler.transform(X_te))[:, 1]

    rf = make_rf().fit(X_tr, y_tr)
    probas["Random Forest"] = rf.predict_proba(X_te)[:, 1]

    if XGBClassifier is not None:
        xgb = make_xgb(y_tr).fit(X_tr, y_tr)
        probas["XGBoost"] = xgb.predict_proba(X_te)[:, 1]
    else:
        print("xgboost is not installed -> skipping XGBoost (pip install xgboost)")

    if with_ann:
        from tensorflow.keras.callbacks import EarlyStopping
        from tensorflow.keras.layers import Dense, Dropout
        from tensorflow.keras.models import Sequential
        ann = Sequential([Dense(64, activation="relu", input_shape=(X_tr.shape[1],)), Dropout(0.2),
                          Dense(32, activation="relu"), Dense(1, activation="sigmoid")])
        ann.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
        ann.fit(scaler.transform(X_tr), y_tr, validation_split=0.2, epochs=20, batch_size=32,
                callbacks=[EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)],
                class_weight={0: 1, 1: (len(y_tr) - y_tr.sum()) / max(y_tr.sum(), 1)}, verbose=1)
        probas["ANN"] = ann.predict(scaler.transform(X_te)).ravel()

    # ---- metrics / ROC / confusion matrix -------------------------------------------------
    rows, roc_rows = [], []
    for name, p in probas.items():
        rows.append(metrics_row(name, y_te, (p >= 0.5).astype(int), p))
        fpr, tpr, _ = roc_curve(y_te, p)
        roc_rows.append(pd.DataFrame({"model": name, "fpr": fpr, "tpr": tpr}))
    metrics = pd.DataFrame(rows).sort_values("F1-score", ascending=False).reset_index(drop=True)
    best = metrics.loc[0, "Model"]
    cm = confusion_matrix(y_te, (probas[best] >= 0.5).astype(int))

    metrics.round(4).to_csv(MODEL_DIR / "metrics.csv", index=False)
    pd.concat(roc_rows).to_csv(MODEL_DIR / "roc_curve.csv", index=False)
    (MODEL_DIR / "confusion_matrix.json").write_text(
        json.dumps({"model": best, "matrix": cm.tolist(), "labels": ["No repeat", "Repeat"]}))

    # ---- feature importance (Random Forest) grouped back to the original features --------
    imp = pd.Series(rf.feature_importances_, index=feature_names)
    group = lambda c: next((g for g in CAT_COLS if c.startswith(g + "_")), c)
    (imp.groupby(group).sum().sort_values(ascending=False)
        .rename("importance").reset_index().rename(columns={"index": "feature"})
        .to_csv(MODEL_DIR / "feature_importance.csv", index=False))

    # ---- repeat probability for every customer (first-order features) --------------------
    # labelled customers: out-of-fold probability (the model never saw their own label)
    # not-yet-labelled customers: prediction from the model fitted on all labelled data
    # (scoring uses the best of Logistic Regression / Random Forest / XGBoost by F1;
    #  the ANN is only used in the comparison table because cross-validating it is slow)
    candidates = [n for n in ("Logistic Regression", "Random Forest", "XGBoost") if n in probas]
    score_name = max(candidates, key=lambda n: metrics.set_index("Model").loc[n, "F1-score"])
    est = {"Random Forest": make_rf,
           "XGBoost": lambda: make_xgb(y),
           "Logistic Regression": lambda: make_pipeline(StandardScaler(with_mean=False), make_lr())}[score_name]()

    skf = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
    proba_all = np.zeros(len(feats))
    proba_all[labeled] = cross_val_predict(est, X, y, cv=skf, method="predict_proba")[:, 1]
    if (~labeled).any():
        est.fit(X, y)
        unl_idx = np.flatnonzero(~labeled)
        for i in range(0, len(unl_idx), 5000):
            idx = unl_idx[i:i + 5000]
            proba_all[idx] = est.predict_proba(encode(feats.iloc[idx], feature_names).sparse.to_coo().tocsr())[:, 1]

    scores = first[["customer_unique_id", "customer_state", "customer_city",
                    "order_purchase_timestamp", "payment_value", "item_count", "is_labeled",
                    "repeat_purchase"]].copy()
    scores["repeat_probability"] = proba_all.round(4)
    scores["scored_by"] = score_name
    scores.to_csv(MODEL_DIR / "customer_scores.csv", index=False)

    print(metrics.round(3).to_string(index=False))
    print(f"\nBest model by F1: {best}\nScored by: {score_name}\nSaved to {MODEL_DIR}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-ann", action="store_true", help="also train the Keras ANN")
    ap.add_argument("--top-cities", type=int, default=0,
                    help="keep only the N biggest cities (others -> 'other'); use if you run out of memory")
    a = ap.parse_args()
    main(a.with_ann, a.top_cities)