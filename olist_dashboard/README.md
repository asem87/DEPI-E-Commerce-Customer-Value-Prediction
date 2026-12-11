# Olist customer dashboard (Plotly Dash + Streamlit)

## Folder layout
```
Graduation Project/
├── 01_cleaning.ipynb      # writes ./data/processed/*.csv
├── 02_eda.ipynb
├── 03_modeling.ipynb
├── data/processed/        # cleaned CSVs (config.py also accepts olist_dashboard/data/processed)
└── olist_dashboard/
    ├── app.py             # Dash dashboard        (python app.py)
    ├── streamlit_app.py   # Streamlit project hub (streamlit run streamlit_app.py)
    ├── data_loader.py     # reads clean CSVs + all KPI / chart logic
    ├── train_model.py     # re-runs the ML part of 03_modeling, saves results for the dashboards
    ├── config.py          # paths + 180-day window
    ├── requirements.txt
    ├── assets/style.css   # Dash loads this automatically
    └── models/            # output of train_model.py
```

## Run it
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows      (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

# 1) run 01_cleaning.ipynb up to the "saved in data/processed/" cell
# 2) train + export model results (re-run whenever the cleaned data changes)
cd olist_dashboard
python train_model.py            # add --with-ann for the Keras ANN (needs tensorflow)
# 3) start a dashboard
python app.py                    # http://127.0.0.1:8050
streamlit run streamlit_app.py
```

## Where each part comes from
| Dashboard element | Source |
|---|---|
| Total revenue, monthly revenue | SQL Q1, Q2 |
| Top 10 categories | SQL Q3 |
| Unique customers, repeat-customer rate | SQL Q4, Q5 |
| Average order value | SQL Q7 |
| Review score by delivery delay | SQL Q9 (5 delay buckets) |
| Payment types | SQL Q10 |
| Model table, confusion matrix, ROC, feature importance, customer probabilities | `train_model.py` (same features and target as `03_modeling.ipynb`) |

## Note: dashboard vs 02_eda numbers
The dashboard uses **delivered orders only** and revenue = order **payment value**.
`02_eda.ipynb` excludes only canceled/unavailable orders and uses item **price** for revenue,
so customer counts, repeat rate and revenue differ slightly between the two.
