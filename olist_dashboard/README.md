# Olist customer dashboard (Plotly Dash)

## Folder layout
```
olist_dashboard/
├── app.py                 # the dashboard  (python app.py)
├── data_loader.py         # reads clean CSVs + all KPI / chart logic (pandas version of the SQL queries)
├── train_model.py         # re-runs the ML part of the notebook, saves results for the dashboard
├── config.py              # paths + 180-day window
├── requirements.txt
├── assets/style.css       # Dash loads this automatically
├── data/processed/        # <- output of Olist_Data_Cleaning_and_ML_DL.ipynb goes here
└── models/                # <- output of train_model.py (created automatically)
```

## Run it (VS Code terminal)
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows      (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

# 1) clean data: run Olist_Data_Cleaning_and_ML_DL.ipynb (cells up to "saved in data/processed/")
#    from inside this folder, so it writes ./data/processed/*.csv
# 2) train + export model results (about 1-3 minutes)
python train_model.py
# 3) start the dashboard
python app.py                   # open http://127.0.0.1:8050
```
Optional: `pip install tensorflow` then `python train_model.py --with-ann` to add the ANN to the comparison table.

## Where each part comes from
| Dashboard element | Source |
|---|---|
| Total revenue, monthly revenue | SQL Q1, Q2 |
| Top 10 categories | SQL Q3 |
| Unique customers, repeat-customer rate | SQL Q4, Q5 |
| Average order value | SQL Q7 |
| Review score by delivery delay | SQL Q9 (extended from 2 groups to 5 delay buckets) |
| Payment types | SQL Q10 |
| Model table, confusion matrix, ROC, feature importance, customer probabilities | `train_model.py` (same features and target as notebook section 6-9) |
