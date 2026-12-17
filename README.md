<img width="3200" height="2000" alt="image" src="https://github.com/user-attachments/assets/618481a8-3725-47b1-847e-1b4b6d0119d4" />

# Olist E-Commerce Customer Value & Repeat-Purchase Prediction

A DEPI Data Science graduation project that turns Brazilian Olist marketplace data into business insights and a repeat-purchase prediction workflow. It combines SQL analysis, data cleaning, exploratory analysis, machine learning, and interactive dashboards.

The project explores how sales change over time, which categories and states contribute most, how delivery experience relates to reviews, and what first-order information can tell us about repeat buying.

## Project workflow

1. **SQL analysis** answers business questions using the raw Olist tables.
2. **Data cleaning** downloads the data, handles quality issues, and exports clean CSV files.
3. **Exploratory analysis** studies customer, order, product, delivery, and payment patterns.
4. **Modeling** predicts whether a customer places another order within 180 days of their first delivered order.
5. **Dashboards** show sales and customer metrics, charts, model comparisons, and customer-level probabilities.

The model uses features from each customer's first delivered order. Customers without a complete 180-day outcome period are excluded from training labels. Repeat orders are uncommon, so compare precision, recall, F1, and ROC-AUC as well as accuracy.

## Repository map

| Path | Purpose |
|---|---|
| `notebooks/01_cleaning.ipynb` | Downloads, cleans, and exports processed CSV files |
| `notebooks/02_eda.ipynb` | Exploratory data analysis and charts |
| `notebooks/03_modeling.ipynb` | Model experiments and evaluation |
| `sql/sql_analysis.ipynb` | Business questions using an in-memory SQLite database |
| `olist_dashboard/app.py` | Plotly Dash dashboard |
| `olist_dashboard/streamlit_app.py` | Streamlit dashboard / project hub |
| `olist_dashboard/data_loader.py` | Loads processed data and prepares dashboard metrics |
| `olist_dashboard/train_model.py` | Trains models and exports dashboard results |
| `olist_dashboard/config.py` | Data paths, model path, and repeat window |
| `olist_dashboard/assets/` | Dashboard styling |
| `models/` | Model artifacts stored in the repository |
| `requirements.txt` | Notebook and SQL dependencies |
| `olist_dashboard/requirements.txt` | Dashboard and model script dependencies |

## Requirements and setup

- Python 3.10 or newer
- Internet access for the first Kaggle dataset download
- Kaggle account/token if KaggleHub requests authentication
- JupyterLab or Jupyter Notebook

SQLite is included with Python; no separate database server is needed.

Clone the repository and create a virtual environment from its root:

```bash
git clone https://github.com/asem87/DEPI-E-Commerce-Customer-Value-Prediction.git
cd DEPI-E-Commerce-Customer-Value-Prediction
python -m venv .venv
```

Activate the environment:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

Install the notebook/SQL packages and dashboard packages:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r olist_dashboard/requirements.txt
```

## Run each part

### 1. SQL analysis

From the repository root, start Jupyter:

```bash
jupyter lab
```

Open `sql/sql_analysis.ipynb` and run its cells from top to bottom. KaggleHub downloads the raw dataset, and the notebook loads the tables into a temporary SQLite database in memory. The database is recreated each time the notebook runs.

### 2. Clean the data

Open `notebooks/01_cleaning.ipynb` and run all cells from top to bottom. KaggleHub downloads the Brazilian E-Commerce Public Dataset by Olist. The notebook writes cleaned tables to:

```text
data/processed/
```

The dashboards need at least `orders.csv`, `customers.csv`, `order_items.csv`, `order_payments.csv`, and `order_reviews.csv` there. The processed data is generated locally and is not stored in the repository.

### 3. Explore the data

After cleaning, open `notebooks/02_eda.ipynb` and run the cells in order. It uses the processed data for summaries and visual analysis.

### 4. Train and evaluate models in the notebook

Open `notebooks/03_modeling.ipynb` and run the cells in order to follow the notebook modeling and evaluation workflow.

### 5. Create model outputs for the dashboards

From the repository root:

```bash
cd olist_dashboard
python train_model.py
```

The script saves model metrics, ROC points, a confusion matrix, feature importance, and customer repeat-purchase scores in `olist_dashboard/models/`. Run it again after the cleaned CSV data changes.

Optional settings:

```bash
python train_model.py --top-cities 100
python train_model.py --with-ann
```

- `--top-cities 100` groups all but the 100 most common cities into “other” to reduce memory use.
- `--with-ann` also trains a neural network and requires TensorFlow.
- Logistic Regression and Random Forest are included. XGBoost is included when installed (`pip install xgboost`).

### 6. Run the Dash dashboard

From `olist_dashboard/`:

```bash
python app.py
```

Open [http://127.0.0.1:8050](http://127.0.0.1:8050). It includes sales KPIs and charts, customer segments, delivery/payment analysis, and model results when training outputs are available.

### 7. Run the Streamlit dashboard

From the repository root, in a terminal with the virtual environment active:

```bash
streamlit run olist_dashboard/streamlit_app.py
```

Open the local URL printed in the terminal. Dash and Streamlit are two ways to view the project; run either or both.

## How to edit the project

- **SQL questions:** edit or add query cells in `sql/sql_analysis.ipynb`. Run the setup cells first to create the SQLite tables.
- **Cleaning and exported tables:** edit `notebooks/01_cleaning.ipynb`. If you rename or change CSV columns, update `olist_dashboard/data_loader.py` as well, then regenerate the data.
- **EDA:** add or change analysis in `notebooks/02_eda.ipynb`.
- **Model features and evaluation:** edit `notebooks/03_modeling.ipynb` for notebook experiments and `olist_dashboard/train_model.py` for model files and scores used by the dashboards. Keep their target definition and feature choices aligned.
- **Data locations and repeat period:** edit `olist_dashboard/config.py`. It checks `olist_dashboard/data/processed/` first, then the root `data/processed/` folder.
- **Dashboard metrics:** edit `olist_dashboard/data_loader.py`.
- **Dashboard layout/charts:** edit `olist_dashboard/app.py` for Dash or `olist_dashboard/streamlit_app.py` for Streamlit. Shared Dash styles live in `olist_dashboard/assets/`.
- **Dependencies:** edit the applicable requirements file and reinstall it with `pip install -r <requirements-file>`.

## Dataset and metric notes

The project uses the [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), with orders from 2016–2018. KaggleHub downloads the data when needed; raw data is not included here.

The SQL notebook analyzes raw data; EDA and dashboards use cleaned data. Dashboard KPIs use delivered orders and payment value for revenue, while the top-category chart uses item price. Metrics may therefore differ between views. Use `customer_unique_id` to identify a person across orders; `customer_id` identifies the customer record associated with an order.

## Team

DEPI Data Scientist Track, Graduation Project 7 — Team AAMMO

Assem Abdelgawad · Ahmed Mostafa · Mohamed Essam · Menna Mohamed · Omar Bastawisy
