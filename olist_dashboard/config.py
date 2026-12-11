"""Shared settings for the Olist dashboard."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Cleaned CSVs written by 01_cleaning.ipynb. Looks first inside olist_dashboard/data/processed
# (use this layout when deploying) and then next to the notebooks: ../data/processed.
_DATA_CANDIDATES = [BASE_DIR / "data" / "processed",
                    BASE_DIR.parent / "data" / "processed"]
DATA_DIR = next((p for p in _DATA_CANDIDATES if (p / "orders.csv").exists()), _DATA_CANDIDATES[0])

MODEL_DIR = BASE_DIR / "models"              # output of train_model.py

REPEAT_WINDOW_DAYS = 180                     # same target definition as 03_modeling.ipynb
RANDOM_STATE = 42
