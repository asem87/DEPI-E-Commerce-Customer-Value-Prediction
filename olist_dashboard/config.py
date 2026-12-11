"""Shared settings for the Olist dashboard."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"   # output of Olist_Data_Cleaning_and_ML_DL.ipynb
MODEL_DIR = BASE_DIR / "models"              # output of train_model.py

REPEAT_WINDOW_DAYS = 180                     # same target definition as the notebook
RANDOM_STATE = 42
