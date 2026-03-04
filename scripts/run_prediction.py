import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.predictor import load_lightgbm_bundle, predict_proba_from_features

# Suppose features_df is built via the same feature pipeline as training
features_df = pd.read_parquet("data/processed/features.parquet").head(10)

probas = predict_proba_from_features(features_df)
print(probas)