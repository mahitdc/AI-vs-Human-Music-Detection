import json
import joblib
from src.config import (
    AI_THRESHOLD,
    CHUNK_DURATION,
    FEATURE_COLS_PATH,
    METADATA_PATH,
    MODEL_PATH,
    SCALER_PATH,
    TARGET_SR,
)


def test_config_constants():
    assert TARGET_SR == 22050
    assert CHUNK_DURATION == 5
    assert AI_THRESHOLD == 0.5


def test_artifacts_exist_and_match_metadata():
    assert MODEL_PATH.exists()
    assert SCALER_PATH.exists()
    assert FEATURE_COLS_PATH.exists()
    assert METADATA_PATH.exists()

    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    feature_cols = joblib.load(FEATURE_COLS_PATH)
    assert len(feature_cols) == metadata["feature_count"] == 104
    assert metadata["selected_model"] == "Vote: LR+XGB+GB"
