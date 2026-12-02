from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pytest
from serving.predict_batch import InputSchemaError, predict_dataframe, run_batch_cli

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
SAMPLE_INPUT = PROJECT_ROOT / "outputs" / "sample_batch_input.csv"


@pytest.fixture(scope="module")
def sample_df() -> pd.DataFrame:
    assert SAMPLE_INPUT.exists(), f"Missing sample batch input: {SAMPLE_INPUT}"
    return pd.read_csv(SAMPLE_INPUT).head(50).copy()


def test_1_missing_numeric_value_imputed(sample_df: pd.DataFrame) -> None:
    df = sample_df.copy()
    num_col = "sales_lag_1" if "sales_lag_1" in df.columns else "fuel_price"
    df.loc[df.index[:5], num_col] = np.nan
    out = predict_dataframe(df, artifacts_dir=ARTIFACTS_DIR)
    assert len(out) == len(df)
    assert out["predicted_weekly_sales"].notna().all()
    assert (out["predicted_weekly_sales"] >= 0).all()
    assert not out["fallback_used"].any()


def test_2_missing_column_safely_handled(sample_df: pd.DataFrame) -> None:
    df = sample_df.drop(columns=["cpi"], errors="ignore").copy()
    out = predict_dataframe(df, artifacts_dir=ARTIFACTS_DIR)
    assert len(out) == len(df)
    assert out["predicted_weekly_sales"].notna().all()
    assert (out["predicted_weekly_sales"] >= 0).all()


def test_3_unseen_category_encoded_minus_one(sample_df: pd.DataFrame) -> None:
    prep = joblib.load(ARTIFACTS_DIR / "preprocessor.joblib")
    df = sample_df.copy()
    cat_col = "store_type" if "store_type" in df.columns else "region"
    if cat_col in df.columns:
        df.loc[df.index[0], cat_col] = "COMPLETELY_UNSEEN_CATEGORY_XYZ"
        assert prep["encoder"].unknown_value == -1
        out = predict_dataframe(df, artifacts_dir=ARTIFACTS_DIR)
        assert out["predicted_weekly_sales"].notna().all()
        assert (out["predicted_weekly_sales"] >= 0).all()


def test_4_extreme_numeric_outlier_capped(sample_df: pd.DataFrame) -> None:
    df = sample_df.copy()
    baseline_out = predict_dataframe(df, artifacts_dir=ARTIFACTS_DIR)
    target_col = "sales_roll4_mean" if "sales_roll4_mean" in df.columns else "fuel_price"
    df.loc[df.index[0], target_col] = 1e16
    outlier_out = predict_dataframe(df, artifacts_dir=ARTIFACTS_DIR)

    pred_val = float(outlier_out.loc[0, "predicted_weekly_sales"])
    base_val = float(baseline_out.loc[0, "predicted_weekly_sales"])
    allowed_upper = max(base_val * 5.0, 1e6)

    assert np.isfinite(pred_val)
    assert pred_val >= 0.0
    assert pred_val < 1e9
    assert pred_val <= allowed_upper


def test_5_malformed_input_raises_clear_error(tmp_path: Path) -> None:
    bad_csv = tmp_path / "malformed.csv"
    bad_csv.write_text('store_id,department,date,sales_lag_1\n1,1,"unclosed_quote,1000\n', encoding="utf-8")
    with pytest.raises(InputSchemaError):
        run_batch_cli(input_csv=bad_csv, output_csv=tmp_path / "out.csv", artifacts_dir=ARTIFACTS_DIR)


def test_6_model_failure_engages_independent_fallback(sample_df: pd.DataFrame, tmp_path: Path) -> None:
    broken_dir = tmp_path / "corrupt_artifacts"
    broken_dir.mkdir()
    (broken_dir / "demand_lgbm.joblib").write_bytes(b"corrupted_binary_content")
    (broken_dir / "preprocessor.joblib").write_bytes(b"corrupted_binary_content")
    out = predict_dataframe(sample_df, artifacts_dir=broken_dir)
    assert len(out) == len(sample_df)
    assert out["fallback_used"].all()
    assert out["predicted_weekly_sales"].notna().all()
    assert (out["predicted_weekly_sales"] >= 0).all()


def test_7_empty_input_file_gracefully_rejected(tmp_path: Path) -> None:
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("store_id,department,date,sales_lag_1\n", encoding="utf-8")
    with pytest.raises(InputSchemaError):
        run_batch_cli(input_csv=empty_csv, output_csv=tmp_path / "out.csv", artifacts_dir=ARTIFACTS_DIR)


def test_8_prediction_output_invariants(sample_df: pd.DataFrame) -> None:
    out = predict_dataframe(sample_df, artifacts_dir=ARTIFACTS_DIR)
    assert "record_id" in out.columns
    assert out["record_id"].notna().all()
    assert out["predicted_weekly_sales"].notna().all()
    assert (out["predicted_weekly_sales"] >= 0).all()
    assert (out["pred_p10"] <= out["pred_p90"]).all()
