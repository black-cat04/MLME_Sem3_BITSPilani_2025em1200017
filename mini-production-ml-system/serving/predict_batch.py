import argparse
import json
import logging
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("predict_batch")

DEFAULT_MODEL_VERSION = "lgbm-l1-v1.1"


class InputSchemaError(ValueError):
    """Raised when batch input is empty, unreadable/malformed, or missing required schema columns."""


def validate_input_dataframe(df: pd.DataFrame) -> None:
    """Validate non-empty DataFrame and presence of key identifier schema columns."""
    if df is None or not isinstance(df, pd.DataFrame):
        raise InputSchemaError("Input payload must be a pandas DataFrame.")
    if len(df) == 0:
        raise InputSchemaError("Input dataset is empty (0 rows); rejecting batch.")
    if df.shape[1] == 0:
        raise InputSchemaError("Input dataset has no columns; rejecting batch.")
    if not {"store_id", "store"}.intersection(df.columns):
        raise InputSchemaError("Missing required store identifier column ('store_id' or 'store').")


def _heuristic_fallback(df: pd.DataFrame, reason: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Completely independent fallback predictor requiring zero model/preprocessor artifacts.
    Uses historical lag/rolling sales if available, otherwise a safe constant prior.
    """
    logger.warning("Engaging independent heuristic fallback due to: %s", reason)
    preds = None
    for col in ["sales_roll4_mean", "sales_lag_1", "sales_lag_2", "sales_roll2_mean"]:
        if col in df.columns:
            s = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
            if s.notna().any():
                med = float(s.median())
                preds = s.fillna(max(med, 0.0)).clip(lower=0.0).values
                break

    if preds is None:
        preds = np.full(len(df), 50000.0, dtype=float)

    p10 = np.clip(preds * 0.5, 0.0, None)
    p90 = np.clip(preds * 1.5, 0.0, None)
    return preds, p10, p90


def predict_dataframe(
    df: pd.DataFrame,
    artifacts_dir: Path,
    model_artifact: object | None = None,
    prep_bundle: dict | None = None,
    metadata: dict | None = None,
) -> pd.DataFrame:
    """
    Validate input schema, sanitize extreme numeric values, and run primary model
    inference inside a protected block with full fallback if artifacts are missing/corrupt
    or model scoring fails.
    """
    validate_input_dataframe(df)
    work = df.copy()

    fallback_used = False
    model_version_used = "fallback-heuristic-v1"

    try:
        loaded_model = model_artifact if model_artifact is not None else joblib.load(artifacts_dir / "demand_lgbm.joblib")
        loaded_prep = prep_bundle if prep_bundle is not None else joblib.load(artifacts_dir / "preprocessor.joblib")
        meta_path = artifacts_dir / "model_metadata.json"
        if metadata is not None:
            loaded_meta = metadata
        elif meta_path.exists():
            loaded_meta = json.loads(meta_path.read_text())
        else:
            loaded_meta = json.loads((artifacts_dir / "metrics.json").read_text())

        if not isinstance(loaded_prep, dict) or "num_cols" not in loaded_prep or "cat_cols" not in loaded_prep:
            raise ValueError("Preprocessor artifact is malformed or missing required keys.")
        if not hasattr(loaded_model, "predict"):
            raise ValueError("Model artifact does not expose a callable .predict() method.")

        known_num_cols = list(loaded_prep["num_cols"])
        for col in known_num_cols:
            if col in work.columns:
                s = pd.to_numeric(work[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
                valid = s.dropna()
                if len(valid) > 0:
                    cap = float(np.percentile(valid, 99.9)) * 5.0
                    if cap > 0.0:
                        s = s.clip(lower=0.0, upper=cap)
                work[col] = s

        q10 = float(loaded_meta.get("prediction_interval_offsets", {}).get("q10", -30000.0))
        q90 = float(loaded_meta.get("prediction_interval_offsets", {}).get("q90", 30000.0))
        model_version_used = str(loaded_meta.get("model_version", DEFAULT_MODEL_VERSION))

        num_cols = list(loaded_prep["num_cols"])
        cat_cols = list(loaded_prep["cat_cols"])
        expected_cols = num_cols + cat_cols

        missing_cols = [c for c in expected_cols if c not in work.columns]
        if missing_cols:
            logger.warning("Missing %d expected feature column(s): %s; filling with NaN.", len(missing_cols), missing_cols)
            for c in missing_cols:
                work[c] = np.nan

        X_in = work[expected_cols].copy()
        for c in num_cols:
            X_in[c] = pd.to_numeric(X_in[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
        for c in cat_cols:
            X_in[c] = X_in[c].fillna("MISSING").astype(str)

        X_num = (
            pd.DataFrame(loaded_prep["num_imputer"].transform(X_in[num_cols]), columns=num_cols, index=X_in.index)
            if num_cols else pd.DataFrame(index=X_in.index)
        )
        X_cat_raw = (
            pd.DataFrame(loaded_prep["cat_imputer"].transform(X_in[cat_cols]), columns=cat_cols, index=X_in.index)
            if cat_cols else pd.DataFrame(index=X_in.index)
        )
        X_cat = (
            pd.DataFrame(loaded_prep["encoder"].transform(X_cat_raw), columns=cat_cols, index=X_in.index)
            if cat_cols else pd.DataFrame(index=X_in.index)
        )

        X_final = pd.concat([X_num, X_cat], axis=1)
        preds = np.clip(np.asarray(loaded_model.predict(X_final), dtype=float), 0.0, None)
        p10 = np.clip(preds + q10, 0.0, None)
        p90 = np.clip(preds + q90, 0.0, None)
    except Exception as exc:
        fallback_used = True
        preds, p10, p90 = _heuristic_fallback(work, reason=str(exc))

    out = pd.DataFrame({
        "record_id": np.arange(len(work), dtype=int),
        "store_id": work["store_id"].values if "store_id" in work.columns else work["store"].values,
        "department": work["department"].values if "department" in work.columns else -1,
        "date": work["date"].astype(str).values if "date" in work.columns else "",
        "predicted_weekly_sales": np.round(preds, 2),
        "pred_p10": np.round(p10, 2),
        "pred_p90": np.round(p90, 2),
        "fallback_used": fallback_used,
        "model_version": model_version_used,
    })
    logger.info(
        "Scored %d records | fallback_used=%s | model_version=%s",
        len(out), fallback_used, model_version_used,
    )
    return out


def run_batch_cli(input_csv: Path, output_csv: Path, artifacts_dir: Path) -> pd.DataFrame:
    """Read input CSV with malformed-file protection, score batch, and write output CSV."""
    if not input_csv.exists():
        raise FileNotFoundError(f"Input CSV does not exist: {input_csv}")

    try:
        df = pd.read_csv(input_csv, low_memory=False)
    except Exception as exc:
        raise InputSchemaError(f"Malformed CSV file '{input_csv}': {exc}") from exc

    out = predict_dataframe(df, artifacts_dir=artifacts_dir)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_csv, index=False)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone Batch Retail Demand Forecasting CLI")
    parser.add_argument("--input", type=Path, required=True, help="Path to input CSV file")
    parser.add_argument("--output", type=Path, required=True, help="Path to output CSV file")
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=Path("artifacts"),
        help="Path to directory containing model & preprocessor artifacts",
    )
    args = parser.parse_args()
    run_batch_cli(input_csv=args.input, output_csv=args.output, artifacts_dir=args.artifacts_dir)


if __name__ == "__main__":
    main()
