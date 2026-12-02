import datetime
import json
from pathlib import Path
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import OrdinalEncoder

SEED = 42
MODEL_VERSION = "lgbm-l1-v1.1"
FORECASTING_MODE = "rolling_one_step_ahead"
FORECASTING_ASSUMPTION = (
    "Rolling one-step-ahead forecasting: lag and rolling features for week t are "
    "computed strictly from historical sales up to t-1 within each store-department "
    "series. Actuals are assumed available after each period before generating the "
    "next weekly forecast (not an unassisted multi-week direct forecast)."
)


def wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Weighted Absolute Percentage Error: sum(|y - y_hat|) / sum(|y|)."""
    denom = float(np.sum(np.abs(y_true)))
    return float("nan") if denom == 0.0 else float(np.sum(np.abs(y_true - y_pred)) / denom)


def find_dataset_files(data_root: Path) -> dict[str, Path]:
    """Locate sales, stores, and features CSVs dynamically inside DATA_ROOT."""
    csv_files = sorted(data_root.rglob("*.csv"))
    found: dict[str, Path] = {}

    for p in csv_files:
        name = p.stem.lower()
        if "sales" in name:
            found.setdefault("sales", p)
        elif "store" in name:
            found.setdefault("stores", p)
        elif "feature" in name:
            found.setdefault("features", p)
        elif "train" in name:
            found.setdefault("train", p)
        elif "test" in name:
            found.setdefault("test", p)

    if not found:
        raise FileNotFoundError(f"No CSV files found in {data_root}: {csv_files}")
    return found


def inspect_raw_data(files: dict[str, Path]) -> dict:
    """Inspect schemas, shapes, and null percentages for raw tables."""
    summary = {}
    for key, path in files.items():
        df = pd.read_csv(path, low_memory=False)
        null_pct = (df.isna().mean() * 100).round(2)
        summary[key] = {
            "file": path.name,
            "rows": int(len(df)),
            "cols": int(df.shape[1]),
            "columns": list(df.columns),
            "missing_pct": null_pct[null_pct > 0].to_dict(),
        }
    return summary


def load_clean_and_split(
    data_root: Path,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """
    Load raw tables, merge safely on matching keys without row explosion,
    engineer rolling one-step-ahead lag/rolling features (.shift(1)), and
    partition strictly by chronological date cutoffs.
    """
    files = find_dataset_files(data_root)
    raw_summary = inspect_raw_data(files)

    main_key = "sales" if "sales" in files else ("train" if "train" in files else next(iter(files)))
    df = pd.read_csv(files[main_key], low_memory=False)
    df.columns = [c.strip().lower() for c in df.columns]

    date_col = "date" if "date" in df.columns else next(c for c in df.columns if "date" in c)
    target_col = (
        "weekly_sales" if "weekly_sales" in df.columns
        else "sales" if "sales" in df.columns
        else next(c for c in df.columns if any(k in c for k in ["sales", "demand", "revenue", "qty"]))
    )

    df["date"] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=["date"]).copy()
    df["target_sales"] = pd.to_numeric(df[target_col], errors="coerce")
    rows_base = len(df)

    if "stores" in files:
        stores_df = pd.read_csv(files["stores"], low_memory=False)
        stores_df.columns = [c.strip().lower() for c in stores_df.columns]
        store_keys = [c for c in ["store_id", "store"] if c in df.columns and c in stores_df.columns]
        if store_keys:
            stores_df = stores_df.drop_duplicates(subset=store_keys).copy()
            overlap = [c for c in stores_df.columns if c in df.columns and c not in store_keys]
            stores_df = stores_df.drop(columns=overlap, errors="ignore")
            df = df.merge(stores_df, on=store_keys, how="left")
            assert len(df) == rows_base, f"Stores merge expanded rows: {rows_base} -> {len(df)}"

    if "features" in files:
        feat_df = pd.read_csv(files["features"], low_memory=False)
        feat_df.columns = [c.strip().lower() for c in feat_df.columns]
        f_date = "date" if "date" in feat_df.columns else next(c for c in feat_df.columns if "date" in c)
        feat_df["date"] = pd.to_datetime(feat_df[f_date], errors="coerce")
        feat_df = feat_df.dropna(subset=["date"]).copy()

        join_keys = [
            c for c in ["store_id", "store", "department", "dept", "date"]
            if c in df.columns and c in feat_df.columns
        ]
        if join_keys:
            feat_df = feat_df.drop_duplicates(subset=join_keys).copy()
            overlap = [c for c in feat_df.columns if c in df.columns and c not in join_keys]
            feat_df = feat_df.drop(columns=overlap, errors="ignore")
            df = df.merge(feat_df, on=join_keys, how="left")
            assert len(df) == rows_base, f"Features merge expanded rows: {rows_base} -> {len(df)}"

    df = df.dropna(subset=["target_sales"]).copy()
    non_positive_pct = round(float((df["target_sales"] <= 0).mean() * 100), 3)
    df["target_sales"] = df["target_sales"].clip(lower=0.0)

    if "holiday_name" in df.columns:
        df["holiday_name_clean"] = df["holiday_name"].fillna("None").astype(str).str.strip()
        df["has_holiday_name"] = df["holiday_name"].notna().astype(int)

    for col in [
        "markdown_1", "markdown_2", "markdown_3", "markdown_4", "markdown_5",
        "temperature", "fuel_price", "cpi", "unemployment",
    ]:
        if col in df.columns:
            df[f"has_missing_{col}"] = df[col].isna().astype(int)

    if "is_holiday" in df.columns:
        df["is_holiday_flag"] = df["is_holiday"].astype(str).str.lower().isin(["true", "1", "yes"]).astype(int)

    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["weekofyear"] = df["date"].dt.isocalendar().week.astype(int)
    df["dayofyear"] = df["date"].dt.dayofyear
    df["quarter"] = df["date"].dt.quarter

    store_col = "store_id" if "store_id" in df.columns else ("store" if "store" in df.columns else None)
    dept_col = "department" if "department" in df.columns else ("dept" if "dept" in df.columns else None)
    group_cols = [c for c in [store_col, dept_col] if c is not None]

    if group_cols:
        df = df.sort_values(group_cols + ["date"]).reset_index(drop=True)
        shifted = df.groupby(group_cols)["target_sales"].shift(1)

        for lag in [1, 2, 4]:
            df[f"sales_lag_{lag}"] = df.groupby(group_cols)["target_sales"].shift(lag)

        for win in [2, 4, 8]:
            df[f"sales_roll{win}_mean"] = (
                shifted.groupby([df[c] for c in group_cols])
                .transform(lambda s: s.rolling(win, min_periods=1).mean())
            )
        df["sales_roll4_std"] = (
            shifted.groupby([df[c] for c in group_cols])
            .transform(lambda s: s.rolling(4, min_periods=2).std())
            .fillna(0.0)
        )
    else:
        df = df.sort_values("date").reset_index(drop=True)
        shifted = df["target_sales"].shift(1)
        for lag in [1, 2, 4]:
            df[f"sales_lag_{lag}"] = df["target_sales"].shift(lag)
        for win in [2, 4, 8]:
            df[f"sales_roll{win}_mean"] = shifted.rolling(win, min_periods=1).mean()
        df["sales_roll4_std"] = shifted.rolling(4, min_periods=2).std().fillna(0.0)

    unique_dates = np.array(sorted(df["date"].unique()))
    n_dates = len(unique_dates)
    train_idx = max(1, int(n_dates * train_ratio))
    val_idx = max(train_idx + 1, int(n_dates * (train_ratio + val_ratio)))
    val_idx = min(val_idx, n_dates - 1)

    train_cutoff = pd.Timestamp(unique_dates[train_idx - 1])
    val_cutoff = pd.Timestamp(unique_dates[val_idx - 1])

    train_df = df[df["date"] <= train_cutoff].copy()
    val_df = df[(df["date"] > train_cutoff) & (df["date"] <= val_cutoff)].copy()
    test_df = df[df["date"] > val_cutoff].copy()

    train_clean = train_df.dropna(subset=["sales_lag_1"]).copy()

    split_meta = {
        "rows_after_safe_merge": int(len(df)),
        "unique_dates": int(n_dates),
        "date_min": str(df["date"].min().date()),
        "date_max": str(df["date"].max().date()),
        "train_cutoff": str(train_cutoff.date()),
        "val_cutoff": str(val_cutoff.date()),
        "train_rows_raw_split": int(len(train_df)),
        "train_rows_after_lag1": int(len(train_clean)),
        "val_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "non_positive_sales_pct": non_positive_pct,
        "forecasting_mode": FORECASTING_MODE,
        "forecasting_assumption": FORECASTING_ASSUMPTION,
        "raw_summary": raw_summary,
    }
    return df, train_clean, val_df, test_df, split_meta


def select_feature_columns(df: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    """Select numeric and categorical features while excluding target & target-derived columns."""
    exclude = {
        "date",
        "target_sales",
        "weekly_sales",
        "sales",
        "is_holiday",
        "had_non_positive_sales",
    }
    candidate_cats = [
        c for c in ["store_type", "region", "season", "holiday_name_clean"]
        if c in df.columns
    ]
    feature_cols = [
        c for c in df.columns
        if c not in exclude and c not in candidate_cats and pd.api.types.is_numeric_dtype(df[c])
    ] + candidate_cats
    num_cols = [c for c in feature_cols if c not in candidate_cats]

    forbidden = {"target_sales", "weekly_sales", "sales", "had_non_positive_sales"}
    leaked = forbidden.intersection(feature_cols)
    assert not leaked, f"Target-derived leakage detected in features: {leaked}"
    return feature_cols, num_cols, candidate_cats


def fit_preprocessor(X_train: pd.DataFrame, num_cols: list[str], cat_cols: list[str]) -> tuple[pd.DataFrame, dict]:
    """Fit imputers and ordinal encoder strictly on the training split."""
    num_imputer = SimpleImputer(strategy="median")
    cat_imputer = SimpleImputer(strategy="constant", fill_value="MISSING")
    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)

    X_num = (
        pd.DataFrame(num_imputer.fit_transform(X_train[num_cols]), columns=num_cols, index=X_train.index)
        if num_cols else pd.DataFrame(index=X_train.index)
    )
    X_cat_raw = (
        pd.DataFrame(cat_imputer.fit_transform(X_train[cat_cols].astype(str)), columns=cat_cols, index=X_train.index)
        if cat_cols else pd.DataFrame(index=X_train.index)
    )
    X_cat = (
        pd.DataFrame(encoder.fit_transform(X_cat_raw), columns=cat_cols, index=X_train.index)
        if cat_cols else pd.DataFrame(index=X_train.index)
    )

    bundle = {
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "num_imputer": num_imputer,
        "cat_imputer": cat_imputer,
        "encoder": encoder,
    }
    return pd.concat([X_num, X_cat], axis=1), bundle


def transform_features(X_df: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    """Apply fitted training preprocessors to validation, test, or inference data."""
    num_cols, cat_cols = bundle["num_cols"], bundle["cat_cols"]
    X_num = (
        pd.DataFrame(bundle["num_imputer"].transform(X_df[num_cols]), columns=num_cols, index=X_df.index)
        if num_cols else pd.DataFrame(index=X_df.index)
    )
    X_cat_raw = (
        pd.DataFrame(bundle["cat_imputer"].transform(X_df[cat_cols].astype(str)), columns=cat_cols, index=X_df.index)
        if cat_cols else pd.DataFrame(index=X_df.index)
    )
    X_cat = (
        pd.DataFrame(bundle["encoder"].transform(X_cat_raw), columns=cat_cols, index=X_df.index)
        if cat_cols else pd.DataFrame(index=X_df.index)
    )
    return pd.concat([X_num, X_cat], axis=1)


def train_and_evaluate(
    data_root: Path,
    project_root: Path,
    report_dir: Path,
) -> dict:
    """Train baselines and LightGBM L1 model without target-derived leakage."""
    _, train_df, val_df, test_df, split_meta = load_clean_and_split(data_root)
    feature_cols, num_cols, cat_cols = select_feature_columns(train_df)

    X_train, prep = fit_preprocessor(train_df[feature_cols], num_cols, cat_cols)
    y_train = train_df["target_sales"].values

    X_val = transform_features(val_df[feature_cols], prep)
    y_val = val_df["target_sales"].values

    X_test = transform_features(test_df[feature_cols], prep)
    y_test = test_df["target_sales"].values

    lag1_test_pred = (
        test_df["sales_lag_1"]
        .fillna(test_df["sales_roll4_mean"])
        .fillna(float(np.median(y_train)))
        .clip(lower=0.0)
        .values
    )

    ridge = Ridge(alpha=10.0, random_state=SEED)
    ridge.fit(X_train, y_train)
    ridge_test_pred = np.clip(ridge.predict(X_test), 0.0, None)

    model = lgb.LGBMRegressor(
        objective="regression_l1",
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=63,
        colsample_bytree=0.8,
        subsample=0.8,
        subsample_freq=1,
        random_state=SEED,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(30, verbose=False)],
    )

    val_pred = np.clip(model.predict(X_val), 0.0, None)
    test_pred = np.clip(model.predict(X_test), 0.0, None)

    val_residuals = y_val - val_pred
    q10_offset = float(np.percentile(val_residuals, 10))
    q90_offset = float(np.percentile(val_residuals, 90))

    metrics = {
        "model_version": MODEL_VERSION,
        "trained_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "forecasting_mode": FORECASTING_MODE,
        "forecasting_assumption": FORECASTING_ASSUMPTION,
        "splits": split_meta,
        "feature_count": len(feature_cols),
        "features": feature_cols,
        "baseline_lag1": {
            "test_mae": round(float(mean_absolute_error(y_test, lag1_test_pred)), 4),
            "test_wape": round(wape(y_test, lag1_test_pred), 6),
        },
        "baseline_ridge": {
            "test_mae": round(float(mean_absolute_error(y_test, ridge_test_pred)), 4),
            "test_wape": round(wape(y_test, ridge_test_pred), 6),
        },
        "lgbm_model": {
            "val_mae": round(float(mean_absolute_error(y_val, val_pred)), 4),
            "val_wape": round(wape(y_val, val_pred), 6),
            "test_mae": round(float(mean_absolute_error(y_test, test_pred)), 4),
            "test_wape": round(wape(y_test, test_pred), 6),
            "best_iteration": int(getattr(model, "best_iteration_", model.n_estimators)),
        },
        "prediction_interval_offsets": {
            "q10": round(q10_offset, 4),
            "q90": round(q90_offset, 4),
        },
    }

    artifacts_dir = project_root / "artifacts"
    outputs_dir = project_root / "outputs"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, artifacts_dir / "demand_lgbm.joblib")
    joblib.dump(prep, artifacts_dir / "preprocessor.joblib")

    model_metadata = {
        "model_version": MODEL_VERSION,
        "trained_at_utc": metrics["trained_at_utc"],
        "objective": "regression_l1",
        "best_iteration": metrics["lgbm_model"]["best_iteration"],
        "forecasting_mode": FORECASTING_MODE,
        "forecasting_assumption": FORECASTING_ASSUMPTION,
        "feature_count": len(feature_cols),
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "prediction_interval_offsets": metrics["prediction_interval_offsets"],
    }
    (artifacts_dir / "model_metadata.json").write_text(json.dumps(model_metadata, indent=2))
    (artifacts_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (report_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    ref_sample = test_df[feature_cols].sample(min(20000, len(test_df)), random_state=SEED)
    ref_sample.to_parquet(artifacts_dir / "reference_features.parquet", index=False)

    keep_id_cols = [c for c in ["store_id", "department", "date"] if c in test_df.columns]
    test_df[keep_id_cols + feature_cols].head(10000).to_csv(
        outputs_dir / "sample_batch_input.csv", index=False
    )
    return metrics


if __name__ == "__main__":
    import kagglehub
    root = Path(kagglehub.dataset_download("noopurbhatt/retail-store-sales-forecasting-dataset"))
    proj = Path.cwd() / "mini-production-ml-system"
    rep = Path.cwd() / "report_artifacts"
    rep.mkdir(parents=True, exist_ok=True)
    res = train_and_evaluate(root, proj, rep)
    print(json.dumps({k: v for k, v in res.items() if k != "features"}, indent=2))
