import datetime
import json
import logging
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("drift_monitor")

PSI_WARNING_THRESHOLD = 0.10
PSI_RETRAIN_THRESHOLD = 0.20
MISSING_RATE_WARNING_DELTA = 0.05
MISSING_RATE_RETRAIN_DELTA = 0.15
CAT_PSI_WARNING_THRESHOLD = 0.10
CAT_PSI_RETRAIN_THRESHOLD = 0.20


def _classify_severity(psi_val: float, warn_th: float = PSI_WARNING_THRESHOLD, retrain_th: float = PSI_RETRAIN_THRESHOLD) -> str:
    if np.isnan(psi_val):
        return "UNKNOWN"
    if psi_val > retrain_th:
        return "RETRAIN_RECOMMENDED"
    if psi_val > warn_th:
        return "WARNING"
    return "OK"


def compute_psi_with_bounds(expected: np.ndarray, actual: np.ndarray, buckets: int = 10) -> float:
    """
    Compute Population Stability Index (PSI) across quantile bins PLUS explicit
    (-inf, min_ref] underflow and (max_ref, +inf) overflow bins so out-of-range
    values are never silently dropped.
    """
    exp = np.asarray(expected, dtype=float)
    act = np.asarray(actual, dtype=float)
    exp = exp[np.isfinite(exp)]
    act = act[np.isfinite(act)]
    if len(exp) == 0 or len(act) == 0:
        return float("nan")

    q_edges = np.unique(np.percentile(exp, np.linspace(0, 100, buckets + 1)))
    if len(q_edges) < 2:
        q_edges = np.array([float(np.min(exp)), float(np.max(exp)) + 1e-6])

    edges = np.concatenate(([-np.inf], q_edges, [np.inf]))
    exp_counts, _ = np.histogram(exp, bins=edges)
    act_counts, _ = np.histogram(act, bins=edges)

    eps = 1e-6
    exp_pct = np.clip(exp_counts / max(len(exp), 1), eps, None)
    act_pct = np.clip(act_counts / max(len(act), 1), eps, None)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def compute_categorical_psi(expected: pd.Series, actual: pd.Series) -> float:
    """Compute PSI over discrete category distributions including UNSEEN categories."""
    exp_s = expected.fillna("MISSING").astype(str)
    act_s = actual.fillna("MISSING").astype(str)
    if len(exp_s) == 0 or len(act_s) == 0:
        return float("nan")

    exp_probs = exp_s.value_counts(normalize=True)
    act_probs = act_s.value_counts(normalize=True)
    categories = sorted(set(exp_probs.index).union(set(act_probs.index)))

    eps = 1e-6
    psi_total = 0.0
    for cat in categories:
        p_exp = max(float(exp_probs.get(cat, 0.0)), eps)
        p_act = max(float(act_probs.get(cat, 0.0)), eps)
        psi_total += (p_act - p_exp) * np.log(p_act / p_exp)
    return float(psi_total)


def evaluate_drift(
    ref_df: pd.DataFrame,
    cur_df: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str] | None = None,
    all_monitor_cols: list[str] | None = None,
) -> dict:
    """Evaluate numeric PSI/KS, missing-rate deltas, and categorical PSI with alert logging."""
    cat_cols = cat_cols or []
    monitor_cols = all_monitor_cols or list(dict.fromkeys(num_cols + cat_cols))

    numeric_report = {}
    for col in num_cols:
        if col not in ref_df.columns or col not in cur_df.columns:
            continue
        exp_v = pd.to_numeric(ref_df[col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().values
        cur_v = pd.to_numeric(cur_df[col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().values
        if len(exp_v) > 0 and len(cur_v) > 0:
            psi_val = compute_psi_with_bounds(exp_v, cur_v)
            ks_stat, ks_pval = ks_2samp(exp_v, cur_v)
            severity = _classify_severity(psi_val)
            numeric_report[col] = {
                "psi": round(psi_val, 4),
                "ks_stat": round(float(ks_stat), 4),
                "ks_pval": round(float(ks_pval), 6),
                "severity": severity,
                "warning": severity in {"WARNING", "RETRAIN_RECOMMENDED"},
                "retrain_recommended": severity == "RETRAIN_RECOMMENDED",
            }
            if severity == "RETRAIN_RECOMMENDED":
                logger.error("RETRAIN ALERT [numeric:%s] | PSI=%.4f (>%.2f) | KS=%.4f", col, psi_val, PSI_RETRAIN_THRESHOLD, ks_stat)
            elif severity == "WARNING":
                logger.warning("DRIFT WARNING [numeric:%s] | PSI=%.4f (>%.2f) | KS=%.4f", col, psi_val, PSI_WARNING_THRESHOLD, ks_stat)

    categorical_report = {}
    for col in cat_cols:
        if col not in ref_df.columns or col not in cur_df.columns:
            continue
        c_psi = compute_categorical_psi(ref_df[col], cur_df[col])
        severity = _classify_severity(c_psi, CAT_PSI_WARNING_THRESHOLD, CAT_PSI_RETRAIN_THRESHOLD)
        categorical_report[col] = {
            "psi": round(c_psi, 4),
            "severity": severity,
            "warning": severity in {"WARNING", "RETRAIN_RECOMMENDED"},
            "retrain_recommended": severity == "RETRAIN_RECOMMENDED",
        }
        if severity == "RETRAIN_RECOMMENDED":
            logger.error("RETRAIN ALERT [cat:%s] | PSI=%.4f (>%.2f)", col, c_psi, CAT_PSI_RETRAIN_THRESHOLD)
        elif severity == "WARNING":
            logger.warning("DRIFT WARNING [cat:%s] | PSI=%.4f (>%.2f)", col, c_psi, CAT_PSI_WARNING_THRESHOLD)

    missing_rate_report = {}
    for col in monitor_cols:
        if col not in ref_df.columns or col not in cur_df.columns:
            continue
        ref_miss = float(ref_df[col].isna().mean())
        cur_miss = float(cur_df[col].isna().mean())
        delta = cur_miss - ref_miss
        if delta > MISSING_RATE_RETRAIN_DELTA:
            m_sev = "RETRAIN_RECOMMENDED"
            logger.error("RETRAIN ALERT [missing:%s] | ref=%.3f cur=%.3f delta=+%.3f", col, ref_miss, cur_miss, delta)
        elif delta > MISSING_RATE_WARNING_DELTA:
            m_sev = "WARNING"
            logger.warning("MISSING WARNING [missing:%s] | ref=%.3f cur=%.3f delta=+%.3f", col, ref_miss, cur_miss, delta)
        else:
            m_sev = "OK"
        missing_rate_report[col] = {
            "ref_missing_rate": round(ref_miss, 4),
            "cur_missing_rate": round(cur_miss, 4),
            "delta": round(delta, 4),
            "severity": m_sev,
        }

    overall_retrain = (
        any(v.get("retrain_recommended") for v in numeric_report.values())
        or any(v.get("retrain_recommended") for v in categorical_report.values())
        or any(v.get("severity") == "RETRAIN_RECOMMENDED" for v in missing_rate_report.values())
    )
    overall_warning = overall_retrain or (
        any(v.get("warning") for v in numeric_report.values())
        or any(v.get("warning") for v in categorical_report.values())
        or any(v.get("severity") == "WARNING" for v in missing_rate_report.values())
    )

    return {
        "overall_status": "RETRAIN_RECOMMENDED" if overall_retrain else ("WARNING" if overall_warning else "OK"),
        "numeric_drift": numeric_report,
        "categorical_drift": categorical_report,
        "missing_rate_drift": missing_rate_report,
    }


def save_drift_report(ref_path: Path, cur_path: Path, report_dir: Path) -> dict:
    """Evaluate normal batch vs. simulated numeric, missing-rate, and categorical drift."""
    ref = pd.read_parquet(ref_path)
    cur = pd.read_csv(cur_path)

    drifted = cur.copy()
    if "sales_roll4_mean" in drifted.columns:
        drifted["sales_roll4_mean"] = pd.to_numeric(drifted["sales_roll4_mean"], errors="coerce") * 1.45
    if "fuel_price" in drifted.columns:
        drifted.loc[drifted.index[: len(drifted) // 3], "fuel_price"] = np.nan
    if "store_type" in drifted.columns:
        drifted.loc[drifted.index[: len(drifted) // 4], "store_type"] = "NEW_FORMAT_X"

    num_cols = [c for c in ["sales_lag_1", "sales_lag_2", "sales_roll4_mean", "fuel_price", "cpi"] if c in ref.columns]
    cat_cols = [c for c in ["store_type", "region", "season"] if c in ref.columns]
    all_cols = list(dict.fromkeys(num_cols + cat_cols))

    report = {
        "evaluated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "policy": {
            "psi_warning": PSI_WARNING_THRESHOLD,
            "psi_retrain": PSI_RETRAIN_THRESHOLD,
            "missing_rate_delta_warning": MISSING_RATE_WARNING_DELTA,
            "missing_rate_delta_retrain": MISSING_RATE_RETRAIN_DELTA,
            "action_warning": "Log warning & inspect upstream data pipeline",
            "action_retrain": "Trigger scheduled model retraining & validation gate",
        },
        "current_batch": evaluate_drift(ref, cur, num_cols=num_cols, cat_cols=cat_cols, all_monitor_cols=all_cols),
        "simulated_multi_drift_batch": evaluate_drift(ref, drifted, num_cols=num_cols, cat_cols=cat_cols, all_monitor_cols=all_cols),
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "drift_report.json").write_text(json.dumps(report, indent=2))
    return report
