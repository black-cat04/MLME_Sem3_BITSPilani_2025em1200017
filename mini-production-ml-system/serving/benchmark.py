import json
import os
import platform
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from serving.predict_batch import predict_dataframe


def get_hardware_specs() -> dict:
    """Collect host OS, CPU, and memory specifications."""
    cpu_count = os.cpu_count() or 1
    mem_gb = None
    try:
        mem_bytes = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        mem_gb = round(mem_bytes / (1024 ** 3), 2)
    except (AttributeError, ValueError, OSError):
        mem_gb = None

    return {
        "platform": platform.platform(),
        "processor": platform.processor() or "unknown",
        "cpu_count": cpu_count,
        "physical_ram_gb": mem_gb,
        "python_version": platform.python_version(),
    }


def run_benchmark(
    input_csv: Path,
    artifacts_dir: Path,
    report_dir: Path,
    runs: int = 35,
) -> dict:
    """
    Run >= 30 repeated measurements separating artifact/model loading time
    from pure inference execution time, reporting batch size, hardware specs,
    throughput, and latency independently.
    """
    if runs < 30:
        raise ValueError(f"Benchmark requires at least 30 runs for reliable percentiles; got {runs}.")

    df = pd.read_csv(input_csv)
    batch_size = int(len(df))

    t_load_0 = time.perf_counter()
    model = joblib.load(artifacts_dir / "demand_lgbm.joblib")
    prep = joblib.load(artifacts_dir / "preprocessor.joblib")
    meta_path = artifacts_dir / "model_metadata.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else json.loads((artifacts_dir / "metrics.json").read_text())
    artifact_load_sec = time.perf_counter() - t_load_0

    _ = predict_dataframe(
        df.head(min(500, batch_size)),
        artifacts_dir=artifacts_dir,
        model_artifact=model,
        prep_bundle=prep,
        metadata=meta,
    )

    inference_latencies_sec = []
    throughputs_rps = []

    for _ in range(runs):
        t0 = time.perf_counter()
        _ = predict_dataframe(
            df,
            artifacts_dir=artifacts_dir,
            model_artifact=model,
            prep_bundle=prep,
            metadata=meta,
        )
        dt = max(time.perf_counter() - t0, 1e-9)
        inference_latencies_sec.append(dt)
        throughputs_rps.append(batch_size / dt)

    lat_arr = np.asarray(inference_latencies_sec, dtype=float)
    thr_arr = np.asarray(throughputs_rps, dtype=float)

    summary = {
        "batch_size": batch_size,
        "runs": int(runs),
        "hardware": get_hardware_specs(),
        "artifact_loading": {
            "load_time_sec": round(float(artifact_load_sec), 5),
            "load_time_ms": round(float(artifact_load_sec * 1000.0), 2),
        },
        "inference_latency_sec": {
            "mean": round(float(np.mean(lat_arr)), 5),
            "std": round(float(np.std(lat_arr, ddof=1)), 5),
            "p50": round(float(np.percentile(lat_arr, 50)), 5),
            "p95": round(float(np.percentile(lat_arr, 95)), 5),
            "p99": round(float(np.percentile(lat_arr, 99)), 5),
        },
        "throughput_records_per_sec": {
            "mean": round(float(np.mean(thr_arr)), 2),
            "std": round(float(np.std(thr_arr, ddof=1)), 2),
            "p50": round(float(np.percentile(thr_arr, 50)), 2),
            "p95": round(float(np.percentile(thr_arr, 95)), 2),
            "p99": round(float(np.percentile(thr_arr, 99)), 2),
        },
    }

    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "benchmark_summary.json").write_text(json.dumps(summary, indent=2))
    return summary
