# Retail Store Weekly Demand Forecasting System

End-to-end batch machine learning system for store-department weekly retail demand forecasting (**Option C**), built with leak-free chronological partitioning, rolling one-step-ahead lag/rolling features, serialized artifacts (`demand_lgbm.joblib`, `preprocessor.joblib`, `model_metadata.json`, `metrics.json`, `reference_features.parquet`), a standalone batch scoring CLI (`serving/predict_batch.py`), separated load-vs.-inference benchmarking (`serving/benchmark.py`), bounded drift monitoring (`monitoring/drift_monitor.py`), and automated `pytest` edge-case coverage (`tests/test_inference_robustness.py`).

**Author:** Yashvee Ranjan (`2025em1200017`)  
**Course:** Machine Learning Model Engineering

---

## Repository Layout

```text
mini-production-ml-system/
├── README.md
├── requirements.txt
├── src/
│   └── pipeline.py                      # Safe merges, rolling .shift(1) features, split, training & export
├── serving/
│   ├── predict_batch.py                 # Standalone batch CLI, validation, clipping & heuristic fallback
│   └── benchmark.py                     # >=30-run benchmark separating load time from inference time
├── monitoring/
│   └── drift_monitor.py                 # PSI (-inf/+inf bins), KS test, categorical & missing-rate drift
├── tests/
│   └── test_inference_robustness.py     # Automated pytest edge-case & output invariant tests
├── artifacts/                           # Serialized model, preprocessor, metadata, metrics & reference data
└── outputs/                             # Sample batch input & generated prediction CSVs