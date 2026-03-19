# GPU Cluster Workload Analytics & Resource Optimizer

Scalable analytics pipeline for GPU cluster trace data — anomaly detection, workload clustering, and early job failure prediction to support capacity planning.

## Dataset

[Alibaba GPU Trace v2020](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2020) — 1M+ GPU cluster job traces across 6,500+ GPUs on ~1,800 machines from Alibaba PAI production ML platform, spanning 2 months of AI/ML training and inference workloads.


## Project Structure

```
├── data/                        # Raw and processed data
├── notebooks/
│   ├── 01_eda.ipynb             # Exploratory data analysis
│   ├── 02_clustering.ipynb      # Workload clustering & outlier detection
│   └── 03_failure_prediction.ipynb  # Job failure classification
├── src/
│   ├── ingestion/
│   │   └── load_data.py         # PySpark data loading & schema validation
│   ├── features/
│   │   ├── engineer.py          # Feature engineering pipeline
│   │   └── transforms.py        # Scaling, encoding, derived features
│   ├── models/
│   │   ├── clustering.py        # K-Means clustering & Isolation Forest
│   │   ├── classifier.py        # XGBoost / Random Forest failure prediction
│   │   └── train.py             # MLflow experiment runner
│   └── evaluation/
│       ├── metrics.py           # Classification & clustering metrics
│       └── feature_importance.py # SHAP / feature importance analysis
├── configs/
│   └── config.yaml              # Hyperparameters and pipeline settings
├── outputs/
│   ├── plots/                   # Visualizations
│   └── models/                  # Saved model artifacts
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
# Run full pipeline
python -m src.models.train

# Or step through notebooks for interactive analysis
jupyter notebook notebooks/
```

## Tech Stack

Python, PySpark, Scikit-learn, XGBoost, MLflow, Pandas, NumPy, Matplotlib, Seaborn
