# LINEGO Group 1: Spatiotemporal Demand Prediction Pipeline

This codebase is for "Group 1: Spatiotemporal Prediction & Data Engineering".

The pipeline now uses real LINEGO `.parquet` data, converting trip-level order data into a grid-time-level demand dataset and using LightGBM to predict ride demand for the next time interval.

---

## Objective

This module aims to predict:

> Ride demand for each `start_grid_id` in the next 30 minutes.

That is:

```text
D_hat_{grid, t+1}
```

Where:

- `grid`: the grid area of the pickup location, i.e. `start_grid_id`
- `t`: the current 30-minute time slot
- `t+1`: the next 30-minute time slot

This prediction result is then provided to Group 2's Gymnasium simulator as the future demand signal in the DRL state.

---

## Current Configuration

The official version uses:

```text
TOP_N_GRIDS = 50
TIME_FREQ = "30min"
```

That is:

1. Keep only the top 50 `start_grid_id`s by order count
2. Use 30 minutes as one time slot
3. Predict the demand for each grid in the next 30 minutes

The reason for selecting Top 50 grids: in the raw data, most demand is concentrated in a few popular areas. Keeping the top 50 grids covers the vast majority of orders while reducing sparsity in the grid-time dataset.

The reason for choosing 30 minutes: at 15-minute granularity, demand for a single grid is sparse with frequent 0 or 1 orders. Using 30 minutes strikes a balance between real-time responsiveness and prediction stability.

---

## File Descriptions

| File | Purpose |
|---|---|
| `01_generate_synthetic_linego_data.py` | Generates synthetic data; currently used as backup testing only, not part of the official pipeline |
| `02_build_grid_demand_dataset.py` | Reads real parquet, aggregates trip-level data into grid-time-level demand dataset |
| `03_train_demand_model.py` | Trains a LightGBM model for next-30-minute demand prediction |
| `04_demand_predictor.py` | Prediction function for Group 2's simulator to call |
| `05_plot_results.py` | Generates prediction result plots, aggregate demand plots, and feature importance plots |
| `run_all.py` | Runs the full real-data pipeline in one go |
| `requirements.txt` | Required packages |

---

## Data Placement

Place real data in:

```text
linego_group1_demand_prediction/
└── data/
    ├── trip_driver_log_000000000019.parquet
    ├── trip_driver_log_000000000058.parquet
    └── ...
```

`02_build_grid_demand_dataset.py` will automatically read and merge all `.parquet` files in the `data/` directory.

---

## Install Packages

```bash
pip install -r requirements.txt
```

If parquet reading fails, make sure the following is installed:

```bash
pip install pyarrow
```

---

## Run the Full Pipeline

The official pipeline now uses real parquet, so running synthetic data is no longer needed.

```bash
python run_all.py
```

Or run manually in order:

```bash
python 02_build_grid_demand_dataset.py
python 03_train_demand_model.py
python 05_plot_results.py
```

---

## Output Files After Success

| Output File | Description |
|---|---|
| `grid_demand_dataset.csv` | Grid-time-level demand dataset for model training |
| `grid_code_mapping.csv` | Mapping between `start_grid_id` and `grid_code` |
| `linego_demand_lgbm.pkl` | Trained LightGBM model |
| `feature_cols.pkl` | Feature columns used by the model |
| `prediction_result.csv` | Test set prediction results |
| `feature_importance.csv` | LightGBM feature importance |
| `model_metrics.csv` | MAE / RMSE comparison between Naive baseline and LightGBM |
| `prediction_sample_plot.png` | Actual vs predicted demand for a single popular grid |
| `aggregate_prediction_plot.png` | Actual vs predicted aggregate demand across top grids |
| `feature_importance_plot.png` | Feature importance plot |

---

## Real Data Field Processing

Current real data fields include:

```text
trip_id
start_county
start_town
start_grid_id
end_county
end_town
end_grid_id
start_lat
start_lng
estimate_amount
did_hash
surge_multiplier
pre_tips
distance
is_next_trip
eta
vehicle_type
age
service_year
total_amount_7d
avg_amount_7d
total_notify_7d
total_reject_7d
total_accept_7d
accept_notify_7
datetime
```

Fields requiring special handling:

| Real Field | Processing |
|---|---|
| `did_hash` | Renamed to `driver_id` |
| `estimate_amount` | May be a string like `"120,131,140"`; parsed into an average value |
| `datetime` | Converted to pandas datetime |
| `start_grid_id` | Used directly as the spatial region ID; no H3 encoding |
| `accept_notify_7` | Used directly from real data |

---

## Demand Prediction Data Format

`grid_demand_dataset.csv` contains:

```text
start_grid_id
time_slot
demand
avg_estimate_amount
avg_surge_multiplier
avg_pre_tips
avg_distance
avg_eta
avg_total_amount_7d
avg_accept_notify_7
unique_driver_count
hour
day_of_week
hour_sin
hour_cos
day_sin
day_cos
is_peak_hour
is_weekend
lag_1
lag_2
lag_4
lag_8
lag_48
rolling_mean_4
rolling_mean_8
target
grid_code
```

Where:

| Field | Meaning |
|---|---|
| `start_grid_id` | Grid of the pickup location |
| `time_slot` | 30-minute time interval |
| `demand` | Number of ride requests in this grid during this 30-minute interval |
| `lag_1` | Demand from the previous 30 minutes |
| `lag_2` | Demand from 1 hour ago |
| `lag_4` | Demand from 2 hours ago |
| `lag_8` | Demand from 4 hours ago |
| `lag_48` | Demand from the same time slot yesterday |
| `rolling_mean_4` | Average demand over the past 2 hours |
| `rolling_mean_8` | Average demand over the past 4 hours |
| `target` | Demand for the next 30 minutes; the model's prediction target |
| `grid_code` | Numeric grid encoding used by the model |

---

## Model Training Approach

`03_train_demand_model.py` uses a time-based split, not a random split.

That is:

```text
First 80% of time data: train set
Last 20% of time data: test set
```

This avoids time-series data leakage.

The model compares two approaches:

| Model | Description |
|---|---|
| Naive baseline | Uses `lag_1` directly as the prediction for the next interval |
| LightGBM | Uses time features, lag features, rolling features, and supply-demand state features for prediction |

---

## Current Model Features

LightGBM uses:

```python
feature_cols = [
    "grid_code",
    "hour_sin",
    "hour_cos",
    "day_sin",
    "day_cos",
    "is_peak_hour",
    "is_weekend",
    "lag_1",
    "lag_2",
    "lag_4",
    "lag_8",
    "lag_48",
    "rolling_mean_4",
    "rolling_mean_8",
    "avg_surge_multiplier",
    "avg_pre_tips",
    "avg_distance",
    "avg_eta",
    "avg_total_amount_7d",
    "avg_accept_notify_7",
    "unique_driver_count",
]
```

---

## Output for Group 2

Group 2 can use:

```python
from demand_predictor import predict_next_demand

result_df = predict_next_demand(state_df)
```

The output will have an additional column:

```text
predicted_demand_t_plus_1
```

This column currently represents:

> The predicted demand for that grid in the next 30 minutes.

Note: for official use, it is recommended to rename:

```text
04_demand_predictor.py
```

to:

```text
demand_predictor.py
```

because Python filenames starting with a digit are inconvenient to import.

---

## Group 2's `state_df` Requirements

The `state_df` passed by Group 2's simulator must include all feature columns used during model training.

You can query them via:

```python
from demand_predictor import get_required_features

print(get_required_features())
```

For short-term integration, if Group 2 has not yet completed the simulator state, you can temporarily use:

```text
prediction_result.csv
```

or:

```text
grid_demand_dataset.csv
```

as simulator test data.

---

## Plot Descriptions

`05_plot_results.py` generates three plots:

| Plot | Description |
|---|---|
| `prediction_sample_plot.png` | Actual vs predicted demand for a single popular grid |
| `aggregate_prediction_plot.png` | Aggregate actual vs predicted demand across top 50 grids |
| `feature_importance_plot.png` | LightGBM feature importance |

For presentations, it is recommended to use:

```text
aggregate_prediction_plot.png
feature_importance_plot.png
model_metrics.csv
```

The reason is that demand for a single grid at 30-minute granularity may still be sparse, while the aggregate demand plot more clearly shows the overall prediction trend.

---

## Notes

1. Place real data in the `data/` directory.
2. `data/` and `.parquet` files should not be pushed to GitHub.
3. `start_grid_id` uses the grid ID provided by the real data directly; no H3 encoding is applied.
4. `did_hash` is renamed to `driver_id` during preprocessing.
5. `estimate_amount` is a string and is parsed into a numeric value.
6. Train/test split uses a time-based split, not a random split.
7. Features may only use current or past information; future information must not be used.
8. The current official configuration is Top 50 grids + 30-minute intervals.

---

## Recommended `.gitignore`

Real data and model outputs should not be uploaded to GitHub. Make sure `.gitignore` includes:

```gitignore
# real data
data/
*.parquet

# generated output
*.csv
*.pkl
*.png

# python cache
__pycache__/
*.pyc

# macOS
.DS_Store
```