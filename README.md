# FlowCast – Smart Traffic Flow Prediction System 🚦

**Predicting Traffic. Understanding Congestion. Enabling Smarter Mobility.**

## Overview

FlowCast is a smart traffic prediction system that uses Machine Learning and Deep Learning to forecast traffic conditions and support better traffic management.

The system analyzes historical traffic sensor data, weather conditions, calendar events, and road-related information to predict upcoming traffic conditions.

## Objectives

- Predict traffic volume for the next 30 minutes.
- Classify congestion into Free-flow, Moderate, Heavy, and Severe.
- Estimate travel time.
- Explore accident count prediction.
- Compare Classical Machine Learning and Deep Learning models.
- Visualize traffic insights through an interactive dashboard.

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- TensorFlow / Keras
- Matplotlib and Seaborn
- Plotly
- Streamlit
- Joblib

## Project Modules

| Module | Description |
|---|---|
| M1 – Data Ingestion & Validation | Dataset loading and validation |
| M2 – Data Cleaning & Wrangling | Missing values, duplicates, standardization and integration |
| M3 – Feature Engineering | Temporal, traffic, weather and historical features |
| M4 – EDA & Reporting | Exploratory analysis and visual reports |
| M5 – Classical ML | Traffic volume, congestion, travel time and accident prediction |
| M6 – Deep Learning | LSTM and GRU model development |
| M7 – Dashboard | Interactive Streamlit application |

## Machine Learning Results

### Traffic Volume Prediction

Best model: HistGradientBoosting Regressor

- MAE: 40.7370
- RMSE: 59.2158
- R² Score: 0.956866

### Congestion Classification

Best model: HistGradientBoosting Classifier

- Accuracy: 87.34%
- Weighted F1 Score: 0.8743

### Travel Time Prediction

Best model: HistGradientBoosting Regressor

- MAE: 0.4439
- RMSE: 1.0590
- R² Score: 0.8246

### Accident Count Prediction

The accident dataset is highly imbalanced. The current model has limited predictive performance and is experimental.

## Deep Learning Model Comparison

| Model | MAE | RMSE | R² Score |
|---|---:|---:|---:|
| HistGradientBoosting | 40.7370 | 59.2158 | 0.9569 |
| LSTM | 230.1266 | 285.4769 | -0.0027 |
| GRU | 44.6265 | 63.6823 | 0.9500 |

HistGradientBoosting achieved the strongest results in the current comparison.

## Project Structure

```text
FlowCast/
│
├── data/
│   └── raw/
│
├── src/
│   ├── data_validation.py
│   ├── data_cleaning.py
│   ├── missing_value_handling.py
│   ├── categorical_standardization.py
│   ├── data_integration.py
│   ├── feature_engineering.py
│   ├── eda_analysis.py
│   ├── ml_traffic_volume.py
│   ├── ml_congestion.py
│   ├── ml_travel_time.py
│   ├── ml_accident_risk.py
│   ├── dl_lstm.py
│   ├── dl_gru.py
│   └── dl_model_comparison.py
│
├── models/
│
├── outputs/
│   ├── flowcast_features.csv
│   └── ml/
│       └── X_train.csv
│
├── reports/
│
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Execution

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd FlowCast
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the dashboard

```bash
streamlit run app.py
```

The dashboard will open in your browser.

## Dashboard Features

- Road and date selection
- Traffic volume prediction
- Congestion classification
- Travel time estimation
- Experimental accident count prediction
- Interactive traffic visualizations
- Model performance comparison
- Dataset preview

## Key Findings

- The busiest traffic hour observed was 8 AM.
- Central Flyover E was identified as the busiest road.
- Weekday average traffic volume was higher than weekend average traffic volume.
- Traffic volume and average speed showed a strong negative correlation.

## Future Enhancements

- Improve accident prediction using better-balanced datasets.
- Explore advanced time-series forecasting techniques.
- Integrate real-time traffic sensor data.
- Improve dashboard functionality.
- Explore deployment and scalability.

## Disclaimer

FlowCast is an academic and experimental traffic prediction project. Its predictions are not a substitute for official traffic information or emergency and road-safety decisions.

## Project

**FlowCast – Smart Traffic Flow Prediction System**

Developed as an academic project using Machine Learning, Deep Learning, and Data Visualization.
