# 📊 Churn Prediction AI

### Production-Grade Machine Learning System for Customer Churn Prediction

---

# 1. Project Overview

## Problem Statement

Subscription-based businesses depend heavily on **customer retention**. When a user cancels their subscription and does not renew, this is known as **customer churn**.

Churn directly impacts:

* recurring revenue
* customer lifetime value
* marketing costs

This project builds a **machine learning system capable of predicting whether a customer will churn 30 days before their subscription expiration date**.

Early churn prediction enables companies to take **proactive retention actions**, such as:

* personalized offers
* discounts
* reminder notifications
* loyalty incentives

The goal is to **identify high-risk users early and reduce churn through targeted interventions.**

---

## Real-World Scenario

Consider a streaming service such as Netflix or Spotify.

Without churn prediction:

* users cancel without warning
* marketing teams react too late
* revenue decreases unexpectedly

With churn prediction:

* high-risk users are identified in advance
* retention campaigns target these users
* many customers renew subscriptions

This project builds the **machine learning infrastructure required to power such predictions.**

---

## Project Scope

This project demonstrates a **complete production-style ML system**, including:

* Data Engineering
* Feature Engineering
* Model Training
* Experiment Tracking
* Model Evaluation
* API-based Model Serving
* Containerized Deployment

---

# 2. End-to-End System Architecture

```
                         ┌────────────────────────┐
                         │        Raw Data        │
                         │ (CSV Datasets)         │
                         │                        │
                         │ train_v2.csv           │
                         │ members_v3.csv         │
                         │ transactions_v2.csv    │
                         │ user_logs_v2.csv       │
                         └─────────────┬──────────┘
                                       │
                                       ▼
                         ┌────────────────────────┐
                         │   Data Processing      │
                         │                        │
                         │ • Schema Validation    │
                         │ • Data Cleaning        │
                         │ • Parquet Conversion   │
                         └─────────────┬──────────┘
                                       │
                                       ▼
                         ┌────────────────────────┐
                         │ Feature Engineering    │
                         │                        │
                         │ Behavioral + Payment   │
                         │ + Recency Features     │
                         └─────────────┬──────────┘
                                       │
                                       ▼
                         ┌────────────────────────┐
                         │ Time-Based Data Split  │
                         │ Train / Val / Test     │
                         └─────────────┬──────────┘
                                       │
                                       ▼
                         ┌────────────────────────┐
                         │ Model Training         │
                         │ Logistic Regression    │
                         │ LightGBM               │
                         └─────────────┬──────────┘
                                       │
                                       ▼
                         ┌────────────────────────┐
                         │ Experiment Tracking    │
                         │ MLflow                 │
                         └─────────────┬──────────┘
                                       │
                                       ▼
                         ┌────────────────────────┐
                         │ Model Packaging        │
                         │ Serialized Model (.pkl)│
                         └─────────────┬──────────┘
                                       │
                                       ▼
                         ┌────────────────────────┐
                         │ FastAPI Prediction API │
                         │ /predict               │
                         │ /health                │
                         └────────────────────────┘
```

This architecture represents the **complete lifecycle of a production ML system**.

---

# 3. Dataset Description

The project uses the **KKBox Churn Prediction dataset**, which contains subscription activity from a music streaming platform.

## Core Datasets

| Dataset             | Description                  |
| ------------------- | ---------------------------- |
| train_v2.csv        | Churn labels for users       |
| members_v3.csv      | User demographic data        |
| transactions_v2.csv | Subscription payment history |
| user_logs_v2.csv    | Listening activity logs      |

---

## Target Variable

```
is_churn
```

| Value | Meaning                   |
| ----- | ------------------------- |
| 0     | User renewed subscription |
| 1     | User churned              |

The model predicts churn **30 days before subscription expiration**.

---

# 4. Feature Engineering

Raw event data is transformed into **aggregated behavioral features** describing user engagement.

## Feature Engineering Pipeline

```
             Raw User Activity Data
                     │
                     ▼
        ┌─────────────────────────┐
        │  Demographic Features   │
        │ city                    │
        │ gender                  │
        │ age_bucket              │
        └─────────────┬───────────┘
                      │
                      ▼
        ┌─────────────────────────┐
        │ Transaction Features    │
        │ total_renewals          │
        │ total_cancellations     │
        │ avg_payment_plan_days   │
        └─────────────┬───────────┘
                      │
                      ▼
        ┌─────────────────────────┐
        │ Behavioral Features     │
        │ total_songs_played      │
        │ active_days             │
        │ avg_listening_secs      │
        └─────────────┬───────────┘
                      │
                      ▼
        ┌─────────────────────────┐
        │ Recency Features        │
        │ days_since_last_login   │
        │ days_since_last_payment │
        └─────────────┬───────────┘
                      │
                      ▼
               Final Feature Matrix
```

Example engineered features:

| Feature                    | Description                     |
| -------------------------- | ------------------------------- |
| registration_duration_days | Time since registration         |
| total_transactions         | Total subscription transactions |
| total_renewals             | Successful renewals             |
| total_cancellations        | Number of cancellations         |
| active_days                | Number of listening days        |
| total_songs_played         | Total songs played              |
| avg_listening_secs         | Average listening time          |
| days_since_last_login      | Recency activity metric         |

These features capture **behavioral patterns associated with churn.**

---

# 5. Data Leakage Prevention

Preventing **data leakage** is critical for realistic model performance.

For each user:

```
cutoff_date = expiration_date − 30 days
```

Only events **before the cutoff date** are used for feature creation.

This simulates real-world prediction conditions.

---

# 6. Dataset Splitting Strategy

Instead of random splitting, the project uses **time-based splitting**.

```
Train Set
Historical user subscriptions

Validation Set
Recent subscription expirations

Test Set
Most recent expirations
```

This ensures the model learns from **past behavior and predicts future churn.**

---

# 7. Training vs Inference Pipeline

## Training Pipeline

```
Raw Data
   │
   ▼
Data Cleaning
   │
   ▼
Feature Engineering
   │
   ▼
Time-Based Split
   │
   ▼
Model Training
   │
   ▼
Evaluation
   │
   ▼
Model Artifact (.pkl)
   │
   ▼
MLflow Logging
```

---

## Inference Pipeline

```
Client Request
   │
   ▼
FastAPI Endpoint (/predict)
   │
   ▼
Request Validation (Pydantic)
   │
   ▼
Feature Alignment
   │
   ▼
LightGBM Model
   │
   ▼
Prediction Probability
   │
   ▼
JSON Response
```

---

# 8. Model Training

Two models are trained.

### Logistic Regression

Used as a baseline model.

Advantages:

* simple
* interpretable
* fast training

---

### LightGBM

Primary production model.

Advantages:

* excellent performance on tabular data
* supports categorical features
* efficient gradient boosting implementation

---

### Handling Class Imbalance

Churn datasets contain **more non-churners than churners**.

Strategies used:

Logistic Regression

```
class_weight = "balanced"
```

LightGBM

```
scale_pos_weight = negative_samples / positive_samples
```

---

# 9. Model Performance

## Validation Performance

| Metric        | Value      |
| ------------- | ---------- |
| ROC-AUC       | **0.7899** |
| Log Loss      | 0.1987     |
| Precision     | 0.2212     |
| Recall        | **0.6714** |
| F1 Score      | 0.3328     |
| Recall@Top10% | **0.6870** |

Interpretation:

The model captures **~67% of churners**, and when targeting the **top 10% highest-risk users**, it captures **~69% of churners**.

---

## Test Performance

| Metric        | Value      |
| ------------- | ---------- |
| ROC-AUC       | **0.8424** |
| Log Loss      | 0.6669     |
| Precision     | **0.9524** |
| Recall        | 0.2488     |
| F1 Score      | 0.3945     |
| Recall@Top10% | **0.3688** |

Interpretation:

* Very high precision → predictions are reliable
* Lower recall → model is conservative when predicting churn

This can be desirable in scenarios where **false positives are costly.**

---

## Baseline Model Comparison

| Model               | ROC-AUC   |
| ------------------- | --------- |
| Logistic Regression | 0.509     |
| LightGBM            | **0.842** |

LightGBM significantly outperforms the baseline model.

---

# 10. Model Serving

The trained model is deployed using **FastAPI**.

Available endpoints:

```
GET /health
POST /predict
```

Example request:

```json
{
  "msno": "user_123",
  "features": {
    "registration_duration_days": 300,
    "city": 1,
    "total_renewals": 5,
    "days_since_last_login": 5
  }
}
```

Example response:

```json
{
  "churn_probability": 0.72
}
```

---

# 11. Technology Stack

| Category             | Tools                  |
| -------------------- | ---------------------- |
| Programming Language | Python                 |
| Data Processing      | Pandas, NumPy          |
| Machine Learning     | Scikit-learn, LightGBM |
| Experiment Tracking  | MLflow                 |
| API Framework        | FastAPI                |
| Validation           | Pydantic               |
| Data Storage         | Parquet                |
| Containerization     | Docker                 |

---

# 12. Project Structure

```
Churn Prediction AI
│
├── configs
├── data
│   ├── raw
│   └── processed
│
├── models
│   └── artifacts
│
├── src
│   ├── data
│   ├── features
│   ├── models
│   ├── api
│   └── utils
│
├── scripts
├── tests
├── logs
└── README.md
```

---

# 13. Running the Project

Install dependencies

```
pip install -r requirements.txt
```

Run data pipeline

```
python scripts/run_data_pipeline.py
```

Build features

```
python scripts/run_feature_pipeline.py
```

Create splits

```
python scripts/run_time_split.py
```

Train models

```
python scripts/train_models.py
```

Start API server

```
python scripts/run_api.py
```

API runs at

```
http://localhost:8000
```

---

# 14. Limitations

Current limitations include:

* dataset represents historical behavior
* feature computation is offline
* model retraining is manual

---

# 15. Future Improvements

Potential improvements include:

* real-time feature pipelines
* model drift detection
* automated retraining pipelines
* feature store integration
* batch prediction API
* cloud deployment

---

# 16. Conclusion

This project demonstrates the **complete lifecycle of a production machine learning system**, including:

* data engineering
* feature engineering
* model training
* evaluation
* experiment tracking
* API-based deployment

Rather than focusing only on model accuracy, the project emphasizes **building a robust and reproducible ML pipeline suitable for real-world production environments.**

---
