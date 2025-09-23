# Procurement Anomaly Detection

This project implements an advanced anomaly detection system for procurement data, designed to identify suspicious tenders and contracts and assign risk scores.

## Features

- **Ensemble Anomaly Detection**: Combines multiple algorithms (Isolation Forest, LOF, One-Class SVM) for better accuracy
- **Domain-Specific Risk Factors**: Identifies procurement-specific risk patterns like single bidders, price deviations, etc.
- **Comprehensive Risk Scoring**: Risk scores consider both ML model predictions and domain-specific heuristics
- **Detailed Risk Factors**: Each flagged record includes specific risk factors that contributed to the anomaly
- **API Service**: FastAPI service to expose the anomaly detection model
- **Batch Processing**: Support for CSV file uploads for bulk analysis

## Setup

1. Create a virtual environment:
   ```
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

3. Prepare data and train the model (now split into two steps):
   ```
   # 3a) Data preparation (feature engineering, scaler + features saved)
   python data_preparation.py

   # 3b) Model training (uses prepared artifacts)
   python model_training.py
   ```

## API Service

Start the API service:

```
python api.py
```

## API Service

Run Frontend

cd frontend

The API will be available at http://localhost:8000

### API Endpoints

- `POST /detect`: Detect anomalies in JSON data
- `POST /upload`: Upload a CSV file for anomaly detection
- `GET /health`: Health check endpoint

API documentation is available at http://localhost:8000/docs

## Model Details

### Ensemble Model

The system uses an ensemble of multiple anomaly detection algorithms:

- **Isolation Forest**: Effective at detecting global anomalies
- **Local Outlier Factor**: Better at detecting local anomalies based on density
- **One-Class SVM**: Good at finding anomalies in high-dimensional spaces

### Domain-Specific Risk Factors

The model identifies specific procurement risk factors:

- **Single bidder**: Only one company submitted a bid
- **Negotiated procedure**: High-risk procurement procedure used
- **Price deviation**: Significant difference between estimated and final price
- **Suspicious estimate match**: Final price suspiciously close to estimate
- **Low competition**: Limited number of bidders
- **Frequent buyer-bidder pair**: Same buyer and bidder appear frequently together
- **Over budget**: Final price exceeds estimated price by more than 10%
- **Under budget**: Final price is less than 90% of estimated price

### Risk Scoring

The risk score (0-100) combines:
- 50% from ML model ensemble scores
- 50% from domain-specific risk factors

A record is flagged as anomalous if either:
1. The ML ensemble detects it as an anomaly, OR
2. It has one or more domain-specific risk factors

## Example Usage

Test the system with example risk factors:

```
python example_risk_factors.py
```

## Project Structure

- `data_preparation.py`: Loads raw data, engineers features, saves scaler and feature list
- `model_training.py`: Trains models using prepared data and saves artifacts/results
- `model.py`: (legacy) monolithic script previously doing both steps
- `api.py`: FastAPI service for anomaly detection
- `example_risk_factors.py`: Example script to test the API with different scenarios
- `requirements.txt`: Python dependencies
- `output/`: Directory for model artifacts
  - `isolation_forest.pkl`: Isolation Forest model
  - `lof.pkl`: Local Outlier Factor model
  - `ocsvm.pkl`: One-Class SVM model
  - `model_scaler.pkl`: Feature scaler
  - `model_features.pkl`: List of features used by the model
  - `ensemble_weights.json`: Weights for each model in the ensemble
  - `anomaly_results.csv`: Full results with all scores
  - `api_data.csv`: Simplified results for API use