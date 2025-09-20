# Procurement Anomaly Detection

This project implements an anomaly detection system for procurement data, designed to identify suspicious tenders and contracts and assign risk scores.

## Dataset

The project uses the AT_DIB_2023.csv dataset, which contains procurement data with various features related to tenders, buyers, bidders, and corruption risk indicators.

## Features

- **Data Analysis**: Exploratory data analysis of procurement dataset
- **Anomaly Detection**: Isolation Forest algorithm to detect anomalies in procurement data
- **Risk Scoring**: Calculation of risk scores for each procurement record
- **API Service**: FastAPI service to expose the anomaly detection model
- **Inference Script**: Command-line tool for batch processing of procurement data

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

3. Run the comprehensive analysis:
   ```
   python comprehensive_analysis.py
   ```


### API Service

Start the API service:

```
python api.py
```

The API will be available at http://localhost:8000

API endpoints:
- `POST /detect`: Detect anomalies in JSON data
- `POST /upload`: Upload a CSV file for anomaly detection
- `GET /health`: Health check endpoint

API documentation is available at http://localhost:8000/docs

## Model Details

- **Algorithm**: Isolation Forest
- **Features**: Financial indicators, corruption indicators, and procurement metadata
- **Output**: Anomaly flag, anomaly score, and risk score

## Project Structure

- `comprehensive_analysis.py`: Complete data preprocessing, EDA, feature engineering, and model training
- `analyze_dataset.py`: Basic data analysis and model training (legacy)
- `inference.py`: Command-line inference tool
- `api.py`: FastAPI service
- `requirements.txt`: Python dependencies
- `output/`: Directory for model artifacts
  - `isolation_forest_model.pkl`: Trained model
  - `scaler.pkl`: Feature scaler
  - `features.pkl`: List of features used by the model
  - `model_features.txt`: List of features used by the model
  - `anomaly_visualization.png`: PCA visualization of anomalies
  - `numeric_distributions.png`: Distribution plots of key features
  - `correlation_matrix.png`: Correlation heatmap
  - `processed_data_with_anomalies.csv`: Preprocessed dataset with anomaly labels
  - `feature_importance.csv`: Feature importance rankings
  - `preprocessing_summary.json`: Summary of preprocessing steps
# Procurement-Anomaly-Detection
