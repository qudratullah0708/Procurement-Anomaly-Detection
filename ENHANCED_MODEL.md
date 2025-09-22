# Enhanced Procurement Anomaly Detection Model

## Overview

This enhanced model significantly improves procurement anomaly detection by implementing an ensemble approach that combines multiple algorithms and domain-specific features to better identify suspicious contracts.

## Key Improvements

### 1. Ensemble of Multiple Models

The enhanced model combines four different anomaly detection algorithms:

- **Isolation Forest**: Effective at detecting global anomalies
- **Local Outlier Factor**: Better at detecting local anomalies based on density
- **One-Class SVM**: Good at finding anomalies in high-dimensional spaces
- **DBSCAN**: Identifies clusters and marks outliers

By combining these models with weighted voting, we achieve better coverage of different types of procurement fraud patterns.

### 2. Domain-Specific Features

The model now includes specialized features for procurement fraud detection:

- **Price deviation features**:
  - Extreme price deviation flag (>50% from estimate)
  - Suspiciously close estimate flag (<1% from estimate)
  
- **Competition features**:
  - Single bidder flag
  - Bidder count risk score (inverse relationship)
  
- **Procedure risk features**:
  - High-risk procedure flag
  - Procedure type risk scoring
  
- **Buyer-Bidder relationship features**:
  - Buyer-bidder pair frequency
  - Frequent relationship flag

### 3. Composite Risk Indicators

The model calculates a weighted composite risk score based on multiple risk factors:

- Single bidder (25%)
- High-risk procedure (20%)
- Extreme price deviation (25%)
- Corruption risk index (20%)
- Frequent relationship (10%)

### 4. Improved Risk Scoring

- More nuanced risk scoring that considers multiple factors
- Better distribution of risk levels
- Model agreement metrics to show consensus among different algorithms

## Using the Enhanced Model

### Training the Model

```bash
python enhanced_model.py
```

This will:
1. Load the procurement dataset
2. Create enhanced features
3. Train the ensemble of models
4. Save the models and results to the output directory

### Using the API

The enhanced API runs on port 8001 (separate from the original API):

```bash
python enhanced_api.py
```

### API Endpoints

- `/detect_enhanced`: Detect anomalies in procurement data
- `/upload_enhanced`: Upload a CSV file for batch processing
- `/health_enhanced`: Check if the enhanced model is loaded

### Risk Factors

The enhanced API now includes detailed risk factors in the response. These indicate specific issues detected in each procurement record:

- **Single bidder**: Only one company submitted a bid
- **Negotiated procedure**: High-risk procurement procedure used
- **Price deviation**: Significant difference between estimated and final price
- **Suspicious estimate match**: Final price suspiciously close to estimate
- **Low competition**: Limited number of bidders
- **Frequent buyer-bidder pair**: Same buyer and bidder appear frequently together
- **Over budget**: Final price exceeds estimated price by more than 10%
- **Under budget**: Final price is less than 90% of estimated price
- **Corruption indicators**: Various corruption risk indicators from the dataset
- **Model-based factors**: Anomalies detected by the ensemble or multiple models

Example response:
```json
{
  "tender_id": "TND-123",
  "anomaly": true,
  "risk_score": 85.7,
  "risk_level": "Very High",
  "risk_factors": [
    "single_bidder",
    "negotiated_procedure",
    "price_deviation",
    "model_ensemble_anomaly"
  ]
}
```

### Testing the Model

```bash
python test_enhanced_model.py
```

This will compare the original and enhanced models on various test cases.

## Performance Improvements

The enhanced model provides several advantages:

1. **Better discrimination**: More effectively separates normal from suspicious contracts
2. **Reduced false positives**: Multiple models must agree for high risk scores
3. **More explainable results**: Risk factors are broken down by category
4. **Wider risk score range**: Better differentiation between cases
5. **Domain-specific insights**: Tailored to procurement fraud patterns

## Model Artifacts

The enhanced model creates the following artifacts in the output directory:

- `enhanced_isolation_forest.pkl`: Isolation Forest model
- `enhanced_lof.pkl`: Local Outlier Factor model
- `enhanced_ocsvm.pkl`: One-Class SVM model
- `enhanced_scaler.pkl`: Feature scaler
- `enhanced_features.pkl`: List of features used by the model
- `ensemble_weights.json`: Weights for each model in the ensemble
- `enhanced_anomaly_results.csv`: Full results with all scores
- `enhanced_api_data.csv`: Simplified results for API use
