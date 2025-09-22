from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import pandas as pd
import numpy as np
import joblib
import io
import os
import uvicorn

app = FastAPI(
    title="Procurement Anomaly Detection API",
    description="API for detecting anomalies in procurement data",
    version="1.0.0"
)

# Global variables to store model artifacts
model = None
scaler = None
features = None

# Global variables for score normalization
GLOBAL_MIN_SCORE = None
GLOBAL_MAX_SCORE = None

# Global variables for feature statistics
FEATURE_STATS = {}
TRAINING_DATA_SAMPLE = None

class ProcurementRecord(BaseModel):
    """Schema for a single procurement record"""
    tender_id: Optional[str] = None
    tender_title: Optional[str] = None
    tender_proceduretype: Optional[str] = None
    tender_finalprice: Optional[float] = None
    tender_estimatedprice: Optional[float] = None
    tender_recordedbidscount: Optional[int] = None
    buyer_name: Optional[str] = None
    bidder_name: Optional[str] = None
    # Add other fields as needed, all optional

class ProcurementData(BaseModel):
    """Schema for multiple procurement records"""
    records: List[Dict[str, Any]]

class AnomalyResult(BaseModel):
    """Schema for anomaly detection result"""
    tender_id: Optional[str] = None
    anomaly: bool
    anomaly_score: float
    raw_anomaly_score: Optional[float] = None
    risk_score: float
    risk_level: str
    bidder_factor: Optional[float] = None
    price_factor: Optional[float] = None
    procedure_factor: Optional[float] = None

@app.on_event("startup")
async def load_model():
    """Load the trained model and related artifacts on startup"""
    global model, scaler, features, GLOBAL_MIN_SCORE, GLOBAL_MAX_SCORE, FEATURE_STATS, TRAINING_DATA_SAMPLE
    
    model_path = 'output/isolation_forest_model.pkl'
    scaler_path = 'output/scaler.pkl'
    features_path = 'output/model_features.txt'
    processed_data_path = 'output/processed_data_with_anomalies.csv'
    
    if not os.path.exists(model_path) or not os.path.exists(scaler_path) or not os.path.exists(features_path):
        raise Exception("Model artifacts not found. Please run analyze_dataset.py first.")
    
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    
    with open(features_path, 'r') as f:
        features = [line.strip() for line in f.readlines()]
    
    # Load global min/max scores and feature statistics from training data if available
    if os.path.exists(processed_data_path):
        try:
            # Load a sample of the training data for feature statistics
            training_data = pd.read_csv(processed_data_path)
            
            # Store global score range
            GLOBAL_MIN_SCORE = float(training_data['anomaly_score'].min())
            GLOBAL_MAX_SCORE = float(training_data['anomaly_score'].max())
            print(f"Global score range loaded: [{GLOBAL_MIN_SCORE}, {GLOBAL_MAX_SCORE}]")
            
            # Calculate statistics for each feature for better defaults
            for feature in features:
                if feature in training_data.columns:
                    FEATURE_STATS[feature] = {
                        'mean': float(training_data[feature].mean()),
                        'median': float(training_data[feature].median()),
                        'min': float(training_data[feature].min()),
                        'max': float(training_data[feature].max()),
                        'std': float(training_data[feature].std())
                    }
            print(f"Feature statistics loaded for {len(FEATURE_STATS)} features")
            
            # Keep a small sample of training data for reference (first 100 rows)
            TRAINING_DATA_SAMPLE = training_data.head(100)
            
        except Exception as e:
            print(f"Warning: Could not load training data statistics: {str(e)}")
            # Default fallback values
            GLOBAL_MIN_SCORE = -0.2
            GLOBAL_MAX_SCORE = 0.2
    else:
        # Default fallback values
        GLOBAL_MIN_SCORE = -0.2
        GLOBAL_MAX_SCORE = 0.2
    
    print(f"Model loaded successfully. Using {len(features)} features.")

def engineer_features(data: pd.DataFrame) -> pd.DataFrame:
    """Engineer features to match the training data"""
    global FEATURE_STATS
    df = data.copy()
    
    # Create engineered features based on comprehensive_analysis.py
    # These match the features used in the model training
    
    # 1. Price ratio features
    if 'tender_finalprice' in df.columns and 'tender_estimatedprice' in df.columns:
        df['price_ratio'] = np.where(
            (df['tender_estimatedprice'] > 0) & (df['tender_finalprice'].notna()),
            df['tender_finalprice'] / df['tender_estimatedprice'],
            np.nan
        )
        
        df['price_difference'] = df['tender_finalprice'] - df['tender_estimatedprice']
        
        df['price_diff_percentage'] = np.where(
            df['tender_estimatedprice'] > 0,
            (df['price_difference'] / df['tender_estimatedprice']) * 100,
            np.nan
        )
    
    # 2. Competition indicators
    if 'tender_recordedbidscount' in df.columns:
        df['single_bidder'] = (df['tender_recordedbidscount'] == 1).astype(int)
        df['low_competition'] = (df['tender_recordedbidscount'] <= 2).astype(int)
        df['high_competition'] = (df['tender_recordedbidscount'] >= 5).astype(int)
    
    # 3. Procedural risk encoding
    if 'tender_proceduretype' in df.columns:
        procedure_risk_mapping = {
            'OPEN': 1,  # Lowest risk
            'RESTRICTED': 2,
            'NEGOTIATED_WITH_PUBLICATION': 3,
            'NEGOTIATED_WITHOUT_PUBLICATION': 4,  # Highest risk
            'COMPETITIVE_DIALOGUE': 2,
            'INNOVATION_PARTNERSHIP': 3
        }
        
        df['procedure_risk_score'] = df['tender_proceduretype'].map(procedure_risk_mapping)
        df['procedure_risk_score'] = df['procedure_risk_score'].fillna(2)  # Default to medium risk
    else:
        # Add procedure_risk_score if it's a required feature
        if 'procedure_risk_score' in features:
            if 'procedure_risk_score' in FEATURE_STATS:
                df['procedure_risk_score'] = FEATURE_STATS['procedure_risk_score']['median']
            else:
                df['procedure_risk_score'] = 2  # Default to medium risk
    
    # 4. Supply type encoding
    if 'tender_supplytype' in df.columns:
        supply_type_mapping = {
            'SUPPLIES': 1,
            'SERVICES': 2,
            'WORKS': 3
        }
        df['supply_type_encoded'] = df['tender_supplytype'].map(supply_type_mapping)
        df['supply_type_encoded'] = df['supply_type_encoded'].fillna(1)
    else:
        # Add supply_type_encoded if it's a required feature
        if 'supply_type_encoded' in features:
            if 'supply_type_encoded' in FEATURE_STATS:
                df['supply_type_encoded'] = FEATURE_STATS['supply_type_encoded']['median']
            else:
                df['supply_type_encoded'] = 1  # Default to supplies
    
    # 5. Year normalization (if available)
    if 'tender_year' in df.columns:
        # Use fixed min/max from training data
        min_year = 2006  # Adjust based on your training data
        max_year = 2023  # Adjust based on your training data
        df['year_normalized'] = (df['tender_year'] - min_year) / (max_year - min_year)
    else:
        # Add year_normalized if it's a required feature
        if 'year_normalized' in features:
            if 'year_normalized' in FEATURE_STATS:
                df['year_normalized'] = FEATURE_STATS['year_normalized']['median']
            else:
                df['year_normalized'] = 0.5  # Default to middle of range
    
    # 6. Text-based features
    if 'tender_description' in df.columns:
        # Calculate description length
        df['tender_description_length'] = df['tender_description'].fillna('').apply(len)
        # Log transform
        df['tender_description_length_log'] = np.log1p(df['tender_description_length'])
    else:
        # Add text feature if it's required
        if 'tender_description_length_log' in features:
            if 'tender_description_length_log' in FEATURE_STATS:
                df['tender_description_length_log'] = FEATURE_STATS['tender_description_length_log']['median']
            else:
                df['tender_description_length_log'] = 0.0  # Default
    
    if 'lot_description' in df.columns:
        # Calculate description length
        df['lot_description_length'] = df['lot_description'].fillna('').apply(len)
        # Log transform
        df['lot_description_length_log'] = np.log1p(df['lot_description_length'])
    else:
        # Add text feature if it's required
        if 'lot_description_length_log' in features:
            if 'lot_description_length_log' in FEATURE_STATS:
                df['lot_description_length_log'] = FEATURE_STATS['lot_description_length_log']['median']
            else:
                df['lot_description_length_log'] = 0.0  # Default
    
    # 7. Filter features (boolean flags)
    filter_features = ['filter_bidder', 'filter_year', 'filter_losingbids']
    for feature in filter_features:
        if feature in features and feature not in df.columns:
            if feature in FEATURE_STATS:
                df[feature] = int(FEATURE_STATS[feature]['median'])
            else:
                df[feature] = 0  # Default for filter features
    
    # 8. Corruption risk indicators
    corruption_features = ['corr_nocft', 'corr_proc', 'cri']
    for feature in corruption_features:
        if feature in features and feature not in df.columns:
            if feature in FEATURE_STATS:
                df[feature] = FEATURE_STATS[feature]['median']
            else:
                df[feature] = 0.0  # Default for corruption indicators
    
    return df

def detect_anomalies(data: pd.DataFrame) -> pd.DataFrame:
    """Detect anomalies in procurement data"""
    global model, scaler, features, GLOBAL_MIN_SCORE, GLOBAL_MAX_SCORE, FEATURE_STATS
    
    if model is None or scaler is None or features is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    # Engineer features to match training data
    data = engineer_features(data)
    
    # Check which features are available in the input data
    available_features = [f for f in features if f in data.columns]
    missing_features = [f for f in features if f not in data.columns]
    
    # Prepare the data
    X = data[available_features].copy() if available_features else pd.DataFrame(index=data.index)
    
    # Fill missing values with statistics from training data when possible
    for col in X.columns:
        if X[col].isnull().sum() > 0:
            if col in FEATURE_STATS:
                X[col] = X[col].fillna(FEATURE_STATS[col]['median'])
            else:
                X[col] = X[col].fillna(X[col].median() if len(X[col].dropna()) > 0 else 0)
    
    # Create dummy columns for missing features with appropriate defaults from training data
    for col in missing_features:
        if col in FEATURE_STATS:
            X[col] = FEATURE_STATS[col]['median']
        else:
            # Fallback defaults based on feature name patterns
            if 'filter_' in col or col.startswith('is_'):
                X[col] = 0  # Boolean defaults
            elif 'corr_' in col or col == 'cri':
                X[col] = 0.0  # Corruption risk defaults
            elif 'risk_score' in col:
                X[col] = 2.0  # Medium risk default
            elif 'normalized' in col:
                X[col] = 0.5  # Normalized value default
            elif 'encoded' in col:
                X[col] = 1  # Encoded category default
            elif 'log' in col:
                X[col] = 0.0  # Log transform default
            elif 'count' in col:
                X[col] = 1  # Count default
            else:
                X[col] = 0  # Generic default
    
    # Reorder columns to match the training data
    X = X[features]
    
    # Scale the features
    X_scaled = scaler.transform(X)
    
    # Predict anomalies
    y_pred = model.predict(X_scaled)
    scores = model.decision_function(X_scaled)
    
    # Add raw results to the input data
    data['anomaly'] = np.where(y_pred == -1, 1, 0)  # 1 for anomaly, 0 for normal
    data['raw_anomaly_score'] = -scores  # Store raw scores (higher = more anomalous)
    
    # Rescale anomaly scores to [0,1] range using MinMaxScaler
    # First, reshape for sklearn's 2D input requirement
    raw_scores = -scores.reshape(-1, 1)
    
    # Apply MinMaxScaler for [0,1] range
    from sklearn.preprocessing import MinMaxScaler
    score_scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_scores = score_scaler.fit_transform(raw_scores).flatten()
    
    # Store the normalized anomaly scores
    data['anomaly_score'] = scaled_scores
    
    # Create a composite risk score that incorporates domain knowledge:
    # 1. Base: Anomaly score from model (0-1)
    # 2. Bidder factor: Fewer bidders = higher risk
    # 3. Price ratio deviation: Difference from expected price
    
    # Calculate bidder factor (inverse relationship with bid count)
    if 'tender_recordedbidscount' in data.columns:
        # Normalize bidder count: 1 bidder → 1.0, 10+ bidders → 0.1
        data['bidder_factor'] = 1.0 / np.maximum(data['tender_recordedbidscount'], 1)
        data['bidder_factor'] = np.minimum(data['bidder_factor'], 1.0)  # Cap at 1.0
    else:
        data['bidder_factor'] = 0.5  # Default if bidder count not available
    
    # Calculate price ratio deviation
    if 'tender_finalprice' in data.columns and 'tender_estimatedprice' in data.columns:
        # Calculate ratio of final price to estimated price
        valid_prices = (data['tender_estimatedprice'] > 0) & (data['tender_finalprice'] > 0)
        data['price_ratio'] = np.where(
            valid_prices,
            data['tender_finalprice'] / data['tender_estimatedprice'],
            1.0  # Default to 1.0 (no deviation) if invalid prices
        )
        
        # Calculate deviation from ideal ratio (1.0)
        data['price_deviation'] = np.abs(data['price_ratio'] - 1.0)
        
        # Normalize price deviation: >100% deviation → 1.0, 0% deviation → 0.0
        data['price_factor'] = np.minimum(data['price_deviation'], 1.0)
    else:
        data['price_factor'] = 0.5  # Default if price data not available
    
    # Calculate procedure risk factor
    if 'procedure_risk_score' in data.columns:
        # Normalize procedure risk: 4 (highest risk) → 1.0, 1 (lowest risk) → 0.25
        data['procedure_factor'] = data['procedure_risk_score'] / 4.0
    else:
        data['procedure_factor'] = 0.5  # Default if procedure risk not available
    
    # Combine factors into composite risk score (0-100 scale)
    # Weight distribution: anomaly score (50%), bidder factor (20%), price factor (20%), procedure factor (10%)
    data['risk_score'] = 100 * (
        0.5 * data['anomaly_score'] +
        0.2 * data['bidder_factor'] +
        0.2 * data['price_factor'] +
        0.1 * data['procedure_factor']
    )
    
    # Add risk level with adjusted thresholds for better distribution
    data['risk_level'] = pd.cut(
        data['risk_score'], 
        bins=[0, 20, 40, 70, 100],  # Adjusted thresholds for better distribution
        labels=['Low', 'Medium', 'High', 'Very High'],
        include_lowest=True
    )
    
    # Add enhanced debugging info
    data['_debug_features_available'] = len(available_features)
    data['_debug_features_missing'] = len(missing_features)
    data['_debug_missing_feature_names'] = str(missing_features)
    data['_debug_available_feature_names'] = str(available_features)
    data['_debug_raw_anomaly_score'] = data['raw_anomaly_score']  # Original model scores
    data['_debug_normalized_anomaly_score'] = data['anomaly_score']  # Normalized [0,1]
    data['_debug_bidder_factor'] = data['bidder_factor']
    data['_debug_price_factor'] = data['price_factor']
    data['_debug_procedure_factor'] = data['procedure_factor']
    data['_debug_anomaly_score_range'] = f"{data['anomaly_score'].min():.6f} to {data['anomaly_score'].max():.6f}"
    data['_debug_global_score_range'] = f"{GLOBAL_MIN_SCORE:.6f} to {GLOBAL_MAX_SCORE:.6f}"
    
    return data

class AnomalyResultWithDebug(AnomalyResult):
    """Schema for anomaly detection result with debug info"""
    _debug_features_available: Optional[int] = None
    _debug_features_missing: Optional[int] = None
    _debug_missing_feature_names: Optional[str] = None

@app.post("/detect")
async def detect_anomalies_endpoint(data: ProcurementData, include_debug: bool = False):
    """
    Detect anomalies in procurement data
    
    Returns anomaly detection results for each record
    
    Parameters:
    - include_debug: Set to true to include debugging information in response
    """
    try:
        # Convert input data to DataFrame
        df = pd.DataFrame(data.records)
        
        if len(df) == 0:
            raise HTTPException(status_code=400, detail="No records provided")
        
        # Detect anomalies
        results = detect_anomalies(df)
        
        # Prepare response
        response = []
        for _, row in results.iterrows():
            result = {
                'anomaly': bool(row['anomaly'] == 1),
                'anomaly_score': float(row['anomaly_score']),
                'raw_anomaly_score': float(row['raw_anomaly_score']),
                'risk_score': float(row['risk_score']),
                'risk_level': str(row['risk_level']),
                'bidder_factor': float(row['bidder_factor']),
                'price_factor': float(row['price_factor']),
                'procedure_factor': float(row['procedure_factor'])
            }
            
            # Add tender_id if available
            if 'tender_id' in row and not pd.isna(row['tender_id']):
                result['tender_id'] = row['tender_id']
            
            # Add debug info if requested
            if include_debug:
                result['_debug_features_available'] = int(row['_debug_features_available'])
                result['_debug_features_missing'] = int(row['_debug_features_missing'])
                result['_debug_missing_feature_names'] = str(row['_debug_missing_feature_names'])
            
            response.append(result)
        
        return response
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing request: {str(e)}")

@app.post("/upload")
async def upload_file(file: UploadFile = File(...), include_debug: bool = False):
    """
    Upload a CSV file with procurement data for anomaly detection
    
    Returns anomaly detection results for each record in the file
    
    Parameters:
    - include_debug: Set to true to include debugging information in response
    """
    if not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail="Only CSV files are supported")
    
    try:
        # Read CSV file
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))
        
        if len(df) == 0:
            raise HTTPException(status_code=400, detail="File contains no records")
        
        # Detect anomalies
        results = detect_anomalies(df)
        
        # Prepare summary response
        anomaly_count = results['anomaly'].sum()
        
        summary = {
            'total_records': len(results),
            'anomaly_count': int(anomaly_count),
            'anomaly_percentage': float(anomaly_count/len(results)*100),
            'avg_risk_score': float(results['risk_score'].mean()),
            'max_risk_score': float(results['risk_score'].max()),
            'risk_distribution': {
                'Low': int((results['risk_level'] == 'Low').sum()),
                'Medium': int((results['risk_level'] == 'Medium').sum()),
                'High': int((results['risk_level'] == 'High').sum()),
                'Very High': int((results['risk_level'] == 'Very High').sum())
            },
            'high_risk_records': []
        }
        
        # Add debugging info if requested
        if include_debug:
            summary['debug'] = {
                'features_available': int(results['_debug_features_available'].iloc[0]),
                'features_missing': int(results['_debug_features_missing'].iloc[0]),
                'missing_feature_names': str(results['_debug_missing_feature_names'].iloc[0]),
                'global_min_score': float(GLOBAL_MIN_SCORE) if GLOBAL_MIN_SCORE is not None else None,
                'global_max_score': float(GLOBAL_MAX_SCORE) if GLOBAL_MAX_SCORE is not None else None,
                'batch_min_score': float(results['anomaly_score'].min()),
                'batch_max_score': float(results['anomaly_score'].max())
            }
        
        # Add top 10 high risk records
        high_risk = results[results['risk_score'] > 75].head(10)
        for _, row in high_risk.iterrows():
            record = {
                'tender_id': row.get('tender_id', 'N/A'),
                'risk_score': float(row['risk_score']),
                'anomaly_score': float(row['anomaly_score']),
                'risk_level': str(row['risk_level'])
            }
            
            # Add key fields if available
            for field in ['tender_title', 'buyer_name', 'bidder_name', 'tender_finalprice', 'tender_estimatedprice']:
                if field in row and not pd.isna(row[field]):
                    record[field] = row[field]
            
            summary['high_risk_records'].append(record)
        
        return JSONResponse(content=summary)
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing file: {str(e)}")

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    if model is None or scaler is None or features is None:
        return {"status": "error", "message": "Model not loaded"}
    return {"status": "ok", "message": "Service is running"}

if __name__ == "__main__":
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
