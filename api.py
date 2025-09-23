from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import pandas as pd
import numpy as np
import joblib
import io
import os
import json
import uvicorn

app = FastAPI(
    title="Procurement Anomaly Detection API",
    description="API for detecting anomalies in procurement data using ensemble models",
    version="2.0.0"
)

# Global variables to store model artifacts
iso_forest = None
lof = None
ocsvm = None
dbscan = None
model_scaler = None
model_features = None
ensemble_weights = None
anomaly_threshold = None

# Default combination weights (can be overridden by ensemble_weights.json)
DEFAULT_MODEL_WEIGHTS = {
    'isolation_forest': 1/3,
    'lof': 1/3,
    'ocsvm': 1/3
}
DEFAULT_W_M = 0.45  # Weight for model ensemble in final risk
DEFAULT_W_D = 0.55  # Weight for domain heuristics in final risk
DEFAULT_NEUTRAL_CUTOFF = 0.55  # Treat scores at or below this as neutral

class ProcurementRecord(BaseModel):
    """Schema for a single procurement record"""
    tender_id: Optional[str] = None
    tender_title: Optional[str] = None
    tender_proceduretype: Optional[str] = None
    tender_finalprice: Optional[float] = None
    tender_estimatedprice: Optional[float] = None
    tender_recordedbidscount: Optional[int] = None
    buyer_name: Optional[str] = None
    buyer_id: Optional[str] = None
    bidder_name: Optional[str] = None
    bidder_id: Optional[str] = None
    # Add other fields as needed, all optional

class ProcurementData(BaseModel):
    """Schema for multiple procurement records"""
    records: List[Dict[str, Any]]

class AnomalyResult(BaseModel):
    """Schema for anomaly detection result"""
    tender_id: Optional[str] = None
    anomaly: bool
    risk_score: float
    risk_level: str
    isolation_forest_score: float
    lof_score: float
    ocsvm_score: float
    dbscan_score: float
    ensemble_anomaly_score: float
    composite_risk: Optional[float] = None
    risk_factor_count: Optional[int] = None
    risk_factors: Optional[List[str]] = None
    
class AnomalyResultWithDebug(AnomalyResult):
    """Schema for anomaly detection result with debug info"""
    _debug_features_available: Optional[int] = None
    _debug_features_missing: Optional[int] = None
    _debug_missing_feature_names: Optional[str] = None
    _debug_price_deviation: Optional[float] = None
    _debug_bidder_count_risk: Optional[float] = None
    _debug_procedure_risk: Optional[float] = None
    _debug_frequent_relationship: Optional[bool] = None
    _debug_models_agreement: Optional[int] = None

@app.on_event("startup")
async def load_models():
    """Load all models and related artifacts on startup"""
    global iso_forest, lof, ocsvm, dbscan, model_scaler, model_features, ensemble_weights, anomaly_threshold
    
    # Define paths to model artifacts
    iso_forest_path = 'output/isolation_forest.pkl'
    lof_path = 'output/lof.pkl'
    ocsvm_path = 'output/ocsvm.pkl'
    scaler_path = 'output/model_scaler.pkl'
    features_path = 'output/model_features.pkl'
    weights_path = 'output/ensemble_weights.json'
    
    # Check if model artifacts exist
    required_files = [iso_forest_path, lof_path, ocsvm_path, scaler_path, features_path, weights_path]
    missing_files = [f for f in required_files if not os.path.exists(f)]
    
    if missing_files:
        print(f"Missing model artifacts: {missing_files}")
        print("Please run data_preparation.py, then model_training.py to create the artifacts.")
        raise Exception("No models available. Run data_preparation.py then model_training.py.")
    
    # Load all models and artifacts
    print("Loading models...")
    iso_forest = joblib.load(iso_forest_path)
    lof = joblib.load(lof_path)
    ocsvm = joblib.load(ocsvm_path)
    
    # DBSCAN doesn't need to be loaded since it's not used for prediction
    # We'll use the saved scores for DBSCAN
    
    model_scaler = joblib.load(scaler_path)
    model_features = joblib.load(features_path)
    
    with open(weights_path, 'r') as f:
        ensemble_weights = json.load(f)
    
    # Load sample data to determine anomaly threshold
    if os.path.exists('output/anomaly_results.csv'):
        sample_data = pd.read_csv('output/anomaly_results.csv', usecols=['ensemble_anomaly_score'])
        # Allow configuration of anomaly percentile via weights file, default 95
        anomaly_percentile = 95
        if isinstance(ensemble_weights, dict):
            anomaly_percentile = float(ensemble_weights.get('anomaly_percentile', 95))
            anomaly_percentile = max(90.0, min(99.9, anomaly_percentile))
        anomaly_threshold = np.percentile(sample_data['ensemble_anomaly_score'], anomaly_percentile)
    else:
        anomaly_threshold = 0.8  # Default if no sample data available
    
    print(f"Models loaded successfully. Using {len(model_features)} features.")
    print(f"Anomaly threshold set at {anomaly_threshold:.4f}")

def engineer_features(data: pd.DataFrame) -> pd.DataFrame:
    """Engineer features for the model"""
    df = data.copy()
    
    # 1. Price deviation features
    if 'tender_finalprice' in df.columns and 'tender_estimatedprice' in df.columns:
        # Calculate price ratio (final/estimated)
        df['price_ratio'] = np.where(
            (df['tender_estimatedprice'] > 0) & (df['tender_finalprice'].notna()),
            df['tender_finalprice'] / df['tender_estimatedprice'],
            np.nan
        )
        
        # Price difference (final - estimated)
        df['price_difference'] = df['tender_finalprice'] - df['tender_estimatedprice']
        
        # Price difference percentage
        df['price_diff_percentage'] = np.where(
            df['tender_estimatedprice'] > 0,
            (df['price_difference'] / df['tender_estimatedprice']) * 100,
            np.nan
        )
        
        # Extreme price deviation flag
        df['extreme_price_deviation'] = np.where(
            abs(df['price_diff_percentage']) > 50,  # More than 50% deviation
            1, 0
        )
        
        # Suspiciously close to estimate flag (within 1%)
        df['suspiciously_close_estimate'] = np.where(
            abs(df['price_diff_percentage']) < 1,  # Less than 1% deviation
            1, 0
        )

    # 2. Competition features
    if 'tender_recordedbidscount' in df.columns:
        # Single bidder flag
        df['single_bidder'] = (df['tender_recordedbidscount'] == 1).astype(int)
        
        # Low competition flag (2 or fewer bidders)
        df['low_competition'] = (df['tender_recordedbidscount'] <= 2).astype(int)
        
        # High competition flag (5 or more bidders)
        df['high_competition'] = (df['tender_recordedbidscount'] >= 5).astype(int)
        
        # Bidder count risk score (inverse relationship)
        df['bidder_count_risk'] = 1.0 / np.maximum(df['tender_recordedbidscount'], 1)
        df['bidder_count_risk'] = df['bidder_count_risk'].clip(upper=1.0)

    # 3. Procedure type risk scoring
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
        
        # High-risk procedure flag
        df['high_risk_procedure'] = np.where(
            df['procedure_risk_score'] >= 3,
            1, 0
        )

    # 4. Buyer-Bidder relationship features
    if 'bidder_id' in df.columns and 'buyer_id' in df.columns:
        # For API calls, we don't have the full dataset to calculate frequencies
        # Instead, we'll set a default value and flag
        df['buyer_bidder_frequency'] = 1  # Default to 1 (first occurrence)
        df['frequent_relationship'] = 0  # Default to not frequent
        
        # These will be updated later if we have historical data

    # 5. Combined risk indicators
    # Create a composite risk indicator based on multiple risk factors
    risk_columns = []

    if 'single_bidder' in df.columns:
        risk_columns.append('single_bidder')
        
    if 'high_risk_procedure' in df.columns:
        risk_columns.append('high_risk_procedure')
        
    if 'extreme_price_deviation' in df.columns:
        risk_columns.append('extreme_price_deviation')
        
    if 'cri' in df.columns:
        risk_columns.append('cri')

    if 'frequent_relationship' in df.columns:
        risk_columns.append('frequent_relationship')

    if risk_columns:
        # Count how many risk factors are present
        df['risk_factor_count'] = df[risk_columns].sum(axis=1)
        
        # Calculate weighted composite risk
        weights = {
            'single_bidder': 0.25,
            'high_risk_procedure': 0.20,
            'extreme_price_deviation': 0.25,
            'cri': 0.20,
            'frequent_relationship': 0.10
        }
        
        # Initialize composite risk with zeros
        df['composite_risk'] = 0.0
        
        # Add weighted risk factors
        for col in risk_columns:
            if col in weights:
                if col == 'cri':  # CRI is already on a 0-1 scale
                    df['composite_risk'] += df[col].fillna(0) * weights[col]
                else:
                    df['composite_risk'] += df[col] * weights[col]
    
    return df

def detect_anomalies(data: pd.DataFrame) -> pd.DataFrame:
    """Detect anomalies using the ensemble model"""
    global iso_forest, lof, ocsvm, dbscan, model_scaler, model_features, ensemble_weights, anomaly_threshold
    
    # Check if models are loaded
    if iso_forest is None or lof is None or ocsvm is None or model_scaler is None or model_features is None:
        raise HTTPException(status_code=500, detail="Models not loaded")
    
    # Engineer features
    data = engineer_features(data)
    
    # Check which features are available in the input data
    available_features = [f for f in model_features if f in data.columns]
    missing_features = [f for f in model_features if f not in data.columns]
    
    # Prepare the data
    X = data[available_features].copy() if available_features else pd.DataFrame(index=data.index)
    
    # Fill missing values
    for col in X.columns:
        if X[col].isnull().sum() > 0:
            X[col] = X[col].fillna(X[col].median() if len(X[col].dropna()) > 0 else 0)
    
    # Create dummy columns for missing features with appropriate defaults
    for col in missing_features:
        # Fallback defaults based on feature name patterns
        if 'single_bidder' in col or 'low_competition' in col or 'high_competition' in col:
            X[col] = 0  # Default for competition flags
        elif 'price_ratio' in col:
            X[col] = 1.0  # Default price ratio (equal to estimate)
        elif 'price_diff_percentage' in col:
            X[col] = 0.0  # Default no difference
        elif 'extreme_price_deviation' in col or 'suspiciously_close_estimate' in col:
            X[col] = 0  # Default for price deviation flags
        elif 'bidder_count_risk' in col:
            X[col] = 0.5  # Default medium risk
        elif 'procedure_risk_score' in col:
            X[col] = 2.0  # Default medium risk
        elif 'high_risk_procedure' in col:
            X[col] = 0  # Default not high risk
        elif 'buyer_bidder_frequency' in col:
            X[col] = 1  # Default first occurrence
        elif 'frequent_relationship' in col:
            X[col] = 0  # Default not frequent
        elif 'risk_factor_count' in col:
            X[col] = 0  # Default no risk factors
        elif 'composite_risk' in col:
            X[col] = 0.0  # Default no composite risk
        elif 'corr_' in col or col == 'cri':
            X[col] = 0.0  # Default for corruption indicators
        else:
            X[col] = 0  # Generic default
    
    # Reorder columns to match the training data
    X = X[model_features]
    
    # Scale the features
    X_scaled = model_scaler.transform(X)
    
    # Predict anomalies using each model
    iso_scores = -iso_forest.decision_function(X_scaled)  # Negative so higher = more anomalous
    lof_scores = -lof.decision_function(X_scaled)  # Negative so higher = more anomalous
    ocsvm_scores = -ocsvm.decision_function(X_scaled)  # Negative so higher = more anomalous
    
    # DBSCAN is not used for prediction, set default scores
    dbscan_scores = np.zeros(len(X_scaled))
    
    # Rank/ECDF normalization to [0,1]
    def ecdf_normalize(scores: np.ndarray) -> np.ndarray:
        n = len(scores)
        if n == 0:
            return scores
        ranks = pd.Series(scores).rank(method='average').to_numpy()
        if n == 1:
            # With a single record, return neutral 0.5 rather than 0
            return np.full_like(scores, 0.5, dtype=float)
        return (ranks - 1) / (n - 1)

    iso_scores_norm = ecdf_normalize(iso_scores)
    lof_scores_norm = ecdf_normalize(lof_scores)
    ocsvm_scores_norm = ecdf_normalize(ocsvm_scores)

    # Base weights from config or defaults
    base_weights = {
        'isolation_forest': ensemble_weights.get('isolation_forest', DEFAULT_MODEL_WEIGHTS['isolation_forest']) if isinstance(ensemble_weights, dict) else DEFAULT_MODEL_WEIGHTS['isolation_forest'],
        'lof': ensemble_weights.get('lof', DEFAULT_MODEL_WEIGHTS['lof']) if isinstance(ensemble_weights, dict) else DEFAULT_MODEL_WEIGHTS['lof'],
        'ocsvm': ensemble_weights.get('ocsvm', DEFAULT_MODEL_WEIGHTS['ocsvm']) if isinstance(ensemble_weights, dict) else DEFAULT_MODEL_WEIGHTS['ocsvm']
    }

    # Optional stability-based reweighting using bootstrap rank-correlation
    def compute_stability_weights(arrays: Dict[str, np.ndarray], num_bootstrap: int = 20, random_state: int = 42) -> Dict[str, float]:
        rng = np.random.default_rng(random_state)
        keys = list(arrays.keys())
        n = len(next(iter(arrays.values())))
        if n < 3:
            # Not enough data to assess stability
            return {k: 1.0 / len(keys) for k in keys}
        # Pre-rank once to reduce scale effects
        ranked = {k: ecdf_normalize(arrays[k]) for k in keys}
        corr_sum = {k: 0.0 for k in keys}
        samples = min(num_bootstrap, max(5, num_bootstrap))
        for _ in range(samples):
            idx = rng.integers(0, n, n)
            for k in keys:
                others = [rk for j, (kk, rk) in enumerate(ranked.items()) if kk != k]
                if not others:
                    continue
                # Agreement with the average of other models on this bootstrap
                avg_others = np.mean([o[idx] for o in others], axis=0)
                # Spearman via ranking both sides
                s1 = pd.Series(ranked[k][idx]).rank(method='average').to_numpy()
                s2 = pd.Series(avg_others).rank(method='average').to_numpy()
                # Kendall or Spearman approximation: use Spearman
                if np.std(s1) == 0 or np.std(s2) == 0:
                    rho = 0.0
                else:
                    rho = np.corrcoef(s1, s2)[0, 1]
                corr_sum[k] += max(0.0, float(rho))
        # Convert to weights with floor to avoid collapse
        eps = 1e-3
        raw = {k: corr_sum[k] + eps for k in keys}
        total = sum(raw.values())
        if total == 0:
            return {k: 1.0 / len(keys) for k in keys}
        weights = {k: raw[k] / total for k in keys}
        # Apply min cap per model and renormalize
        min_cap = 0.15
        capped = {k: max(min_cap, v) for k, v in weights.items()}
        cap_total = sum(capped.values())
        return {k: v / cap_total for k, v in capped.items()}

    use_stability = bool(ensemble_weights.get('use_stability_weights', True)) if isinstance(ensemble_weights, dict) else True
    if use_stability:
        stability_weights = compute_stability_weights({
            'isolation_forest': iso_scores_norm,
            'lof': lof_scores_norm,
            'ocsvm': ocsvm_scores_norm
        })
        # Blend base and stability weights (50/50)
        blended = {k: 0.5 * base_weights[k] + 0.5 * stability_weights[k] for k in base_weights.keys()}
        norm = sum(blended.values()) or 1.0
        model_weights = {k: blended[k] / norm for k in blended.keys()}
    else:
        norm = sum(base_weights.values()) or 1.0
        model_weights = {k: base_weights[k] / norm for k in base_weights.keys()}

    # Calculate ensemble scores (rank-normalized, weighted)
    ensemble_scores = (
        iso_scores_norm * model_weights['isolation_forest'] +
        lof_scores_norm * model_weights['lof'] +
        ocsvm_scores_norm * model_weights['ocsvm']
    )
    
    # Add scores to dataframe
    data['isolation_forest_score'] = iso_scores_norm
    data['lof_score'] = lof_scores_norm
    data['ocsvm_score'] = ocsvm_scores_norm
    data['dbscan_score'] = dbscan_scores  # Default scores
    data['ensemble_anomaly_score'] = ensemble_scores
    
    # Initialize risk factors list for each record
    data['risk_factors'] = [[] for _ in range(len(data))]
    
    # Identify domain-specific risk factors first (will be populated later in the code)
    domain_risk_factors_count = np.zeros(len(data))
    
    # Determine anomalies based on ensemble score threshold (strictly greater to avoid neutral=0.5 inflations)
    data['ensemble_anomaly'] = np.where(ensemble_scores > anomaly_threshold, 1, 0)
    
    # Calculate risk score (0-100) using configurable model vs heuristic weights
    w_m = float(ensemble_weights.get('w_m', DEFAULT_W_M)) if isinstance(ensemble_weights, dict) else DEFAULT_W_M
    w_d = float(ensemble_weights.get('w_d', DEFAULT_W_D)) if isinstance(ensemble_weights, dict) else DEFAULT_W_D
    # Renormalize if user provided non-summing weights
    w_total = w_m + w_d
    if w_total <= 0:
        w_m, w_d = DEFAULT_W_M, DEFAULT_W_D
        w_total = w_m + w_d
    w_m /= w_total
    w_d /= w_total
    
    # Count how many models flagged the case as anomalous
    # Count models that are meaningfully high; treat 0.5 as neutral
    neutral_cutoff = float(ensemble_weights.get('neutral_cutoff', DEFAULT_NEUTRAL_CUTOFF)) if isinstance(ensemble_weights, dict) else DEFAULT_NEUTRAL_CUTOFF
    data['models_agreement'] = (
        (iso_scores_norm > neutral_cutoff).astype(int) + 
        (lof_scores_norm > neutral_cutoff).astype(int) + 
        (ocsvm_scores_norm > neutral_cutoff).astype(int)
    )
    
    # Identify triggered risk factors
    risk_factor_mapping = {
        'single_bidder': 'single_bidder',
        'high_risk_procedure': 'negotiated_procedure',
        'extreme_price_deviation': 'price_deviation',
        'suspiciously_close_estimate': 'suspicious_estimate_match',
        'frequent_relationship': 'frequent_buyer_bidder_pair',
        'low_competition': 'low_competition'
    }
    
    # Add corruption risk indicators if available
    corruption_indicators = {
        'corr_singleb': 'corruption_single_bidding',
        'corr_proc': 'corruption_procedure',
        'corr_nocft': 'corruption_no_call_for_tender',
        'corr_subm': 'corruption_submission_period',
        'corr_decp': 'corruption_decision_period',
        'corr_tax_haven': 'corruption_tax_haven'
    }
    
    # Add price-related factors
    price_factors = [
        ('price_ratio', 'over_budget', lambda x: x > 1.1),  # 10% over budget
        ('price_ratio', 'under_budget', lambda x: x < 0.9)   # 10% under budget
    ]
    
    # Check each risk factor
    for col, name in risk_factor_mapping.items():
        if col in data.columns:
            for i, val in enumerate(data[col]):
                if val == 1 or (isinstance(val, (int, float)) and val > 0.5):
                    data['risk_factors'][i].append(name)
                    domain_risk_factors_count[i] += 1
    
    # Check corruption indicators
    for col, name in corruption_indicators.items():
        if col in data.columns:
            for i, val in enumerate(data[col]):
                if isinstance(val, (int, float)) and val > 0.5:
                    data['risk_factors'][i].append(name)
                    domain_risk_factors_count[i] += 1
    
    # Check price factors
    for col, name, condition in price_factors:
        if col in data.columns:
            for i, val in enumerate(data[col]):
                if isinstance(val, (int, float)) and condition(val):
                    data['risk_factors'][i].append(name)
                    domain_risk_factors_count[i] += 1
    
    # Calculate composite risk from domain factors (0-1 scale)
    composite_risk = np.minimum(domain_risk_factors_count / 3.0, 1.0)
    data['composite_risk'] = composite_risk
    
    # Final risk score using w_m and w_d
    data['risk_score'] = 100.0 * (w_m * ensemble_scores + w_d * composite_risk)
    
    # Update anomaly flag to consider both ML and domain rules
    # A record is anomalous if either ML models or domain rules flag it
    data['anomaly'] = np.where(
        (data['ensemble_anomaly'] == 1) | (domain_risk_factors_count > 0), 
        True, False
    )
    
    # Add model-based risk factors
    for i in range(len(data)):
        # If ensemble score is high enough for anomaly
        if data['ensemble_anomaly'].iloc[i] == 1:
            data['risk_factors'][i].append('model_ensemble_anomaly')
        
        # If multiple models agree
        if data['models_agreement'].iloc[i] >= 2:
            data['risk_factors'][i].append('multiple_models_agreement')
    
    # Update risk_factor_count to match the length of risk_factors list
    data['risk_factor_count'] = [len(factors) for factors in data['risk_factors']]
    
    # Add risk level
    data['risk_level'] = pd.cut(
        data['risk_score'],
        bins=[0, 20, 40, 70, 100],
        labels=['Low', 'Medium', 'High', 'Very High'],
        include_lowest=True
    )
    
    # Add debugging info
    data['_debug_features_available'] = len(available_features)
    data['_debug_features_missing'] = len(missing_features)
    data['_debug_missing_feature_names'] = str(missing_features)
    data['_debug_price_deviation'] = data['price_ratio'] if 'price_ratio' in data.columns else None
    data['_debug_bidder_count_risk'] = data['bidder_count_risk'] if 'bidder_count_risk' in data.columns else None
    data['_debug_procedure_risk'] = data['procedure_risk_score'] if 'procedure_risk_score' in data.columns else None
    data['_debug_frequent_relationship'] = data['frequent_relationship'] if 'frequent_relationship' in data.columns else None
    data['_debug_models_agreement'] = data['models_agreement']
    # Expose weights for transparency
    data['_debug_model_weights_iso'] = model_weights['isolation_forest']
    data['_debug_model_weights_lof'] = model_weights['lof']
    data['_debug_model_weights_ocsvm'] = model_weights['ocsvm']
    data['_debug_w_m'] = w_m
    data['_debug_w_d'] = w_d
    
    return data

@app.post("/detect")
async def detect_anomalies_endpoint(data: ProcurementData, include_debug: bool = Query(False, description="Include debugging information in the response")):
    """
    Detect anomalies in procurement data using the ensemble model
    
    Returns anomaly detection results for each record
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
                'tender_id': row.get('tender_id', None),
                'anomaly': bool(row['anomaly']),
                'risk_score': float(row['risk_score']),
                'risk_level': str(row['risk_level']),
                'isolation_forest_score': float(row['isolation_forest_score']),
                'lof_score': float(row['lof_score']),
                'ocsvm_score': float(row['ocsvm_score']),
                'dbscan_score': float(row['dbscan_score']),
                'ensemble_anomaly_score': float(row['ensemble_anomaly_score']),
                'risk_factors': row['risk_factors'],  # Include the list of triggered risk factors
                'risk_factor_count': int(row['risk_factor_count'])
            }
            
            # Add composite risk if available
            if 'composite_risk' in row:
                result['composite_risk'] = float(row['composite_risk'])
            
            # Add debug info if requested
            if include_debug:
                result['_debug_features_available'] = int(row['_debug_features_available'])
                result['_debug_features_missing'] = int(row['_debug_features_missing'])
                result['_debug_missing_feature_names'] = str(row['_debug_missing_feature_names'])
                result['_debug_price_deviation'] = float(row['_debug_price_deviation']) if pd.notna(row['_debug_price_deviation']) else None
                result['_debug_bidder_count_risk'] = float(row['_debug_bidder_count_risk']) if pd.notna(row['_debug_bidder_count_risk']) else None
                result['_debug_procedure_risk'] = float(row['_debug_procedure_risk']) if pd.notna(row['_debug_procedure_risk']) else None
                result['_debug_models_agreement'] = int(row['_debug_models_agreement'])
            
            response.append(result)
        
        return response
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing request: {str(e)}")

@app.post("/upload")
async def upload_file(file: UploadFile = File(...), include_debug: bool = Query(False, description="Include debugging information in the response")):
    """
    Upload a CSV file with procurement data for anomaly detection
    
    Returns anomaly detection results for each record in the file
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
        
        # Count occurrences of each risk factor
        risk_factor_counts = {}
        for risk_factors_list in results['risk_factors']:
            for factor in risk_factors_list:
                if factor in risk_factor_counts:
                    risk_factor_counts[factor] += 1
                else:
                    risk_factor_counts[factor] = 1
        
        # Sort risk factors by frequency
        sorted_risk_factors = sorted(risk_factor_counts.items(), key=lambda x: x[1], reverse=True)
        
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
            'risk_factor_summary': {factor: count for factor, count in sorted_risk_factors},
            'high_risk_records': []
        }
        
        # Add debugging info if requested
        if include_debug:
            summary['debug'] = {
                'features_available': int(results['_debug_features_available'].iloc[0]),
                'features_missing': int(results['_debug_features_missing'].iloc[0]),
                'missing_feature_names': str(results['_debug_missing_feature_names'].iloc[0]),
                'anomaly_threshold': float(anomaly_threshold)
            }
        
        # Add top 10 high risk records
        high_risk = results[results['risk_score'] > 70].head(10)
        for _, row in high_risk.iterrows():
            record = {
                'tender_id': row.get('tender_id', 'N/A'),
                'risk_score': float(row['risk_score']),
                'risk_level': str(row['risk_level']),
                'ensemble_anomaly_score': float(row['ensemble_anomaly_score']),
                'models_agreement': int(row['models_agreement']),
                'risk_factors': row['risk_factors']  # Include the list of triggered risk factors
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
    if iso_forest is None or lof is None or ocsvm is None or model_scaler is None or model_features is None:
        return {"status": "error", "message": "Model not loaded"}
    return {"status": "ok", "message": "Service is running"}

if __name__ == "__main__":
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)