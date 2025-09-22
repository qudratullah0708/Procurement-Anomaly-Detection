import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
import joblib
import os
import json
import warnings
warnings.filterwarnings('ignore')

# Set display options for better readability
pd.set_option('display.max_columns', 20)
pd.set_option('display.width', 1000)

print('=' * 80)
print('ENHANCED PROCUREMENT ANOMALY DETECTION MODEL')
print('=' * 80)

# Create output directory if it doesn't exist
if not os.path.exists('output'):
    os.makedirs('output')

# Load the dataset
print('\n1. LOADING DATASET')
print('-' * 40)
df = pd.read_csv('AT_DIB_2023.csv')
print(f'Dataset shape: {df.shape}')

# Load the preprocessed data if available
if os.path.exists('output/processed_data_with_anomalies.csv'):
    print('\nLoading preprocessed data...')
    df_clean = pd.read_csv('output/processed_data_with_anomalies.csv')
    print(f'Preprocessed data shape: {df_clean.shape}')
else:
    print('\nPreprocessed data not found. Using raw data...')
    df_clean = df.copy()

# Define key features for procurement fraud detection
print('\n2. DEFINING KEY FRAUD DETECTION FEATURES')
print('-' * 40)

# 1. Price-related features
price_features = [
    'tender_finalprice', 'tender_estimatedprice', 'price_ratio', 
    'price_difference', 'price_diff_percentage'
]

# 2. Competition-related features
competition_features = [
    'tender_recordedbidscount', 'single_bidder', 'low_competition', 
    'high_competition', 'tender_lotscount'
]

# 3. Procedure-related features
procedure_features = [
    'tender_proceduretype', 'procedure_risk_score', 'tender_isframeworkagreement',
    'tender_isdps', 'tender_isjointprocurement'
]

# 4. Corruption indicators
corruption_features = [
    'corr_singleb', 'corr_proc', 'corr_subm', 'corr_nocft', 
    'corr_decp', 'corr_tax_haven', 'cri'
]

# 5. Temporal features
temporal_features = [
    'tender_year', 'year_normalized', 'is_recent', 'is_old'
]

# Check which features are available in the dataset
available_features = {
    'price': [f for f in price_features if f in df_clean.columns],
    'competition': [f for f in competition_features if f in df_clean.columns],
    'procedure': [f for f in procedure_features if f in df_clean.columns],
    'corruption': [f for f in corruption_features if f in df_clean.columns],
    'temporal': [f for f in temporal_features if f in df_clean.columns]
}

for category, features in available_features.items():
    print(f'{category} features: {len(features)} available')
    if features:
        print(f'  Examples: {features[:3]}')

# Create enhanced features
print('\n3. CREATING ENHANCED FEATURES')
print('-' * 40)

# 3.1 Price deviation features
if 'tender_finalprice' in df_clean.columns and 'tender_estimatedprice' in df_clean.columns:
    # Calculate price ratio (final/estimated)
    df_clean['price_ratio'] = np.where(
        (df_clean['tender_estimatedprice'] > 0) & (df_clean['tender_finalprice'].notna()),
        df_clean['tender_finalprice'] / df_clean['tender_estimatedprice'],
        np.nan
    )
    
    # Price difference (final - estimated)
    df_clean['price_difference'] = df_clean['tender_finalprice'] - df_clean['tender_estimatedprice']
    
    # Price difference percentage
    df_clean['price_diff_percentage'] = np.where(
        df_clean['tender_estimatedprice'] > 0,
        (df_clean['price_difference'] / df_clean['tender_estimatedprice']) * 100,
        np.nan
    )
    
    # Extreme price deviation flag
    df_clean['extreme_price_deviation'] = np.where(
        abs(df_clean['price_diff_percentage']) > 50,  # More than 50% deviation
        1, 0
    )
    
    # Suspiciously close to estimate flag (within 1%)
    df_clean['suspiciously_close_estimate'] = np.where(
        abs(df_clean['price_diff_percentage']) < 1,  # Less than 1% deviation
        1, 0
    )
    
    print('Created enhanced price deviation features')

# 3.2 Enhanced competition features
if 'tender_recordedbidscount' in df_clean.columns:
    # Single bidder flag
    df_clean['single_bidder'] = (df_clean['tender_recordedbidscount'] == 1).astype(int)
    
    # Low competition flag (2 or fewer bidders)
    df_clean['low_competition'] = (df_clean['tender_recordedbidscount'] <= 2).astype(int)
    
    # High competition flag (5 or more bidders)
    df_clean['high_competition'] = (df_clean['tender_recordedbidscount'] >= 5).astype(int)
    
    # Bidder count risk score (inverse relationship)
    df_clean['bidder_count_risk'] = 1.0 / np.maximum(df_clean['tender_recordedbidscount'], 1)
    df_clean['bidder_count_risk'] = df_clean['bidder_count_risk'].clip(upper=1.0)
    
    print('Created enhanced competition features')

# 3.3 Procedure type risk scoring
if 'tender_proceduretype' in df_clean.columns:
    procedure_risk_mapping = {
        'OPEN': 1,  # Lowest risk
        'RESTRICTED': 2,
        'NEGOTIATED_WITH_PUBLICATION': 3,
        'NEGOTIATED_WITHOUT_PUBLICATION': 4,  # Highest risk
        'COMPETITIVE_DIALOGUE': 2,
        'INNOVATION_PARTNERSHIP': 3
    }
    
    df_clean['procedure_risk_score'] = df_clean['tender_proceduretype'].map(procedure_risk_mapping)
    df_clean['procedure_risk_score'] = df_clean['procedure_risk_score'].fillna(2)  # Default to medium risk
    
    # High-risk procedure flag
    df_clean['high_risk_procedure'] = np.where(
        df_clean['procedure_risk_score'] >= 3,
        1, 0
    )
    
    print('Created enhanced procedure risk features')

# 3.4 Buyer-Bidder relationship features
if 'bidder_id' in df_clean.columns and 'buyer_id' in df_clean.columns:
    # Create a unique identifier for each buyer-bidder pair
    df_clean['buyer_bidder_pair'] = df_clean['buyer_id'].astype(str) + '_' + df_clean['bidder_id'].astype(str)
    
    # Count occurrences of each buyer-bidder pair
    pair_counts = df_clean['buyer_bidder_pair'].value_counts().to_dict()
    
    # Add the count as a feature
    df_clean['buyer_bidder_frequency'] = df_clean['buyer_bidder_pair'].map(pair_counts)
    
    # Flag frequent relationships (more than 3 contracts)
    df_clean['frequent_relationship'] = np.where(
        df_clean['buyer_bidder_frequency'] > 3,
        1, 0
    )
    
    print('Created buyer-bidder relationship features')

# 3.5 Combined risk indicators
# Create a composite risk indicator based on multiple risk factors
risk_columns = []

if 'single_bidder' in df_clean.columns:
    risk_columns.append('single_bidder')
    
if 'high_risk_procedure' in df_clean.columns:
    risk_columns.append('high_risk_procedure')
    
if 'extreme_price_deviation' in df_clean.columns:
    risk_columns.append('extreme_price_deviation')
    
if 'cri' in df_clean.columns:
    risk_columns.append('cri')

if 'frequent_relationship' in df_clean.columns:
    risk_columns.append('frequent_relationship')

if risk_columns:
    # Count how many risk factors are present
    df_clean['risk_factor_count'] = df_clean[risk_columns].sum(axis=1)
    
    # Calculate weighted composite risk
    weights = {
        'single_bidder': 0.25,
        'high_risk_procedure': 0.20,
        'extreme_price_deviation': 0.25,
        'cri': 0.20,
        'frequent_relationship': 0.10
    }
    
    # Initialize composite risk with zeros
    df_clean['composite_risk'] = 0.0
    
    # Add weighted risk factors
    for col in risk_columns:
        if col in weights:
            if col == 'cri':  # CRI is already on a 0-1 scale
                df_clean['composite_risk'] += df_clean[col].fillna(0) * weights[col]
            else:
                df_clean['composite_risk'] += df_clean[col] * weights[col]
    
    print('Created composite risk indicators')

# Select features for modeling
print('\n4. SELECTING FEATURES FOR MODELING')
print('-' * 40)

# Combine all available features
model_features = []

# Add price features
model_features.extend([f for f in [
    'price_ratio', 'price_diff_percentage', 'extreme_price_deviation', 
    'suspiciously_close_estimate'
] if f in df_clean.columns])

# Add competition features
model_features.extend([f for f in [
    'tender_recordedbidscount', 'single_bidder', 'low_competition',
    'bidder_count_risk'
] if f in df_clean.columns])

# Add procedure features
model_features.extend([f for f in [
    'procedure_risk_score', 'high_risk_procedure'
] if f in df_clean.columns])

# Add corruption indicators
model_features.extend([f for f in [
    'corr_singleb', 'corr_proc', 'corr_nocft', 'cri'
] if f in df_clean.columns])

# Add relationship features
model_features.extend([f for f in [
    'buyer_bidder_frequency', 'frequent_relationship'
] if f in df_clean.columns])

# Add composite features
model_features.extend([f for f in [
    'risk_factor_count', 'composite_risk'
] if f in df_clean.columns])

print(f'Selected {len(model_features)} features for modeling')
print(f'Features: {model_features[:10]}...')

# Prepare dataset for modeling
print('\n5. PREPARING DATASET FOR MODELING')
print('-' * 40)

# Handle missing values
X = df_clean[model_features].copy()

# Fill missing values
for col in X.columns:
    if X[col].isnull().sum() > 0:
        if X[col].dtype in ['float64', 'int64']:
            X[col] = X[col].fillna(X[col].median())
        else:
            X[col] = X[col].fillna(X[col].mode()[0] if len(X[col].mode()) > 0 else 0)

# Handle infinite values
X = X.replace([np.inf, -np.inf], np.nan)
X = X.fillna(X.median())

print(f'Final dataset shape: {X.shape}')
print(f'Missing values: {X.isnull().sum().sum()}')

# Scale the features
scaler = RobustScaler()
X_scaled = scaler.fit_transform(X)

# Save the feature list and scaler
joblib.dump(model_features, 'output/enhanced_features.pkl')
joblib.dump(scaler, 'output/enhanced_scaler.pkl')

# 6. Train multiple models
print('\n6. TRAINING MULTIPLE MODELS')
print('-' * 40)

# 6.1 Isolation Forest (baseline)
print('6.1 Training Isolation Forest model...')
iso_forest = IsolationForest(
    contamination=0.05,  # Expect 5% anomalies
    random_state=42,
    n_estimators=200,
    max_samples='auto',
    max_features=1.0
)
iso_forest.fit(X_scaled)
iso_scores = -iso_forest.decision_function(X_scaled)  # Negative so higher = more anomalous

# 6.2 Local Outlier Factor
print('6.2 Training Local Outlier Factor model...')
lof = LocalOutlierFactor(
    n_neighbors=20,
    contamination=0.05,
    novelty=True
)
lof.fit(X_scaled)
lof_scores = -lof.decision_function(X_scaled)  # Negative so higher = more anomalous

# 6.3 One-Class SVM
print('6.3 Training One-Class SVM model...')
ocsvm = OneClassSVM(
    nu=0.05,
    kernel='rbf',
    gamma='scale'
)
ocsvm.fit(X_scaled)
ocsvm_scores = -ocsvm.decision_function(X_scaled)  # Negative so higher = more anomalous

# 6.4 DBSCAN for clustering-based anomaly detection
print('6.4 Training DBSCAN model...')
dbscan = DBSCAN(
    eps=0.5,
    min_samples=5
)
dbscan_labels = dbscan.fit_predict(X_scaled)
# Convert DBSCAN labels to anomaly scores (-1 is outlier, others are inliers)
dbscan_scores = np.where(dbscan_labels == -1, 1.0, 0.0)

# 7. Create ensemble model
print('\n7. CREATING ENSEMBLE MODEL')
print('-' * 40)

# Normalize all scores to [0,1] range
def normalize_scores(scores):
    min_val = np.min(scores)
    max_val = np.max(scores)
    if max_val > min_val:
        return (scores - min_val) / (max_val - min_val)
    else:
        return np.zeros_like(scores)

# Normalize each model's scores
iso_scores_norm = normalize_scores(iso_scores)
lof_scores_norm = normalize_scores(lof_scores)
ocsvm_scores_norm = normalize_scores(ocsvm_scores)
dbscan_scores_norm = dbscan_scores  # Already 0 or 1

# Weighted ensemble (can adjust weights based on model performance)
ensemble_weights = {
    'isolation_forest': 0.4,
    'lof': 0.3,
    'ocsvm': 0.2,
    'dbscan': 0.1
}

# Calculate ensemble scores
ensemble_scores = (
    iso_scores_norm * ensemble_weights['isolation_forest'] +
    lof_scores_norm * ensemble_weights['lof'] +
    ocsvm_scores_norm * ensemble_weights['ocsvm'] +
    dbscan_scores_norm * ensemble_weights['dbscan']
)

# Add scores to dataframe
df_clean['isolation_forest_score'] = iso_scores_norm
df_clean['lof_score'] = lof_scores_norm
df_clean['ocsvm_score'] = ocsvm_scores_norm
df_clean['dbscan_score'] = dbscan_scores_norm
df_clean['ensemble_anomaly_score'] = ensemble_scores

# Determine anomalies based on ensemble score threshold
anomaly_threshold = np.percentile(ensemble_scores, 95)  # Top 5% as anomalies
df_clean['ensemble_anomaly'] = np.where(ensemble_scores >= anomaly_threshold, 1, 0)

# Calculate risk score (0-100 scale)
df_clean['risk_score'] = ensemble_scores * 100

# Add risk level
df_clean['risk_level'] = pd.cut(
    df_clean['risk_score'],
    bins=[0, 20, 40, 70, 100],
    labels=['Low', 'Medium', 'High', 'Very High'],
    include_lowest=True
)

# 8. Model Evaluation
print('\n8. MODEL EVALUATION')
print('-' * 40)

# Count anomalies detected by each model
anomaly_counts = {
    'Isolation Forest': sum(iso_scores_norm > np.percentile(iso_scores_norm, 95)),
    'Local Outlier Factor': sum(lof_scores_norm > np.percentile(lof_scores_norm, 95)),
    'One-Class SVM': sum(ocsvm_scores_norm > np.percentile(ocsvm_scores_norm, 95)),
    'DBSCAN': sum(dbscan_scores_norm > 0),
    'Ensemble': sum(df_clean['ensemble_anomaly'] == 1)
}

print('Anomalies detected by each model:')
for model, count in anomaly_counts.items():
    print(f'{model}: {count} ({count/len(df_clean)*100:.2f}%)')

# Analyze overlap between models
print('\nAnalyzing overlap between models...')

# Create binary anomaly flags for each model
df_clean['iso_anomaly'] = np.where(iso_scores_norm > np.percentile(iso_scores_norm, 95), 1, 0)
df_clean['lof_anomaly'] = np.where(lof_scores_norm > np.percentile(lof_scores_norm, 95), 1, 0)
df_clean['ocsvm_anomaly'] = np.where(ocsvm_scores_norm > np.percentile(ocsvm_scores_norm, 95), 1, 0)
df_clean['dbscan_anomaly'] = dbscan_scores_norm

# Count agreements between models
agreement_counts = [
    sum((df_clean['iso_anomaly'] == 1) & (df_clean['lof_anomaly'] == 1)),
    sum((df_clean['iso_anomaly'] == 1) & (df_clean['ocsvm_anomaly'] == 1)),
    sum((df_clean['iso_anomaly'] == 1) & (df_clean['dbscan_anomaly'] == 1)),
    sum((df_clean['lof_anomaly'] == 1) & (df_clean['ocsvm_anomaly'] == 1)),
    sum((df_clean['lof_anomaly'] == 1) & (df_clean['dbscan_anomaly'] == 1)),
    sum((df_clean['ocsvm_anomaly'] == 1) & (df_clean['dbscan_anomaly'] == 1))
]

print(f'Average agreement between model pairs: {np.mean(agreement_counts):.1f} cases')

# Count how many models flagged each case
df_clean['models_agreement'] = (
    df_clean['iso_anomaly'] + 
    df_clean['lof_anomaly'] + 
    df_clean['ocsvm_anomaly'] + 
    df_clean['dbscan_anomaly']
)

agreement_distribution = df_clean['models_agreement'].value_counts().sort_index()
print('\nDistribution of model agreement:')
for count, num_cases in agreement_distribution.items():
    print(f'{count} models agree: {num_cases} cases ({num_cases/len(df_clean)*100:.2f}%)')

# 9. Save Results
print('\n9. SAVING RESULTS')
print('-' * 40)

# Save the models
joblib.dump(iso_forest, 'output/enhanced_isolation_forest.pkl')
joblib.dump(lof, 'output/enhanced_lof.pkl')
joblib.dump(ocsvm, 'output/enhanced_ocsvm.pkl')
joblib.dump(dbscan, 'output/enhanced_dbscan.pkl')

# Save ensemble weights
with open('output/ensemble_weights.json', 'w') as f:
    json.dump(ensemble_weights, f)

# Save the processed data with anomaly scores
df_clean.to_csv('output/enhanced_anomaly_results.csv', index=False)

# Save key columns for API use
key_columns = [
    'tender_id', 'tender_title', 'tender_proceduretype', 'tender_finalprice', 
    'tender_estimatedprice', 'tender_recordedbidscount', 'buyer_name', 'bidder_name',
    'isolation_forest_score', 'lof_score', 'ocsvm_score', 'dbscan_score',
    'ensemble_anomaly_score', 'ensemble_anomaly', 'risk_score', 'risk_level',
    'composite_risk', 'risk_factor_count'
]

available_key_columns = [col for col in key_columns if col in df_clean.columns]
df_clean[available_key_columns].to_csv('output/enhanced_api_data.csv', index=False)

print('\n' + '=' * 80)
print('ENHANCED MODEL TRAINING COMPLETE!')
print('=' * 80)
print('✓ Created enhanced features for fraud detection')
print('✓ Trained multiple anomaly detection models')
print('✓ Created ensemble model for improved performance')
print('✓ Saved models and results to output directory')
print('=' * 80)
