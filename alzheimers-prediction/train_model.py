"""
Script to train the Alzheimer's prediction model
Run this ONCE to create the model files
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import os

# Set random seed for reproducibility
np.random.seed(42)

print("Step 1: Creating synthetic dataset...")
n_samples = 500

# Create patient data
data = {
    'Age': np.random.randint(60, 96, n_samples),
    'Gender': np.random.choice(['M', 'F'], n_samples),
    'EDUC': np.random.randint(6, 23, n_samples),
    'SES': np.random.randint(1, 6, n_samples),
    'MMSE': np.random.randint(4, 31, n_samples),
    'CDR': np.random.choice([0, 0.5, 1, 2], n_samples, p=[0.4, 0.3, 0.2, 0.1]),
    'eTIV': np.random.randint(1100, 2000, n_samples),
    'nWBV': np.random.uniform(0.6, 0.85, n_samples),
    'ASF': np.random.uniform(0.8, 1.6, n_samples)
}

df = pd.DataFrame(data)
df['Dementia_Class'] = df['CDR'].apply(lambda x: 0 if x == 0 else 1)

# Add realistic correlations
for idx, row in df.iterrows():
    if row['Age'] > 80 and row['MMSE'] < 24:
        df.at[idx, 'Dementia_Class'] = 1
    if row['Age'] < 70 and row['MMSE'] > 27:
        df.at[idx, 'Dementia_Class'] = 0
    if row['nWBV'] < 0.7:
        df.at[idx, 'Dementia_Class'] = 1

print(f"Dataset created: {df.shape[0]} samples")
print(f"Class distribution:\n{df['Dementia_Class'].value_counts()}")

print("\nStep 2: Preprocessing data...")
df['Gender_Numeric'] = df['Gender'].map({'M': 1, 'F': 0})

feature_columns = ['Age', 'Gender_Numeric', 'EDUC', 'SES', 'MMSE', 'CDR', 'eTIV', 'nWBV', 'ASF']
X = df[feature_columns]
y = df['Dementia_Class']

print("\nStep 3: Splitting data (80% train, 20% test)...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Training samples: {X_train.shape[0]}")
print(f"Testing samples: {X_test.shape[0]}")

print("\nStep 4: Scaling features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nStep 5: Training Random Forest model...")
rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    class_weight='balanced',
    n_jobs=-1
)

rf_model.fit(X_train_scaled, y_train)
print("Model training completed!")

print("\nStep 6: Evaluating model...")
y_pred = rf_model.predict(X_test_scaled)
y_pred_proba = rf_model.predict_proba(X_test_scaled)

accuracy = accuracy_score(y_test, y_pred)
print(f"\nAccuracy: {accuracy:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['No Dementia', 'Dementia']))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

feature_importance = pd.DataFrame({
    'Feature': feature_columns,
    'Importance': rf_model.feature_importances_
}).sort_values('Importance', ascending=False)
print("\nFeature Importance:")
print(feature_importance)

print("\nStep 7: Saving model files...")
os.makedirs('model', exist_ok=True)

joblib.dump(rf_model, 'model/alzheimer_rf_model.pkl')
print("✓ Model saved: model/alzheimer_rf_model.pkl")

joblib.dump(scaler, 'model/scaler.pkl')
print("✓ Scaler saved: model/scaler.pkl")

joblib.dump(feature_columns, 'model/feature_names.pkl')
print("✓ Feature names saved: model/feature_names.pkl")

print("\n" + "="*60)
print("TRAINING COMPLETE! You can now run: python app.py")
print("="*60)
