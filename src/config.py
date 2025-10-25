"""
Configuration file for AlzPredict
Contains all hyperparameters, paths, and settings
"""

import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SPLITS_DIR = DATA_DIR / "splits"
MODELS_DIR = PROJECT_ROOT / "models"

# Data paths
MRI_RAW_DIR = RAW_DATA_DIR / "mri_scans"
MRI_PROCESSED_DIR = PROCESSED_DATA_DIR / "mri_preprocessed"
CLINICAL_DATA_PATH = RAW_DATA_DIR / "clinical_data.csv"
CLINICAL_PROCESSED_PATH = PROCESSED_DATA_DIR / "clinical_processed.csv"

# Model save paths
TABULAR_MODEL_PATH = MODELS_DIR / "tabular_model.pkl"
CNN_MODEL_PATH = MODELS_DIR / "cnn_model.pth"
FUSION_MODEL_PATH = MODELS_DIR / "fusion_model.pth"

# Class labels
CLASS_NAMES = ['CN', 'MCI', 'AD']  # Cognitively Normal, Mild Cognitive Impairment, Alzheimer's Disease
NUM_CLASSES = len(CLASS_NAMES)

# Clinical features (tabular data)
CLINICAL_FEATURES = [
    'Age', 'Gender', 'Education_Years', 'MMSE',  # Mini-Mental State Examination
    'CDR', 'eTIV', 'nWBV', 'ASF'  # Clinical Dementia Rating, Total Intracranial Volume, etc.
]

# MRI preprocessing parameters
MRI_TARGET_SHAPE = (128, 128, 128)  # Target voxel dimensions for 3D MRI
MRI_SLICE_SHAPE = (128, 128)  # For 2D slice extraction
MRI_NUM_SLICES = 32  # Number of slices to extract for 2D CNN
MRI_NORMALIZATION = 'z-score'  # 'z-score' or 'min-max'

# Model hyperparameters - Tabular
TABULAR_MODEL_TYPE = 'xgboost'  # 'xgboost' or 'randomforest'
XGB_PARAMS = {
    'n_estimators': 200,
    'max_depth': 6,
    'learning_rate': 0.05,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'random_state': 42
}

RF_PARAMS = {
    'n_estimators': 200,
    'max_depth': 10,
    'min_samples_split': 5,
    'min_samples_leaf': 2,
    'random_state': 42
}

# Model hyperparameters - CNN
CNN_TYPE = '3d'  # '2d' or '3d'
CNN_ARCHITECTURE = {
    'in_channels': 1,
    'base_filters': 32,
    'dropout_rate': 0.5
}

# Model hyperparameters - Fusion
FUSION_HIDDEN_DIM = 128
FUSION_DROPOUT = 0.3

# Training parameters
BATCH_SIZE = 8
LEARNING_RATE = 0.001
NUM_EPOCHS = 50
EARLY_STOPPING_PATIENCE = 10
WEIGHT_DECAY = 1e-4

# Data split ratios
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Random seed for reproducibility
RANDOM_SEED = 42

# Device configuration
DEVICE = 'cuda'  # 'cuda' or 'cpu'

# Evaluation metrics
METRICS = ['accuracy', 'precision', 'recall', 'f1', 'auc']

# Explainability
SHAP_BACKGROUND_SIZE = 100  # Number of background samples for SHAP
GRADCAM_TARGET_LAYER = 'layer4'  # Target layer for Grad-CAM

# Create directories if they don't exist
for dir_path in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, SPLITS_DIR, 
                 MODELS_DIR, MRI_RAW_DIR, MRI_PROCESSED_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)