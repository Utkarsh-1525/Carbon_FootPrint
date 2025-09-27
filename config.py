"""
Configuration file for Carbon Footprint ML Project
"""
import os

# Project paths
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw')
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, 'processed')
SYNTHETIC_DATA_DIR = os.path.join(DATA_DIR, 'synthetic')

# Create directories if they don't exist
for directory in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, SYNTHETIC_DATA_DIR]:
    os.makedirs(directory, exist_ok=True)

# Model settings
MODEL_CONFIG = {
    'test_size': 0.2,           # 80% train, 20% test
    'random_state': 42,         # For reproducibility
    'cv_folds': 5              # Cross-validation folds
}

# Synthetic data settings (we'll use this in next step)
SYNTHETIC_DATA_CONFIG = {
    'n_samples': 10000,           # Number of synthetic data points
    'random_state': 42          # For reproducible synthetic data
}



print("✅ Configuration loaded successfully!")
print(f"📁 Data directory: {DATA_DIR}")
print(f"🎯 Model config: {MODEL_CONFIG}")
print(f"📊 Synthetic data config: {SYNTHETIC_DATA_CONFIG}")