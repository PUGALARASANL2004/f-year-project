"""
Configuration file for EV Battery Performance Forecasting System
Contains all hyperparameters, paths, and model settings
"""

import os
import torch

# ============================================================================
# PATHS
# ============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'datasets')
CHECKPOINT_DIR = os.path.join(BASE_DIR, 'checkpoints')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')

# Dataset URLs
NASA_DATASET_URL = "https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostic-data-repository/"
OXFORD_DATASET_URL = "https://ora.ox.ac.uk/objects/uuid:03ba4b01-cfed-46d3-9b1a-7d4a7bdf6fac"

# ============================================================================
# DEVICE CONFIGURATION
# ============================================================================
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
NUM_WORKERS = 4
PIN_MEMORY = True if torch.cuda.is_available() else False

# ============================================================================
# DATA PREPROCESSING
# ============================================================================
SEQUENCE_LENGTH = 100  # Number of timesteps in each sequence
PREDICTION_HORIZON = 20  # How many steps ahead to predict
TRAIN_SPLIT = 0.7
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15

# Feature columns
FEATURE_COLUMNS = ['voltage', 'current', 'temperature', 'cycle_count']
TARGET_COLUMNS = ['soc', 'soh', 'rul']

# Normalization
NORMALIZE_METHOD = 'minmax'  # 'minmax' or 'standard'

# ============================================================================
# GAN CONFIGURATION
# ============================================================================
GAN_CONFIG = {
    'latent_dim': 128,
    'hidden_dim': 256,
    'num_layers': 3,
    'dropout': 0.2,
    'learning_rate_g': 0.0002,
    'learning_rate_d': 0.0001,
    'beta1': 0.5,
    'beta2': 0.999,
    'batch_size': 64,
    'epochs': 200,
    'critic_iterations': 5,
    'lambda_gp': 10,  # Gradient penalty coefficient
    'lambda_physics': 0.5,  # Physics-informed loss weight
}

# ============================================================================
# VAE CONFIGURATION
# ============================================================================
VAE_CONFIG = {
    'latent_dim': 64,
    'hidden_dim': 256,
    'num_layers': 2,
    'dropout': 0.2,
    'learning_rate': 0.001,
    'beta': 1.0,  # KL divergence weight (beta-VAE)
    'batch_size': 64,
    'epochs': 150,
}

# ============================================================================
# LSTM FORECASTER CONFIGURATION
# ============================================================================
LSTM_CONFIG = {
    'input_dim': len(FEATURE_COLUMNS),
    'hidden_dim': 128,
    'num_layers': 3,
    'output_dim': len(TARGET_COLUMNS),
    'dropout': 0.3,
    'bidirectional': True,
    'attention': True,
    'learning_rate': 0.001,
    'batch_size': 32,
    'epochs': 100,
    'weight_decay': 1e-5,
}

# ============================================================================
# TRANSFORMER FORECASTER CONFIGURATION
# ============================================================================
TRANSFORMER_CONFIG = {
    'input_dim': len(FEATURE_COLUMNS),
    'd_model': 128,
    'nhead': 8,
    'num_encoder_layers': 4,
    'num_decoder_layers': 4,
    'dim_feedforward': 512,
    'dropout': 0.1,
    'output_dim': len(TARGET_COLUMNS),
    'learning_rate': 0.0001,
    'batch_size': 32,
    'epochs': 100,
    'warmup_steps': 4000,
}

# ============================================================================
# TRAINING CONFIGURATION
# ============================================================================
TRAINING_CONFIG = {
    'early_stopping_patience': 15,
    'lr_scheduler': 'ReduceLROnPlateau',
    'lr_patience': 5,
    'lr_factor': 0.5,
    'gradient_clip': 1.0,
    'save_frequency': 10,  # Save checkpoint every N epochs
    'log_frequency': 100,  # Log metrics every N batches
}

# ============================================================================
# SYNTHETIC DATA GENERATION
# ============================================================================
SYNTHETIC_CONFIG = {
    'num_samples': 1000,  # Number of synthetic sequences to generate
    'augmentation_ratio': 0.5,  # Ratio of synthetic to real data
    'temperature_range': (15, 45),  # Celsius
    'current_range': (-5, 5),  # Amperes
    'voltage_range': (2.5, 4.2),  # Volts
}

# ============================================================================
# EVALUATION METRICS
# ============================================================================
METRICS = ['mae', 'rmse', 'mape', 'r2']
UNCERTAINTY_QUANTILES = [0.05, 0.95]  # For prediction intervals

# ============================================================================
# VISUALIZATION
# ============================================================================
VIZ_CONFIG = {
    'figure_size': (12, 6),
    'dpi': 100,
    'style': 'seaborn-v0_8-darkgrid',
    'color_palette': 'husl',
}

# ============================================================================
# RANDOM SEEDS (for reproducibility)
# ============================================================================
RANDOM_SEED = 42
torch.manual_seed(RANDOM_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)
