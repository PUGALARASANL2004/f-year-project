"""
Training script for forecasting models (LSTM/Transformer)
Trains on hybrid real + synthetic battery data
"""

import os
import sys
import torch
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.forecasting.lstm_forecaster import LSTMForecasterSystem
from models.forecasting.transformer_forecaster import TransformerForecasterSystem
from data.data_loader import BatteryDataLoader
from data.preprocessor import BatteryPreprocessor, create_dataloaders
from utils.utils import setup_logging, save_checkpoint, EarlyStopping, save_metrics
from config import (LSTM_CONFIG, TRANSFORMER_CONFIG, FEATURE_COLUMNS, 
                   TARGET_COLUMNS, CHECKPOINT_DIR, RESULTS_DIR, TRAINING_CONFIG)


def train_forecaster(model_type='lstm', use_synthetic=False, num_epochs=100):
    """
    Train forecasting model
    
    Args:
        model_type: 'lstm' or 'transformer'
        use_synthetic: Whether to use synthetic data augmentation
        num_epochs: Number of training epochs
    """
    # Setup
    logger = setup_logging(log_name=f'train_{model_type}.log')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Training {model_type.upper()} on device: {device}")
    
    # Load data
    logger.info("Loading battery data...")
    data_loader = BatteryDataLoader()
    
    # Load multiple batteries for better generalization
    all_data = []
    for battery_id in ['B0005', 'B0006', 'B0007']:
        df = data_loader.load_nasa_battery_data(battery_id)
        all_data.append(df)
    
    import pandas as pd
    df = pd.concat(all_data, ignore_index=True)
    logger.info(f"Loaded {len(df)} total samples from {len(all_data)} batteries")
    
    # Preprocess
    logger.info("Preprocessing data...")
    preprocessor = BatteryPreprocessor(sequence_length=100, prediction_horizon=20)
    train_df, val_df, test_df = preprocessor.split_data(df)
    
    preprocessor.fit_scalers(train_df, FEATURE_COLUMNS, TARGET_COLUMNS)
    train_df_norm = preprocessor.normalize(train_df, FEATURE_COLUMNS, TARGET_COLUMNS)
    val_df_norm = preprocessor.normalize(val_df, FEATURE_COLUMNS, TARGET_COLUMNS)
    test_df_norm = preprocessor.normalize(test_df, FEATURE_COLUMNS, TARGET_COLUMNS)
    
    # Create sequences
    X_train, y_train = preprocessor.create_sequences(train_df_norm, FEATURE_COLUMNS, TARGET_COLUMNS)
    X_val, y_val = preprocessor.create_sequences(val_df_norm, FEATURE_COLUMNS, TARGET_COLUMNS)
    X_test, y_test = preprocessor.create_sequences(test_df_norm, FEATURE_COLUMNS, TARGET_COLUMNS)
    
    # Add synthetic data if requested
    if use_synthetic:
        logger.info("Loading synthetic data...")
        synthetic_path = os.path.join(RESULTS_DIR, 'gan_samples_epoch_50.npy')
        
        if os.path.exists(synthetic_path):
            synthetic_data = np.load(synthetic_path)
            
            # Create synthetic targets (simplified - in practice, use VAE or separate model)
            synthetic_targets = np.random.rand(len(synthetic_data), 3) * 100
            
            # Augment training data
            X_train = np.concatenate([X_train, synthetic_data], axis=0)
            y_train = np.concatenate([y_train, synthetic_targets], axis=0)
            
            logger.info(f"Added {len(synthetic_data)} synthetic samples")
        else:
            logger.warning(f"Synthetic data not found at {synthetic_path}")
    
    logger.info(f"Training samples: {len(X_train)}")
    logger.info(f"Validation samples: {len(X_val)}")
    logger.info(f"Test samples: {len(X_test)}")
    
    # Create dataloaders
    batch_size = LSTM_CONFIG['batch_size'] if model_type == 'lstm' else TRANSFORMER_CONFIG['batch_size']
    train_loader, val_loader, test_loader = create_dataloaders(
        X_train, y_train, X_val, y_val, X_test, y_test,
        batch_size=batch_size
    )
    
    # Initialize model
    logger.info(f"Initializing {model_type.upper()} model...")
    if model_type == 'lstm':
        forecaster = LSTMForecasterSystem(LSTM_CONFIG, device=device)
    else:
        forecaster = TransformerForecasterSystem(TRANSFORMER_CONFIG, device=device)
    
    # Training loop
    logger.info("Starting training...")
    early_stopping = EarlyStopping(
        patience=TRAINING_CONFIG['early_stopping_patience'],
        mode='min'
    )
    
    history = {
        'train_loss': [],
        'val_loss': [],
        'val_metrics': []
    }
    
    best_val_loss = float('inf')
    
    for epoch in range(num_epochs):
        # Train
        train_loss = forecaster.train_epoch(train_loader)
        
        # Validate
        val_loss, val_metrics = forecaster.evaluate(val_loader)
        
        # Track history
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_metrics'].append(val_metrics)
        
        logger.info(f"Epoch {epoch+1}/{num_epochs}")
        logger.info(f"  Train Loss: {train_loss:.4f}")
        logger.info(f"  Val Loss: {val_loss:.4f}")
        logger.info(f"  Val Metrics: SOC MAE={val_metrics['soc_mae']:.2f}, "
                   f"SOH MAE={val_metrics['soh_mae']:.2f}, "
                   f"RUL MAE={val_metrics['rul_mae']:.2f}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            checkpoint_path = os.path.join(CHECKPOINT_DIR, f'{model_type}_best.pt')
            save_checkpoint(forecaster.model, forecaster.optimizer, epoch, val_loss, checkpoint_path)
            logger.info(f"  ✓ New best model saved (val_loss={val_loss:.4f})")
        
        # Early stopping
        if early_stopping(val_loss):
            logger.info(f"Early stopping triggered at epoch {epoch+1}")
            break
    
    # Final evaluation on test set
    logger.info("Evaluating on test set...")
    test_loss, test_metrics = forecaster.evaluate(test_loader)
    
    logger.info(f"Test Loss: {test_loss:.4f}")
    logger.info(f"Test Metrics:")
    for metric, value in test_metrics.items():
        logger.info(f"  {metric}: {value:.4f}")
    
    # Save metrics
    final_metrics = {
        'test_loss': test_loss,
        'test_metrics': test_metrics,
        'best_val_loss': best_val_loss,
        'history': history
    }
    
    metrics_path = os.path.join(RESULTS_DIR, f'{model_type}_metrics.json')
    save_metrics(final_metrics, metrics_path)
    
    # Plot training history
    plot_training_history(history, model_type)
    
    logger.info("Training completed!")
    
    return forecaster, history


def plot_training_history(history, model_type):
    """
    Plot training history
    
    Args:
        history: Dictionary of training metrics
        model_type: Model type name
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Loss curves
    axes[0, 0].plot(history['train_loss'], label='Train')
    axes[0, 0].plot(history['val_loss'], label='Validation')
    axes[0, 0].set_title('Loss Curves')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # SOC MAE
    soc_mae = [m['soc_mae'] for m in history['val_metrics']]
    axes[0, 1].plot(soc_mae, color='green')
    axes[0, 1].set_title('SOC MAE')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('MAE (%)')
    axes[0, 1].grid(True)
    
    # SOH MAE
    soh_mae = [m['soh_mae'] for m in history['val_metrics']]
    axes[1, 0].plot(soh_mae, color='orange')
    axes[1, 0].set_title('SOH MAE')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('MAE (%)')
    axes[1, 0].grid(True)
    
    # RUL MAE
    rul_mae = [m['rul_mae'] for m in history['val_metrics']]
    axes[1, 1].plot(rul_mae, color='red')
    axes[1, 1].set_title('RUL MAE')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('MAE (cycles)')
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    
    plot_path = os.path.join(RESULTS_DIR, f'{model_type}_training_history.png')
    os.makedirs(RESULTS_DIR, exist_ok=True)
    plt.savefig(plot_path, dpi=150)
    print(f"✓ Training history saved to {plot_path}")
    plt.close()


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Train battery forecasting model')
    parser.add_argument('--model', type=str, default='lstm', choices=['lstm', 'transformer'],
                       help='Model type to train')
    parser.add_argument('--use_synthetic', action='store_true',
                       help='Use synthetic data augmentation')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs')
    
    args = parser.parse_args()
    
    print("\n" + "="*70)
    print(f"TRAINING {args.model.upper()} FORECASTER")
    print("="*70 + "\n")
    
    forecaster, history = train_forecaster(
        model_type=args.model,
        use_synthetic=args.use_synthetic,
        num_epochs=args.epochs
    )
    
    print("\n" + "="*70)
    print("TRAINING COMPLETED")
    print("="*70)
