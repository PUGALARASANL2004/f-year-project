"""
Main script to train forecasting models and generate predictions
"""

import os
import sys
import argparse
import numpy as np
import torch

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from training.train_forecaster import train_forecaster
from models.forecasting.lstm_forecaster import LSTMForecasterSystem
from models.forecasting.transformer_forecaster import TransformerForecasterSystem
from data.data_loader import BatteryDataLoader
from data.preprocessor import BatteryPreprocessor, create_dataloaders
from evaluation.metrics import compute_all_metrics
from visualization.plot_utils import plot_predictions, plot_time_series_forecast
from config import (LSTM_CONFIG, TRANSFORMER_CONFIG, FEATURE_COLUMNS, 
                   TARGET_COLUMNS, CHECKPOINT_DIR, RESULTS_DIR)


def main():
    parser = argparse.ArgumentParser(description='Train and evaluate battery forecasting models')
    parser.add_argument('--model', type=str, default='lstm', choices=['lstm', 'transformer'],
                       help='Model type to use')
    parser.add_argument('--train', action='store_true', help='Train the model')
    parser.add_argument('--evaluate', action='store_true', help='Evaluate the model')
    parser.add_argument('--use_synthetic', action='store_true',
                       help='Use synthetic data augmentation')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs')
    parser.add_argument('--checkpoint', type=str, default=None,
                       help='Path to checkpoint to load')
    
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if args.train:
        print("\n" + "="*70)
        print(f"TRAINING {args.model.upper()} FORECASTER")
        print("="*70 + "\n")
        
        forecaster, history = train_forecaster(
            model_type=args.model,
            use_synthetic=args.use_synthetic,
            num_epochs=args.epochs
        )
        
        print("\n✓ Training completed")
    
    if args.evaluate:
        print("\n" + "="*70)
        print(f"EVALUATING {args.model.upper()} FORECASTER")
        print("="*70 + "\n")
        
        # Load data
        print("Loading data...")
        loader = BatteryDataLoader()
        df = loader.load_nasa_battery_data('B0005')
        
        # Preprocess
        preprocessor = BatteryPreprocessor(sequence_length=100, prediction_horizon=20)
        train_df, val_df, test_df = preprocessor.split_data(df)
        
        preprocessor.fit_scalers(train_df, FEATURE_COLUMNS, TARGET_COLUMNS)
        test_df_norm = preprocessor.normalize(test_df, FEATURE_COLUMNS, TARGET_COLUMNS)
        
        X_test, y_test = preprocessor.create_sequences(test_df_norm, FEATURE_COLUMNS, TARGET_COLUMNS)
        
        # Initialize model
        if args.model == 'lstm':
            forecaster = LSTMForecasterSystem(LSTM_CONFIG, device=device)
        else:
            forecaster = TransformerForecasterSystem(TRANSFORMER_CONFIG, device=device)
        
        # Load checkpoint
        checkpoint_path = args.checkpoint if args.checkpoint else \
                         os.path.join(CHECKPOINT_DIR, f'{args.model}_best.pt')
        
        if os.path.exists(checkpoint_path):
            checkpoint = torch.load(checkpoint_path, map_location=device)
            forecaster.model.load_state_dict(checkpoint['model_state_dict'])
            print(f"✓ Loaded checkpoint from {checkpoint_path}")
        else:
            print(f"⚠ No checkpoint found at {checkpoint_path}")
            return
        
        # Evaluate
        forecaster.model.eval()
        
        X_test_tensor = torch.FloatTensor(X_test).to(device)
        y_test_tensor = torch.FloatTensor(y_test).to(device)
        
        with torch.no_grad():
            y_pred = forecaster.model(X_test_tensor)
        
        # Denormalize predictions
        y_pred_denorm = preprocessor.denormalize_targets(y_pred.cpu().numpy())
        y_test_denorm = preprocessor.denormalize_targets(y_test)
        
        # Compute metrics
        metrics = compute_all_metrics(y_test_denorm, y_pred_denorm)
        
        print("\n" + "="*70)
        print("EVALUATION RESULTS")
        print("="*70)
        
        for metric, value in metrics.items():
            print(f"{metric:20s}: {value:8.4f}")
        
        # Visualize predictions
        print("\nGenerating visualizations...")
        
        viz_dir = os.path.join(RESULTS_DIR, 'visualizations')
        os.makedirs(viz_dir, exist_ok=True)
        
        # Prediction scatter plots
        plot_predictions(
            y_test_denorm,
            y_pred_denorm,
            save_path=os.path.join(viz_dir, f'{args.model}_predictions.png')
        )
        
        # Time series forecasts
        for task_idx, task_name in enumerate(['SOC', 'SOH', 'RUL']):
            plot_time_series_forecast(
                np.arange(len(y_test_denorm[:100])),
                y_test_denorm[:100, task_idx],
                y_pred_denorm[:100, task_idx],
                task_name=task_name,
                save_path=os.path.join(viz_dir, f'{args.model}_{task_name.lower()}_forecast.png')
            )
        
        print(f"✓ Visualizations saved to {viz_dir}")
    
    if not args.train and not args.evaluate:
        print("Please specify --train or --evaluate (or both)")
        parser.print_help()


if __name__ == '__main__':
    main()
