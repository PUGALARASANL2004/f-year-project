"""
Comprehensive training script for all models with different datasets
This script trains GAN, VAE, LSTM, and Transformer models on multiple battery datasets
"""

import os
import sys
import json
import numpy as np
import torch
from datetime import datetime

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data.data_loader import BatteryDataLoader
from data.preprocessor import BatteryPreprocessor, create_dataloaders
from training.train_gan import train_gan
from training.train_forecaster import train_forecaster
from models.generative.battery_gan import BatteryGAN
from models.generative.battery_vae import BatteryVAE
from models.forecasting.lstm_forecaster import LSTMForecasterSystem
from models.forecasting.transformer_forecaster import TransformerForecasterSystem
from evaluation.metrics import compute_all_metrics
from visualization.plot_utils import plot_predictions, plot_time_series_forecast
from config import (GAN_CONFIG, VAE_CONFIG, LSTM_CONFIG, TRANSFORMER_CONFIG,
                   FEATURE_COLUMNS, TARGET_COLUMNS, CHECKPOINT_DIR, RESULTS_DIR)


class ComprehensiveTrainer:
    """
    Trains all models on multiple datasets with different configurations
    """
    
    def __init__(self, output_dir='training_results'):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"\n🖥️  Using device: {self.device}")
        
        if torch.cuda.is_available():
            print(f"   GPU: {torch.cuda.get_device_name(0)}")
            print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        
        self.results = {
            'timestamp': datetime.now().isoformat(),
            'device': str(self.device),
            'datasets': {},
            'models': {}
        }
    
    def load_datasets(self, battery_ids=['B0005', 'B0006', 'B0007', 'B0018']):
        """
        Load multiple NASA battery datasets
        """
        print("\n" + "="*70)
        print("📊 LOADING DATASETS")
        print("="*70)
        
        loader = BatteryDataLoader()
        datasets = {}
        
        for battery_id in battery_ids:
            print(f"\nLoading {battery_id}...")
            df = loader.load_nasa_battery_data(battery_id)
            datasets[battery_id] = df
            
            info = loader.get_dataset_info(df)
            print(f"  ✓ Loaded {len(df)} samples")
            print(f"    Cycles: {info['num_cycles']}")
            print(f"    Capacity fade: {info['capacity_fade']:.2f}%")
            
            self.results['datasets'][battery_id] = {
                'num_samples': len(df),
                'num_cycles': info['num_cycles'],
                'capacity_fade': info['capacity_fade']
            }
        
        return datasets
    
    def train_gan_model(self, dataset, battery_id, epochs=30):
        """
        Train GAN model on specific dataset
        """
        print("\n" + "="*70)
        print(f"🤖 TRAINING GAN MODEL - {battery_id}")
        print("="*70)
        
        # Prepare data
        preprocessor = BatteryPreprocessor()
        train_df, val_df, test_df = preprocessor.split_data(dataset)
        
        preprocessor.fit_scalers(train_df, FEATURE_COLUMNS, TARGET_COLUMNS)
        train_df_norm = preprocessor.normalize(train_df, FEATURE_COLUMNS, TARGET_COLUMNS)
        
        X_train, y_train = preprocessor.create_sequences(
            train_df_norm, FEATURE_COLUMNS, TARGET_COLUMNS
        )
        
        # Train GAN
        config = GAN_CONFIG.copy()
        config['epochs'] = epochs
        
        gan, history = train_gan(config, X_train=X_train)
        
        # Save checkpoint
        checkpoint_path = os.path.join(
            CHECKPOINT_DIR, f'gan_{battery_id.lower()}_final.pt'
        )
        torch.save({
            'model_state_dict': gan.generator.state_dict(),
            'config': config,
            'battery_id': battery_id
        }, checkpoint_path)
        
        print(f"\n✓ GAN model saved to {checkpoint_path}")
        
        # Generate synthetic samples
        num_samples = 500
        synthetic_data = gan.generate_samples(num_samples)
        
        synthetic_path = os.path.join(
            self.output_dir, f'synthetic_{battery_id.lower()}_{num_samples}.npy'
        )
        np.save(synthetic_path, synthetic_data)
        
        print(f"✓ Generated {num_samples} synthetic samples")
        print(f"  Saved to {synthetic_path}")
        
        self.results['models'][f'GAN_{battery_id}'] = {
            'epochs': epochs,
            'final_loss': history['g_loss'][-1] if history['g_loss'] else None,
            'checkpoint': checkpoint_path,
            'synthetic_samples': num_samples
        }
        
        return gan, synthetic_data
    
    def train_vae_model(self, dataset, battery_id, epochs=30):
        """
        Train VAE model on specific dataset
        """
        print("\n" + "="*70)
        print(f"🧬 TRAINING VAE MODEL - {battery_id}")
        print("="*70)
        
        # Prepare data
        preprocessor = BatteryPreprocessor()
        train_df, val_df, test_df = preprocessor.split_data(dataset)
        
        preprocessor.fit_scalers(train_df, FEATURE_COLUMNS, TARGET_COLUMNS)
        train_df_norm = preprocessor.normalize(train_df, FEATURE_COLUMNS, TARGET_COLUMNS)
        
        X_train, y_train = preprocessor.create_sequences(
            train_df_norm, FEATURE_COLUMNS, TARGET_COLUMNS
        )
        
        # Initialize VAE
        config = VAE_CONFIG.copy()
        config['epochs'] = epochs
        config['input_dim'] = X_train.shape[2]
        config['sequence_length'] = X_train.shape[1]
        
        vae = BatteryVAE(config, device=self.device)
        
        # Simple training loop
        from torch.utils.data import TensorDataset, DataLoader
        
        train_dataset = TensorDataset(torch.FloatTensor(X_train))
        train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True)
        
        optimizer = torch.optim.Adam(vae.parameters(), lr=config['learning_rate'])
        
        print(f"Training for {epochs} epochs...")
        for epoch in range(epochs):
            total_loss = 0
            for batch_idx, (data,) in enumerate(train_loader):
                data = data.to(self.device)
                
                optimizer.zero_grad()
                recon_batch, mu, logvar = vae(data)
                loss = vae.loss_function(recon_batch, data, mu, logvar)
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
            
            avg_loss = total_loss / len(train_loader)
            if (epoch + 1) % 10 == 0:
                print(f"  Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f}")
        
        # Save checkpoint
        checkpoint_path = os.path.join(
            CHECKPOINT_DIR, f'vae_{battery_id.lower()}_final.pt'
        )
        torch.save({
            'model_state_dict': vae.state_dict(),
            'config': config,
            'battery_id': battery_id
        }, checkpoint_path)
        
        print(f"\n✓ VAE model saved to {checkpoint_path}")
        
        self.results['models'][f'VAE_{battery_id}'] = {
            'epochs': epochs,
            'final_loss': avg_loss,
            'checkpoint': checkpoint_path
        }
        
        return vae
    
    def train_lstm_model(self, dataset, battery_id, epochs=50, use_synthetic=False):
        """
        Train LSTM forecaster on specific dataset
        """
        print("\n" + "="*70)
        print(f"📈 TRAINING LSTM FORECASTER - {battery_id}")
        if use_synthetic:
            print("   (with synthetic data augmentation)")
        print("="*70)
        
        # Train using the existing training function
        forecaster, history = train_forecaster(
            model_type='lstm',
            battery_id=battery_id,
            use_synthetic=use_synthetic,
            num_epochs=epochs
        )
        
        # Evaluate on test set
        preprocessor = BatteryPreprocessor()
        train_df, val_df, test_df = preprocessor.split_data(dataset)
        
        preprocessor.fit_scalers(train_df, FEATURE_COLUMNS, TARGET_COLUMNS)
        test_df_norm = preprocessor.normalize(test_df, FEATURE_COLUMNS, TARGET_COLUMNS)
        
        X_test, y_test = preprocessor.create_sequences(
            test_df_norm, FEATURE_COLUMNS, TARGET_COLUMNS
        )
        
        forecaster.model.eval()
        X_test_tensor = torch.FloatTensor(X_test).to(self.device)
        
        with torch.no_grad():
            y_pred = forecaster.model(X_test_tensor)
        
        y_pred_denorm = preprocessor.denormalize_targets(y_pred.cpu().numpy())
        y_test_denorm = preprocessor.denormalize_targets(y_test)
        
        metrics = compute_all_metrics(y_test_denorm, y_pred_denorm)
        
        print("\n📊 Test Metrics:")
        for metric, value in metrics.items():
            print(f"  {metric:20s}: {value:8.4f}")
        
        model_key = f"LSTM_{battery_id}{'_synthetic' if use_synthetic else ''}"
        self.results['models'][model_key] = {
            'epochs': epochs,
            'use_synthetic': use_synthetic,
            'metrics': metrics,
            'checkpoint': os.path.join(CHECKPOINT_DIR, f'lstm_{battery_id.lower()}_best.pt')
        }
        
        return forecaster, metrics
    
    def train_transformer_model(self, dataset, battery_id, epochs=50):
        """
        Train Transformer forecaster on specific dataset
        """
        print("\n" + "="*70)
        print(f"🔮 TRAINING TRANSFORMER FORECASTER - {battery_id}")
        print("="*70)
        
        # Train using the existing training function
        forecaster, history = train_forecaster(
            model_type='transformer',
            battery_id=battery_id,
            use_synthetic=False,
            num_epochs=epochs
        )
        
        # Evaluate on test set
        preprocessor = BatteryPreprocessor()
        train_df, val_df, test_df = preprocessor.split_data(dataset)
        
        preprocessor.fit_scalers(train_df, FEATURE_COLUMNS, TARGET_COLUMNS)
        test_df_norm = preprocessor.normalize(test_df, FEATURE_COLUMNS, TARGET_COLUMNS)
        
        X_test, y_test = preprocessor.create_sequences(
            test_df_norm, FEATURE_COLUMNS, TARGET_COLUMNS
        )
        
        forecaster.model.eval()
        X_test_tensor = torch.FloatTensor(X_test).to(self.device)
        
        with torch.no_grad():
            y_pred = forecaster.model(X_test_tensor)
        
        y_pred_denorm = preprocessor.denormalize_targets(y_pred.cpu().numpy())
        y_test_denorm = preprocessor.denormalize_targets(y_test)
        
        metrics = compute_all_metrics(y_test_denorm, y_pred_denorm)
        
        print("\n📊 Test Metrics:")
        for metric, value in metrics.items():
            print(f"  {metric:20s}: {value:8.4f}")
        
        self.results['models'][f'Transformer_{battery_id}'] = {
            'epochs': epochs,
            'metrics': metrics,
            'checkpoint': os.path.join(CHECKPOINT_DIR, f'transformer_{battery_id.lower()}_best.pt')
        }
        
        return forecaster, metrics
    
    def save_results(self):
        """
        Save training results to JSON
        """
        results_path = os.path.join(self.output_dir, 'training_results.json')
        with open(results_path, 'w') as f:
            json.dump(self.results, f, indent=2)
        
        print(f"\n✓ Results saved to {results_path}")
        
        # Print summary
        print("\n" + "="*70)
        print("📊 TRAINING SUMMARY")
        print("="*70)
        print(f"\nTotal datasets: {len(self.results['datasets'])}")
        print(f"Total models trained: {len(self.results['models'])}")
        
        print("\n🏆 Best Performing Models:")
        
        # Find best LSTM
        lstm_models = {k: v for k, v in self.results['models'].items() if 'LSTM' in k and 'metrics' in v}
        if lstm_models:
            best_lstm = min(lstm_models.items(), key=lambda x: x[1]['metrics'].get('Overall_MAE', float('inf')))
            print(f"\n  LSTM: {best_lstm[0]}")
            print(f"    MAE: {best_lstm[1]['metrics']['Overall_MAE']:.4f}")
            print(f"    RMSE: {best_lstm[1]['metrics']['Overall_RMSE']:.4f}")
        
        # Find best Transformer
        trans_models = {k: v for k, v in self.results['models'].items() if 'Transformer' in k and 'metrics' in v}
        if trans_models:
            best_trans = min(trans_models.items(), key=lambda x: x[1]['metrics'].get('Overall_MAE', float('inf')))
            print(f"\n  Transformer: {best_trans[0]}")
            print(f"    MAE: {best_trans[1]['metrics']['Overall_MAE']:.4f}")
            print(f"    RMSE: {best_trans[1]['metrics']['Overall_RMSE']:.4f}")


def main():
    """
    Main training pipeline
    """
    print("\n" + "="*70)
    print("🚀 COMPREHENSIVE MODEL TRAINING PIPELINE")
    print("="*70)
    
    trainer = ComprehensiveTrainer()
    
    # Load datasets
    datasets = trainer.load_datasets(['B0005', 'B0006'])  # Start with 2 datasets
    
    # Train models on each dataset
    for battery_id, dataset in datasets.items():
        print(f"\n\n{'='*70}")
        print(f"🔋 TRAINING ON DATASET: {battery_id}")
        print(f"{'='*70}")
        
        # 1. Train GAN (lightweight - 30 epochs)
        try:
            trainer.train_gan_model(dataset, battery_id, epochs=30)
        except Exception as e:
            print(f"⚠️  GAN training failed: {e}")
        
        # 2. Train VAE (lightweight - 30 epochs)
        try:
            trainer.train_vae_model(dataset, battery_id, epochs=30)
        except Exception as e:
            print(f"⚠️  VAE training failed: {e}")
        
        # 3. Train LSTM without synthetic data
        try:
            trainer.train_lstm_model(dataset, battery_id, epochs=50, use_synthetic=False)
        except Exception as e:
            print(f"⚠️  LSTM training failed: {e}")
        
        # 4. Train LSTM with synthetic data
        try:
            trainer.train_lstm_model(dataset, battery_id, epochs=50, use_synthetic=True)
        except Exception as e:
            print(f"⚠️  LSTM (synthetic) training failed: {e}")
        
        # 5. Train Transformer
        try:
            trainer.train_transformer_model(dataset, battery_id, epochs=50)
        except Exception as e:
            print(f"⚠️  Transformer training failed: {e}")
    
    # Save results
    trainer.save_results()
    
    print("\n" + "="*70)
    print("✅ TRAINING PIPELINE COMPLETED!")
    print("="*70)
    print(f"\nCheckpoints saved in: {CHECKPOINT_DIR}")
    print(f"Results saved in: {trainer.output_dir}")


if __name__ == '__main__':
    main()
