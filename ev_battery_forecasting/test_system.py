"""
Quick test script to verify the installation and basic functionality
"""

import sys
import os

# Add project to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

print("\n" + "="*70)
print("TESTING EV BATTERY FORECASTING SYSTEM")
print("="*70 + "\n")

# Test 1: Import core modules
print("Test 1: Importing core modules...")
try:
    import torch
    import numpy as np
    import pandas as pd
    from config import GAN_CONFIG, LSTM_CONFIG, TRANSFORMER_CONFIG
    from data.data_loader import BatteryDataLoader
    from data.preprocessor import BatteryPreprocessor
    from models.generative.battery_gan import BatteryGAN
    from models.generative.battery_vae import BatteryVAE
    from models.forecasting.lstm_forecaster import LSTMForecasterSystem
    from models.forecasting.transformer_forecaster import TransformerForecasterSystem
    print("✓ All imports successful")
except Exception as e:
    print(f"✗ Import failed: {e}")
    sys.exit(1)

# Test 2: Check device
print("\nTest 2: Checking compute device...")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"✓ Using device: {device}")
if torch.cuda.is_available():
    print(f"  GPU: {torch.cuda.get_device_name(0)}")

# Test 3: Load synthetic data
print("\nTest 3: Loading synthetic battery data...")
try:
    loader = BatteryDataLoader()
    df = loader.load_nasa_battery_data('B0005')
    print(f"✓ Loaded {len(df)} samples")
    print(f"  Columns: {list(df.columns)}")
except Exception as e:
    print(f"✗ Data loading failed: {e}")
    sys.exit(1)

# Test 4: Preprocessing
print("\nTest 4: Testing preprocessing pipeline...")
try:
    preprocessor = BatteryPreprocessor(sequence_length=50, prediction_horizon=10)
    train_df, val_df, test_df = preprocessor.split_data(df)
    
    feature_cols = ['voltage', 'current', 'temperature', 'cycle_count']
    target_cols = ['soc', 'soh', 'rul']
    
    preprocessor.fit_scalers(train_df, feature_cols, target_cols)
    train_df_norm = preprocessor.normalize(train_df, feature_cols, target_cols)
    
    X_train, y_train = preprocessor.create_sequences(train_df_norm, feature_cols, target_cols)
    print(f"✓ Created sequences: X={X_train.shape}, y={y_train.shape}")
except Exception as e:
    print(f"✗ Preprocessing failed: {e}")
    sys.exit(1)

# Test 5: GAN initialization
print("\nTest 5: Initializing GAN model...")
try:
    gan = BatteryGAN(GAN_CONFIG, device=device)
    print(f"✓ GAN initialized")
    
    # Test generation
    samples = gan.generate_samples(5)
    print(f"  Generated samples shape: {samples.shape}")
except Exception as e:
    print(f"✗ GAN initialization failed: {e}")
    sys.exit(1)

# Test 6: VAE initialization
print("\nTest 6: Initializing VAE model...")
try:
    from config import VAE_CONFIG
    vae = BatteryVAE(VAE_CONFIG, device=device)
    print(f"✓ VAE initialized")
    
    # Test generation
    samples = vae.generate_samples(5)
    print(f"  Generated samples shape: {samples.shape}")
except Exception as e:
    print(f"✗ VAE initialization failed: {e}")
    sys.exit(1)

# Test 7: LSTM forecaster
print("\nTest 7: Initializing LSTM forecaster...")
try:
    lstm_forecaster = LSTMForecasterSystem(LSTM_CONFIG, device=device)
    print(f"✓ LSTM forecaster initialized")
    
    # Test forward pass
    X_test = torch.FloatTensor(X_train[:4]).to(device)
    predictions = lstm_forecaster.model(X_test)
    print(f"  Predictions shape: {predictions.shape}")
except Exception as e:
    print(f"✗ LSTM initialization failed: {e}")
    sys.exit(1)

# Test 8: Transformer forecaster
print("\nTest 8: Initializing Transformer forecaster...")
try:
    transformer_forecaster = TransformerForecasterSystem(TRANSFORMER_CONFIG, device=device)
    print(f"✓ Transformer forecaster initialized")
    
    # Test forward pass
    predictions = transformer_forecaster.model(X_test)
    print(f"  Predictions shape: {predictions.shape}")
except Exception as e:
    print(f"✗ Transformer initialization failed: {e}")
    sys.exit(1)

# Test 9: Evaluation metrics
print("\nTest 9: Testing evaluation metrics...")
try:
    from evaluation.metrics import compute_all_metrics
    
    y_true = np.random.rand(100, 3) * 100
    y_pred = y_true + np.random.randn(100, 3) * 5
    
    metrics = compute_all_metrics(y_true, y_pred)
    print(f"✓ Metrics computed: {list(metrics.keys())[:3]}...")
except Exception as e:
    print(f"✗ Metrics computation failed: {e}")
    sys.exit(1)

# Test 10: Visualization
print("\nTest 10: Testing visualization utilities...")
try:
    from visualization.plot_utils import plot_predictions
    
    # This will just test the function, not display
    print(f"✓ Visualization utilities loaded")
except Exception as e:
    print(f"✗ Visualization failed: {e}")
    sys.exit(1)

print("\n" + "="*70)
print("ALL TESTS PASSED! ✓")
print("="*70)
print("\nThe system is ready to use!")
print("\nNext steps:")
print("  1. Train GAN: python main_generate.py --train --epochs 30")
print("  2. Generate data: python main_generate.py --generate --num_samples 1000")
print("  3. Train forecaster: python main_forecast.py --model lstm --train --epochs 50")
print("  4. Evaluate: python main_forecast.py --model lstm --evaluate")
print("\n")
