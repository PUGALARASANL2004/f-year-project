"""
Simplified Working Demo - Battery Forecasting System
Shows data loading, preprocessing, and model initialization
"""

import os
import sys
import torch
import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

print("\n" + "="*70)
print("BATTERY FORECASTING SYSTEM - QUICK DEMO")
print("="*70 + "\n")

# ============================================================================
# STEP 1: Data Loading & Preprocessing
# ============================================================================
print("STEP 1: Loading and preprocessing battery data...")
print("-"*70)

from data.data_loader import BatteryDataLoader
from data.preprocessor import BatteryPreprocessor

loader = BatteryDataLoader()
df = loader.load_nasa_battery_data('B0005')
print(f"✓ Loaded {len(df)} samples from NASA battery B0005")
print(f"  Columns: {list(df.columns)}")
print(f"  Cycles: {df['cycle'].nunique()}")

preprocessor = BatteryPreprocessor(sequence_length=50, prediction_horizon=10)
train_df, val_df, test_df = preprocessor.split_data(df)

feature_cols = ['voltage', 'current', 'temperature', 'cycle_count']
target_cols = ['soc', 'soh', 'rul']

preprocessor.fit_scalers(train_df, feature_cols, target_cols)
train_df_norm = preprocessor.normalize(train_df, feature_cols, target_cols)

X_train, y_train = preprocessor.create_sequences(train_df_norm, feature_cols, target_cols)

print(f"✓ Training sequences created: {X_train.shape}")
print(f"✓ Training targets: {y_train.shape}\n")

# ============================================================================
# STEP 2: GAN Model Demo
# ============================================================================
print("STEP 2: Demonstrating GAN model...")
print("-"*70)

from models.generative.battery_gan import BatteryGenerator, BatteryDiscriminator

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Initialize generator
generator = BatteryGenerator(
    latent_dim=128,
    hidden_dim=256,
    output_dim=4,
    sequence_length=50,
    num_layers=2,
    dropout=0.2
).to(device)

print(f"✓ Generator initialized")
print(f"  Parameters: {sum(p.numel() for p in generator.parameters()):,}")

# Generate synthetic samples
with torch.no_grad():
    z = torch.randn(10, 128).to(device)
    synthetic_samples = generator(z).cpu().numpy()

print(f"✓ Generated {len(synthetic_samples)} synthetic battery sequences")
print(f"  Shape: {synthetic_samples.shape}\n")

# ============================================================================
# STEP 3: VAE Model Demo
# ============================================================================
print("STEP 3: Demonstrating VAE model...")
print("-"*70)

from models.generative.battery_vae import BatteryEncoder, BatteryDecoder

encoder = BatteryEncoder(
    input_dim=4,
    hidden_dim=256,
    latent_dim=64,
    num_layers=2,
    dropout=0.2
).to(device)

decoder = BatteryDecoder(
    latent_dim=64,
    hidden_dim=256,
    output_dim=4,
    sequence_length=50,
    num_layers=2,
    dropout=0.2
).to(device)

print(f"✓ VAE Encoder initialized")
print(f"  Parameters: {sum(p.numel() for p in encoder.parameters()):,}")
print(f"✓ VAE Decoder initialized")
print(f"  Parameters: {sum(p.numel() for p in decoder.parameters()):,}")

# Test VAE
with torch.no_grad():
    X_sample = torch.FloatTensor(X_train[:5]).to(device)
    mu, logvar = encoder(X_sample)
    
    # Sample from latent space
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std)
    z = mu + eps * std
    
    # Reconstruct
    reconstructed = decoder(z).cpu().numpy()

print(f"✓ VAE forward pass successful")
print(f"  Latent dimension: {mu.shape}\n")

# ============================================================================
# STEP 4: LSTM Forecaster Demo
# ============================================================================
print("STEP 4: Demonstrating LSTM forecaster...")
print("-"*70)

from models.forecasting.lstm_forecaster import LSTMForecaster

lstm_model = LSTMForecaster(
    input_dim=4,
    hidden_dim=128,
    num_layers=2,
    output_dim=3,
    dropout=0.2,
    bidirectional=True,
    attention=True
).to(device)

print(f"✓ LSTM Forecaster initialized")
print(f"  Parameters: {sum(p.numel() for p in lstm_model.parameters()):,}")

# Test prediction
with torch.no_grad():
    X_test = torch.FloatTensor(X_train[:5]).to(device)
    predictions = lstm_model(X_test).cpu().numpy()

print(f"✓ LSTM forward pass successful")
print(f"  Input shape: {X_test.shape}")
print(f"  Output shape: {predictions.shape}")
print(f"  Sample prediction (SOC, SOH, RUL): {predictions[0]}\n")

# ============================================================================
# STEP 5: Transformer Forecaster Demo
# ============================================================================
print("STEP 5: Demonstrating Transformer forecaster...")
print("-"*70)

from models.forecasting.transformer_forecaster import TransformerForecaster

transformer_model = TransformerForecaster(
    input_dim=4,
    d_model=128,
    nhead=4,
    num_encoder_layers=2,
    num_decoder_layers=2,
    dim_feedforward=256,
    dropout=0.1,
    output_dim=3
).to(device)

print(f"✓ Transformer Forecaster initialized")
print(f"  Parameters: {sum(p.numel() for p in transformer_model.parameters()):,}")

# Test prediction
with torch.no_grad():
    predictions = transformer_model(X_test).cpu().numpy()

print(f"✓ Transformer forward pass successful")
print(f"  Output shape: {predictions.shape}")
print(f"  Sample prediction (SOC, SOH, RUL): {predictions[0]}\n")

# ============================================================================
# STEP 6: Evaluation Metrics Demo
# ============================================================================
print("STEP 6: Demonstrating evaluation metrics...")
print("-"*70)

from evaluation.metrics import compute_all_metrics

# Create dummy predictions for demo
y_true = y_train[:100]
y_pred = y_true + np.random.randn(*y_true.shape) * 5

metrics = compute_all_metrics(y_true, y_pred)

print(f"✓ Computed evaluation metrics:")
for metric, value in list(metrics.items())[:6]:
    print(f"  {metric:20s}: {value:8.4f}")
print()

# ============================================================================
# STEP 7: Visualization Demo
# ============================================================================
print("STEP 7: Creating visualizations...")
print("-"*70)

from visualization.plot_utils import plot_battery_degradation, plot_predictions
from config import RESULTS_DIR

os.makedirs(RESULTS_DIR, exist_ok=True)

# Plot 1: Real vs Synthetic
plot_battery_degradation(
    X_train[:5],
    synthetic_samples[:5],
    save_path=os.path.join(RESULTS_DIR, 'demo_real_vs_synthetic.png')
)
print(f"✓ Saved: demo_real_vs_synthetic.png")

# Plot 2: Predictions
plot_predictions(
    y_true,
    y_pred,
    save_path=os.path.join(RESULTS_DIR, 'demo_prediction_scatter.png')
)
print(f"✓ Saved: demo_prediction_scatter.png")

print(f"\nVisualizations saved to: {RESULTS_DIR}/\n")

# ============================================================================
# Summary
# ============================================================================
print("="*70)
print("DEMO COMPLETED SUCCESSFULLY!")
print("="*70)
print("\n✅ What was demonstrated:")
print("  ✓ Data loading (NASA battery dataset)")
print("  ✓ Preprocessing pipeline (normalization, sequences)")
print("  ✓ GAN Generator (synthetic data generation)")
print("  ✓ VAE Encoder/Decoder (latent space modeling)")
print("  ✓ LSTM Forecaster (temporal prediction)")
print("  ✓ Transformer Forecaster (attention-based prediction)")
print("  ✓ Evaluation metrics (MAE, RMSE, MAPE, R²)")
print("  ✓ Visualizations (degradation, predictions)")

print("\n📊 Model Summary:")
print(f"  Generator params:    {sum(p.numel() for p in generator.parameters()):>10,}")
print(f"  LSTM params:         {sum(p.numel() for p in lstm_model.parameters()):>10,}")
print(f"  Transformer params:  {sum(p.numel() for p in transformer_model.parameters()):>10,}")

print("\n🚀 Next Steps:")
print("  To train models, use the training scripts:")
print("    python training/train_gan.py")
print("    python training/train_forecaster.py")
print("\n  Or use the main scripts:")
print("    python main_forecast.py --model lstm --train --epochs 50")
print("    python main_forecast.py --model transformer --train --epochs 50")

print("\n" + "="*70 + "\n")
