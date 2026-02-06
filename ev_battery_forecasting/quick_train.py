"""
Quick Training Script - Train models with progress tracking
Run this to train your models quickly with visible progress
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

print("\n" + "="*70)
print("🚀 QUICK MODEL TRAINING")
print("="*70)

# Configuration
TRAIN_GAN = True
TRAIN_LSTM = True
TRAIN_TRANSFORMER = False  # Set to True if you want to train Transformer too

GAN_EPOCHS = 20  # Reduced for faster training
LSTM_EPOCHS = 30  # Reduced for faster training
TRANSFORMER_EPOCHS = 30

print(f"\n📋 Configuration:")
print(f"   Train GAN: {TRAIN_GAN} ({GAN_EPOCHS} epochs)")
print(f"   Train LSTM: {TRAIN_LSTM} ({LSTM_EPOCHS} epochs)")
print(f"   Train Transformer: {TRAIN_TRANSFORMER} ({TRANSFORMER_EPOCHS} epochs)")

# Import after configuration
from data.data_loader import BatteryDataLoader
from training.train_gan import train_gan
from training.train_forecaster import train_forecaster
from config import GAN_CONFIG, CHECKPOINT_DIR, RESULTS_DIR
import torch

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"\n🖥️  Device: {device}")

# Load data for verification
print("\n" + "="*70)
print("📊 VERIFYING DATA")
print("="*70)

loader = BatteryDataLoader()
df = loader.load_nasa_battery_data('B0005')
info = loader.get_dataset_info(df)
print(f"✓ Loaded {len(df)} samples, {info['num_cycles']} cycles")

results = {}

# Train GAN
if TRAIN_GAN:
    print(f"\n{'='*70}")
    print(f"🤖 TRAINING GAN MODEL ({GAN_EPOCHS} epochs)")
    print(f"{'='*70}")
    
    try:
        config = GAN_CONFIG.copy()
        config['epochs'] = GAN_EPOCHS
        
        gan, history = train_gan(config, num_epochs=GAN_EPOCHS)
        
        # Generate samples
        synthetic_data = gan.generate_samples(100)
        print(f"✓ Generated 100 synthetic samples")
        
        results['GAN'] = {
            'status': 'success',
            'epochs': GAN_EPOCHS,
            'final_g_loss': history['g_loss'][-1] if history['g_loss'] else None,
            'final_d_loss': history['d_loss'][-1] if history['d_loss'] else None
        }
        
    except Exception as e:
        print(f"⚠️  GAN training failed: {e}")
        import traceback
        traceback.print_exc()
        results['GAN'] = {'status': 'failed', 'error': str(e)}

# Train LSTM
if TRAIN_LSTM:
    print(f"\n{'='*70}")
    print(f"📈 TRAINING LSTM MODEL ({LSTM_EPOCHS} epochs)")
    print(f"{'='*70}")
    
    try:
        forecaster, history = train_forecaster(
            model_type='lstm',
            use_synthetic=False,
            num_epochs=LSTM_EPOCHS
        )
        
        results['LSTM'] = {
            'status': 'success',
            'epochs': LSTM_EPOCHS,
            'final_train_loss': history['train_loss'][-1] if history['train_loss'] else None,
            'final_val_loss': history['val_loss'][-1] if history['val_loss'] else None
        }
        
    except Exception as e:
        print(f"⚠️  LSTM training failed: {e}")
        import traceback
        traceback.print_exc()
        results['LSTM'] = {'status': 'failed', 'error': str(e)}

# Train Transformer
if TRAIN_TRANSFORMER:
    print(f"\n{'='*70}")
    print(f"🔮 TRAINING TRANSFORMER MODEL ({TRANSFORMER_EPOCHS} epochs)")
    print(f"{'='*70}")
    
    try:
        forecaster, history = train_forecaster(
            model_type='transformer',
            use_synthetic=False,
            num_epochs=TRANSFORMER_EPOCHS
        )
        
        results['Transformer'] = {
            'status': 'success',
            'epochs': TRANSFORMER_EPOCHS,
            'final_train_loss': history['train_loss'][-1] if history['train_loss'] else None,
            'final_val_loss': history['val_loss'][-1] if history['val_loss'] else None
        }
        
    except Exception as e:
        print(f"⚠️  Transformer training failed: {e}")
        import traceback
        traceback.print_exc()
        results['Transformer'] = {'status': 'failed', 'error': str(e)}

# Print summary
print("\n" + "="*70)
print("📊 TRAINING SUMMARY")
print("="*70)

for model_name, result in results.items():
    status_icon = "✅" if result['status'] == 'success' else "❌"
    print(f"\n{status_icon} {model_name}: {result['status']}")
    if result['status'] == 'success':
        for key, value in result.items():
            if key not in ['status', 'epochs'] and value is not None:
                print(f"   {key}: {value:.4f}")

print("\n" + "="*70)
print("✅ TRAINING COMPLETED!")
print("="*70)
print(f"\n📁 Checkpoints saved in: {CHECKPOINT_DIR}")
print(f"📁 Results saved in: {RESULTS_DIR}")
print(f"\n💡 Next steps:")
print(f"   1. Evaluate models: python main_forecast.py --model lstm --evaluate")
print(f"   2. Generate more synthetic data: python main_generate.py --generate --num_samples 1000")
print(f"   3. View training history plots in: {RESULTS_DIR}")
