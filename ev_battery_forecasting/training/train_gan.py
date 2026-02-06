"""
Training script for GAN model
Implements WGAN-GP training with physics-informed constraints
"""

import os
import sys
import torch
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.generative.battery_gan import BatteryGAN
from data.data_loader import BatteryDataLoader
from data.preprocessor import BatteryPreprocessor, create_dataloaders
from utils.utils import setup_logging, save_checkpoint, EarlyStopping
from config import GAN_CONFIG, FEATURE_COLUMNS, CHECKPOINT_DIR, RESULTS_DIR


def train_gan(config, num_epochs=200, save_interval=10):
    """
    Train GAN model for battery degradation synthesis
    
    Args:
        config: GAN configuration
        num_epochs: Number of training epochs
        save_interval: Save checkpoint every N epochs
    """
    # Setup
    logger = setup_logging(log_name='train_gan.log')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Training on device: {device}")
    
    # Load data
    logger.info("Loading battery data...")
    data_loader = BatteryDataLoader()
    df = data_loader.load_nasa_battery_data('B0005')
    
    # Preprocess
    logger.info("Preprocessing data...")
    preprocessor = BatteryPreprocessor(sequence_length=100)
    train_df, val_df, test_df = preprocessor.split_data(df)
    
    preprocessor.fit_scalers(train_df, FEATURE_COLUMNS, ['soc', 'soh', 'rul'])
    train_df_norm = preprocessor.normalize(train_df, FEATURE_COLUMNS, ['soc', 'soh', 'rul'])
    
    # Create sequences (only features, no targets needed for GAN)
    X_train, _ = preprocessor.create_sequences(train_df_norm, FEATURE_COLUMNS, ['soc', 'soh', 'rul'])
    
    # Create dataloader
    from torch.utils.data import TensorDataset, DataLoader
    train_dataset = TensorDataset(torch.FloatTensor(X_train))
    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True)
    
    logger.info(f"Training samples: {len(X_train)}")
    
    # Initialize GAN
    logger.info("Initializing GAN...")
    gan = BatteryGAN(config, device=device)
    
    # Training loop
    logger.info("Starting training...")
    history = {
        'g_loss': [],
        'd_loss': [],
        'gp': [],
        'physics_loss': []
    }
    
    for epoch in range(num_epochs):
        epoch_g_loss = 0
        epoch_d_loss = 0
        epoch_gp = 0
        epoch_physics = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
        
        for batch_idx, (real_data,) in enumerate(pbar):
            real_data = real_data.to(device)
            batch_size = real_data.size(0)
            
            # Train Discriminator
            for _ in range(config['critic_iterations']):
                # Generate fake data
                z = torch.randn(batch_size, config['latent_dim']).to(device)
                fake_data = gan.generator(z)
                
                # Discriminator outputs
                d_real = gan.discriminator(real_data)
                d_fake = gan.discriminator(fake_data.detach())
                
                # Gradient penalty
                gp = gan.compute_gradient_penalty(real_data, fake_data)
                
                # Wasserstein loss with gradient penalty
                d_loss = -torch.mean(d_real) + torch.mean(d_fake) + config['lambda_gp'] * gp
                
                # Update discriminator
                gan.optimizer_d.zero_grad()
                d_loss.backward()
                gan.optimizer_d.step()
            
            # Train Generator
            z = torch.randn(batch_size, config['latent_dim']).to(device)
            fake_data = gan.generator(z)
            
            d_fake = gan.discriminator(fake_data)
            
            # Physics-informed loss
            physics_loss = gan.physics_informed_loss(fake_data)
            
            # Generator loss
            g_loss = -torch.mean(d_fake) + config['lambda_physics'] * physics_loss
            
            # Update generator
            gan.optimizer_g.zero_grad()
            g_loss.backward()
            gan.optimizer_g.step()
            
            # Track losses
            epoch_g_loss += g_loss.item()
            epoch_d_loss += d_loss.item()
            epoch_gp += gp.item()
            epoch_physics += physics_loss.item()
            
            pbar.set_postfix({
                'G_loss': f"{g_loss.item():.4f}",
                'D_loss': f"{d_loss.item():.4f}",
                'GP': f"{gp.item():.4f}"
            })
        
        # Average losses
        avg_g_loss = epoch_g_loss / len(train_loader)
        avg_d_loss = epoch_d_loss / len(train_loader)
        avg_gp = epoch_gp / len(train_loader)
        avg_physics = epoch_physics / len(train_loader)
        
        history['g_loss'].append(avg_g_loss)
        history['d_loss'].append(avg_d_loss)
        history['gp'].append(avg_gp)
        history['physics_loss'].append(avg_physics)
        
        logger.info(f"Epoch {epoch+1}: G_loss={avg_g_loss:.4f}, D_loss={avg_d_loss:.4f}, "
                   f"GP={avg_gp:.4f}, Physics={avg_physics:.4f}")
        
        # Save checkpoint
        if (epoch + 1) % save_interval == 0:
            checkpoint_path = os.path.join(CHECKPOINT_DIR, f'gan_epoch_{epoch+1}.pt')
            save_checkpoint(gan.generator, gan.optimizer_g, epoch, avg_g_loss, checkpoint_path)
            
            # Generate and save samples
            samples = gan.generate_samples(10)
            sample_path = os.path.join(RESULTS_DIR, f'gan_samples_epoch_{epoch+1}.npy')
            os.makedirs(RESULTS_DIR, exist_ok=True)
            np.save(sample_path, samples)
            logger.info(f"Saved samples to {sample_path}")
    
    # Save final model
    final_path = os.path.join(CHECKPOINT_DIR, 'gan_final.pt')
    save_checkpoint(gan.generator, gan.optimizer_g, num_epochs, avg_g_loss, final_path)
    
    # Plot training history
    plot_training_history(history)
    
    logger.info("Training completed!")
    
    return gan, history


def plot_training_history(history):
    """
    Plot training history
    
    Args:
        history: Dictionary of training metrics
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    axes[0, 0].plot(history['g_loss'])
    axes[0, 0].set_title('Generator Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    
    axes[0, 1].plot(history['d_loss'])
    axes[0, 1].set_title('Discriminator Loss')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Loss')
    
    axes[1, 0].plot(history['gp'])
    axes[1, 0].set_title('Gradient Penalty')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('GP')
    
    axes[1, 1].plot(history['physics_loss'])
    axes[1, 1].set_title('Physics Loss')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Loss')
    
    plt.tight_layout()
    
    plot_path = os.path.join(RESULTS_DIR, 'gan_training_history.png')
    os.makedirs(RESULTS_DIR, exist_ok=True)
    plt.savefig(plot_path, dpi=150)
    print(f"✓ Training history saved to {plot_path}")
    plt.close()


if __name__ == '__main__':
    print("\n" + "="*70)
    print("TRAINING BATTERY GAN")
    print("="*70 + "\n")
    
    gan, history = train_gan(GAN_CONFIG, num_epochs=50, save_interval=10)
    
    print("\n" + "="*70)
    print("TRAINING COMPLETED")
    print("="*70)
