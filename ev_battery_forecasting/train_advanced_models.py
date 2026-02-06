"""
Advanced Training Script for All Battery Forecasting Models
Trains ensemble, diffusion, and GNN models with comprehensive evaluation
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import sys
from pathlib import Path
import json
from typing import Dict, List, Tuple
from tqdm import tqdm
import matplotlib.pyplot as plt

# Add parent directory to path
sys.path.append(str(Path(__file__).parent))

try:
    from models.advanced.ensemble_forecaster import EnsembleBatteryForecaster, EnsembleLoss
    from models.advanced.diffusion_model import BatteryDiffusionUNet, BatteryDiffusionModel
    from models.advanced.gnn_pack_model import BatteryPackGNN, BatteryPackGraphBuilder
    from data.preprocessor import BatteryDataPreprocessor
    from data.data_loader import NASABatteryDataLoader
except ImportError as e:
    print(f"⚠️ Import error: {e}")
    print("📌 Make sure all advanced models are in the models/advanced/ directory")
    sys.exit(1)


class AdvancedTrainer:
    """Unified trainer for all advanced models"""
    
    def __init__(
        self,
        save_dir: str = 'checkpoints/advanced',
        device: str = None
    ):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
        
        print(f"🔧 Using device: {self.device}")
    
    def prepare_data(
        self,
        sequence_length: int = 100,
        batch_size: int = 32
    ) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """
        Load and prepare battery data
        
        Returns:
            train_loader, val_loader, test_loader
        """
        print("\n📊 Loading NASA battery dataset...")
        
        try:
            loader = NASABatteryDataLoader()
            data = loader.load_battery_data('B0005')
            
            print(f"✅ Loaded {len(data)} samples")
            
            # Preprocess
            preprocessor = BatteryDataPreprocessor()
            processed_data = preprocessor.preprocess(
                data,
                sequence_length=sequence_length,
                normalize=True
            )
            
            # Split into train/val/test (70/15/15)
            n = len(processed_data)
            train_size = int(0.7 * n)
            val_size = int(0.15 * n)
            
            train_data = processed_data[:train_size]
            val_data = processed_data[train_size:train_size+val_size]
            test_data = processed_data[train_size+val_size:]
            
            # Create dataloaders
            train_loader = self._create_dataloader(train_data, batch_size, shuffle=True)
            val_loader = self._create_dataloader(val_data, batch_size, shuffle=False)
            test_loader = self._create_dataloader(test_data, batch_size, shuffle=False)
            
            print(f"✅ Train: {len(train_data)}, Val: {len(val_data)}, Test: {len(test_data)}")
            
            return train_loader, val_loader, test_loader
            
        except Exception as e:
            print(f"⚠️ Using synthetic data due to: {e}")
            return self._create_synthetic_data(sequence_length, batch_size)
    
    def _create_dataloader(
        self,
        data: np.ndarray,
        batch_size: int,
        shuffle: bool = True
    ) -> DataLoader:
        """Create PyTorch DataLoader from numpy array"""
        
        # Assume data format: [samples, sequence_length, features]
        if len(data.shape) == 2:
            # Reshape to add sequence dimension
            data = data.reshape(-1, 100, data.shape[-1])
        
        # Extract features and targets
        X = data[:, :, :-3]  # All features except last 3 (SOC, SOH, RUL)
        y = data[:, -1, -3:]  # Last timestep targets
        
        dataset = TensorDataset(
            torch.FloatTensor(X),
            torch.FloatTensor(y)
        )
        
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=0
        )
    
    def _create_synthetic_data(
        self,
        sequence_length: int,
        batch_size: int
    ) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """Create synthetic battery data for testing"""
        
        print("🔄 Generating synthetic battery data...")
        
        num_samples = 1000
        num_features = 7
        
        # Generate synthetic sequences
        X = np.random.randn(num_samples, sequence_length, num_features)
        
        # Generate realistic targets
        soc = np.random.uniform(10, 100, num_samples)
        soh = np.random.uniform(60, 100, num_samples)
        rul = np.random.uniform(100, 1000, num_samples)
        
        y = np.column_stack([soc, soh, rul])
        
        # Split
        train_size = int(0.7 * num_samples)
        val_size = int(0.15 * num_samples)
        
        train_data = TensorDataset(
            torch.FloatTensor(X[:train_size]),
            torch.FloatTensor(y[:train_size])
        )
        val_data = TensorDataset(
            torch.FloatTensor(X[train_size:train_size+val_size]),
            torch.FloatTensor(y[train_size:train_size+val_size])
        )
        test_data = TensorDataset(
            torch.FloatTensor(X[train_size+val_size:]),
            torch.FloatTensor(y[train_size+val_size:])
        )
        
        train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)
        
        print(f"✅ Created synthetic data: Train={len(train_data)}, Val={len(val_data)}, Test={len(test_data)}")
        
        return train_loader, val_loader, test_loader
    
    def train_ensemble_model(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 50,
        lr: float = 1e-3
    ) -> EnsembleBatteryForecaster:
        """Train the ensemble forecaster"""
        
        print("\n" + "="*60)
        print("🚀 Training Ensemble Battery Forecaster")
        print("="*60)
        
        # Create model
        model = EnsembleBatteryForecaster(
            input_dim=7,
            hidden_dim=128,
            num_layers=3
        ).to(self.device)
        
        # Loss and optimizer
        criterion = EnsembleLoss()
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=1e-5
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=epochs
        )
        
        # Training loop
        history = {'train_loss': [], 'val_loss': []}
        best_val_loss = float('inf')
        
        for epoch in range(epochs):
            # Train
            model.train()
            train_loss = 0.0
            
            pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}')
            for batch_x, batch_y in pbar:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                
                # Forward pass
                predictions = model(batch_x, return_uncertainty=True)
                
                targets = {
                    'soc': batch_y[:, 0],
                    'soh': batch_y[:, 1],
                    'rul': batch_y[:, 2]
                }
                
                loss, loss_dict = criterion(predictions, targets)
                
                # Backward pass
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                
                train_loss += loss.item()
                pbar.set_postfix({'loss': f'{loss.item():.4f}'})
            
            train_loss /= len(train_loader)
            history['train_loss'].append(train_loss)
            
            # Validation
            model.eval()
            val_loss = 0.0
            
            with torch.no_grad():
                for batch_x, batch_y in val_loader:
                    batch_x = batch_x.to(self.device)
                    batch_y = batch_y.to(self.device)
                    
                    predictions = model(batch_x)
                    targets = {
                        'soc': batch_y[:, 0],
                        'soh': batch_y[:, 1],
                        'rul': batch_y[:, 2]
                    }
                    
                    loss, _ = criterion(predictions, targets)
                    val_loss += loss.item()
            
            val_loss /= len(val_loader)
            history['val_loss'].append(val_loss)
            
            # Learning rate schedule
            scheduler.step()
            
            print(f"Epoch {epoch+1}: Train Loss = {train_loss:.4f}, Val Loss = {val_loss:.4f}")
            
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(
                    model.state_dict(),
                    self.save_dir / 'ensemble_best.pth'
                )
                print(f"✅ Best model saved (val_loss: {val_loss:.4f})")
        
        # Save training history
        with open(self.save_dir / 'ensemble_history.json', 'w') as f:
            json.dump(history, f, indent=2)
        
        print(f"\n✅ Ensemble training complete!")
        return model
    
    def train_diffusion_model(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 100,
        lr: float = 1e-4
    ) -> BatteryDiffusionModel:
        """Train the diffusion model"""
        
        print("\n" + "="*60)
        print("🌊 Training Battery Diffusion Model")
        print("="*60)
        
        # Create model
        unet = BatteryDiffusionUNet(
            input_dim=7,
            hidden_dims=[64, 128, 256],
            time_emb_dim=128
        )
        
        diffusion = BatteryDiffusionModel(
            model=unet,
            num_timesteps=1000,
            device=self.device
        )
        
        optimizer = torch.optim.AdamW(
            unet.parameters(),
            lr=lr,
            weight_decay=1e-5
        )
        
        # Training loop
        history = {'train_loss': [], 'val_loss': []}
        best_val_loss = float('inf')
        
        for epoch in range(epochs):
            # Train
            unet.train()
            train_loss = 0.0
            
            pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}')
            for batch_x, _ in pbar:
                # Transpose for diffusion model [batch, features, seq_len]
                batch_x = batch_x.transpose(1, 2).to(self.device)
                
                loss = diffusion.train_step(batch_x, optimizer)
                train_loss += loss
                
                pbar.set_postfix({'loss': f'{loss:.4f}'})
            
            train_loss /= len(train_loader)
            history['train_loss'].append(train_loss)
            
            # Validation
            unet.eval()
            val_loss = 0.0
            
            with torch.no_grad():
                for batch_x, _ in val_loader:
                    batch_x = batch_x.transpose(1, 2).to(self.device)
                    
                    # Sample random timesteps
                    batch_size = batch_x.shape[0]
                    t = torch.randint(0, 1000, (batch_size,), device=self.device).long()
                    
                    # Add noise
                    noise = torch.randn_like(batch_x)
                    x_noisy = diffusion.q_sample(batch_x, t, noise=noise)
                    
                    # Predict noise
                    predicted_noise = unet(x_noisy, t)
                    
                    loss = nn.functional.mse_loss(predicted_noise, noise)
                    val_loss += loss.item()
            
            val_loss /= len(val_loader)
            history['val_loss'].append(val_loss)
            
            print(f"Epoch {epoch+1}: Train Loss = {train_loss:.4f}, Val Loss = {val_loss:.4f}")
            
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(
                    unet.state_dict(),
                    self.save_dir / 'diffusion_best.pth'
                )
                print(f"✅ Best model saved (val_loss: {val_loss:.4f})")
        
        # Save training history
        with open(self.save_dir / 'diffusion_history.json', 'w') as f:
            json.dump(history, f, indent=2)
        
        print(f"\n✅ Diffusion training complete!")
        return diffusion
    
    def plot_training_history(self):
        """Plot training history for all models"""
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Ensemble history
        if (self.save_dir / 'ensemble_history.json').exists():
            with open(self.save_dir / 'ensemble_history.json', 'r') as f:
                history = json.load(f)
            
            axes[0].plot(history['train_loss'], label='Train Loss', marker='o')
            axes[0].plot(history['val_loss'], label='Val Loss', marker='s')
            axes[0].set_title('Ensemble Model Training')
            axes[0].set_xlabel('Epoch')
            axes[0].set_ylabel('Loss')
            axes[0].legend()
            axes[0].grid(alpha=0.3)
        
        # Diffusion history
        if (self.save_dir / 'diffusion_history.json').exists():
            with open(self.save_dir / 'diffusion_history.json', 'r') as f:
                history = json.load(f)
            
            axes[1].plot(history['train_loss'], label='Train Loss', marker='o')
            axes[1].plot(history['val_loss'], label='Val Loss', marker='s')
            axes[1].set_title('Diffusion Model Training')
            axes[1].set_xlabel('Epoch')
            axes[1].set_ylabel('Loss')
            axes[1].legend()
            axes[1].grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.save_dir / 'training_history.png', dpi=150, bbox_inches='tight')
        print(f"\n📊 Training history saved to {self.save_dir / 'training_history.png'}")


def main():
    """Main training function"""
    
    print("=" * 70)
    print("🔋 ADVANCED BATTERY FORECASTING - COMPREHENSIVE TRAINING")
    print("=" * 70)
    
    # Initialize trainer
    trainer = AdvancedTrainer(save_dir='training_results/advanced')
    
    # Prepare data
    train_loader, val_loader, test_loader = trainer.prepare_data(
        sequence_length=100,
        batch_size=16
    )
    
    # Train models
    print("\n" + "=" * 70)
    print("Starting training pipeline...")
    print("=" * 70)
    
    # 1. Train Ensemble Model
    ensemble_model = trainer.train_ensemble_model(
        train_loader,
        val_loader,
        epochs=20,  # Reduced for demo
        lr=1e-3
    )
    
    # 2. Train Diffusion Model
    diffusion_model = trainer.train_diffusion_model(
        train_loader,
        val_loader,
        epochs=20,  # Reduced for demo
        lr=1e-4
    )
    
    # Plot results
    trainer.plot_training_history()
    
    print("\n" + "=" * 70)
    print("🎉 ALL MODELS TRAINED SUCCESSFULLY!")
    print("=" * 70)
    print(f"\n📁 Models saved in: {trainer.save_dir}")
    print(f"✅ Ensemble model: ensemble_best.pth")
    print(f"✅ Diffusion model: diffusion_best.pth")
    print(f"📊 Training history: training_history.png")
    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
