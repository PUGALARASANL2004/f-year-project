"""
Transformer-based Forecasting Model for Battery Performance Prediction
Uses self-attention for capturing long-range dependencies
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class PositionalEncoding(nn.Module):
    """
    Positional encoding for Transformer
    """
    
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        # Create positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                            (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        
        self.register_buffer('pe', pe)
        
    def forward(self, x):
        """
        Args:
            x: Input tensor (batch, seq_len, d_model)
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class TransformerForecaster(nn.Module):
    """
    Transformer-based forecasting model for battery performance
    """
    
    def __init__(self, input_dim=4, d_model=128, nhead=8, 
                 num_encoder_layers=4, num_decoder_layers=4,
                 dim_feedforward=512, dropout=0.1, output_dim=3):
        """
        Args:
            input_dim: Number of input features
            d_model: Dimension of model embeddings
            nhead: Number of attention heads
            num_encoder_layers: Number of encoder layers
            num_decoder_layers: Number of decoder layers
            dim_feedforward: Dimension of feedforward network
            dropout: Dropout rate
            output_dim: Number of outputs (SOC, SOH, RUL)
        """
        super(TransformerForecaster, self).__init__()
        
        self.d_model = d_model
        
        # Input projection
        self.input_projection = nn.Linear(input_dim, d_model)
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model, dropout=dropout)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_encoder_layers
        )
        
        # Global pooling
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        
        # Output head
        self.output_head = nn.Sequential(
            nn.Linear(d_model, dim_feedforward // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward // 2, dim_feedforward // 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward // 4, output_dim)
        )
        
        # Task-specific heads
        self.soc_head = nn.Linear(dim_feedforward // 4, 1)
        self.soh_head = nn.Linear(dim_feedforward // 4, 1)
        self.rul_head = nn.Linear(dim_feedforward // 4, 1)
        
    def forward(self, x, mask=None):
        """
        Forward pass
        
        Args:
            x: Input sequences (batch, seq_len, input_dim)
            mask: Optional attention mask
            
        Returns:
            predictions: (batch, 3) - [SOC, SOH, RUL]
        """
        # Project input to d_model dimension
        x = self.input_projection(x) * math.sqrt(self.d_model)
        
        # Add positional encoding
        x = self.pos_encoder(x)
        
        # Transformer encoding
        encoded = self.transformer_encoder(x, src_key_padding_mask=mask)
        
        # Global pooling over sequence dimension
        pooled = self.global_pool(encoded.transpose(1, 2)).squeeze(-1)
        
        # Output prediction
        output = self.output_head(pooled)
        
        # Multi-task outputs - use output directly
        soc = torch.sigmoid(output[:, 0:1]) * 100
        soh = torch.sigmoid(output[:, 1:2]) * 100
        rul = F.relu(output[:, 2:3])
        
        predictions = torch.cat([soc, soh, rul], dim=1)
        
        return predictions


class TransformerForecasterSystem:
    """
    Complete Transformer forecasting system
    """
    
    def __init__(self, config, device='cpu'):
        """
        Args:
            config: Configuration dictionary
            device: Device to run on
        """
        self.config = config
        self.device = device
        
        # Initialize model
        self.model = TransformerForecaster(
            input_dim=config['input_dim'],
            d_model=config['d_model'],
            nhead=config['nhead'],
            num_encoder_layers=config['num_encoder_layers'],
            num_decoder_layers=config['num_decoder_layers'],
            dim_feedforward=config['dim_feedforward'],
            dropout=config['dropout'],
            output_dim=config['output_dim']
        ).to(device)
        
        # Optimizer with warmup
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=config['learning_rate'],
            betas=(0.9, 0.98),
            eps=1e-9
        )
        
        # Learning rate scheduler with warmup
        self.warmup_steps = config.get('warmup_steps', 4000)
        self.current_step = 0
        
        print(f"✓ Transformer Forecaster initialized on {device}")
        
    def _update_learning_rate(self):
        """
        Update learning rate with warmup schedule
        """
        self.current_step += 1
        lr = self.config['d_model'] ** (-0.5) * min(
            self.current_step ** (-0.5),
            self.current_step * self.warmup_steps ** (-1.5)
        )
        
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
    
    def compute_loss(self, predictions, targets):
        """
        Compute multi-task loss
        
        Args:
            predictions: Model predictions
            targets: Ground truth
            
        Returns:
            total_loss, individual losses
        """
        soc_loss = F.mse_loss(predictions[:, 0], targets[:, 0])
        soh_loss = F.mse_loss(predictions[:, 1], targets[:, 1])
        rul_loss = F.mse_loss(predictions[:, 2], targets[:, 2])
        
        total_loss = soc_loss + soh_loss + 2.0 * rul_loss
        
        return total_loss, {
            'soc_loss': soc_loss.item(),
            'soh_loss': soh_loss.item(),
            'rul_loss': rul_loss.item()
        }
    
    def train_epoch(self, train_loader):
        """
        Train for one epoch
        
        Args:
            train_loader: Training data loader
            
        Returns:
            Average loss
        """
        self.model.train()
        total_loss = 0
        
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(self.device)
            batch_y = batch_y.to(self.device)
            
            # Forward pass
            predictions = self.model(batch_x)
            loss, _ = self.compute_loss(predictions, batch_y)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            self._update_learning_rate()
            
            total_loss += loss.item()
        
        return total_loss / len(train_loader)
    
    def evaluate(self, val_loader):
        """
        Evaluate on validation set
        
        Args:
            val_loader: Validation data loader
            
        Returns:
            Average loss, metrics
        """
        self.model.eval()
        total_loss = 0
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                
                predictions = self.model(batch_x)
                loss, _ = self.compute_loss(predictions, batch_y)
                
                total_loss += loss.item()
                all_predictions.append(predictions.cpu())
                all_targets.append(batch_y.cpu())
        
        avg_loss = total_loss / len(val_loader)
        
        all_predictions = torch.cat(all_predictions, dim=0)
        all_targets = torch.cat(all_targets, dim=0)
        
        metrics = self._compute_metrics(all_predictions, all_targets)
        
        return avg_loss, metrics
    
    def _compute_metrics(self, predictions, targets):
        """
        Compute evaluation metrics
        """
        mae = torch.abs(predictions - targets).mean(dim=0)
        rmse = torch.sqrt(((predictions - targets) ** 2).mean(dim=0))
        
        metrics = {
            'soc_mae': mae[0].item(),
            'soh_mae': mae[1].item(),
            'rul_mae': mae[2].item(),
            'soc_rmse': rmse[0].item(),
            'soh_rmse': rmse[1].item(),
            'rul_rmse': rmse[2].item(),
        }
        
        return metrics


if __name__ == '__main__':
    # Test Transformer forecaster
    from config import TRANSFORMER_CONFIG
    
    print("\n" + "="*70)
    print("TESTING TRANSFORMER FORECASTER")
    print("="*70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    forecaster = TransformerForecasterSystem(TRANSFORMER_CONFIG, device=device)
    
    # Test forward pass
    batch_size = 4
    seq_len = 100
    x = torch.randn(batch_size, seq_len, TRANSFORMER_CONFIG['input_dim']).to(device)
    
    predictions = forecaster.model(x)
    print(f"\n✓ Input shape: {x.shape}")
    print(f"✓ Predictions shape: {predictions.shape}")
    print(f"✓ Sample prediction: {predictions[0].detach().cpu().numpy()}")
