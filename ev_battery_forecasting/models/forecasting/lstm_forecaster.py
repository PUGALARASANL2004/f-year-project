"""
LSTM-based Forecasting Model for Battery Performance Prediction
Predicts SOC, SOH, and RUL from battery sensor data
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionLayer(nn.Module):
    """
    Attention mechanism for focusing on important timesteps
    """
    
    def __init__(self, hidden_dim):
        super(AttentionLayer, self).__init__()
        self.attention = nn.Linear(hidden_dim, 1)
        
    def forward(self, lstm_output):
        """
        Args:
            lstm_output: LSTM outputs (batch, seq_len, hidden_dim)
            
        Returns:
            context: Attention-weighted context vector
            weights: Attention weights
        """
        # Compute attention scores
        scores = self.attention(lstm_output)  # (batch, seq_len, 1)
        weights = F.softmax(scores, dim=1)
        
        # Weighted sum
        context = torch.sum(weights * lstm_output, dim=1)  # (batch, hidden_dim)
        
        return context, weights


class LSTMForecaster(nn.Module):
    """
    LSTM-based forecasting model with attention for battery performance prediction
    """
    
    def __init__(self, input_dim=4, hidden_dim=128, num_layers=3, output_dim=3,
                 dropout=0.3, bidirectional=True, attention=True):
        """
        Args:
            input_dim: Number of input features (voltage, current, temp, cycle)
            hidden_dim: Hidden dimension of LSTM
            num_layers: Number of LSTM layers
            output_dim: Number of outputs (SOC, SOH, RUL)
            dropout: Dropout rate
            bidirectional: Use bidirectional LSTM
            attention: Use attention mechanism
        """
        super(LSTMForecaster, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.use_attention = attention
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True,
            bidirectional=bidirectional
        )
        
        # Attention layer
        lstm_output_dim = hidden_dim * 2 if bidirectional else hidden_dim
        
        if attention:
            self.attention = AttentionLayer(lstm_output_dim)
        
        # Output layers
        self.fc = nn.Sequential(
            nn.Linear(lstm_output_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim)
        )
        
        # Separate heads for each output (optional, for better interpretability)
        self.soc_head = nn.Linear(hidden_dim // 2, 1)
        self.soh_head = nn.Linear(hidden_dim // 2, 1)
        self.rul_head = nn.Linear(hidden_dim // 2, 1)
        
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: Input sequences (batch_size, sequence_length, input_dim)
            
        Returns:
            predictions: (batch_size, 3) - [SOC, SOH, RUL]
        """
        # LSTM encoding
        lstm_out, (h_n, c_n) = self.lstm(x)
        
        # Apply attention or use final hidden state
        if self.use_attention:
            context, _ = self.attention(lstm_out)
        else:
            # Use final hidden state
            if self.bidirectional:
                context = torch.cat([h_n[-2], h_n[-1]], dim=1)
            else:
                context = h_n[-1]
        
        # Prediction
        output = self.fc(context)
        
        # Multi-task output - use output directly for task heads
        soc = torch.sigmoid(output[:, 0:1]) * 100  # 0-100%
        soh = torch.sigmoid(output[:, 1:2]) * 100  # 0-100%
        rul = F.relu(output[:, 2:3])  # Non-negative cycles
        
        predictions = torch.cat([soc, soh, rul], dim=1)
        
        return predictions
    
    def predict_with_uncertainty(self, x, num_samples=10):
        """
        Predict with uncertainty estimation using MC Dropout
        
        Args:
            x: Input sequences
            num_samples: Number of forward passes for uncertainty estimation
            
        Returns:
            mean_pred, std_pred: Mean and standard deviation of predictions
        """
        self.train()  # Enable dropout
        
        predictions = []
        with torch.no_grad():
            for _ in range(num_samples):
                pred = self.forward(x)
                predictions.append(pred)
        
        predictions = torch.stack(predictions)
        mean_pred = predictions.mean(dim=0)
        std_pred = predictions.std(dim=0)
        
        self.eval()
        
        return mean_pred, std_pred


class LSTMForecasterSystem:
    """
    Complete LSTM forecasting system with training utilities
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
        self.model = LSTMForecaster(
            input_dim=config['input_dim'],
            hidden_dim=config['hidden_dim'],
            num_layers=config['num_layers'],
            output_dim=config['output_dim'],
            dropout=config['dropout'],
            bidirectional=config['bidirectional'],
            attention=config['attention']
        ).to(device)
        
        # Optimizer
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=config['learning_rate'],
            weight_decay=config.get('weight_decay', 0)
        )
        
        # Learning rate scheduler
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            patience=5,
            factor=0.5
        )
        
        print(f"✓ LSTM Forecaster initialized on {device}")
        
    def compute_loss(self, predictions, targets):
        """
        Compute multi-task loss for SOC, SOH, RUL
        
        Args:
            predictions: Model predictions (batch, 3)
            targets: Ground truth (batch, 3)
            
        Returns:
            total_loss, individual losses
        """
        # Separate losses for each task
        soc_loss = F.mse_loss(predictions[:, 0], targets[:, 0])
        soh_loss = F.mse_loss(predictions[:, 1], targets[:, 1])
        rul_loss = F.mse_loss(predictions[:, 2], targets[:, 2])
        
        # Weighted combination (RUL is harder, give it more weight)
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
        
        # Compute metrics
        all_predictions = torch.cat(all_predictions, dim=0)
        all_targets = torch.cat(all_targets, dim=0)
        
        metrics = self._compute_metrics(all_predictions, all_targets)
        
        return avg_loss, metrics
    
    def _compute_metrics(self, predictions, targets):
        """
        Compute evaluation metrics
        
        Args:
            predictions: Model predictions
            targets: Ground truth
            
        Returns:
            Dictionary of metrics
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
    # Test LSTM forecaster
    from config import LSTM_CONFIG
    
    print("\n" + "="*70)
    print("TESTING LSTM FORECASTER")
    print("="*70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    forecaster = LSTMForecasterSystem(LSTM_CONFIG, device=device)
    
    # Test forward pass
    batch_size = 4
    seq_len = 100
    x = torch.randn(batch_size, seq_len, LSTM_CONFIG['input_dim']).to(device)
    
    predictions = forecaster.model(x)
    print(f"\n✓ Input shape: {x.shape}")
    print(f"✓ Predictions shape: {predictions.shape}")
    print(f"✓ Sample prediction: {predictions[0].detach().cpu().numpy()}")
    
    # Test uncertainty estimation
    mean_pred, std_pred = forecaster.model.predict_with_uncertainty(x, num_samples=5)
    print(f"\n✓ Mean prediction shape: {mean_pred.shape}")
    print(f"✓ Std prediction shape: {std_pred.shape}")
