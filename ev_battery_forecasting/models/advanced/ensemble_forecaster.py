"""
Advanced Ensemble Forecasting Model with Explainable AI (XAI)
Combines LSTM, Transformer, and XGBoost for superior prediction accuracy
Includes SHAP values for model interpretability
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Tuple, Optional
import xgboost as xgb
import shap


class EnsembleBatteryForecaster(nn.Module):
    """
    Advanced ensemble model combining:
    - LSTM for temporal patterns
    - Transformer for long-range dependencies
    - XGBoost for non-linear feature interactions
    """
    
    def __init__(
        self,
        input_dim: int = 7,
        hidden_dim: int = 128,
        num_layers: int = 3,
        num_heads: int = 8,
        dropout: float = 0.3,
        output_dim: int = 3,  # SOC, SOH, RUL
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        # ============ LSTM Branch ============
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            bidirectional=True,
            batch_first=True
        )
        
        # Attention mechanism for LSTM
        self.lstm_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim * 2,
            num_heads=4,
            dropout=dropout,
            batch_first=True
        )
        
        # ============ Transformer Branch ============
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=input_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # ============ Feature Extraction ============
        self.feature_extractor = nn.Sequential(
            nn.Linear(input_dim + hidden_dim * 2 + input_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
        # ============ Output Heads ============
        self.soc_head = self._create_output_head(hidden_dim, 1)
        self.soh_head = self._create_output_head(hidden_dim, 1)
        self.rul_head = self._create_output_head(hidden_dim, 1)
        
        # ============ Uncertainty Quantification ============
        self.uncertainty_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 3),  # Uncertainty for SOC, SOH, RUL
            nn.Softplus()  # Ensure positive values
        )
        
        # XGBoost models (trained separately)
        self.xgb_models = {
            'soc': None,
            'soh': None,
            'rul': None
        }
        
    def _create_output_head(self, input_dim: int, output_dim: int) -> nn.Module:
        return nn.Sequential(
            nn.Linear(input_dim, input_dim // 2),
            nn.LayerNorm(input_dim // 2),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(input_dim // 2, output_dim),
            nn.Sigmoid() if output_dim == 1 else nn.Identity()
        )
    
    def forward(
        self, 
        x: torch.Tensor,
        return_uncertainty: bool = False,
        return_attention: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through ensemble model
        
        Args:
            x: Input tensor [batch_size, seq_len, input_dim]
            return_uncertainty: Whether to return prediction uncertainty
            return_attention: Whether to return attention weights
            
        Returns:
            Dictionary with predictions, uncertainty, and attention weights
        """
        batch_size, seq_len, _ = x.shape
        
        # ============ LSTM Branch ============
        lstm_out, (h_n, c_n) = self.lstm(x)  # [batch, seq, hidden*2]
        
        # Apply attention to LSTM output
        lstm_attn_out, lstm_attn_weights = self.lstm_attention(
            lstm_out, lstm_out, lstm_out
        )
        lstm_features = lstm_attn_out[:, -1, :]  # Last timestep [batch, hidden*2]
        
        # ============ Transformer Branch ============
        transformer_out = self.transformer(x)  # [batch, seq, input_dim]
        transformer_features = transformer_out[:, -1, :]  # [batch, input_dim]
        
        # ============ Combine Features ============
        raw_features = x[:, -1, :]  # [batch, input_dim]
        combined = torch.cat([
            lstm_features, 
            transformer_features, 
            raw_features
        ], dim=-1)
        
        # Extract high-level features
        features = self.feature_extractor(combined)  # [batch, hidden]
        
        # ============ Multi-Task Predictions ============
        soc_pred = self.soc_head(features) * 100  # Scale to 0-100%
        soh_pred = self.soh_head(features) * 100  # Scale to 0-100%
        rul_pred = self.rul_head(features) * 2000  # Scale to reasonable RUL range
        
        results = {
            'soc': soc_pred.squeeze(-1),
            'soh': soh_pred.squeeze(-1),
            'rul': rul_pred.squeeze(-1),
            'features': features
        }
        
        # ============ Uncertainty Estimation ============
        if return_uncertainty:
            uncertainty = self.uncertainty_head(features)
            results['uncertainty_soc'] = uncertainty[:, 0]
            results['uncertainty_soh'] = uncertainty[:, 1]
            results['uncertainty_rul'] = uncertainty[:, 2]
        
        # ============ Attention Weights ============
        if return_attention:
            results['lstm_attention'] = lstm_attn_weights
        
        return results
    
    def train_xgboost_ensemble(
        self, 
        X_train: np.ndarray, 
        y_train: Dict[str, np.ndarray],
        X_val: np.ndarray = None,
        y_val: Dict[str, np.ndarray] = None
    ):
        """
        Train XGBoost models for ensemble
        
        Args:
            X_train: Training features [num_samples, num_features]
            y_train: Training targets {'soc': [...], 'soh': [...], 'rul': [...]}
            X_val: Validation features
            y_val: Validation targets
        """
        xgb_params = {
            'objective': 'reg:squarederror',
            'max_depth': 8,
            'learning_rate': 0.05,
            'n_estimators': 300,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'min_child_weight': 3,
            'gamma': 0.1,
            'reg_alpha': 0.1,
            'reg_lambda': 1.0,
            'random_state': 42,
            'tree_method': 'hist',
            'early_stopping_rounds': 20
        }
        
        for target_name in ['soc', 'soh', 'rul']:
            print(f"\n🔧 Training XGBoost for {target_name.upper()}...")
            
            eval_set = [(X_val, y_val[target_name])] if X_val is not None else None
            
            model = xgb.XGBRegressor(**xgb_params)
            model.fit(
                X_train, 
                y_train[target_name],
                eval_set=eval_set,
                verbose=False
            )
            
            self.xgb_models[target_name] = model
            print(f"✅ {target_name.upper()} XGBoost trained")
    
    def predict_ensemble(
        self, 
        x_torch: torch.Tensor,
        x_numpy: np.ndarray,
        ensemble_weights: Dict[str, float] = None
    ) -> Dict[str, np.ndarray]:
        """
        Make ensemble predictions combining neural network and XGBoost
        
        Args:
            x_torch: Input tensor for PyTorch models
            x_numpy: Input numpy array for XGBoost
            ensemble_weights: Weights for combining predictions
                            e.g., {'nn': 0.7, 'xgb': 0.3}
        
        Returns:
            Dictionary with ensemble predictions
        """
        if ensemble_weights is None:
            ensemble_weights = {'nn': 0.6, 'xgb': 0.4}
        
        # Neural network predictions
        self.eval()
        with torch.no_grad():
            nn_preds = self(x_torch, return_uncertainty=True)
        
        # XGBoost predictions
        xgb_preds = {}
        for target in ['soc', 'soh', 'rul']:
            if self.xgb_models[target] is not None:
                xgb_preds[target] = self.xgb_models[target].predict(x_numpy)
        
        # Ensemble combination
        ensemble_preds = {}
        for target in ['soc', 'soh', 'rul']:
            nn_pred = nn_preds[target].cpu().numpy()
            
            if target in xgb_preds:
                ensemble_preds[target] = (
                    ensemble_weights['nn'] * nn_pred + 
                    ensemble_weights['xgb'] * xgb_preds[target]
                )
            else:
                ensemble_preds[target] = nn_pred
            
            # Add uncertainty
            uncertainty_key = f'uncertainty_{target}'
            if uncertainty_key in nn_preds:
                ensemble_preds[uncertainty_key] = nn_preds[uncertainty_key].cpu().numpy()
        
        return ensemble_preds
    
    def explain_prediction(
        self, 
        x_numpy: np.ndarray,
        target: str = 'soc',
        feature_names: Optional[list] = None
    ) -> Dict:
        """
        Generate SHAP explanations for predictions
        
        Args:
            x_numpy: Input features [num_samples, num_features]
            target: Which target to explain ('soc', 'soh', or 'rul')
            feature_names: Names of input features
            
        Returns:
            Dictionary with SHAP values and explanations
        """
        if self.xgb_models[target] is None:
            raise ValueError(f"XGBoost model for {target} not trained")
        
        if feature_names is None:
            feature_names = [f'Feature_{i}' for i in range(x_numpy.shape[1])]
        
        # Create SHAP explainer
        explainer = shap.TreeExplainer(self.xgb_models[target])
        shap_values = explainer.shap_values(x_numpy)
        
        return {
            'shap_values': shap_values,
            'base_value': explainer.expected_value,
            'feature_names': feature_names,
            'predictions': self.xgb_models[target].predict(x_numpy)
        }


class EnsembleLoss(nn.Module):
    """Multi-task loss with uncertainty weighting"""
    
    def __init__(self):
        super().__init__()
        # Learnable loss weights (log variance)
        self.log_var_soc = nn.Parameter(torch.zeros(1))
        self.log_var_soh = nn.Parameter(torch.zeros(1))
        self.log_var_rul = nn.Parameter(torch.zeros(1))
    
    def forward(
        self, 
        preds: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute multi-task loss with uncertainty weighting
        
        Args:
            preds: Predictions from model
            targets: Ground truth targets
            
        Returns:
            Total loss and individual loss values
        """
        # Individual losses
        loss_soc = nn.functional.mse_loss(preds['soc'], targets['soc'])
        loss_soh = nn.functional.mse_loss(preds['soh'], targets['soh'])
        loss_rul = nn.functional.mse_loss(preds['rul'], targets['rul'])
        
        # Uncertainty-weighted loss (homoscedastic uncertainty)
        precision_soc = torch.exp(-self.log_var_soc)
        precision_soh = torch.exp(-self.log_var_soh)
        precision_rul = torch.exp(-self.log_var_rul)
        
        total_loss = (
            precision_soc * loss_soc + self.log_var_soc +
            precision_soh * loss_soh + self.log_var_soh +
            precision_rul * loss_rul + self.log_var_rul
        )
        
        loss_dict = {
            'total': total_loss.item(),
            'soc': loss_soc.item(),
            'soh': loss_soh.item(),
            'rul': loss_rul.item(),
            'weight_soc': precision_soc.item(),
            'weight_soh': precision_soh.item(),
            'weight_rul': precision_rul.item()
        }
        
        return total_loss, loss_dict


if __name__ == "__main__":
    # Test the ensemble model
    print("🧪 Testing Ensemble Battery Forecaster...")
    
    batch_size = 16
    seq_len = 100
    input_dim = 7
    
    # Create model
    model = EnsembleBatteryForecaster(
        input_dim=input_dim,
        hidden_dim=128,
        num_layers=3
    )
    
    # Test input
    x = torch.randn(batch_size, seq_len, input_dim)
    
    # Forward pass
    output = model(x, return_uncertainty=True, return_attention=True)
    
    print("\n✅ Model Output:")
    for key, value in output.items():
        if isinstance(value, torch.Tensor):
            print(f"  {key}: shape {value.shape}")
    
    print("\n✅ Ensemble Forecaster ready!")
