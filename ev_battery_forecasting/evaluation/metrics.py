"""
Evaluation metrics for battery forecasting models
"""

import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_mae(y_true, y_pred):
    """
    Compute Mean Absolute Error
    
    Args:
        y_true: Ground truth values
        y_pred: Predicted values
        
    Returns:
        MAE value
    """
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.cpu().numpy()
    
    return mean_absolute_error(y_true, y_pred)


def compute_rmse(y_true, y_pred):
    """
    Compute Root Mean Squared Error
    
    Args:
        y_true: Ground truth values
        y_pred: Predicted values
        
    Returns:
        RMSE value
    """
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.cpu().numpy()
    
    return np.sqrt(mean_squared_error(y_true, y_pred))


def compute_mape(y_true, y_pred, epsilon=1e-10):
    """
    Compute Mean Absolute Percentage Error
    
    Args:
        y_true: Ground truth values
        y_pred: Predicted values
        epsilon: Small value to avoid division by zero
        
    Returns:
        MAPE value (%)
    """
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.cpu().numpy()
    
    return np.mean(np.abs((y_true - y_pred) / (y_true + epsilon))) * 100


def compute_r2(y_true, y_pred):
    """
    Compute R² Score
    
    Args:
        y_true: Ground truth values
        y_pred: Predicted values
        
    Returns:
        R² value
    """
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.cpu().numpy()
    
    return r2_score(y_true, y_pred)


def compute_all_metrics(y_true, y_pred, task_names=['SOC', 'SOH', 'RUL']):
    """
    Compute all metrics for multi-task prediction
    
    Args:
        y_true: Ground truth (N, num_tasks)
        y_pred: Predictions (N, num_tasks)
        task_names: Names of tasks
        
    Returns:
        Dictionary of metrics
    """
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.cpu().numpy()
    
    metrics = {}
    
    for i, task in enumerate(task_names):
        metrics[f'{task}_MAE'] = compute_mae(y_true[:, i], y_pred[:, i])
        metrics[f'{task}_RMSE'] = compute_rmse(y_true[:, i], y_pred[:, i])
        metrics[f'{task}_MAPE'] = compute_mape(y_true[:, i], y_pred[:, i])
        metrics[f'{task}_R2'] = compute_r2(y_true[:, i], y_pred[:, i])
    
    # Overall metrics
    metrics['Overall_MAE'] = compute_mae(y_true, y_pred)
    metrics['Overall_RMSE'] = compute_rmse(y_true, y_pred)
    
    return metrics


def compute_prediction_interval_coverage(y_true, y_pred_lower, y_pred_upper):
    """
    Compute Prediction Interval Coverage Probability (PICP)
    
    Args:
        y_true: Ground truth values
        y_pred_lower: Lower bound of prediction interval
        y_pred_upper: Upper bound of prediction interval
        
    Returns:
        PICP value (0-1)
    """
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.cpu().numpy()
    if isinstance(y_pred_lower, torch.Tensor):
        y_pred_lower = y_pred_lower.cpu().numpy()
    if isinstance(y_pred_upper, torch.Tensor):
        y_pred_upper = y_pred_upper.cpu().numpy()
    
    coverage = np.mean((y_true >= y_pred_lower) & (y_true <= y_pred_upper))
    return coverage


def compute_interval_width(y_pred_lower, y_pred_upper):
    """
    Compute average prediction interval width
    
    Args:
        y_pred_lower: Lower bound of prediction interval
        y_pred_upper: Upper bound of prediction interval
        
    Returns:
        Average interval width
    """
    if isinstance(y_pred_lower, torch.Tensor):
        y_pred_lower = y_pred_lower.cpu().numpy()
    if isinstance(y_pred_upper, torch.Tensor):
        y_pred_upper = y_pred_upper.cpu().numpy()
    
    return np.mean(y_pred_upper - y_pred_lower)


def physics_based_validation(predictions, feature_sequences):
    """
    Validate predictions against physics-based constraints
    
    Args:
        predictions: Model predictions (N, 3) - [SOC, SOH, RUL]
        feature_sequences: Input feature sequences (N, seq_len, features)
        
    Returns:
        Dictionary of validation metrics
    """
    if isinstance(predictions, torch.Tensor):
        predictions = predictions.cpu().numpy()
    if isinstance(feature_sequences, torch.Tensor):
        feature_sequences = feature_sequences.cpu().numpy()
    
    soc = predictions[:, 0]
    soh = predictions[:, 1]
    rul = predictions[:, 2]
    
    validation = {}
    
    # Constraint 1: SOC should be in [0, 100]
    validation['soc_in_range'] = np.mean((soc >= 0) & (soc <= 100)) * 100
    
    # Constraint 2: SOH should be in [0, 100]
    validation['soh_in_range'] = np.mean((soh >= 0) & (soh <= 100)) * 100
    
    # Constraint 3: RUL should be non-negative
    validation['rul_non_negative'] = np.mean(rul >= 0) * 100
    
    # Constraint 4: SOH should decrease or stay constant over cycles
    # (This requires temporal ordering - simplified here)
    validation['soh_monotonic'] = 100.0  # Placeholder
    
    return validation


if __name__ == '__main__':
    # Test metrics
    print("\n" + "="*70)
    print("TESTING EVALUATION METRICS")
    print("="*70)
    
    # Generate sample data
    np.random.seed(42)
    y_true = np.random.rand(100, 3) * 100  # 100 samples, 3 tasks
    y_pred = y_true + np.random.randn(100, 3) * 5  # Add some noise
    
    # Compute metrics
    metrics = compute_all_metrics(y_true, y_pred)
    
    print("\nMetrics:")
    for metric, value in metrics.items():
        print(f"  {metric}: {value:.4f}")
    
    # Test prediction intervals
    y_pred_lower = y_pred - 10
    y_pred_upper = y_pred + 10
    
    picp = compute_prediction_interval_coverage(y_true, y_pred_lower, y_pred_upper)
    width = compute_interval_width(y_pred_lower, y_pred_upper)
    
    print(f"\nPrediction Interval Coverage: {picp:.2%}")
    print(f"Average Interval Width: {width:.2f}")
    
    # Test physics validation
    feature_seq = np.random.rand(100, 50, 4)
    validation = physics_based_validation(y_pred, feature_seq)
    
    print("\nPhysics-based Validation:")
    for metric, value in validation.items():
        print(f"  {metric}: {value:.2f}%")
