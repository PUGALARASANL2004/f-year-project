"""
Visualization utilities for battery forecasting results
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.gridspec import GridSpec
import os


# Set style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10


def plot_battery_degradation(real_data, synthetic_data=None, save_path=None):
    """
    Plot real vs synthetic battery degradation sequences
    
    Args:
        real_data: Real battery sequences (N, seq_len, features)
        synthetic_data: Synthetic sequences (optional)
        save_path: Path to save figure
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    feature_names = ['Voltage (V)', 'Current (A)', 'Temperature (°C)', 'Cycle Count']
    colors_real = 'blue'
    colors_synthetic = 'red'
    
    for idx, (ax, feature) in enumerate(zip(axes.flat, feature_names)):
        # Plot real data (multiple samples)
        for i in range(min(5, len(real_data))):
            ax.plot(real_data[i, :, idx], color=colors_real, alpha=0.3, linewidth=1)
        
        # Plot synthetic data if provided
        if synthetic_data is not None:
            for i in range(min(5, len(synthetic_data))):
                ax.plot(synthetic_data[i, :, idx], color=colors_synthetic, alpha=0.3, 
                       linewidth=1, linestyle='--')
        
        ax.set_title(feature)
        ax.set_xlabel('Time Step')
        ax.set_ylabel('Value')
        ax.grid(True, alpha=0.3)
    
    # Add legend
    from matplotlib.lines import Line2D
    legend_elements = [Line2D([0], [0], color=colors_real, label='Real'),
                      Line2D([0], [0], color=colors_synthetic, linestyle='--', label='Synthetic')]
    if synthetic_data is not None:
        axes[0, 0].legend(handles=legend_elements, loc='upper right')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ Saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_predictions(y_true, y_pred, task_names=['SOC', 'SOH', 'RUL'], save_path=None):
    """
    Plot prediction vs ground truth
    
    Args:
        y_true: Ground truth (N, num_tasks)
        y_pred: Predictions (N, num_tasks)
        task_names: Names of tasks
        save_path: Path to save figure
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    for idx, (ax, task) in enumerate(zip(axes, task_names)):
        ax.scatter(y_true[:, idx], y_pred[:, idx], alpha=0.5, s=20)
        
        # Perfect prediction line
        min_val = min(y_true[:, idx].min(), y_pred[:, idx].min())
        max_val = max(y_true[:, idx].max(), y_pred[:, idx].max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect')
        
        ax.set_xlabel(f'True {task}')
        ax.set_ylabel(f'Predicted {task}')
        ax.set_title(f'{task} Prediction')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ Saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_time_series_forecast(time_steps, y_true, y_pred, y_std=None, 
                              task_name='SOC', save_path=None):
    """
    Plot time series forecast with uncertainty
    
    Args:
        time_steps: Time step indices
        y_true: Ground truth values
        y_pred: Predicted values
        y_std: Standard deviation (for uncertainty bands)
        task_name: Name of the task
        save_path: Path to save figure
    """
    plt.figure(figsize=(12, 5))
    
    plt.plot(time_steps, y_true, 'b-', label='Ground Truth', linewidth=2)
    plt.plot(time_steps, y_pred, 'r--', label='Prediction', linewidth=2)
    
    if y_std is not None:
        plt.fill_between(time_steps, 
                        y_pred - 2*y_std, 
                        y_pred + 2*y_std,
                        alpha=0.3, color='red', label='95% Confidence')
    
    plt.xlabel('Time Step')
    plt.ylabel(task_name)
    plt.title(f'{task_name} Forecasting')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ Saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_metrics_comparison(metrics_dict, save_path=None):
    """
    Plot comparison of metrics across different models
    
    Args:
        metrics_dict: Dictionary of {model_name: metrics}
        save_path: Path to save figure
    """
    models = list(metrics_dict.keys())
    metric_names = ['SOC_MAE', 'SOH_MAE', 'RUL_MAE', 'SOC_RMSE', 'SOH_RMSE', 'RUL_RMSE']
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    
    for idx, (ax, metric) in enumerate(zip(axes.flat, metric_names)):
        values = [metrics_dict[model].get(metric, 0) for model in models]
        
        bars = ax.bar(models, values, color=['blue', 'green', 'orange'][:len(models)])
        ax.set_title(metric)
        ax.set_ylabel('Value')
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.2f}',
                   ha='center', va='bottom')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ Saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_attention_weights(attention_weights, time_steps=None, save_path=None):
    """
    Visualize attention weights
    
    Args:
        attention_weights: Attention weight matrix (seq_len, seq_len) or (seq_len,)
        time_steps: Optional time step labels
        save_path: Path to save figure
    """
    plt.figure(figsize=(10, 8))
    
    if len(attention_weights.shape) == 2:
        # Heatmap for 2D attention
        sns.heatmap(attention_weights, cmap='viridis', cbar=True)
        plt.xlabel('Key Position')
        plt.ylabel('Query Position')
    else:
        # Line plot for 1D attention
        if time_steps is None:
            time_steps = np.arange(len(attention_weights))
        plt.plot(time_steps, attention_weights, 'b-', linewidth=2)
        plt.xlabel('Time Step')
        plt.ylabel('Attention Weight')
        plt.grid(True, alpha=0.3)
    
    plt.title('Attention Weights Visualization')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ Saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def create_comprehensive_report(results, save_dir):
    """
    Create comprehensive visualization report
    
    Args:
        results: Dictionary containing all results
        save_dir: Directory to save figures
    """
    os.makedirs(save_dir, exist_ok=True)
    
    print("\n" + "="*70)
    print("GENERATING COMPREHENSIVE VISUALIZATION REPORT")
    print("="*70)
    
    # 1. Degradation comparison
    if 'real_data' in results and 'synthetic_data' in results:
        plot_battery_degradation(
            results['real_data'],
            results['synthetic_data'],
            save_path=os.path.join(save_dir, 'degradation_comparison.png')
        )
    
    # 2. Predictions
    if 'y_true' in results and 'y_pred' in results:
        plot_predictions(
            results['y_true'],
            results['y_pred'],
            save_path=os.path.join(save_dir, 'predictions.png')
        )
    
    # 3. Time series forecasts
    if 'time_series' in results:
        for task_idx, task_name in enumerate(['SOC', 'SOH', 'RUL']):
            plot_time_series_forecast(
                results['time_series']['time_steps'],
                results['time_series']['y_true'][:, task_idx],
                results['time_series']['y_pred'][:, task_idx],
                y_std=results['time_series'].get('y_std', None),
                task_name=task_name,
                save_path=os.path.join(save_dir, f'{task_name.lower()}_forecast.png')
            )
    
    # 4. Metrics comparison
    if 'metrics' in results:
        plot_metrics_comparison(
            results['metrics'],
            save_path=os.path.join(save_dir, 'metrics_comparison.png')
        )
    
    print(f"\n✓ Report saved to {save_dir}")


if __name__ == '__main__':
    # Test visualizations
    print("\n" + "="*70)
    print("TESTING VISUALIZATION UTILITIES")
    print("="*70)
    
    # Generate sample data
    np.random.seed(42)
    
    # Test degradation plot
    real_data = np.random.rand(10, 100, 4)
    synthetic_data = np.random.rand(10, 100, 4)
    plot_battery_degradation(real_data, synthetic_data)
    
    # Test predictions plot
    y_true = np.random.rand(100, 3) * 100
    y_pred = y_true + np.random.randn(100, 3) * 5
    plot_predictions(y_true, y_pred)
    
    # Test time series forecast
    time_steps = np.arange(100)
    y_true_ts = 100 - 0.2 * time_steps + np.random.randn(100) * 2
    y_pred_ts = 100 - 0.2 * time_steps + np.random.randn(100) * 3
    y_std_ts = np.abs(np.random.randn(100) * 2)
    plot_time_series_forecast(time_steps, y_true_ts, y_pred_ts, y_std_ts)
    
    print("\n✓ All visualizations tested successfully")
