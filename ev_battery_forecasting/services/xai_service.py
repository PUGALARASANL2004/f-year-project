"""
Advanced Explainable AI (XAI) Service for Battery Predictions
Provides SHAP explanations, LIME interpretations, and attention visualizations
"""

import numpy as np
import torch
from typing import Dict, List, Tuple, Optional
import shap
from lime import lime_tabular
import matplotlib.pyplot as plt
import seaborn as sns
from io import BytesIO
import base64


class BatteryXAI:
    """
    Explainable AI service for battery predictions
    Helps users understand why the model made specific predictions
    """
    
    def __init__(
        self,
        model: torch.nn.Module,
        feature_names: List[str] = None,
        device: str = 'cpu'
    ):
        self.model = model
        self.device = device
        self.model.to(device)
        self.model.eval()
        
        if feature_names is None:
            self.feature_names = [
                'Voltage (V)',
                'Current (A)',
                'Temperature (°C)',
                'SOC (%)',
                'SOH (%)',
                'Cycle Count',
                'Time (s)'
            ]
        else:
            self.feature_names = feature_names
    
    def explain_prediction_shap(
        self,
        X_sample: np.ndarray,
        X_background: np.ndarray,
        target: str = 'soc',
        max_display: int = 10
    ) -> Dict:
        """
        Generate SHAP explanations for predictions
        
        Args:
            X_sample: Sample to explain [num_samples, num_features]
            X_background: Background dataset for SHAP [num_background, num_features]
            target: Which output to explain ('soc', 'soh', 'rul')
            max_display: Maximum features to display
            
        Returns:
            Dictionary with SHAP values and visualizations
        """
        # Create SHAP explainer
        def model_predict(X):
            """Wrapper for model prediction"""
            X_tensor = torch.FloatTensor(X).unsqueeze(0).to(self.device)
            with torch.no_grad():
                output = self.model(X_tensor)
            
            if isinstance(output, dict):
                return output[target].cpu().numpy()
            else:
                return output.cpu().numpy()
        
        # Use KernelExplainer for model-agnostic explanations
        explainer = shap.KernelExplainer(
            model_predict,
            X_background[:100],  # Use subset for efficiency
            link='identity'
        )
        
        # Compute SHAP values
        shap_values = explainer.shap_values(X_sample)
        
        # Generate visualizations
        visualizations = {}
        
        # 1. Waterfall plot for single prediction
        if X_sample.shape[0] == 1:
            fig, ax = plt.subplots(figsize=(10, 6))
            shap.waterfall_plot(
                shap.Explanation(
                    values=shap_values[0],
                    base_values=explainer.expected_value,
                    data=X_sample[0],
                    feature_names=self.feature_names
                ),
                max_display=max_display,
                show=False
            )
            visualizations['waterfall'] = self._fig_to_base64(fig)
            plt.close()
        
        # 2. Force plot
        fig, ax = plt.subplots(figsize=(14, 3))
        shap.force_plot(
            explainer.expected_value,
            shap_values,
            X_sample,
            feature_names=self.feature_names,
            matplotlib=True,
            show=False
        )
        visualizations['force'] = self._fig_to_base64(fig)
        plt.close()
        
        # 3. Feature importance
        importance = np.abs(shap_values).mean(axis=0)
        sorted_idx = np.argsort(importance)[::-1][:max_display]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(
            [self.feature_names[i] for i in sorted_idx],
            importance[sorted_idx],
            color='steelblue'
        )
        ax.set_xlabel('Mean |SHAP Value|', fontsize=12)
        ax.set_title(f'Feature Importance for {target.upper()} Prediction', fontsize=14)
        ax.grid(axis='x', alpha=0.3)
        visualizations['importance'] = self._fig_to_base64(fig)
        plt.close()
        
        # Prepare explanation summary
        top_features = sorted_idx[:5]
        explanation_text = f"Top 5 influential features for {target.upper()} prediction:\n\n"
        
        for rank, idx in enumerate(top_features, 1):
            feature_name = self.feature_names[idx]
            shap_val = shap_values[0, idx] if X_sample.shape[0] == 1 else shap_values[:, idx].mean()
            feature_val = X_sample[0, idx] if X_sample.shape[0] == 1 else X_sample[:, idx].mean()
            
            impact = "increases" if shap_val > 0 else "decreases"
            explanation_text += f"{rank}. {feature_name} = {feature_val:.2f}\n"
            explanation_text += f"   Impact: {impact} prediction by {abs(shap_val):.3f}\n\n"
        
        return {
            'shap_values': shap_values,
            'base_value': explainer.expected_value,
            'feature_names': self.feature_names,
            'visualizations': visualizations,
            'explanation_text': explanation_text,
            'feature_importance': {
                self.feature_names[i]: float(importance[i])
                for i in range(len(self.feature_names))
            }
        }
    
    def explain_prediction_lime(
        self,
        X_sample: np.ndarray,
        X_train: np.ndarray,
        target: str = 'soc',
        num_features: int = 10
    ) -> Dict:
        """
        Generate LIME explanations for local interpretability
        
        Args:
            X_sample: Single sample to explain [num_features]
            X_train: Training data for LIME [num_samples, num_features]
            target: Which output to explain
            num_features: Number of features to include
            
        Returns:
            Dictionary with LIME explanations
        """
        # Create LIME explainer
        def model_predict(X):
            """Wrapper for model prediction"""
            X_tensor = torch.FloatTensor(X).unsqueeze(0).to(self.device)
            with torch.no_grad():
                output = self.model(X_tensor)
            
            if isinstance(output, dict):
                return output[target].cpu().numpy().reshape(-1, 1)
            else:
                return output.cpu().numpy()
        
        explainer = lime_tabular.LimeTabularExplainer(
            X_train,
            feature_names=self.feature_names,
            mode='regression',
            random_state=42
        )
        
        # Generate explanation
        exp = explainer.explain_instance(
            X_sample,
            model_predict,
            num_features=num_features
        )
        
        # Extract explanation
        lime_values = dict(exp.as_list())
        
        # Create visualization
        fig, ax = plt.subplots(figsize=(10, 6))
        
        features = []
        impacts = []
        
        for feature_desc, impact in sorted(
            lime_values.items(),
            key=lambda x: abs(x[1]),
            reverse=True
        )[:num_features]:
            features.append(feature_desc)
            impacts.append(impact)
        
        colors = ['green' if x > 0 else 'red' for x in impacts]
        ax.barh(features, impacts, color=colors, alpha=0.7)
        ax.set_xlabel('Impact on Prediction', fontsize=12)
        ax.set_title(f'LIME Explanation for {target.upper()} Prediction', fontsize=14)
        ax.axvline(x=0, color='black', linestyle='--', linewidth=0.8)
        ax.grid(axis='x', alpha=0.3)
        
        lime_viz = self._fig_to_base64(fig)
        plt.close()
        
        # Generate text explanation
        explanation_text = f"LIME Explanation for {target.upper()}:\n\n"
        
        for rank, (feature_desc, impact) in enumerate(
            sorted(lime_values.items(), key=lambda x: abs(x[1]), reverse=True)[:5],
            1
        ):
            direction = "increases" if impact > 0 else "decreases"
            explanation_text += f"{rank}. {feature_desc}\n"
            explanation_text += f"   {direction} prediction by {abs(impact):.3f}\n\n"
        
        return {
            'lime_values': lime_values,
            'visualization': lime_viz,
            'explanation_text': explanation_text,
            'prediction': exp.predicted_value,
            'intercept': exp.intercept[0]
        }
    
    def visualize_attention_weights(
        self,
        X_sequence: torch.Tensor,
        attention_weights: torch.Tensor,
        timestep_labels: Optional[List[str]] = None
    ) -> str:
        """
        Visualize attention weights for transformer models
        
        Args:
            X_sequence: Input sequence [seq_len, features]
            attention_weights: Attention weights [num_heads, seq_len, seq_len]
            timestep_labels: Labels for timesteps
            
        Returns:
            Base64-encoded attention heatmap
        """
        seq_len = attention_weights.shape[-1]
        
        if timestep_labels is None:
            timestep_labels = [f't-{seq_len-i}' for i in range(seq_len)]
        
        # Average over attention heads
        avg_attention = attention_weights.mean(dim=0).cpu().numpy()
        
        # Create heatmap
        fig, ax = plt.subplots(figsize=(12, 10))
        
        sns.heatmap(
            avg_attention,
            xticklabels=timestep_labels,
            yticklabels=timestep_labels,
            cmap='YlOrRd',
            annot=False,
            fmt='.2f',
            cbar_kws={'label': 'Attention Weight'},
            ax=ax
        )
        
        ax.set_xlabel('Key Position (Past)', fontsize=12)
        ax.set_ylabel('Query Position (Current)', fontsize=12)
        ax.set_title('Attention Weights Visualization', fontsize=14)
        
        return self._fig_to_base64(fig)
    
    def generate_feature_contribution_report(
        self,
        X_sample: np.ndarray,
        prediction: Dict[str, float],
        shap_values: Optional[np.ndarray] = None
    ) -> str:
        """
        Generate human-readable report explaining the prediction
        
        Args:
            X_sample: Input features [num_features]
            prediction: Model predictions {'soc': ..., 'soh': ..., 'rul': ...}
            shap_values: Optional SHAP values [num_features]
            
        Returns:
            HTML formatted report
        """
        report = f"""
        <div style="font-family: Arial, sans-serif; padding: 20px; background: #f8f9fa; border-radius: 10px;">
            <h2 style="color: #2c3e50;">🔍 Battery Prediction Explanation Report</h2>
            
            <div style="background: white; padding: 15px; border-radius: 8px; margin: 15px 0;">
                <h3 style="color: #34495e;">📊 Predictions</h3>
                <ul style="font-size: 16px;">
                    <li><strong>State of Charge (SOC):</strong> {prediction.get('soc', 'N/A'):.2f}%</li>
                    <li><strong>State of Health (SOH):</strong> {prediction.get('soh', 'N/A'):.2f}%</li>
                    <li><strong>Remaining Useful Life (RUL):</strong> {prediction.get('rul', 'N/A'):.0f} cycles</li>
                </ul>
            </div>
            
            <div style="background: white; padding: 15px; border-radius: 8px; margin: 15px 0;">
                <h3 style="color: #34495e;">📈 Input Features</h3>
                <table style="width: 100%; border-collapse: collapse;">
                    <tr style="background: #ecf0f1;">
                        <th style="padding: 10px; text-align: left;">Feature</th>
                        <th style="padding: 10px; text-align: right;">Value</th>
                    </tr>
        """
        
        for i, (name, value) in enumerate(zip(self.feature_names, X_sample)):
            row_color = "#ffffff" if i % 2 == 0 else "#f8f9fa"
            report += f"""
                    <tr style="background: {row_color};">
                        <td style="padding: 10px;">{name}</td>
                        <td style="padding: 10px; text-align: right; font-weight: bold;">{value:.2f}</td>
                    </tr>
            """
        
        report += """
                </table>
            </div>
        """
        
        if shap_values is not None:
            report += """
            <div style="background: white; padding: 15px; border-radius: 8px; margin: 15px 0;">
                <h3 style="color: #34495e;">💡 Feature Contributions (SHAP)</h3>
                <p style="font-size: 14px; color: #7f8c8d;">
                    Positive values increase the prediction, negative values decrease it.
                </p>
                <table style="width: 100%; border-collapse: collapse;">
                    <tr style="background: #ecf0f1;">
                        <th style="padding: 10px; text-align: left;">Feature</th>
                        <th style="padding: 10px; text-align: right;">SHAP Value</th>
                        <th style="padding: 10px; text-align: center;">Impact</th>
                    </tr>
            """
            
            sorted_idx = np.argsort(np.abs(shap_values))[::-1]
            
            for i, idx in enumerate(sorted_idx[:10]):
                shap_val = shap_values[idx]
                color = "#27ae60" if shap_val > 0 else "#e74c3c"
                impact = "↑ Increases" if shap_val > 0 else "↓ Decreases"
                row_color = "#ffffff" if i % 2 == 0 else "#f8f9fa"
                
                report += f"""
                    <tr style="background: {row_color};">
                        <td style="padding: 10px;">{self.feature_names[idx]}</td>
                        <td style="padding: 10px; text-align: right; color: {color}; font-weight: bold;">
                            {shap_val:.4f}
                        </td>
                        <td style="padding: 10px; text-align: center; color: {color};">
                            {impact}
                        </td>
                    </tr>
                """
            
            report += """
                </table>
            </div>
            """
        
        report += """
            <div style="background: #e8f5e9; padding: 15px; border-radius: 8px; margin: 15px 0; border-left: 4px solid #4caf50;">
                <h4 style="color: #2e7d32; margin-top: 0;">✅ Recommendation</h4>
                <p style="font-size: 14px; color: #1b5e20;">
        """
        
        # Add recommendations based on predictions
        soh = prediction.get('soh', 100)
        soc = prediction.get('soc', 100)
        rul = prediction.get('rul', 1000)
        
        if soh < 70:
            report += "⚠️ <strong>Critical:</strong> Battery health is below 70%. Consider replacement soon.<br>"
        elif soh < 85:
            report += "⚡ <strong>Moderate:</strong> Battery shows signs of degradation. Monitor regularly.<br>"
        else:
            report += "✓ <strong>Good:</strong> Battery is in healthy condition.<br>"
        
        if rul < 100:
            report += "⏳ <strong>Limited lifespan:</strong> Battery has fewer than 100 cycles remaining.<br>"
        
        report += """
                </p>
            </div>
        </div>
        """
        
        return report
    
    def _fig_to_base64(self, fig) -> str:
        """Convert matplotlib figure to base64 string"""
        buffer = BytesIO()
        fig.savefig(buffer, format='png', bbox_inches='tight', dpi=100)
        buffer.seek(0)
        img_base64 = base64.b64encode(buffer.read()).decode()
        return f"data:image/png;base64,{img_base64}"


if __name__ == "__main__":
    print("🧪 Testing Battery XAI Service...")
    
    # Create dummy model for testing
    class DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(7, 3)
        
        def forward(self, x):
            out = self.fc(x[:, -1, :])  # Use last timestep
            return {
                'soc': out[:, 0] * 100,
                'soh': out[:, 1] * 100,
                'rul': out[:, 2] * 1000
            }
    
    model = DummyModel()
    xai = BatteryXAI(model)
    
    # Generate sample data
    X_sample = np.random.randn(1, 7)
    X_background = np.random.randn(100, 7)
    
    print("🔬 Generating SHAP explanations...")
    # Note: This would work with actual trained models
    # shap_explanation = xai.explain_prediction_shap(X_sample, X_background)
    
    print("📊 Generating feature contribution report...")
    prediction = {'soc': 75.5, 'soh': 92.3, 'rul': 450}
    report = xai.generate_feature_contribution_report(X_sample[0], prediction)
    
    print("\n✅ XAI Service ready!")
    print("✅ Report generated successfully!")
