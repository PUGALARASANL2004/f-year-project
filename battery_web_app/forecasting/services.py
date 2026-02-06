"""
ML Model Integration Services with Demo Mode
"""
import numpy as np
import time
import logging

logger = logging.getLogger(__name__)


class ModelService:
    """
    Service class for ML model operations with demo mode fallback
    """
    
    def make_prediction(self, model_type, input_data, horizon=20, uncertainty=False):
        """
        Make battery performance prediction with demo mode
        """
        start_time = time.time()
        
        # DEMO MODE - Generate realistic simulated predictions
        logger.info(f"Using demo mode for {model_type} prediction")
        pred_array = self._generate_demo_prediction(input_data, horizon)
        
        execution_time = time.time() - start_time
        
        # Extract predictions
        soc_pred = pred_array[:, 0].tolist()
        soh_pred = pred_array[:, 1].tolist()
        rul_pred = pred_array[:, 2].tolist()
        
        result = {
            'soc': soc_pred,
            'soh': soh_pred,
            'rul': rul_pred,
            'execution_time': execution_time,
            'model_type': model_type,
            'demo_mode': True
        }
        
        if uncertainty:
            result['confidence_intervals'] = self._estimate_uncertainty(pred_array)
        
        return result
    
    def _generate_demo_prediction(self, input_data, horizon=20):
        """
        Generate realistic demo predictions based on input data
        """
        # Get input values with defaults
        voltage = float(input_data.get('voltage', 3.7))
        current = float(input_data.get('current', 2.5))
        temperature = float(input_data.get('temperature', 25.0))
        cycle_count = int(input_data.get('cycle_count', 100))
        
        # Calculate realistic SOC based on voltage (typical Li-ion curve)
        if voltage >= 4.2:
            base_soc = 100.0
        elif voltage >= 3.9:
            base_soc = 80.0 + (voltage - 3.9) * 66.7
        elif voltage >= 3.7:
            base_soc = 50.0 + (voltage - 3.7) * 150
        elif voltage >= 3.5:
            base_soc = 20.0 + (voltage - 3.5) * 150
        else:
            base_soc = max(0, (voltage - 3.0) * 40)
        
        # Calculate SOH based on cycle count (degradation model)
        base_soh = max(70.0, 100.0 - (cycle_count / 1000.0) * 30.0)
        
        # Temperature impact on SOH
        if temperature > 35:
            base_soh -= (temperature - 35) * 0.5
        elif temperature < 15:
            base_soh -= (15 - temperature) * 0.3
        
        # Calculate RUL (Remaining Useful Life in cycles)
        remaining_capacity = base_soh - 70.0  # 70% is end of life
        degradation_rate = 0.03  # 3% per 100 cycles
        base_rul = (remaining_capacity / degradation_rate) * 100
        
        # Generate prediction arrays with slight variations
        predictions = []
        for i in range(min(horizon, 20)):
            # Add realistic decay over time
            decay_factor = 1.0 - (i * 0.002)
            noise = np.random.normal(0, 0.5)
            
            soc = max(0, min(100, base_soc * decay_factor + noise))
            soh = max(70, min(100, base_soh * decay_factor + noise * 0.5))
            rul = max(0, base_rul - (i * 10) + noise * 20)
            
            predictions.append([soc, soh, rul])
        
        return np.array(predictions)
    
    def _estimate_uncertainty(self, predictions):
        """
        Estimate uncertainty for predictions
        """
        std = np.std(predictions, axis=0)
        return {
            'lower': (predictions - 1.96 * std).tolist(),
            'upper': (predictions + 1.96 * std).tolist()
        }
    
    def generate_synthetic_data(self, model_type, num_samples, latent_dim=128):
        """
        Generate synthetic battery data (demo mode)
        """
        logger.info(f"Using demo mode for {model_type} synthetic data generation")
        
        # Generate realistic synthetic battery data
        synthetic_data = []
        for _ in range(num_samples):
            voltage = np.random.uniform(3.0, 4.2)
            current = np.random.uniform(-5.0, 5.0)
            temperature = np.random.uniform(15.0, 40.0)
            soc = np.random.uniform(20.0, 100.0)
            soh = np.random.uniform(70.0, 100.0)
            
            synthetic_data.append([voltage, current, temperature, soc, soh])
        
        return np.array(synthetic_data)


# Singleton instance
model_service = ModelService()
