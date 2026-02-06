"""
Celery tasks for periodic monitoring
"""
from celery import shared_task
import logging
from django.utils import timezone
from datetime import timedelta

logger = logging.getLogger(__name__)


@shared_task(name='tasks.detect_anomalies')
def detect_anomalies():
    """
    Periodic task to detect anomalies in recent battery data
    """
    from forecasting.models import BatteryData, Anomaly
    
    try:
        # Get recent data (last hour)
        recent_data = BatteryData.objects.filter(
            timestamp__gte=timezone.now() - timedelta(hours=1)
        )
        
        anomalies_detected = 0
        
        for data in recent_data:
            # Simple anomaly detection rules
            anomalies = []
            
            # Check voltage
            if data.voltage < 2.5 or data.voltage > 4.3:
                anomalies.append({
                    'type': 'voltage_out_of_range',
                    'severity': 'high' if data.voltage < 2.0 or data.voltage > 4.5 else 'medium',
                    'description': f'Voltage {data.voltage}V is out of safe range',
                    'score': min(abs(data.voltage - 3.7) / 3.7, 1.0)
                })
            
            # Check temperature
            if data.temperature < 0 or data.temperature > 45:
                anomalies.append({
                    'type': 'temperature_out_of_range',
                    'severity': 'critical' if data.temperature > 60 or data.temperature < -10 else 'high',
                    'description': f'Temperature {data.temperature}°C is out of safe range',
                    'score': min(abs(data.temperature - 25) / 50, 1.0)
                })
            
            # Check SOC if available
            if data.soc is not None and data.soc < 10:
                anomalies.append({
                    'type': 'low_soc',
                    'severity': 'critical' if data.soc < 5 else 'high',
                    'description': f'State of Charge is critically low: {data.soc}%',
                    'score': 1.0 - (data.soc / 100)
                })
            
            # Check SOH if available
            if data.soh is not None and data.soh < 70:
                anomalies.append({
                    'type': 'low_soh',
                    'severity': 'high' if data.soh < 50 else 'medium',
                    'description': f'State of Health is degraded: {data.soh}%',
                    'score': 1.0 - (data.soh / 100)
                })
            
            # Create anomaly records
            for anomaly in anomalies:
                Anomaly.objects.create(
                    battery_data=data,
                    anomaly_type=anomaly['type'],
                    severity=anomaly['severity'],
                    description=anomaly['description'],
                    anomaly_score=anomaly['score']
                )
                anomalies_detected += 1
        
        logger.info(f"Anomaly detection completed: {anomalies_detected} anomalies detected")
        
        return {
            'status': 'completed',
            'anomalies_detected': anomalies_detected
        }
        
    except Exception as e:
        logger.error(f"Anomaly detection failed: {e}")
        raise


@shared_task(name='tasks.cleanup_old_data')
def cleanup_old_data(days=30):
    """
    Periodic task to cleanup old data
    """
    from forecasting.models import BatteryData, Prediction
    
    try:
        cutoff_date = timezone.now() - timedelta(days=days)
        
        # Delete old battery data
        deleted_battery = BatteryData.objects.filter(
            timestamp__lt=cutoff_date,
            is_synthetic=True  # Only delete synthetic data
        ).delete()
        
        # Delete old predictions
        deleted_predictions = Prediction.objects.filter(
            timestamp__lt=cutoff_date
        ).delete()
        
        logger.info(f"Cleanup completed: {deleted_battery[0]} battery records, {deleted_predictions[0]} predictions")
        
        return {
            'status': 'completed',
            'deleted_battery_records': deleted_battery[0],
            'deleted_predictions': deleted_predictions[0]
        }
        
    except Exception as e:
        logger.error(f"Cleanup failed: {e}")
        raise
