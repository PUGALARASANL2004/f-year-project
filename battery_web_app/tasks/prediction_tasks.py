"""
Celery tasks for async ML predictions
"""
from celery import shared_task
from django.utils import timezone
import logging
import time

logger = logging.getLogger(__name__)


@shared_task(bind=True, name='tasks.predict_battery_performance')
def predict_battery_performance(self, model_type, input_data, horizon=20, uncertainty=False):
    """
    Async task for battery performance prediction
    """
    from forecasting.services import model_service
    from forecasting.models import Prediction
    
    try:
        # Update task state
        self.update_state(state='PROGRESS', meta={'status': 'Loading model...'})
        
        # Make prediction
        result = model_service.make_prediction(
            model_type=model_type,
            input_data=input_data,
            horizon=horizon,
            uncertainty=uncertainty
        )
        
        # Save to database
        prediction = Prediction.objects.create(
            model_type=model_type,
            input_data=input_data,
            predicted_soc=result['soc'],
            predicted_soh=result['soh'],
            predicted_rul=result['rul'],
            confidence_intervals=result.get('confidence_intervals'),
            prediction_horizon=horizon,
            execution_time=result['execution_time']
        )
        
        logger.info(f"Prediction task completed: {prediction.id}")
        
        return {
            'status': 'completed',
            'prediction_id': prediction.id,
            'result': result,
        }
        
    except Exception as e:
        logger.error(f"Prediction task failed: {e}")
        self.update_state(state='FAILURE', meta={'error': str(e)})
        raise


@shared_task(bind=True, name='tasks.batch_predict')
def batch_predict(self, model_type, input_data_list, horizon=20):
    """
    Batch prediction task
    """
    from forecasting.services import model_service
    
    results = []
    total = len(input_data_list)
    
    for idx, input_data in enumerate(input_data_list):
        try:
            self.update_state(
                state='PROGRESS',
                meta={'current': idx + 1, 'total': total}
            )
            
            result = model_service.make_prediction(
                model_type=model_type,
                input_data=input_data,
                horizon=horizon
            )
            results.append(result)
            
        except Exception as e:
            logger.error(f"Batch prediction item {idx} failed: {e}")
            results.append({'error': str(e)})
    
    return {
        'status': 'completed',
        'total': total,
        'results': results
    }
