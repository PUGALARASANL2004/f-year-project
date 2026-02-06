"""
Celery tasks for synthetic data generation
"""
from celery import shared_task
import logging
import time
import numpy as np
import os
from django.conf import settings

logger = logging.getLogger(__name__)


@shared_task(bind=True, name='tasks.generate_synthetic_data')
def generate_synthetic_data(self, model_type, num_samples, latent_dim=128):
    """
    Async task for synthetic data generation
    """
    from forecasting.services import model_service
    from forecasting.models import SyntheticDataGeneration
    
    # Create database record
    generation = SyntheticDataGeneration.objects.create(
        model_type=model_type,
        num_samples=num_samples,
        latent_dim=latent_dim,
        status='running'
    )
    
    try:
        self.update_state(state='PROGRESS', meta={'status': 'Generating data...'})
        
        start_time = time.time()
        
        # Generate data
        synthetic_data = model_service.generate_synthetic_data(
            model_type=model_type,
            num_samples=num_samples,
            latent_dim=latent_dim
        )
        
        # Save to file
        output_dir = settings.ML_CONFIG['RESULTS_DIR']
        os.makedirs(output_dir, exist_ok=True)
        
        timestamp = int(time.time())
        output_file = os.path.join(
            output_dir,
            f'synthetic_{model_type}_{num_samples}_{timestamp}.npy'
        )
        np.save(output_file, synthetic_data)
        
        execution_time = time.time() - start_time
        
        # Update database record
        generation.status = 'completed'
        generation.output_file = output_file
        generation.execution_time = execution_time
        generation.quality_metrics = {
            'shape': synthetic_data.shape,
            'mean': float(np.mean(synthetic_data)),
            'std': float(np.std(synthetic_data)),
        }
        generation.save()
        
        logger.info(f"Synthetic data generation completed: {generation.id}")
        
        return {
            'status': 'completed',
            'generation_id': generation.id,
            'output_file': output_file,
            'num_samples': num_samples,
            'execution_time': execution_time,
        }
        
    except Exception as e:
        logger.error(f"Synthetic data generation failed: {e}")
        generation.status = 'failed'
        generation.error_message = str(e)
        generation.save()
        
        self.update_state(state='FAILURE', meta={'error': str(e)})
        raise
