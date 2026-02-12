"""
Cloud storage utility for downloading ML models from Google Drive.
Supports caching to avoid repeated downloads.
"""
import os
import logging
from pathlib import Path
from django.conf import settings

logger = logging.getLogger(__name__)

def download_from_google_drive(file_id, destination_path, force_download=False):
    """
    Download a file from Google Drive using its file ID.
    
    Args:
        file_id (str): Google Drive file ID (from shareable link)
        destination_path (str or Path): Local path to save the downloaded file
        force_download (bool): If True, download even if file exists locally
    
    Returns:
        str: Path to the downloaded file
    
    Example:
        >>> model_path = download_from_google_drive(
        ...     file_id='1ABC123def456GHI789',
        ...     destination_path='/path/to/model.pth'
        ... )
    """
    destination_path = Path(destination_path)
    
    # Check if file already exists (caching)
    if destination_path.exists() and not force_download:
        logger.info(f"File already exists at {destination_path}, using cached version")
        return str(destination_path)
    
    # Create parent directory if it doesn't exist
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    
    try:
        # Import gdown only when needed to avoid dependency issues
        import gdown
        
        # Construct Google Drive download URL
        url = f'https://drive.google.com/uc?id={file_id}'
        
        logger.info(f"Downloading file from Google Drive (ID: {file_id})...")
        gdown.download(url, str(destination_path), quiet=False)
        
        logger.info(f"Successfully downloaded file to {destination_path}")
        return str(destination_path)
        
    except ImportError:
        logger.error("gdown package not installed. Install with: pip install gdown")
        raise ImportError("gdown is required for Google Drive downloads. Install with: pip install gdown")
    
    except Exception as e:
        logger.error(f"Failed to download file from Google Drive: {e}")
        raise


def get_model_path(model_name, gdrive_file_id=None):
    """
    Get the path to a model file, downloading from Google Drive if necessary.
    
    Args:
        model_name (str): Name of the model file (e.g., 'lstm_model.pth')
        gdrive_file_id (str, optional): Google Drive file ID. If None, uses local path.
    
    Returns:
        Path: Path to the model file
    
    Example:
        >>> model_path = get_model_path('lstm_model.pth', gdrive_file_id='1ABC...')
    """
    # Define model cache directory
    cache_dir = settings.MEDIA_ROOT / 'model_cache'
    cache_dir.mkdir(parents=True, exist_ok=True)
    
    local_path = cache_dir / model_name
    
    # If Google Drive file ID is provided and file doesn't exist locally, download it
    if gdrive_file_id and not local_path.exists():
        logger.info(f"Model {model_name} not found locally, downloading from Google Drive...")
        download_from_google_drive(gdrive_file_id, local_path)
    
    # If file still doesn't exist, check in project's checkpoints directory
    if not local_path.exists():
        project_path = settings.ML_CONFIG.get('CHECKPOINT_DIR', Path()) / model_name
        if project_path.exists():
            logger.info(f"Using model from project directory: {project_path}")
            return project_path
    
    return local_path


def download_all_models():
    """
    Download all configured models from Google Drive.
    This can be run as a management command or during deployment.
    
    Reads file IDs from environment variables:
    - GDRIVE_MODEL_FILE_ID
    - GDRIVE_DATASET_FILE_ID
    """
    from django.conf import settings
    import environ
    
    env = environ.Env()
    
    models_config = {
        'model.pth': env('GDRIVE_MODEL_FILE_ID', default=None),
        'dataset.pkl': env('GDRIVE_DATASET_FILE_ID', default=None),
    }
    
    for model_name, file_id in models_config.items():
        if file_id:
            try:
                get_model_path(model_name, gdrive_file_id=file_id)
                logger.info(f"✓ {model_name} ready")
            except Exception as e:
                logger.warning(f"✗ Failed to download {model_name}: {e}")
        else:
            logger.info(f"⊘ No Google Drive ID configured for {model_name}")
