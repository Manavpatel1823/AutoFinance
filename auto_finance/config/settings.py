import os
from dotenv import load_dotenv
import logging

logger = logging.getLogger(__name__)

def load_config():
    """Load configuration from environment variables"""
    logger.info("Loading configuration from environment")
    load_dotenv()
    
    required_vars = [
        'GOOGLE_API_KEY',
        'FINNHUB_KEY'
    ]
    
    # Check for missing variables
    missing_vars = [var for var in required_vars if not os.getenv(var)]
    if missing_vars:
        logger.error(f"Missing required environment variables: {missing_vars}")
        raise ValueError(
            f"Missing required environment variables: {', '.join(missing_vars)}"
        )
    
    # Set up logging level
    log_level = os.getenv('LOG_LEVEL', 'INFO')
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    logger.info(f"Log level set to {log_level}")
    
    config = {
        'google_api_key': os.getenv('GOOGLE_API_KEY'),
        'google_model_name': os.getenv('GOOGLE_MODEL_NAME', 'gemini-2.5-pro'), #gemini-1.5-flash
        'google_temperature': float(os.getenv('GOOGLE_TEMPERATURE', '0.3')),
        'finnhub_key': os.getenv('FINNHUB_KEY'),
        'log_level': log_level,
    }
    
    logger.debug("Configuration loaded successfully")
    return config