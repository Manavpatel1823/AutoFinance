import os
from dotenv import load_dotenv

def load_config():
    """Load configuration from environment variables"""
    load_dotenv()
    
    required_vars = [
        'GOOGLE_API_KEY',
        'ALPHA_VANTAGE_KEY'
    ]
    
    # Check for required environment variables
    missing_vars = [var for var in required_vars if not os.getenv(var)]
    if missing_vars:
        raise ValueError(
            f"Missing required environment variables: {', '.join(missing_vars)}"
        )
    
    return {
        'google_api_key': os.getenv('GOOGLE_API_KEY'),
        'alpha_vantage_key': os.getenv('ALPHA_VANTAGE_KEY'),
        'log_level': os.getenv('LOG_LEVEL', 'INFO'),
    }