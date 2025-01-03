class APIError(Exception):
    """Exception raised for API-related errors."""
    pass

class ConfigurationError(Exception):
    """Exception raised for configuration-related errors"""
    pass

class ValidationError(Exception):
    """Exception raised for data validation errors"""
    pass 