import logging
import time
from functools import wraps
from typing import Callable, Any
import json

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("text-classifier")

def retry(max_attempts: int = 3, delay: int = 1):
    """Retry decorator for API calls"""
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs) -> Any:
            last_exception = None
            for attempt in range(max_attempts):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    last_exception = e
                    if attempt < max_attempts - 1:
                        time.sleep(delay * (attempt + 1))
                    logger.warning(f"Attempt {attempt + 1} failed: {e}")
            raise last_exception
        return wrapper
    return decorator

def load_config() -> dict:
    """Load configuration from YAML file"""
    try:
        with open('config.yaml', 'r') as f:
            import yaml
            return yaml.safe_load(f)
    except FileNotFoundError:
        return {
            "ollama": {
                "base_url": "http://localhost:11434",
                "default_model": "mistral",
                "timeout": 30
            }
        }

def save_predictions(text: str, predictions: list, filename: str = "predictions.json"):
    """Save predictions to file for analysis"""
    try:
        try:
            with open(filename, 'r') as f:
                data = json.load(f)
        except FileNotFoundError:
            data = []
        
        data.append({
            "text": text,
            "predictions": predictions,
            "timestamp": time.time()
        })
        
        with open(filename, 'w') as f:
            json.dump(data, f, indent=2)
            
    except Exception as e:
        logger.error(f"Failed to save predictions: {e}")