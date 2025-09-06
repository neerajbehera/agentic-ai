import requests
import json
import time
import logging

# Setup logging
logger = logging.getLogger(__name__)

class TagClassifier:
    def __init__(self, model_name="tag-classifier:latest", base_url="http://localhost:11434", timeout=30):
        self.model_name = model_name
        self.base_url = base_url.rstrip('/')  # Remove trailing slash
        self.timeout = timeout
        self.session = requests.Session()
        
        # Configure session
        self.session.headers.update({
            'Content-Type': 'application/json',
            'Accept': 'application/json'
        })
        
        logger.info(f"Initialized TagClassifier with model: {model_name}, base_url: {base_url}")

    def health_check(self):
        """Check if Ollama server is available and model exists"""
        try:
            # Check server status
            response = self.session.get(f"{self.base_url}/api/tags", timeout=5)
            response.raise_for_status()
            
            # Check if model exists
            models = response.json().get('models', [])
            model_exists = any(model['name'] == self.model_name for model in models)
            
            if not model_exists:
                logger.warning(f"Model '{self.model_name}' not found in Ollama. Available models: {[m['name'] for m in models]}")
            
            return model_exists
            
        except requests.exceptions.RequestException as e:
            logger.error(f"Health check failed: {e}")
            return False

    def predict(self, text):
        """Classify text using the trained model with enhanced prompt"""
        # Enhanced prompt for better results
        prompt = self._create_enhanced_prompt(text)
        
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.1,
                "top_p": 0.9,
                "top_k": 40
            }
        }
        
        try:
            start_time = time.time()
            response = self.session.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=self.timeout
            )
            response.raise_for_status()
            
            result = response.json()
            processing_time = time.time() - start_time
            
            logger.info(f"Prediction completed in {processing_time:.2f}s")
            
            # Clean up the response
            prediction = result.get('response', '').strip()
            
            # Remove any extra text that might come after the tags
            if '\n' in prediction:
                prediction = prediction.split('\n')[0]
            
            return prediction
            
        except requests.exceptions.Timeout:
            logger.error("Ollama request timeout")
            raise
        except requests.exceptions.ConnectionError:
            logger.error("Cannot connect to Ollama server")
            raise
        except requests.exceptions.HTTPError as e:
            logger.error(f"Ollama API error: {e}")
            if response.status_code == 404:
                return f"Error: Model '{self.model_name}' not found. Please ensure the model is created."
            else:
                return f"Error: Ollama API returned {response.status_code}"
        except Exception as e:
            logger.error(f"Unexpected error in prediction: {e}")
            return f"Error: {str(e)}"

    def _create_enhanced_prompt(self, text):
        """Create enhanced prompt for better classification results"""
        return f"""SUPPORT TICKET CLASSIFICATION

TEXT: "{text}"

AVAILABLE TAGS: account, login, payment, error, technical, password, refund, billing, email, server

EXAMPLES:
- "I can't login to my account" → login,account,password
- "Payment failed with error 500" → payment,error,technical  
- "Server is down and email not working" → server,technical,email
- "Need refund for last month" → refund,billing
- "Password reset not working" → password,technical,error

INSTRUCTIONS:
1. Analyze the support ticket text
2. Select all relevant tags from the available list
3. Return ONLY comma-separated tags
4. No explanations, no additional text
5. If no tags match, return "unknown"

TAGS:"""

    def batch_predict(self, texts):
        """Predict multiple texts at once"""
        results = []
        for text in texts:
            results.append(self.predict(text))
            time.sleep(0.1)  # Small delay to avoid overwhelming the server
        return results

def test_predictions():
    """Test the model with some sample texts"""
    classifier = TagClassifier()
    
    # First check health
    if not classifier.health_check():
        print("❌ Ollama health check failed. Please ensure:")
        print("  1. Ollama server is running: 'ollama serve'")
        print("  2. Model exists: 'ollama list'")
        print("  3. If model doesn't exist, create it first")
        return
    
    test_texts = [
        "I can't login to my account, it says password is wrong",
        "Payment failed with error code 500",
        "Server is down and I can't access my email",
        "Need refund for last month's billing",
        "Technical issues with password reset",
        "This is a completely unrelated text that shouldn't match any tags"
    ]
    
    print("🧪 Testing predictions:")
    print("=" * 70)
    
    for i, text in enumerate(test_texts, 1):
        print(f"\nTest {i}:")
        print(f"Text: {text}")
        
        prediction = classifier.predict(text)
        print(f"Predicted Tags: {prediction}")
        
        print("-" * 70)

if __name__ == "__main__":
    test_predictions()