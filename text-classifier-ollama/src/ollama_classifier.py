import requests
import json
from typing import List, Dict, Optional
import time
from .utils import retry, logger
import ollama

class OllamaTextClassifier:
    def __init__(self, base_url: str = "http://localhost:11435", model: str = "llama2:7b-chat-q4_K_M"):
        self.base_url = base_url
        self.model = model
        self.tags = self.load_tags()
        self.session = requests.Session()
        
    def load_tags(self) -> List[str]:
        """Load available tags from file"""
        try:
            with open('data/tags.json', 'r') as f:
                return json.load(f)
        except FileNotFoundError:
            return []
    
    def is_ollama_running(self) -> bool:
        """Check if Ollama is running"""
        try:
            response = self.session.get(f"{self.base_url}/api/tags", timeout=5)
            return response.status_code == 200
        except requests.ConnectionError:
            return False
    
    @retry(max_attempts=3, delay=2)
    def generate_response(self, prompt: str, system: Optional[str] = None) -> str:
        """Generate response using Ollama Python library"""
        try:
            response = ollama.generate(
                model=self.model,
                prompt=prompt,
                system=system,
                options={
                    'temperature': 0.1,
                    'top_p': 0.9,
                    'top_k': 40
                }
            )
            return response['response']
        except Exception as e:
            logger.error(f"Ollama library error: {e}")
            raise
    
    def create_classification_prompt(self, text: str) -> str:
        """Create prompt for classification"""
        tags_str = ", ".join(self.tags)
        return f"""
Text: "{text}"

Analyze this text and assign relevant tags from the following options: {tags_str}.
Return only comma-separated tags, nothing else.

Tags:
"""
    
    def extract_tags(self, response: str) -> List[str]:
        """Extract tags from Ollama response"""
        # Clean and normalize response
        response = response.strip().lower()
        
        # Remove any explanatory text and get only tags
        lines = response.split('\n')
        tags_line = lines[0] if lines else response
        
        # Split by commas and clean
        possible_tags = [tag.strip() for tag in tags_line.split(',')]
        
        # Match against known tags
        valid_tags = []
        for tag in possible_tags:
            # Fuzzy matching for typos or variations
            for known_tag in self.tags:
                if known_tag.lower() in tag.lower() or tag.lower() in known_tag.lower():
                    valid_tags.append(known_tag)
                    break
        
        return list(set(valid_tags))  # Remove duplicates
    
    def predict(self, text: str) -> List[Dict]:
        """Predict tags for given text"""
        if not self.is_ollama_running():
            return [{"error": "Ollama is not running. Please start Ollama service."}]
        
        system_prompt = f"""You are a text classification expert. 
        Always return only comma-separated tags from this list: {', '.join(self.tags)}.
        Do not include any explanations, just the tags."""
        
        user_prompt = self.create_classification_prompt(text)
        
        try:
            response = self.generate_response(user_prompt, system_prompt)
            predicted_tags = self.extract_tags(response)
            
            return [{"tag": tag, "confidence": "high", "source": "ollama"} 
                   for tag in predicted_tags]
            
        except Exception as e:
            return [{"error": f"Prediction failed: {str(e)}"}]
    
    def batch_predict(self, texts: List[str]) -> List[List[Dict]]:
        """Predict tags for multiple texts"""
        results = []
        for i, text in enumerate(texts):
            results.append(self.predict(text))
            # Small delay to avoid overwhelming Ollama
            if i < len(texts) - 1:
                time.sleep(0.1)
        return results
    
    def get_available_models(self) -> List[str]:
        """Get list of available Ollama models"""
        try:
            response = self.session.get(f"{self.base_url}/api/tags")
            models = response.json().get("models", [])
            return [model["name"] for model in models]
        except:
            return []

# Factory function for easy classifier creation
def create_classifier(model: str = "mistral") -> OllamaTextClassifier:
    return OllamaTextClassifier(model=model)