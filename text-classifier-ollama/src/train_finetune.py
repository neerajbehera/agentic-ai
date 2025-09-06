import json
import requests
from typing import List, Dict
import os
from datetime import datetime

class OllamaFineTuner:
    def __init__(self, base_url: str = "http://localhost:11435"):
        self.base_url = base_url
        self.training_data_file = "data/training_data.json"
        
    def load_training_data(self) -> List[Dict]:
        """Load training data from JSON file"""
        try:
            with open(self.training_data_file, 'r') as f:
                return json.load(f)
        except FileNotFoundError:
            print(f"❌ Training data file {self.training_data_file} not found")
            print("💡 Create data/training_data.json with your training examples")
            return []
    
    def prepare_training_data(self, data: List[Dict]) -> List[Dict]:
        """Prepare data in chat format for fine-tuning"""
        formatted_data = []
        
        for item in data:
            conversation = {
                "messages": [
                    {
                        "role": "system",
                        "content": f"You are a text classification expert. Always return only comma-separated tags from the available options. Do not include any explanations."
                    },
                    {
                        "role": "user", 
                        "content": f"Text: {item['text']}\n\nTags:"
                    },
                    {
                        "role": "assistant",
                        "content": ", ".join(item['tags'])
                    }
                ]
            }
            formatted_data.append(conversation)
        
        return formatted_data
    
    def create_modelfile(self, model_name: str, training_data: List[Dict]) -> str:
        """Create a Modelfile for fine-tuning"""
        modelfile_content = f"""FROM {model_name}

# System prompt for classification
PARAMETER temperature 0.1
PARAMETER top_p 0.9  
PARAMETER top_k 40

# Template for classification tasks
TEMPLATE '''
<|system|>
You are a text classification expert. Analyze the following text and assign relevant tags.
Return only comma-separated tags, nothing else.<|end|>
<|user|>
Text: {{{{ .Text }}}}

Tags:<|end|>
<|assistant|>
'''

# Training examples
"""
        
        # Add training examples
        for i, item in enumerate(training_data[:10]):  # Limit to first 10 examples
            modelfile_content += f"\n# Example {i+1}\n"
            modelfile_content += f"MESSAGE <|system|>You are a classification expert<|end|>\\\n"
            modelfile_content += f"  <|user|>Text: {item['text']}\\n\\nTags:<|end|>\\\n"
            modelfile_content += f"  <|assistant|>{', '.join(item['tags'])}<|end|>\n"
        
        return modelfile_content
    
    def create_finetune_job(self, base_model: str, new_model_name: str):
        """Create fine-tuning job using Ollama's Modelfile approach"""
        
        # Load and prepare training data
        raw_data = self.load_training_data()
        if not raw_data:
            return None
        
        print(f"📊 Loaded {len(raw_data)} training examples")
        
        # Create Modelfile
        modelfile_content = self.create_modelfile(base_model, raw_data)
        
        # Save Modelfile
        modelfile_path = f"models/{new_model_name}.Modelfile"
        os.makedirs("models", exist_ok=True)
        
        with open(modelfile_path, 'w') as f:
            f.write(modelfile_content)
        
        print(f"📝 Created Modelfile: {modelfile_path}")
        
        # Create new model using Ollama CLI
        try:
            import subprocess
            result = subprocess.run([
                "ollama", "create", new_model_name, "-f", modelfile_path
            ], capture_output=True, text=True, timeout=300)
            
            if result.returncode == 0:
                print(f"✅ Successfully created fine-tuned model: {new_model_name}")
                return new_model_name
            else:
                print(f"❌ Failed to create model: {result.stderr}")
                return None
                
        except Exception as e:
            print(f"❌ Error creating model: {e}")
            return None
    
    def evaluate_model(self, model_name: str, test_data: List[Dict]):
        """Evaluate the fine-tuned model"""
        print(f"🧪 Evaluating model: {model_name}")
        
        correct = 0
        total = len(test_data)
        
        for i, item in enumerate(test_data):
            try:
                # Test the model
                response = requests.post(
                    f"{self.base_url}/api/generate",
                    json={
                        "model": model_name,
                        "prompt": f"Text: {item['text']}\n\nTags:",
                        "stream": False
                    },
                    timeout=30
                )
                
                if response.status_code == 200:
                    predicted_tags = response.json()["response"].strip().split(", ")
                    expected_tags = item['tags']
                    
                    # Check if prediction matches
                    if set(predicted_tags) == set(expected_tags):
                        correct += 1
                        print(f"✅ Example {i+1}: Correct")
                    else:
                        print(f"❌ Example {i+1}: Expected {expected_tags}, Got {predicted_tags}")
                
            except Exception as e:
                print(f"⚠️ Example {i+1}: Error - {e}")
        
        accuracy = correct / total if total > 0 else 0
        print(f"📊 Accuracy: {accuracy:.2%} ({correct}/{total})")
        return accuracy

def fine_tune_model():
    """Main fine-tuning function"""
    print("🎯 Starting Ollama Fine-Tuning")
    print("=" * 50)
    
    finetuner = OllamaFineTuner()
    
    # Check if Ollama is running
    try:
        response = requests.get("http://localhost:11435/api/tags", timeout=5)
        if response.status_code != 200:
            print("❌ Ollama is not running. Please start: ollama serve")
            return
    except:
        print("❌ Cannot connect to Ollama. Please start: ollama serve")
        return
    
    # Choose base model and new model name
    base_model = "mistral:7b-instruct-v0.2-q4_K_M"  # or "llama2:7b-chat-q4_K_M"
    new_model_name = f"text-classifier-{datetime.now().strftime('%Y%m%d')}"
    
    print(f"🏗️ Fine-tuning {base_model} -> {new_model_name}")
    
    # Create fine-tuned model
    success = finetuner.create_finetune_job(base_model, new_model_name)
    
    if success:
        print("\n🎉 Fine-tuning completed successfully!")
        print(f"🤖 New model: {new_model_name}")
        print(f"💡 Use it in your app: create_classifier(model='{new_model_name}')")
        
        # Evaluate the model (optional)
        test_data = finetuner.load_training_data()[:5]  # Use first 5 as test
        if test_data:
            finetuner.evaluate_model(new_model_name, test_data)
    else:
        print("❌ Fine-tuning failed")

if __name__ == '__main__':
    fine_tune_model()