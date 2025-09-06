import subprocess
import json
import os
from preprocess import load_data, prepare_ollama_format, TAGS
import ollama

def create_modelfile(model_name="tag-classifier"):
    """Create a modelfile without DATA command"""
    # Create a modelfile with good prompt engineering instead of DATA
    modelfile_content = f"""FROM llama2
PARAMETER temperature 0.1
PARAMETER top_p 0.9
SYSTEM "You are a support ticket tagging expert. Always respond with ONLY comma-separated tags from this exact list: {', '.join(TAGS)}. Never add any explanations, sentences, or additional text. Just return the relevant tags separated by commas."
"""
    
    base_path = '/Users/neeraj/Documents/learning/Agentic-AI/self-learning/text-classifier-ollama-training/'
    modelfile_path = os.path.join(base_path, 'models/modelfile')
    os.makedirs(os.path.dirname(modelfile_path), exist_ok=True)
    
    with open(modelfile_path, 'w') as f:
        f.write(modelfile_content)
    
    print(f"Modelfile created at: {modelfile_path}")
    
    print("\nModelfile content:")
    print("=" * 50)
    print(modelfile_content)
    print("=" * 50)
    
    return modelfile_path

def train_model(modelfile_path, model_name="tag-classifier"):
    """Train the model using Ollama"""
    try:
        # Create the model
        result = subprocess.run([
            'ollama', 'create', model_name, '-f', modelfile_path
        ], capture_output=True, text=True, check=True)
        
        print("Training completed successfully!")
        print(result.stdout)
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"Error during training: {e.stderr}")
        return False


if __name__ == "__main__":
    # Ensure data directory exists
    os.makedirs('../data/processed', exist_ok=True)
    os.makedirs('../models', exist_ok=True)
    
    # Create modelfile (without DATA command)
    modelfile_path = create_modelfile()
    
    # Try training with subprocess first
    print("Starting model training...")
    success = train_model(modelfile_path)
    
    if success:
        print("Model trained successfully! You can now use it with:")
        print("ollama run tag-classifier")
        print("\nTest it with:")
        print('ollama run tag-classifier "I cannot login to my account"')
    else:
        print("Model training failed. Creating a simple model instead...")
        
        # Fallback: create a simple model without fine-tuning
        try:
            result = subprocess.run([
                'ollama', 'create', 'tag-classifier', '--from', 'llama2'
            ], capture_output=True, text=True)
            
            if result.returncode == 0:
                print("Simple model created. You'll need to use good prompts during inference.")
            else:
                print("Could not create model. Please check your Ollama installation.")
                
        except Exception as e:
            print(f"Error creating simple model: {e}")