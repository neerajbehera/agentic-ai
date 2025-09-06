#!/bin/bash

echo "🚀 Starting Text Classification Training Pipeline"
echo "================================================="

# Step 1: Generate synthetic data
echo "📊 Generating synthetic training data..."
python src/generate_training_data.py

# Step 2: Combine with existing data
echo "🔄 Combining training data..."
python -c "
import json
with open('data/training_data.json') as f1, open('data/synthetic_training.json') as f2:
    data1 = json.load(f1)
    data2 = json.load(f2)
    combined = data1 + data2
    with open('data/combined_training.json', 'w') as out:
        json.dump(combined, out, indent=2)
"
echo "✅ Combined data: $(wc -l < data/combined_training.json) examples"

# Step 3: Run fine-tuning
echo "🎯 Starting fine-tuning..."
python src/train_finetune.py

# Step 4: Test the new model
echo "🧪 Testing the fine-tuned model..."
python -c "
from src.ollama_classifier import OllamaTextClassifier
classifier = OllamaTextClassifier(model='llama2:7b-chat-q4_K_M')
result = classifier.predict('Payment failed during checkout')
print('Test prediction:', result)
"

echo "🎉 Training pipeline completed!"