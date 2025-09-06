#!/bin/bash

# Start Ollama service
echo "Starting Ollama service..."
ollama serve &

# Wait for Ollama to start
sleep 3

# Pull required models
echo "Pulling models..."
ollama pull mistral
ollama pull llama2
ollama pull phi3

# Start the classification service
echo "Starting text classification service..."
source ../venv/bin/activate
python src/app.py