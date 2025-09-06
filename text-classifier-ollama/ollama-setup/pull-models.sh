#!/bin/bash

# Pull models for text classification
echo "Pulling Ollama models..."

# Mistral (recommended for classification)
ollama pull mistral:7b-instruct-v0.2-q4_K_M

# Llama 2 (alternative)
ollama pull llama2:7b-chat-q4_K_M

# Phi-3 (small and efficient)
ollama pull phi3:3.8b-mini-instruct-q4_K_M

echo "Models pulled successfully!"
echo "Available models:"
ollama list