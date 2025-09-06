#!/bin/bash

# Clean startup script without config files
ALTERNATIVE_PORT=11435
FLASK_PORT=5000

echo "🎯 Starting Ollama Text Classifier"
echo "=================================="

# Kill any existing processes
echo "🧹 Cleaning up existing processes..."
pkill -f "ollama" 2>/dev/null
pkill -f "python src/app.py" 2>/dev/null
sleep 2

# Clear port conflicts
echo "🚫 Clearing port conflicts..."
kill -9 $(lsof -ti:$ALTERNATIVE_PORT) 2>/dev/null
kill -9 $(lsof -ti:$FLASK_PORT) 2>/dev/null
sleep 1

# Start Ollama on alternative port
echo "🦙 Starting Ollama on port $ALTERNATIVE_PORT..."
OLLAMA_HOST="0.0.0.0:$ALTERNATIVE_PORT" ollama serve &
OLLAMA_PID=$!
sleep 5

# Check if Ollama started
if curl -s http://localhost:$ALTERNATIVE_PORT/api/tags > /dev/null; then
    echo "✅ Ollama running on port $ALTERNATIVE_PORT"
else
    echo "❌ Ollama failed to start, trying default port..."
    kill $OLLAMA_PID 2>/dev/null
    ollama serve &
    OLLAMA_PID=$!
    sleep 5
    ALTERNATIVE_PORT=11434
fi

# Modify the app to use the correct port temporarily
echo "🔧 Patching application for port $ALTERNATIVE_PORT..."

# Create a temporary modified version of ollama_classifier.py
cp src/ollama_classifier.py src/ollama_classifier.py.backup

# Use sed to modify the base URL directly in the file
sed -i '' 's/base_url: str = "http:\/\/localhost:11434"/base_url: str = "http:\/\/localhost:'$ALTERNATIVE_PORT'"/' src/ollama_classifier.py

echo "🐍 Starting Flask application..."
echo "🌐 Web interface: http://localhost:$FLASK_PORT"
echo "🦙 Ollama API: http://localhost:$ALTERNATIVE_PORT"
echo "🛑 Press Ctrl+C to stop all services"

# Start Flask application
python src/app.py &
FLASK_PID=$!

# Cleanup function
cleanup() {
    echo ""
    echo "🧹 Cleaning up and restoring files..."
    # Restore original file
    mv src/ollama_classifier.py.backup src/ollama_classifier.py 2>/dev/null
    # Kill processes
    kill $OLLAMA_PID 2>/dev/null
    kill $FLASK_PID 2>/dev/null
    pkill -f "ollama" 2>/dev/null
    echo "✅ Cleanup complete"
    exit 0
}

# Set up signal handler
trap cleanup SIGINT SIGTERM

# Wait for Flask to finish
wait $FLASK_PID
cleanup