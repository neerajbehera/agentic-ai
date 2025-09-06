import sys
import os
import json

# Add the project root to Python path to resolve imports
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from flask import Flask, request, jsonify, render_template

# Import your custom modules
try:
    from src.ollama_classifier import create_classifier
    from src.utils import logger, save_predictions
except ImportError:
    # Fallback for direct execution
    from ollama_classifier import create_classifier
    from utils import logger, save_predictions

app = Flask(__name__)
classifier = create_classifier()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        text = data.get('text', '').strip()
        
        if not text:
            return jsonify({'error': 'No text provided'}), 400
        
        if len(text) > 1000:
            return jsonify({'error': 'Text too long. Maximum 1000 characters.'}), 400
        
        predictions = classifier.predict(text)
        
        # Save prediction for analysis
        save_predictions(text, predictions)
        
        return jsonify({
            'text': text,
            'predictions': predictions,
            'model': classifier.model
        })
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/batch-predict', methods=['POST'])
def batch_predict():
    try:
        data = request.get_json()
        texts = data.get('texts', [])
        
        if not texts or not isinstance(texts, list):
            return jsonify({'error': 'No texts provided or invalid format'}), 400
        
        if len(texts) > 50:
            return jsonify({'error': 'Too many texts. Maximum 50 per batch.'}), 400
        
        results = classifier.batch_predict(texts)
        
        return jsonify({
            'results': [
                {'text': text, 'predictions': preds}
                for text, preds in zip(texts, results)
            ],
            'model': classifier.model
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/models')
def get_models():
    try:
        models = classifier.get_available_models()
        return jsonify({'models': models, 'current_model': classifier.model})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/health')
def health():
    is_healthy = classifier.is_ollama_running()
    return jsonify({
        'status': 'healthy' if is_healthy else 'unhealthy',
        'ollama_running': is_healthy,
        'model': classifier.model
    })

@app.route('/api/switch-model', methods=['POST'])
def switch_model():
    try:
        data = request.get_json()
        new_model = data.get('model')
        
        if not new_model:
            return jsonify({'error': 'No model specified'}), 400
        
        global classifier
        classifier = create_classifier(model=new_model)
        
        return jsonify({
            'message': f'Switched to model: {new_model}',
            'model': new_model
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # Create templates directory if it doesn't exist
    templates_dir = os.path.join(project_root, 'templates')
    os.makedirs(templates_dir, exist_ok=True)
    
    # Create enhanced HTML template
    template_path = os.path.join(templates_dir, 'index.html')
    with open(template_path, 'w') as f:
        f.write('''
        <!DOCTYPE html>
        <html>
        <head>
            <title>Ollama Text Classifier!</title>
            <style>
                body { font-family: -apple-system, BlinkMacSystemFont, sans-serif; max-width: 1000px; margin: 0 auto; padding: 20px; }
                .container { margin-top: 20px; }
                textarea { width: 100%; height: 120px; padding: 12px; border: 1px solid #ddd; border-radius: 8px; font-size: 14px; }
                button { padding: 12px 24px; background: #007bff; color: white; border: none; border-radius: 6px; cursor: pointer; font-size: 16px; }
                button:hover { background: #0056b3; }
                .results { margin-top: 24px; padding: 20px; background: #f8f9fa; border-radius: 8px; }
                .prediction { background: white; padding: 12px; margin: 8px 0; border-radius: 6px; border-left: 4px solid #007bff; }
                .model-selector { margin: 15px 0; padding: 12px; background: #e9ecef; border-radius: 6px; }
                .status { padding: 10px; border-radius: 6px; margin: 10px 0; }
                .status.healthy { background: #d4edda; color: #155724; }
                .status.unhealthy { background: #f8d7da; color: #721c24; }
                .error { color: #dc3545; background: #f8d7da; padding: 10px; border-radius: 4px; }
            </style>
        </head>
        <body>
            <div class="container">
                <h1>🦙 Ollama Text Classifier</h1>
                
                <div id="status" class="status"></div>
                
                <div class="model-selector">
                    <label for="modelSelect">Select Model: </label>
                    <select id="modelSelect">
                        <option value="mistral">Mistral 7B</option>
                        <option value="llama2">Llama 2</option>
                        <option value="phi3">Phi-3</option>
                    </select>
                    <button onclick="switchModel()">Switch Model</button>
                </div>
                
                <textarea id="textInput" placeholder="Enter text to classify..."></textarea>
                <br>
                <button onclick="predict()">Classify Text</button>
                <button onclick="checkHealth()">Check Health</button>
                
                <div id="results" class="results"></div>
            </div>

            <script>
                async function checkHealth() {
                    try {
                        const response = await fetch('/api/health');
                        const data = await response.json();
                        
                        const statusDiv = document.getElementById('status');
                        statusDiv.className = `status ${data.ollama_running ? 'healthy' : 'unhealthy'}`;
                        statusDiv.innerHTML = data.ollama_running ? 
                            `✅ Ollama is running | Model: ${data.model}` : 
                            `❌ Ollama is not running. Please start Ollama service.`;
                    } catch (error) {
                        document.getElementById('status').innerHTML = 
                            `<div class="error">Health check failed: ${error.message}</div>`;
                    }
                }
                
                async function switchModel() {
                    const modelSelect = document.getElementById('modelSelect');
                    const model = modelSelect.value;
                    
                    try {
                        const response = await fetch('/api/switch-model', {
                            method: 'POST',
                            headers: { 'Content-Type': 'application/json' },
                            body: JSON.stringify({ model: model })
                        });
                        
                        const data = await response.json();
                        alert(data.message || data.error);
                        checkHealth();
                    } catch (error) {
                        alert('Failed to switch model: ' + error.message);
                    }
                }
                
                async function predict() {
                    const text = document.getElementById('textInput').value;
                    console.log('predict ',text);
                    if (!text) {
                        alert('Please enter some text');
                        return;
                    }
                    
                    try {
                        const response = await fetch('/api/predict', {
                            method: 'POST',
                            headers: { 'Content-Type': 'application/json' },
                            body: JSON.stringify({ text: text })
                        });
                        
                        const data = await response.json();
                        console.log('response',data);
                        displayResults(data);
                    } catch (error) {
                        document.getElementById('results').innerHTML = 
                            `<div class="error">Prediction failed: ${error.message}</div>`;
                    }
                }
                
                function displayResults(data) {
                    const resultsDiv = document.getElementById('results');
                    
                    if (data.error) {
                        resultsDiv.innerHTML = `<div class="error">Error: ${data.error}</div>`;
                        return;
                    }
                    
                    let html = `<h3>Classification Results</h3>`;
                    html += `<p><strong>Text:</strong> "${data.text}"</p>`;
                    html += `<p><strong>Model:</strong> ${data.model}</p>`;
                    
                    if (data.predictions && data.predictions.length > 0) {
                        html += `<h4>Predicted Tags:</h4>`;
                        data.predictions.forEach(pred => {
                            if (pred.error) {
                                html += `<div class="prediction error">Error: ${pred.error}</div>`;
                            } else {
                                html += `
                                    <div class="prediction">
                                        <strong>${pred.tag}</strong> 
                                        <span>(${pred.confidence} confidence)</span>
                                    </div>
                                `;
                            }
                        });
                    } else {
                        html += '<div>No tags predicted or classification failed</div>';
                    }
                    
                    resultsDiv.innerHTML = html;
                }
                
                // Check health on page load
                checkHealth();
            </script>
        </body>
        </html>
        ''')
    
    # Run the application
    app.run(debug=True, host='0.0.0.0', port=5001)