from flask import Flask, render_template, request, jsonify
from predict import TagClassifier
import logging
import os

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Initialize classifier with configurable settings
classifier = TagClassifier(
    model_name=os.getenv('OLLAMA_MODEL', 'tag-classifier'),
    base_url=os.getenv('OLLAMA_BASE_URL', 'http://localhost:11434'),
    timeout=int(os.getenv('OLLAMA_TIMEOUT', '30'))
)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/health')
def health_check():
    """Health check endpoint for deployment"""
    try:
        # Test Ollama connection
        status = classifier.health_check()
        return jsonify({
            'status': 'healthy',
            'ollama_connected': status,
            'model': classifier.model_name
        })
    except Exception as e:
        return jsonify({
            'status': 'unhealthy',
            'error': str(e)
        }), 500

@app.route('/classify', methods=['POST'])
def classify_text():
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No JSON data provided'}), 400
            
        text = data.get('text', '')
        
        if not text or not isinstance(text, str) or len(text.strip()) == 0:
            return jsonify({'error': 'Valid text is required'}), 400
        
        if len(text) > 1000:  # Reasonable length limit
            return jsonify({'error': 'Text too long. Maximum 1000 characters.'}), 400
        
        logger.info(f"Classifying text: {text[:100]}...")  # Log first 100 chars
        
        prediction = classifier.predict(text)
        logger.info(f"Prediction: {prediction}")
        
        return jsonify({
            'prediction': prediction,
            'text': text[:100] + '...' if len(text) > 100 else text
        })
    
    except requests.exceptions.Timeout:
        logger.error("Request timeout when calling Ollama")
        return jsonify({'error': 'Service timeout. Please try again.'}), 504
        
    except requests.exceptions.ConnectionError:
        logger.error("Cannot connect to Ollama server")
        return jsonify({'error': 'Ollama server not available. Please ensure Ollama is running.'}), 503
        
    except Exception as e:
        logger.error(f"Error in classification: {str(e)}")
        return jsonify({'error': 'Internal server error'}), 500

@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    host = os.getenv('FLASK_HOST', '0.0.0.0')
    port = int(os.getenv('FLASK_PORT', '5001'))
    debug = os.getenv('FLASK_DEBUG', 'False').lower() == 'true'
    
    logger.info(f"Starting Flask server on {host}:{port}")
    logger.info(f"Ollama endpoint: {classifier.base_url}")
    logger.info(f"Model: {classifier.model_name}")
    
    app.run(host=host, port=port, debug=debug)