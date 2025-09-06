
ollama serve
python app.py
curl http://localhost:5001/health
curl -X POST http://localhost:5001/classify \
  -H "Content-Type: application/json" \
  -d '{"text": "I cannot login to my account"}'


![Alt text](image.png)