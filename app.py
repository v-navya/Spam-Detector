from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np

app = Flask(__name__)

# Force CORS for all routes
CORS(app, resources={r"/*": {"origins": "*"}})

model      = joblib.load('model.pkl')
vectorizer = joblib.load('vectorizer.pkl')

@app.route('/')
def home():
    return jsonify({'message': 'Spam Detector API is running!'})

@app.route('/predict', methods=['POST', 'OPTIONS'])
def predict():
    if request.method == 'OPTIONS':
        response = app.make_default_options_response()
        response.headers['Access-Control-Allow-Origin'] = '*'
        response.headers['Access-Control-Allow-Headers'] = 'Content-Type'
        response.headers['Access-Control-Allow-Methods'] = 'POST, OPTIONS'
        return response

    data = request.get_json()
    text = data.get('text', '').strip()

    if not text:
        return jsonify({'error': 'No text provided'}), 400

    vec  = vectorizer.transform([text])
    pred = model.predict(vec)[0]
    prob = model.predict_proba(vec)[0]

    return jsonify({
        'label':      'SPAM' if pred == 1 else 'HAM',
        'confidence': round(float(np.max(prob)) * 100, 1),
        'spam_prob':  round(float(prob[1]) * 100, 1),
        'ham_prob':   round(float(prob[0]) * 100, 1)
    })

@app.route('/health')
def health():
    return jsonify({ 'status': 'ok' })

if __name__ == '__main__':
    app.run(debug=True, port=5000)