from flask import Flask, render_template, request, jsonify
import joblib
import os
import re

app = Flask(__name__)

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE = os.path.join(BASE_DIR, 'sentiment_model.pkl')

print(f"Loading model from {MODEL_FILE}...")
try:
    model = joblib.load(MODEL_FILE)
    print("Model loaded successfully.")
except FileNotFoundError:
    model = None
    print("Error: Model file not found. Please train the model first.")

def clean_text(text):
    """
    Clean text function, same as in training to ensure consistency.
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'[^a-z0-9\s]', '', text)
    return text

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if not model:
        return jsonify({'error': 'Model not loaded'}), 500
    
    try:
        data = request.get_json()
        text = data.get('text', '')
        
        if not text:
            return jsonify({'error': 'No text provided'}), 400
        
        cleaned_text = clean_text(text)
        
        # Get probabilities [prob_class1, prob_class2]
        # Assuming classes are [1, 2] (Negative, Positive)
        # Check classes_ attribute if unsure, but typically sorted
        probs = model.predict_proba([cleaned_text])[0]
        
        # Assuming index 1 is Positive (label 2)
        # Index 0 is Negative (label 1)
        prob_positive = probs[1]
        
        if 0.35 <= prob_positive <= 0.65:
            sentiment = "Neutral"
        elif prob_positive > 0.65:
            sentiment = "Positive"
        else:
            sentiment = "Negative"
        
        return jsonify({
            'text': text,
            'sentiment': sentiment,
            'confidence': f"{max(probs)*100:.1f}%"
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("Starting Flask app on http://localhost:5000")
    app.run(debug=True, port=5000)
