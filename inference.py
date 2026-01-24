import joblib
import sys
import re

# Paths
model_file = r'c:\projects\sentiment-analysis\sentiment_model.pkl'

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'[^a-z0-9\s]', '', text)
    return text

def predict(text):
    try:
        model = joblib.load(model_file)
    except FileNotFoundError:
        print("Model file not found. Please run train_model.py first.")
        return

    cleaned = clean_text(text)
    prediction = model.predict([cleaned])[0]
    
    sentiment = "Positive" if prediction == 2 else "Negative"
    print(f"Text: {text}")
    print(f"Sentiment: {sentiment}")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        text_to_predict = " ".join(sys.argv[1:])
        predict(text_to_predict)
    else:
        print("Usage: python inference.py <text_to_analyze>")
        # Test example
        predict("This product is amazing! I love it.")
        predict("Terrible experience. Waste of money.")
