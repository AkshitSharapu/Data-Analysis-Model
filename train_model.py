import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, ConfusionMatrixDisplay
import joblib
import re
import matplotlib.pyplot as plt

# Paths
input_file = r'c:\projects\sentiment-analysis\train_sample.csv'
model_file = r'c:\projects\sentiment-analysis\sentiment_model.pkl'
cm_file = r'c:\projects\sentiment-analysis\confusion_matrix.png'

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'http\S+', '', text) # remove urls
    text = re.sub(r'[^a-z0-9\s]', '', text) # remove punctuation
    return text

def train():
    print("Loading data...")
    try:
        df = pd.read_csv(input_file)
    except FileNotFoundError:
        print("Sample file not found. Please run create_sample.py first.")
        return

    # Preprocess
    print("Preprocessing...")
    df['full_text'] = df['title'].fillna('') + " " + df['text'].fillna('')
    df['clean_text'] = df['full_text'].apply(clean_text)
    
    X = df['clean_text']
    y = df['label']
    
    # Split
    print("Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Pipeline
    print("Training model (LinearSVC + N-grams + Calibration)...")
    # LinearSVC doesn't provide probs by default, so we wrap it
    linear_svc = LinearSVC(max_iter=1000, dual=False)
    calibrated_svc = CalibratedClassifierCV(linear_svc, method='sigmoid')

    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=10000, stop_words='english', ngram_range=(1, 2))),
        ('clf', calibrated_svc)
    ])
    
    pipeline.fit(X_train, y_train)
    
    # Evaluate
    print("Evaluating...")
    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc}")
    print(classification_report(y_test, y_pred))
    
    # Confusion Matrix
    print(f"Generating confusion matrix to {cm_file}...")
    cm = confusion_matrix(y_test, y_pred, labels=pipeline.classes_)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=pipeline.classes_)
    disp.plot(cmap='Blues')
    plt.title(f'Confusion Matrix (Calibrated SVC, Acc={acc:.4f})')
    plt.savefig(cm_file)
    plt.close()
    
    # Save
    print(f"Saving model to {model_file}...")
    joblib.dump(pipeline, model_file)
    print("Done.")

if __name__ == "__main__":
    train()
