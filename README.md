# Sentiment Analysis Web App

A Flask-based web application that analyzes the sentiment of text inputs using a LinearSVC model trained with N-grams. It classifies text as **Positive**, **Negative**, or **Neutral** (based on confidence threshold).

## Prerequisites

-   Python 3.8+ installed.
-   `pip` (Python package manager).

## Installation

1.  Open your terminal/command prompt.
2.  Navigate to the project directory:
    ```bash
    cd c:\projects\sentiment-analysis
    ```
3.  Install the required dependencies:
    ```bash
    pip install -r requirements.txt
    ```

## How to Run

1.  Run the Flask application:
    ```bash
    python app.py
    ```
2.  You will see output indicating the server is running (usually on `http://127.0.0.1:5000`).
3.  Open your web browser and execute the URL:
    ```
    http://localhost:5000
    ```
4.  Type into the text box and click "Analyze Sentiment".

## Project Structure

-   `app.py`: The Flask backend.
-   `train_model.py`: Script to retrain the model.
-   `create_sample.py`: Helper to create training samples.
-   `templates/`: HTML files.
-   `static/`: CSS and JS files.
