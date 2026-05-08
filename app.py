"""
Flask Server for Sentiment Analyzer
====================================
Run:  python app.py
Then open: http://localhost:5000
"""

from flask import Flask, request, jsonify, render_template
from model import load_model, predict, train_model
import os

app = Flask(__name__)

# Load (or train) the model once on startup
print("Loading sentiment model...")
MODEL = load_model()
print("Model ready!\n")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict_route():
    data = request.get_json()
    text = data.get("text", "").strip()

    if not text:
        return jsonify({"error": "No text provided"}), 400
    if len(text) > 2000:
        return jsonify({"error": "Text too long (max 2000 chars)"}), 400

    result = predict(text, MODEL)
    return jsonify(result)


@app.route("/retrain", methods=["POST"])
def retrain_route():
    global MODEL
    MODEL = train_model()
    return jsonify({"message": "Model retrained successfully!"})


@app.route("/health")
def health():
    return jsonify({"status": "ok", "model_loaded": MODEL is not None})


if __name__ == "__main__":
    print("=" * 50)
    print("  Sentiment Analyzer running at:")
    print("  http://localhost:5000")
    print("=" * 50 + "\n")
    app.run(debug=True, port=5000)
