"""
Sentiment Analysis Model
========================
A complete ML pipeline using TF-IDF + Logistic Regression
trained on built-in sample data. No external dataset needed.
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import pickle
import os

# ─── Built-in Training Data ───────────────────────────────────────────────────

POSITIVE_COMMENTS = [
    "This product is absolutely amazing! Best purchase I've ever made.",
    "I love how easy this is to use. The design is beautiful!",
    "Great value for money, very happy with this purchase.",
    "Exceeded my expectations! Shipping was fast too.",
    "Outstanding quality. Highly recommend to everyone.",
    "Five stars! This changed my life for the better.",
    "Incredible customer service. They went above and beyond.",
    "So happy with this. Will definitely buy again.",
    "Perfect product, works exactly as described.",
    "Brilliant! Simply brilliant. Worth every penny.",
    "Fantastic experience from start to finish.",
    "I am so impressed with the quality and service.",
    "Wonderful product, my whole family loves it.",
    "Exceptional build quality and thoughtful design.",
    "Delighted with this purchase. Fast delivery too.",
    "This is exactly what I needed. Absolutely perfect.",
    "Super easy to set up and works flawlessly.",
    "Great product, great price, great service.",
    "I couldn't be happier. Highly satisfied!",
    "Wow, this is so much better than I expected.",
    "Really impressed with how well this works.",
    "Excellent value. Would buy again without hesitation.",
    "Such a joy to use every single day.",
    "Genuinely the best product in this category.",
    "Amazingly fast shipping and perfect packaging.",
    "Loved it from the moment I opened the box.",
    "Superb quality. Feels very premium and durable.",
    "The customer support team was incredibly helpful.",
    "Very pleased with this. Does everything promised.",
    "This product made my day so much easier.",
    "Reliable, well-made, and exactly as advertised.",
    "Hands down the best purchase this year.",
    "Works perfectly. No issues whatsoever.",
    "I am thoroughly impressed. A+ product.",
    "Great addition to my home. Very satisfied.",
    "Top notch quality. Seller was great too.",
    "Just what I was looking for. Exceeded expectations.",
    "Smooth experience from ordering to delivery.",
    "Really happy with how this turned out.",
    "Best money I've spent in a long time.",
    "The product looks even better in person.",
    "Absolutely love it. Cannot recommend enough.",
    "Works like a dream. Very intuitive design.",
    "Perfect fit for my needs. Highly satisfied.",
    "This is genuinely impressive. So glad I bought it.",
    "Outstanding! Every detail has been thought through.",
    "Very high quality materials. Built to last.",
    "My go-to product now. Wouldn't use anything else.",
    "Received quickly and in perfect condition.",
    "What an upgrade! Totally transformed my routine.",
]

NEGATIVE_COMMENTS = [
    "Terrible quality. Broke after two days. Completely useless.",
    "Awful customer service. They ignored my complaint entirely.",
    "Worst experience ever. Would not recommend to anyone.",
    "This is garbage. Save your money and avoid this.",
    "Extremely disappointed. Not as advertised at all.",
    "Waste of money. Returned it immediately.",
    "Horrible product. Fell apart within a week.",
    "Do not buy this. Cheap, flimsy, and overpriced.",
    "The worst purchase I have ever made. Regret it.",
    "Absolutely useless. Doesn't work at all.",
    "Disgusting quality. Looked nothing like the photo.",
    "Customer service was rude and unhelpful.",
    "Very poor quality. Expected so much better.",
    "Broke on the first use. Total waste of money.",
    "I am furious. This is a scam product.",
    "Nothing but problems since day one.",
    "Cheap materials. Will not last even a month.",
    "The description was completely misleading.",
    "Defective out of the box. Very frustrating.",
    "Took weeks to arrive and arrived broken.",
    "Completely unreliable. Stopped working after a day.",
    "Awful smell and poor finish. Not worth it.",
    "Sent the wrong item and refused to refund.",
    "This is a ripoff. Overpriced junk.",
    "Never again. Absolute disaster from start to finish.",
    "Impossible to use. Instructions make no sense.",
    "Fell apart after one use. Total garbage.",
    "Would give zero stars if I could.",
    "Very disappointing. Returned within the hour.",
    "The quality is embarrassingly bad.",
    "Cheap plastic that broke immediately.",
    "This product is a joke. Do not buy.",
    "Terrible smell and rough texture. Unusable.",
    "Shipping took forever and arrived damaged.",
    "Nothing worked as described. False advertising.",
    "Regret every penny I spent on this.",
    "So bad I had to warn everyone I know.",
    "Faulty from the start. No help from support.",
    "Extremely overpriced for this level of quality.",
    "Completely failed after a single use.",
    "Looks awful and functions even worse.",
    "A complete disappointment. Expected much more.",
    "The worst customer experience of my life.",
    "Broke in half on first use. Appalling.",
    "Would not recommend this to my worst enemy.",
    "Total junk. Bought it twice by mistake. Both broken.",
    "Offensive smell and terrible build quality.",
    "Avoid at all costs. Pure rubbish.",
    "Stopped working after 3 days. No refund given.",
    "Cheaply made and dangerously fragile.",
]


# ─── Model Training ───────────────────────────────────────────────────────────

MODEL_PATH = "sentiment_model.pkl"


def build_dataset():
    texts = POSITIVE_COMMENTS + NEGATIVE_COMMENTS
    labels = [1] * len(POSITIVE_COMMENTS) + [0] * len(NEGATIVE_COMMENTS)
    return texts, labels


def train_model():
    print("🔧 Building dataset...")
    texts, labels = build_dataset()

    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=5000,
            sublinear_tf=True,
            strip_accents="unicode",
            analyzer="word",
            min_df=1,
        )),
        ("clf", LogisticRegression(
            C=1.0,
            max_iter=1000,
            solver="lbfgs",
            random_state=42,
        )),
    ])

    print("🤖 Training model...")
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n✅ Model trained! Accuracy: {acc:.1%}")
    print("\n" + classification_report(y_test, y_pred, target_names=["Negative", "Positive"]))

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(pipeline, f)
    print(f"💾 Model saved to {MODEL_PATH}\n")

    return pipeline


def load_model():
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as f:
            return pickle.load(f)
    return train_model()


# ─── Prediction ───────────────────────────────────────────────────────────────

def predict(text: str, model=None):
    if model is None:
        model = load_model()

    sentiment_id = model.predict([text])[0]
    proba = model.predict_proba([text])[0]
    confidence = float(np.max(proba))
    sentiment = "positive" if sentiment_id == 1 else "negative"

    return {
        "text": text,
        "sentiment": sentiment,
        "confidence": round(confidence * 100, 1),
        "positive_score": round(float(proba[1]) * 100, 1),
        "negative_score": round(float(proba[0]) * 100, 1),
    }


# ─── CLI Demo ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    model = load_model()

    test_comments = [
        "This is the best product I have ever used!",
        "Terrible quality, broke after one day.",
        "Pretty decent, does what it says.",
        "Absolutely horrible, total waste of money.",
        "I'm really happy with this purchase.",
    ]

    print("=" * 55)
    print("       SENTIMENT ANALYSIS — DEMO PREDICTIONS")
    print("=" * 55)
    for comment in test_comments:
        result = predict(comment, model)
        icon = "✅" if result["sentiment"] == "positive" else "❌"
        print(f"\n{icon} [{result['sentiment'].upper()}] {result['confidence']}% confident")
        print(f"   \"{comment}\"")
    print("\n" + "=" * 55)
