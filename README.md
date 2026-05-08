# Sentiment Analyzer

A web application that analyzes the sentiment of text input using machine learning.

## Features

- Real-time sentiment analysis
- Web-based user interface
- Support for multiple text inputs
- Sentiment classification (positive, negative, neutral)

## Project Structure

```
sentiment_analyzer/
├── app.py              # Flask application
├── model.py            # Sentiment analysis model
├── requirements.txt    # Project dependencies
├── static/             # Static assets (CSS, JS)
├── templates/          # HTML templates
│   └── index.html      # Main web interface
└── README.md          # Project documentation
```

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd sentiment_analyzer
```

2. Create a virtual environment:
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

1. Run the application:
```bash
python app.py
```

2. Open your browser and navigate to:
```
http://localhost:5000
```

3. Enter text to analyze and view the sentiment results.

## Requirements

See `requirements.txt` for the full list of dependencies.

## License

This project is open source and available under the MIT License.
