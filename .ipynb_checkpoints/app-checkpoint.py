# app.py - Flask API for Movie Sentiment Analysis
from flask import Flask, request, jsonify
import joblib
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Initialize Flask app
app = Flask(__name__)

# Load trained model and vectorizer
print("📦 Loading trained model...")
model = joblib.load('best_sentiment_model.pkl')
vectorizer = joblib.load('tfidf_vectorizer.pkl')
print("✅ Model loaded!")

def preprocess_text(text):
    """
    Text preprocessing function
    """
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words('english'))
    
    def clean_text(text):
        # 1. Remove HTML tags
        text = re.sub(r'<.*?>', '', text)
        # 2. Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        # 3. Remove special characters and numbers, keep only letters
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        # 4. Convert to lowercase
        text = text.lower()
        # 5. Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        return text
    
    # Clean the text
    text = clean_text(text)
    
    # Tokenize
    tokens = word_tokenize(text)
    
    # Remove stopwords
    tokens = [token for token in tokens if token not in stop_words]
    
    # Lemmatize
    tokens = [lemmatizer.lemmatize(token) for token in tokens]
    
    # Join back to string
    return ' '.join(tokens)

@app.route('/')
def home():
    return """
    <html>
        <head>
            <title>🎬 Movie Sentiment Analysis API</title>
            <style>
                body { font-family: Arial, sans-serif; margin: 40px; }
                code { background: #f4f4f4; padding: 10px; display: block; }
            </style>
        </head>
        <body>
            <h1>🎬 Movie Sentiment Analysis API</h1>
            <p>Welcome to the Sentiment Analysis API!</p>
            <p>Use <code>/predict</code> endpoint with a review text to get sentiment analysis.</p>
            
            <h3>📝 Example Usage:</h3>
            <code>
            curl -X POST -H "Content-Type: application/json" -d '{"review":"This movie was amazing!"}' http://localhost:5000/predict
            </code>
            
            <h3>🔧 Endpoints:</h3>
            <ul>
                <li><strong>GET /</strong> - This documentation</li>
                <li><strong>POST /predict</strong> - Predict sentiment of a review</li>
                <li><strong>GET /health</strong> - Health check</li>
            </ul>
        </body>
    </html>
    """

@app.route('/predict', methods=['POST'])
def predict_sentiment():
    try:
        # Get JSON data from request
        data = request.get_json()
        
        if not data or 'review' not in data:
            return jsonify({'error': 'No review text provided'}), 400
        
        review_text = data['review']
        
        # Preprocess the text
        cleaned_text = preprocess_text(review_text)
        
        # Transform using TF-IDF
        text_vector = vectorizer.transform([cleaned_text])
        
        # Make prediction
        prediction = model.predict(text_vector)[0]
        probability = model.predict_proba(text_vector)[0]
        
        # Prepare response
        sentiment = "positive" if prediction == 1 else "negative"
        confidence = float(probability[1] if prediction == 1 else probability[0])
        
        response = {
            'review': review_text,
            'sentiment': sentiment,
            'confidence': round(confidence, 4),
            'prediction_probabilities': {
                'negative': round(float(probability[0]), 4),
                'positive': round(float(probability[1]), 4)
            }
        }
        
        return jsonify(response)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy', 
        'model_loaded': True,
        'message': 'Sentiment Analysis API is running!'
    })

if __name__ == '__main__':
    print("🚀 Starting Movie Sentiment Analysis API...")
    print("📍 API Documentation: http://localhost:5000")
    print("🎯 Predict Endpoint: http://localhost:5000/predict")
    print("🩺 Health Check: http://localhost:5000/health")
    print("⏹️  Press CTRL+C to stop the server")
    print("=" * 60)
    
    app.run(debug=True, host='0.0.0.0', port=5000)