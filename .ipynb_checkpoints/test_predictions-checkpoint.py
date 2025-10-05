# test_predictions.py - Direct model testing (without API)
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
import numpy as np

def test_model_directly():
    """Test the model directly without API"""
    print("🧪 Testing Model Directly")
    print("=" * 50)
    
    try:
        # Load model and vectorizer
        print("📦 Loading model and vectorizer...")
        model = joblib.load('best_sentiment_model.pkl')
        vectorizer = joblib.load('tfidf_vectorizer.pkl')
        
        print("✅ Model and vectorizer loaded successfully!")
        
        # Test cases
        test_reviews = [
            "This movie was absolutely fantastic and amazing!",
            "Terrible film, complete waste of time.",
            "Excellent acting and wonderful storyline!",
            "Boring and predictable, would not recommend.",
            "One of the best movies I've ever seen!",
            "Poor script and awful acting."
        ]
        
        print(f"\n📊 Testing {len(test_reviews)} sample reviews...")
        print("=" * 50)
        
        for i, review in enumerate(test_reviews, 1):
            # Preprocess (you'll need to import your preprocessing function)
            # For now, we'll use simple cleaning
            cleaned_review = review.lower()
            
            # Transform and predict
            review_vector = vectorizer.transform([cleaned_review])
            prediction = model.predict(review_vector)[0]
            probability = model.predict_proba(review_vector)[0]
            
            sentiment = "POSITIVE" if prediction == 1 else "NEGATIVE"
            confidence = probability[1] if prediction == 1 else probability[0]
            
            print(f"\nTest {i}:")
            print(f"   Review: {review}")
            print(f"   Prediction: {sentiment}")
            print(f"   Confidence: {confidence:.2%}")
            print(f"   Probabilities: Negative={probability[0]:.3f}, Positive={probability[1]:.3f}")
        
        print("\n" + "=" * 50)
        print("✅ Direct model testing completed!")
        
    except Exception as e:
        print(f"❌ Error in direct model testing: {e}")

def test_model_accuracy():
    """Test model accuracy on test dataset"""
    print("\n📈 Testing Model Accuracy")
    print("=" * 50)
    
    try:
        # Load test data
        test_df = pd.read_csv('test_data_preprocessed.csv')
        
        # Load model and vectorizer
        model = joblib.load('best_sentiment_model.pkl')
        vectorizer = joblib.load('tfidf_vectorizer.pkl')
        
        # Sample some test data for quick testing
        sample_size = min(100, len(test_df))
        test_sample = test_df.sample(sample_size, random_state=42)
        
        # Transform features
        X_test = vectorizer.transform(test_sample['cleaned_review'])
        y_test = test_sample['label']
        
        # Make predictions
        predictions = model.predict(X_test)
        
        # Calculate accuracy
        accuracy = accuracy_score(y_test, predictions)
        
        print(f"📊 Test Sample Size: {sample_size}")
        print(f"🎯 Model Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"\n📋 Classification Report:")
        print(classification_report(y_test, predictions, target_names=['Negative', 'Positive']))
        
    except Exception as e:
        print(f"❌ Error in accuracy testing: {e}")

if __name__ == "__main__":
    test_model_directly()
    test_model_accuracy()