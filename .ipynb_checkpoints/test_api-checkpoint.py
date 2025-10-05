# test_api.py - Comprehensive API testing
import requests
import json
import time

def test_api_health():
    """Test the health endpoint"""
    print("🧪 Testing API Health Endpoint...")
    try:
        response = requests.get('http://localhost:5000/health', timeout=5)
        if response.status_code == 200:
            data = response.json()
            print(f"✅ Health Check: {data['status']}")
            print(f"✅ Message: {data['message']}")
            return True
        else:
            print(f"❌ Health check failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Health check error: {e}")
        return False

def test_sentiment_prediction(review_text, expected_sentiment=None):
    """Test sentiment prediction for a given review"""
    print(f"\n🧪 Testing: '{review_text}'")
    try:
        response = requests.post(
            'http://localhost:5000/predict',
            json={'review': review_text},
            timeout=5
        )
        
        if response.status_code == 200:
            result = response.json()
            sentiment_emoji = "😊" if result['sentiment'] == 'positive' else "😞"
            
            print(f"✅ {sentiment_emoji} Sentiment: {result['sentiment'].upper()}")
            print(f"✅ Confidence: {result['confidence']:.2%}")
            print(f"✅ Probabilities - Negative: {result['prediction_probabilities']['negative']:.3f}")
            print(f"✅ Probabilities - Positive: {result['prediction_probabilities']['positive']:.3f}")
            
            # Check if prediction matches expectation
            if expected_sentiment and result['sentiment'] == expected_sentiment:
                print("✅ Prediction matches expected sentiment!")
            elif expected_sentiment:
                print("⚠️  Prediction differs from expected sentiment")
                
            return True
        else:
            print(f"❌ Prediction failed: {response.status_code} - {response.text}")
            return False
            
    except Exception as e:
        print(f"❌ Prediction error: {e}")
        return False

def run_comprehensive_tests():
    """Run a comprehensive test suite"""
    print("🚀 Starting Comprehensive API Tests")
    print("=" * 60)
    
    # Test cases with expected sentiments
    test_cases = [
        ("This movie was absolutely fantastic! Great acting and wonderful storyline.", "positive"),
        ("Terrible film, complete waste of time and money. Boring and predictable.", "negative"),
        ("The cinematography was beautiful but the plot was weak and disappointing.", "negative"),
        ("One of the best movies I've ever seen! Excellent performances all around.", "positive"),
        ("Awful acting and stupid storyline, would not recommend to anyone.", "negative"),
        ("Brilliant direction and amazing character development throughout the film!", "positive"),
        ("Poor script and bad acting made this movie unbearable to watch.", "negative"),
        ("I loved everything about this film! The casting was perfect.", "positive")
    ]
    
    # Run health check first
    if not test_api_health():
        print("❌ API health check failed. Stopping tests.")
        return
    
    print(f"\n📊 Running {len(test_cases)} sentiment prediction tests...")
    print("=" * 60)
    
    successful_tests = 0
    start_time = time.time()
    
    for i, (review, expected_sentiment) in enumerate(test_cases, 1):
        print(f"\n📝 Test {i}/{len(test_cases)}:")
        if test_sentiment_prediction(review, expected_sentiment):
            successful_tests += 1
    
    end_time = time.time()
    
    print("\n" + "=" * 60)
    print("📈 TEST SUMMARY")
    print("=" * 60)
    print(f"✅ Successful tests: {successful_tests}/{len(test_cases)}")
    print(f"⏱️  Total time: {end_time - start_time:.2f} seconds")
    print(f"📊 Success rate: {(successful_tests/len(test_cases))*100:.1f}%")
    
    if successful_tests == len(test_cases):
        print("🎉 ALL TESTS PASSED! API is working perfectly!")
    else:
        print("⚠️  Some tests failed. Check the API connection.")

if __name__ == "__main__":
    run_comprehensive_tests()