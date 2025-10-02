"""
Test script for the FastAPI text classification service.
"""

import requests
import json
import time

def test_api():
    """Test the text classification API."""
    
    # Give the server a moment to start
    time.sleep(3)
    
    base_url = "http://localhost:8000"
    
    print("Testing Text Classification API")
    print("=" * 40)
    
    # Test health endpoint
    try:
        response = requests.get(f"{base_url}/health")
        if response.status_code == 200:
            print("[OK] Health check passed")
            print(f"  Response: {response.json()}")
        else:
            print("[FAIL] Health check failed")
            return
    except requests.exceptions.ConnectionError:
        print("[FAIL] Cannot connect to API server")
        print("  Make sure the server is running with: python api.py")
        return
    
    # Test categories endpoint
    try:
        response = requests.get(f"{base_url}/categories")
        if response.status_code == 200:
            print("[OK] Categories endpoint working")
            categories = response.json()
            print(f"  Available categories: {len(categories)}")
            for cat in categories:
                print(f"    - {cat}")
        else:
            print("[FAIL] Categories endpoint failed")
    except Exception as e:
        print(f"[FAIL] Categories test error: {e}")
    
    # Test prediction endpoint with sample texts
    test_texts = [
        {
            "text": "I'm having trouble with my graphics card",
            "expected": "comp.graphics"
        },
        {
            "text": "What are the latest treatments for diabetes?",
            "expected": "sci.med"
        },
        {
            "text": "The Second Amendment protects our right to bear arms",
            "expected": "talk.politics.guns"
        },
        {
            "text": "I find comfort in prayer and Christian faith",
            "expected": "soc.religion.christian"
        },
        {
            "text": "There is no scientific evidence for supernatural beings",
            "expected": "alt.atheism"
        }
    ]
    
    print("\nTesting predictions:")
    print("-" * 40)
    
    correct_predictions = 0
    
    for i, test_case in enumerate(test_texts, 1):
        try:
            response = requests.post(
                f"{base_url}/predict",
                json={"text": test_case["text"]},
                headers={"Content-Type": "application/json"}
            )
            
            if response.status_code == 200:
                result = response.json()
                predicted = result["predicted_category"]
                confidence = result["confidence_scores"][predicted]
                
                is_correct = predicted == test_case["expected"]
                if is_correct:
                    correct_predictions += 1
                
                status = "[OK]" if is_correct else "[FAIL]"
                print(f"{status} Test {i}: {test_case['text'][:50]}...")
                print(f"  Expected: {test_case['expected']}")
                print(f"  Predicted: {predicted} (confidence: {confidence:.3f})")
                
                if not is_correct:
                    print("  Top 3 predictions:")
                    sorted_scores = sorted(result["confidence_scores"].items(), 
                                         key=lambda x: x[1], reverse=True)
                    for cat, score in sorted_scores[:3]:
                        print(f"    {cat}: {score:.3f}")
                print()
            else:
                print(f"[FAIL] Test {i} failed with status {response.status_code}")
                print(f"  Error: {response.text}")
                
        except Exception as e:
            print(f"[FAIL] Test {i} error: {e}")
    
    print(f"Results: {correct_predictions}/{len(test_texts)} predictions correct")
    accuracy = correct_predictions / len(test_texts) * 100
    print(f"API Test Accuracy: {accuracy:.1f}%")
    
    # Test root endpoint
    try:
        response = requests.get(base_url)
        if response.status_code == 200:
            print("\n[OK] Root endpoint working")
            print("  API documentation available at: http://localhost:8000/docs")
        else:
            print("\n[FAIL] Root endpoint failed")
    except Exception as e:
        print(f"\n[FAIL] Root endpoint error: {e}")
    
    print("\n" + "=" * 40)
    print("API testing completed!")
    print("Visit http://localhost:8000/docs for interactive API documentation")

if __name__ == "__main__":
    test_api()
