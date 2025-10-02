"""
Demo Script for Text Classification
===================================

This script demonstrates the text classification functionality
with example texts from different categories.
"""

from main import TextClassifier

def run_demo():
    """Run a demonstration of the text classifier."""
    
    print("="*60)
    print("TEXT CLASSIFICATION DEMO")
    print("="*60)
    
    # Initialize and load/train classifier
    classifier = TextClassifier()
    
    # Try to load existing model
    if not classifier.load_model():
        print("No pre-trained model found. Training new model...")
        train_data, test_data = classifier.load_data()
        classifier.train_models(train_data, test_data)
    
    # Demo texts for each category
    demo_texts = {
        "Graphics/Computer": [
            "I'm having trouble with my graphics card. The display keeps flickering and showing artifacts.",
            "What's the best software for 3D modeling and rendering? I need something for architectural visualization.",
            "My computer crashes when running graphics-intensive games. Could this be a GPU overheating issue?"
        ],
        "Medical/Science": [
            "I've been experiencing headaches and dizziness. Should I be concerned about these symptoms?",
            "What are the latest treatments for diabetes? I'm looking for information about new medications.",
            "The research shows promising results for gene therapy in treating genetic disorders."
        ],
        "Atheism": [
            "I don't believe in any supernatural beings or divine entities. Science explains natural phenomena.",
            "Religion is just a human construct used to explain what we couldn't understand in the past.",
            "There's no empirical evidence for the existence of any gods or supernatural forces."
        ],
        "Christianity": [
            "I find great comfort and guidance in my Christian faith and regular prayer.",
            "The Bible teaches us about love, compassion, and forgiveness towards all people.",
            "Our church community has been incredibly supportive during difficult times."
        ],
        "Politics/Guns": [
            "The Second Amendment protects our constitutional right to bear arms for self-defense.",
            "Gun control legislation needs to balance public safety with individual rights.",
            "There's an ongoing debate about background checks and firearm regulations in Congress."
        ]
    }
    
    print("\nDemonstrating predictions on sample texts:")
    print("-" * 50)
    
    for category, texts in demo_texts.items():
        print(f"\n{category.upper()} EXAMPLES:")
        print("=" * (len(category) + 10))
        
        for i, text in enumerate(texts, 1):
            print(f"\nExample {i}: {text}")
            
            try:
                predicted_category, confidence_scores = classifier.predict(text)
                
                print(f"Predicted: {predicted_category}")
                print("Confidence scores:")
                
                # Sort by confidence and show top 3
                sorted_scores = sorted(confidence_scores.items(), 
                                     key=lambda x: x[1], reverse=True)
                
                for cat, score in sorted_scores[:3]:
                    print(f"  {cat}: {score:.3f}")
                    
            except Exception as e:
                print(f"Error: {e}")
    
    print("\n" + "="*60)
    print("Demo completed! You can now:")
    print("1. Run 'python main.py' for the full pipeline")
    print("2. Run 'python api.py' to start the web API")
    print("3. Visit http://localhost:8000/docs for API documentation")
    print("="*60)

if __name__ == "__main__":
    run_demo()
