"""
Text Classification Project - Main Module
==========================================

This module contains the main text classification pipeline including:
- Data loading and preprocessing
- Exploratory data analysis
- Model training and evaluation
- Prediction functionality

Dataset: 20 Newsgroups (subset of 5 categories)
Models: Logistic Regression, Naive Bayes, Random Forest
Features: TF-IDF vectorization with preprocessing
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer
import re
import pickle
import warnings
warnings.filterwarnings('ignore')

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

class TextClassifier:
    """
    A comprehensive text classification system with preprocessing,
    training, and prediction capabilities.
    """
    
    def __init__(self):
        self.categories = [
            'alt.atheism',
            'comp.graphics', 
            'sci.med',
            'soc.religion.christian',
            'talk.politics.guns'
        ]
        self.vectorizer = None
        self.models = {}
        self.best_model = None
        self.stemmer = PorterStemmer()
        self.stop_words = set(stopwords.words('english'))
        
    def preprocess_text(self, text):
        """
        Preprocess text data with cleaning, tokenization, and stemming.
        
        Args:
            text (str): Raw text to preprocess
            
        Returns:
            str: Preprocessed text
        """
        # Convert to lowercase
        text = text.lower()
        
        # Remove special characters and digits
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        # Tokenize
        tokens = word_tokenize(text)
        
        # Remove stopwords and apply stemming
        tokens = [self.stemmer.stem(token) for token in tokens 
                 if token not in self.stop_words and len(token) > 2]
        
        return ' '.join(tokens)
    
    def load_data(self):
        """
        Load the 20 Newsgroups dataset and prepare it for training.
        
        Returns:
            tuple: Training and test data with labels
        """
        print("Loading 20 Newsgroups dataset...")
        
        # Load training data
        train_data = fetch_20newsgroups(
            subset='train',
            categories=self.categories,
            shuffle=True,
            random_state=42,
            remove=('headers', 'footers', 'quotes')
        )
        
        # Load test data
        test_data = fetch_20newsgroups(
            subset='test',
            categories=self.categories,
            shuffle=True,
            random_state=42,
            remove=('headers', 'footers', 'quotes')
        )
        
        print(f"Loaded {len(train_data.data)} training samples")
        print(f"Loaded {len(test_data.data)} test samples")
        print(f"Categories: {self.categories}")
        
        return train_data, test_data
    
    def exploratory_analysis(self, train_data):
        """
        Perform exploratory data analysis on the dataset.
        
        Args:
            train_data: Training dataset from sklearn
        """
        print("\n" + "="*50)
        print("EXPLORATORY DATA ANALYSIS")
        print("="*50)
        
        # Create DataFrame for easier analysis
        df = pd.DataFrame({
            'text': train_data.data,
            'category': [train_data.target_names[i] for i in train_data.target],
            'target': train_data.target
        })
        
        # Basic statistics
        print(f"\nDataset Shape: {df.shape}")
        print(f"Number of categories: {len(df['category'].unique())}")
        
        # Category distribution
        print("\nCategory Distribution:")
        category_counts = df['category'].value_counts()
        print(category_counts)
        
        # Text length statistics
        df['text_length'] = df['text'].str.len()
        df['word_count'] = df['text'].str.split().str.len()
        
        print(f"\nText Length Statistics:")
        print(f"Average text length: {df['text_length'].mean():.2f} characters")
        print(f"Average word count: {df['word_count'].mean():.2f} words")
        
        # Create visualizations
        plt.figure(figsize=(15, 10))
        
        # Category distribution
        plt.subplot(2, 2, 1)
        category_counts.plot(kind='bar')
        plt.title('Distribution of Categories')
        plt.xticks(rotation=45)
        plt.ylabel('Number of Documents')
        
        # Text length distribution
        plt.subplot(2, 2, 2)
        plt.hist(df['text_length'], bins=50, alpha=0.7)
        plt.title('Distribution of Text Lengths')
        plt.xlabel('Text Length (characters)')
        plt.ylabel('Frequency')
        
        # Word count distribution
        plt.subplot(2, 2, 3)
        plt.hist(df['word_count'], bins=50, alpha=0.7)
        plt.title('Distribution of Word Counts')
        plt.xlabel('Word Count')
        plt.ylabel('Frequency')
        
        # Box plot of word counts by category
        plt.subplot(2, 2, 4)
        df.boxplot(column='word_count', by='category', ax=plt.gca())
        plt.title('Word Count Distribution by Category')
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        plt.savefig('exploratory_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return df
    
    def train_models(self, train_data, test_data):
        """
        Train multiple classification models and compare their performance.
        
        Args:
            train_data: Training dataset
            test_data: Test dataset
        """
        print("\n" + "="*50)
        print("MODEL TRAINING AND EVALUATION")
        print("="*50)
        
        # Preprocess the text data
        print("Preprocessing text data...")
        X_train = [self.preprocess_text(text) for text in train_data.data]
        X_test = [self.preprocess_text(text) for text in test_data.data]
        y_train = train_data.target
        y_test = test_data.target
        
        # Create TF-IDF vectorizer
        self.vectorizer = TfidfVectorizer(
            max_features=10000,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95
        )
        
        # Fit and transform the data
        X_train_tfidf = self.vectorizer.fit_transform(X_train)
        X_test_tfidf = self.vectorizer.transform(X_test)
        
        print(f"TF-IDF feature matrix shape: {X_train_tfidf.shape}")
        
        # Define models to train
        models_to_train = {
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'Naive Bayes': MultinomialNB(),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42)
        }
        
        # Train and evaluate each model
        results = {}
        
        for name, model in models_to_train.items():
            print(f"\nTraining {name}...")
            
            # Train the model
            model.fit(X_train_tfidf, y_train)
            
            # Make predictions
            y_pred = model.predict(X_test_tfidf)
            
            # Calculate accuracy
            accuracy = accuracy_score(y_test, y_pred)
            results[name] = accuracy
            
            print(f"{name} Accuracy: {accuracy:.4f}")
            
            # Store the model
            self.models[name] = model
            
            # Detailed classification report
            print(f"\nClassification Report for {name}:")
            print(classification_report(y_test, y_pred, 
                                      target_names=self.categories))
        
        # Find best model
        self.best_model = max(results, key=results.get)
        print(f"\nBest Model: {self.best_model} with accuracy: {results[self.best_model]:.4f}")
        
        # Create comparison visualization
        self.visualize_results(results, y_test, 
                             self.models[self.best_model].predict(X_test_tfidf))
        
        # Save the best model and vectorizer
        self.save_model()
        
        return results
    
    def visualize_results(self, results, y_true, y_pred):
        """
        Create visualizations for model results.
        
        Args:
            results (dict): Model accuracy results
            y_true: True labels
            y_pred: Predicted labels
        """
        plt.figure(figsize=(15, 5))
        
        # Model comparison
        plt.subplot(1, 2, 1)
        models = list(results.keys())
        accuracies = list(results.values())
        bars = plt.bar(models, accuracies)
        plt.title('Model Accuracy Comparison')
        plt.ylabel('Accuracy')
        plt.ylim(0, 1)
        
        # Add value labels on bars
        for bar, acc in zip(bars, accuracies):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{acc:.3f}', ha='center', va='bottom')
        
        plt.xticks(rotation=45)
        
        # Confusion matrix
        plt.subplot(1, 2, 2)
        cm = confusion_matrix(y_true, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=[cat.split('.')[-1] for cat in self.categories],
                   yticklabels=[cat.split('.')[-1] for cat in self.categories])
        plt.title(f'Confusion Matrix - {self.best_model}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        plt.tight_layout()
        plt.savefig('model_results.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def predict(self, text):
        """
        Predict the category of a given text.
        
        Args:
            text (str): Text to classify
            
        Returns:
            tuple: (predicted_category, confidence_scores)
        """
        if not self.vectorizer or not self.models:
            raise ValueError("Models not trained yet. Please run train_models first.")
        
        # Preprocess the text
        processed_text = self.preprocess_text(text)
        
        # Vectorize the text
        text_tfidf = self.vectorizer.transform([processed_text])
        
        # Get prediction from best model
        best_model_obj = self.models[self.best_model]
        prediction = best_model_obj.predict(text_tfidf)[0]
        probabilities = best_model_obj.predict_proba(text_tfidf)[0]
        
        # Get category name
        predicted_category = self.categories[prediction]
        
        # Create confidence scores dictionary
        confidence_scores = {
            self.categories[i]: prob for i, prob in enumerate(probabilities)
        }
        
        return predicted_category, confidence_scores
    
    def save_model(self):
        """Save the trained model and vectorizer."""
        model_data = {
            'vectorizer': self.vectorizer,
            'models': self.models,
            'best_model': self.best_model,
            'categories': self.categories
        }
        
        with open('text_classifier_model.pkl', 'wb') as f:
            pickle.dump(model_data, f)
        
        print("Model saved as 'text_classifier_model.pkl'")
    
    def load_model(self):
        """Load a pre-trained model."""
        try:
            with open('text_classifier_model.pkl', 'rb') as f:
                model_data = pickle.load(f)
            
            self.vectorizer = model_data['vectorizer']
            self.models = model_data['models']
            self.best_model = model_data['best_model']
            self.categories = model_data['categories']
            
            print("Model loaded successfully")
            return True
        except FileNotFoundError:
            print("No saved model found")
            return False


def main():
    """Main function to run the complete text classification pipeline."""
    
    print("="*60)
    print("TEXT CLASSIFICATION PROJECT")
    print("="*60)
    
    # Initialize classifier
    classifier = TextClassifier()
    
    # Load data
    train_data, test_data = classifier.load_data()
    
    # Perform exploratory analysis
    df = classifier.exploratory_analysis(train_data)
    
    # Train models
    results = classifier.train_models(train_data, test_data)
    
    # Interactive prediction demo
    print("\n" + "="*50)
    print("INTERACTIVE PREDICTION DEMO")
    print("="*50)
    
    while True:
        user_input = input("\nEnter text to classify (or 'quit' to exit): ")
        
        if user_input.lower() == 'quit':
            break
        
        try:
            predicted_category, confidence_scores = classifier.predict(user_input)
            
            print(f"\nPredicted Category: {predicted_category}")
            print("\nConfidence Scores:")
            for category, score in sorted(confidence_scores.items(), 
                                        key=lambda x: x[1], reverse=True):
                print(f"  {category}: {score:.4f}")
        
        except Exception as e:
            print(f"Error making prediction: {e}")
    
    print("\nThank you for using the Text Classifier!")


if __name__ == "__main__":
    main()
