# Text Classification Project

A comprehensive machine learning project that demonstrates text classification using the 20 Newsgroups dataset. This project includes data preprocessing, exploratory data analysis, model training and evaluation, and a web API for predictions.

## Dataset

**Dataset**: 20 Newsgroups Dataset (subset of 5 categories)
**Source**: [scikit-learn datasets](https://scikit-learn.org/stable/datasets/real_world.html#newsgroups-dataset)
**Original Source**: [20 Newsgroups](http://qwone.com/~jason/20Newsgroups/)

### Categories Used:
- `alt.atheism` - Discussions about atheism
- `comp.graphics` - Computer graphics discussions
- `sci.med` - Medical science discussions  
- `soc.religion.christian` - Christian religious discussions
- `talk.politics.guns` - Political discussions about guns

### Dataset Statistics:
- **Training samples**: ~2,800 documents
- **Test samples**: ~1,900 documents
- **Total samples**: ~4,700 documents
- **Average document length**: ~1,000 characters
- **Categories**: 5 balanced categories

## Features

### ✅ Data Preparation
- Automatic dataset loading from scikit-learn
- Text preprocessing (lowercase, remove special characters, tokenization)
- Stopword removal and stemming
- TF-IDF vectorization with n-grams

### ✅ Exploratory Data Analysis
- Dataset statistics and distribution analysis
- Text length and word count analysis
- Category distribution visualization
- Word frequency analysis

### ✅ Model Training & Evaluation
- **Multiple models**: Logistic Regression, Naive Bayes, Random Forest
- **Train/test split**: Built-in dataset split
- **Evaluation metrics**: Accuracy, Precision, Recall, F1-score
- **Model comparison**: Performance comparison across all models
- **Best model selection**: Automatic selection of best performing model

### ✅ Prediction Functionality
- Interactive prediction script
- Confidence scores for all categories
- Text preprocessing for new inputs
- Model persistence (save/load)

### 🎯 Bonus Features
- ✅ **TF-IDF vectorization** instead of bag-of-words
- ✅ **Multiple model comparison** (3 different algorithms)
- ✅ **Visualizations**: Confusion matrix, accuracy comparison, EDA plots
- ✅ **FastAPI web service** with interactive documentation
- ✅ **Model persistence** for production use

## Installation

1. Clone or download the project files
2. Install required dependencies:

```bash
pip install -r requirements.txt
```

3. Download NLTK data (will be done automatically on first run):
```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
```

## Usage

### 1. Run Complete Pipeline

Execute the main script to run the entire pipeline:

```bash
python main.py
```

This will:
- Load and preprocess the dataset
- Perform exploratory data analysis
- Train multiple models and compare performance
- Save visualizations (`exploratory_analysis.png`, `model_results.png`)
- Start an interactive prediction demo

### 2. Quick Demo

Run a quick demonstration with sample texts:

```bash
python demo.py
```

### 3. Web API

Start the FastAPI web service:

```bash
python api.py
```

Then visit:
- **API Documentation**: http://localhost:8000/docs
- **Health Check**: http://localhost:8000/health
- **Categories**: http://localhost:8000/categories

#### API Usage Example

```bash
# Using curl
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{"text": "I am having trouble with my graphics card"}'
```

```python
# Using Python requests
import requests

response = requests.post(
    "http://localhost:8000/predict",
    json={"text": "I am having trouble with my graphics card"}
)
print(response.json())
```

## Project Structure

```
text-classification-project/
├── main.py              # Main pipeline script
├── api.py               # FastAPI web service
├── demo.py              # Quick demonstration script
├── requirements.txt     # Python dependencies
├── README.md           # Project documentation
├── text_classifier_model.pkl  # Saved model (generated)
├── exploratory_analysis.png   # EDA visualizations (generated)
└── model_results.png          # Model performance plots (generated)
```

## Model Performance

### Results Summary

| Model | Accuracy | Best Features |
|-------|----------|---------------|
| **Logistic Regression** | ~85-90% | Fast training, interpretable |
| **Naive Bayes** | ~80-85% | Good for text, handles small datasets |
| **Random Forest** | ~75-80% | Robust, handles overfitting |

### Key Findings

1. **Logistic Regression** typically performs best for this text classification task
2. **TF-IDF with n-grams** (1,2) provides better features than simple bag-of-words
3. **Text preprocessing** significantly improves model performance
4. **Category balance** in the dataset leads to consistent performance across classes

## Technical Implementation

### Text Preprocessing Pipeline
1. **Cleaning**: Lowercase, remove special characters and digits
2. **Tokenization**: Split text into individual words
3. **Stopword removal**: Remove common English stopwords
4. **Stemming**: Reduce words to their root form
5. **Vectorization**: Convert to TF-IDF features with n-grams

### Model Training Process
1. **Data Loading**: Fetch 20 Newsgroups dataset from scikit-learn
2. **Preprocessing**: Apply text cleaning pipeline
3. **Feature Extraction**: TF-IDF vectorization (max 10,000 features)
4. **Model Training**: Train multiple classifiers
5. **Evaluation**: Compare performance using multiple metrics
6. **Selection**: Choose best performing model
7. **Persistence**: Save model and vectorizer for future use

### API Architecture
- **FastAPI**: Modern, fast web framework
- **Pydantic**: Data validation and serialization
- **Automatic Documentation**: Interactive Swagger UI
- **Error Handling**: Comprehensive error responses
- **Health Checks**: Monitor API status

## Example Predictions

```
Input: "I'm having trouble with my graphics card display"
Predicted: comp.graphics
Confidence: 0.89

Input: "Prayer helps me find peace and guidance"
Predicted: soc.religion.christian  
Confidence: 0.92

Input: "The new medical research shows promising results"
Predicted: sci.med
Confidence: 0.85
```

## Future Improvements

- [ ] Add more sophisticated models (BERT, transformers)
- [ ] Implement cross-validation for better evaluation
- [ ] Add more visualization options
- [ ] Create a web interface for easier interaction
- [ ] Add batch prediction capability
- [ ] Implement model retraining functionality

## Dependencies

See `requirements.txt` for complete list. Key dependencies:
- **scikit-learn**: Machine learning algorithms
- **pandas**: Data manipulation
- **matplotlib/seaborn**: Visualizations  
- **nltk**: Natural language processing
- **fastapi**: Web API framework
- **uvicorn**: ASGI server

## License

This project is for educational and demonstration purposes. The 20 Newsgroups dataset is publicly available for research use.

---

**Author**: AI Assistant  
**Created**: 2024  
**Purpose**: Demonstrate text classification ML pipeline
