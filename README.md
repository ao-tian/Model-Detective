# Model Detective

A machine learning project that identifies which AI model (ChatGPT, Claude, or Gemini) user feedback refers to based on survey responses and text descriptions.

## Overview

Model Detective analyzes user feedback about AI models to automatically classify which specific model (ChatGPT, Claude, or Gemini) the feedback is describing. The system uses a combination of structured survey data (ratings, task preferences) and natural language text to make predictions.

## Problem Statement

Given user feedback about AI models in the form of:
- Likert scale ratings (e.g., "How likely are you to use this model for academic tasks?")
- Multi-select task preferences (which tasks the model handles best/worst)
- Free-text descriptions (user experiences, suboptimal responses, verification methods)

The goal is to predict which AI model (ChatGPT, Claude, or Gemini) the feedback refers to.

## Features

The model uses a rich feature set combining:

1. **Structured Features:**
   - 4 rating features (Likert scales)
   - 16 binary task preference features (8 tasks × 2 questions)

2. **Text Features:**
   - Word-level TF-IDF (unigrams and bigrams)
   - Character-level n-grams (3-5 grams) with dimensionality reduction
   - Combined text from 3 survey questions

## Machine Learning Approaches

The project explores multiple ML algorithms:

### 1. Logistic Regression (`LogisticRegression/`)
- Final model with optimized hyperparameters
- Uses word + character TF-IDF with SVD dimensionality reduction
- Best test accuracy: **0.683**

### 2. Naive Bayes (`NaiveBayes/`)
- Multinomial Naive Bayes classifier
- Iterative improvements with feature engineering and hyperparameter tuning

### 3. Random Forest (`RandomForest/`)
- Ensemble methods with various feature combinations
- Explored stacking and voting ensembles

### 4. Neural Networks (`NeuralNetwork/`)
- Multi-layer perceptrons with various embeddings
- Experiments with TF-IDF, Doc2Vec, and GloVe embeddings

### 5. Aggregated Models (`LogisticRegressionAggregate/`)
- Ensemble approaches combining multiple models
- Soft voting and stacking strategies

## Project Structure

```
Model_Detective/
├── pred.py                          # Main prediction script (uses best model)
├── artifacts/                       # Trained model artifacts (vocab, weights, etc.)
├── DataSet/
│   └── training_data_clean.csv     # Training dataset
├── LogisticRegression/              # Logistic regression iterations & final model
├── NaiveBayes/                      # Naive Bayes iterations & final model
├── RandomForest/                    # Random Forest experiments
├── NeuralNetwork/                   # Neural network experiments
└── LogisticRegressionAggregate/    # Ensemble model experiments
```

## Usage

### Making Predictions

Use the main prediction script with a CSV file containing the same column structure as the training data:

```bash
python3 pred.py DataSet/training_data_clean.csv
```

Or with your own CSV file:

```bash
python3 pred.py path/to/your/file.csv
```

The script will output one prediction per row (ChatGPT, Claude, or Gemini).

### Training Models

Each model directory contains iterative training scripts showing the development process:
- `iter1_*`: Baseline models
- `iter2_*`, `iter3_*`, etc.: Progressive improvements
- `*_final_*`: Final optimized models
- `*_pred.py`: Prediction scripts for individual models

## Key Techniques

- **Student-wise splitting**: Prevents data leakage by ensuring the same student's responses don't appear in both train and test sets
- **Feature engineering**: Combines structured survey data with rich text representations
- **Dimensionality reduction**: Uses SVD to reduce character n-gram features
- **Hyperparameter tuning**: Grid search and cross-validation for optimal parameters

## Results

The best performing model (Logistic Regression) achieves:
- **Training accuracy**: 0.958
- **Test accuracy**: 0.683

## Requirements

- Python 3.x
- NumPy
- Pandas
- scikit-learn
- (See individual model directories for specific dependencies)

## License

See LICENSE file for details.
