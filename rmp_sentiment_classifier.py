"""
Rate My Professor Sentiment Classifier
======================================
A text classification model that predicts whether a professor review 
is positive or negative using TF-IDF vectorization and logistic regression.

This project demonstrates NLP fundamentals including:
- Text preprocessing (tokenization, stopword removal, lemmatization)
- Feature extraction using TF-IDF
- Binary classification with logistic regression
- Model evaluation with accuracy, precision, recall, and F1-score

Author: Pashia Vang
"""

import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, 
    precision_score, 
    recall_score, 
    f1_score, 
    confusion_matrix,
    classification_report
)

# Set random seed for reproducibility
np.random.seed(42)


def create_dataset():
    """
    Create a synthetic dataset of Rate My Professor reviews.
    
    In a real project, you would scrape or download this data from Kaggle.
    These reviews are based on common patterns found in actual RMP reviews.
    
    Returns:
        pd.DataFrame: DataFrame with 'review' and 'label' columns
    """
    
    # Positive review templates (label = 1)
    positive_reviews = [
        "Best professor I've ever had! Explains concepts clearly and actually cares about students learning.",
        "Amazing teacher. Lectures are engaging and the assignments actually help you understand the material.",
        "Dr. Smith is incredibly helpful during office hours. Would definitely take again.",
        "Clear explanations, fair grading, and genuinely wants students to succeed. Highly recommend!",
        "This class was tough but the professor made it manageable. Great at breaking down complex topics.",
        "Loved this class! Professor is passionate about the subject and it shows.",
        "Very organized lectures and the study guides are super helpful for exams.",
        "One of the best in the department. Makes even boring topics interesting.",
        "Super approachable and always willing to help. Exams are fair if you do the homework.",
        "Excellent professor. Challenging course but you'll actually learn something.",
        "Really cares about student success. Flexible with deadlines when needed.",
        "Great at explaining difficult concepts. Would take any class they teach.",
        "Fantastic lecturer. Always prepared and makes good use of class time.",
        "Professor is knowledgeable and presents material in an understandable way.",
        "Highly recommend! Fair tests and the professor is always available for questions.",
        "Engaging lectures and reasonable workload. One of my favorite classes.",
        "Very clear expectations and grading rubric. No surprises on exams.",
        "Professor genuinely cares about teaching. You can tell they love the subject.",
        "Best stats professor I've had. Finally understand regression!",
        "Awesome class! Challenging but rewarding. Professor is very supportive.",
        "Makes complex material accessible. Great real-world examples.",
        "Wonderful professor. Patient with questions and explains things multiple ways.",
        "Tough grader but you'll learn a lot. Very fair and transparent.",
        "Incredible teacher. Changed how I think about the subject.",
        "Super helpful and responds to emails quickly. Great course overall.",
        "Professor is amazing at making dry material interesting. Would take again.",
        "Clear lectures, helpful TAs, and fair exams. Great experience.",
        "One of the few professors who actually teaches instead of just reading slides.",
        "Brilliant and approachable. Office hours are really valuable.",
        "Excellent course. Professor is enthusiastic and well-prepared.",
        "Really enjoyed this class. Professor makes you want to learn more.",
        "Fair grading and helpful feedback on assignments. Learned a lot.",
        "Great professor! Explains things clearly and is very patient.",
        "Challenging but worth it. Professor is supportive and knowledgeable.",
        "Best class I've taken at this school. Professor is fantastic.",
        "Very engaging lecturer. Class time flies by.",
        "Professor is dedicated to student learning. Highly recommend.",
        "Awesome teacher. Makes difficult concepts easy to understand.",
        "Great course structure and the professor is very organized.",
        "Loved the hands-on approach. Actually learned practical skills.",
        "Professor provides great resources and is always willing to help.",
        "Excellent at explaining theory and showing real applications.",
        "Very fair professor. Hard work pays off in this class.",
        "One of the best courses I've taken. Professor is outstanding.",
        "Engaging and knowledgeable. Makes you excited about the subject.",
        "Really appreciate how available the professor is for help.",
        "Great teacher who actually cares. Would recommend to anyone.",
        "Professor makes learning fun. Best class this semester.",
        "Very thorough explanations and helpful practice problems.",
        "Solid professor. Fair exams and useful lectures.",
    ]
    
    # Negative review templates (label = 0)
    negative_reviews = [
        "Avoid at all costs. Lectures are confusing and exams test material never covered in class.",
        "Terrible professor. Doesn't explain anything and gets annoyed when you ask questions.",
        "Worst class I've ever taken. Professor reads directly from slides and is super boring.",
        "Do not take this professor. Grading is unfair and they never respond to emails.",
        "Incredibly disorganized. Syllabus changed every week and nobody knew what was going on.",
        "Professor doesn't care about students at all. Just wants to do research.",
        "Impossible to get a good grade. Exams are nothing like homework or lectures.",
        "Avoid this class. Professor is rude and condescending to students.",
        "Waste of time and money. Learned nothing and barely passed.",
        "Horrible experience. Professor plays favorites and grades unfairly.",
        "Don't take this class unless you have to. Professor can't teach.",
        "Extremely difficult for no reason. Professor seems to want students to fail.",
        "Lectures are useless. Had to teach myself everything from the textbook.",
        "Professor is always late and ends class early. Doesn't respect students' time.",
        "Unfair grading. Same answer as someone else but got way fewer points.",
        "Awful professor. Makes simple concepts confusing and complicated.",
        "Never available during office hours despite what the syllabus says.",
        "Tests are ridiculously hard and nothing like the practice problems.",
        "Professor has no idea how to teach. Just reads from notes.",
        "Avoid! Dropped the class after the first exam. Impossible to pass.",
        "Disrespectful to students. Rolls eyes when you ask questions.",
        "Homework takes forever and isn't even graded. Total waste of time.",
        "Professor doesn't know the material that well. Got several things wrong in lecture.",
        "Terrible communication. Never know when assignments are due.",
        "Exams are designed to trick you, not test understanding.",
        "Class is a mess. No organization whatsoever.",
        "Professor is incredibly boring. Couldn't stay awake in lecture.",
        "Don't bother going to class. Professor just reads slides word for word.",
        "Unfair attendance policy. Lost points for missing one class.",
        "Would give zero stars if I could. Absolute worst professor.",
        "No feedback on assignments. Just get a grade with no explanation.",
        "Professor doesn't seem to care if anyone learns anything.",
        "Curve was a lie. Class average was still failing after the curve.",
        "Avoid this prof. Made me hate a subject I used to love.",
        "Completely unapproachable. Too intimidating to ask questions.",
        "Tests material from random textbook chapters not covered in class.",
        "Group projects with no guidance. Just thrown to the wolves.",
        "Professor talks too fast and gets annoyed if you ask them to slow down.",
        "Grading is arbitrary. No consistency between assignments.",
        "Office hours are useless. Professor just tells you to read the book.",
        "Worst teaching I've experienced. Should not be allowed to teach.",
        "Class was a disaster. Different TAs gave contradicting information.",
        "Professor doesn't know how to explain things. Just repeats the same thing louder.",
        "Avoid if you want to keep your GPA. Unfair and unreasonable.",
        "Lectures have nothing to do with exams. Complete disconnect.",
        "Professor is arrogant and dismissive. Makes students feel stupid.",
        "No study guide, no review session, no help whatsoever.",
        "Dropped this class. Not worth the stress and frustration.",
        "Absolutely terrible. Professor should not be teaching.",
        "Save yourself the headache and take someone else.",
    ]
    
    # Create DataFrame
    reviews = positive_reviews + negative_reviews
    labels = [1] * len(positive_reviews) + [0] * len(negative_reviews)
    
    df = pd.DataFrame({
        'review': reviews,
        'label': labels
    })
    
    # Shuffle the dataset
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    return df


def preprocess_text(text):
    """
    Clean and preprocess review text for NLP analysis.
    
    Steps:
    1. Convert to lowercase
    2. Remove special characters and numbers
    3. Remove extra whitespace
    
    Args:
        text (str): Raw review text
        
    Returns:
        str: Cleaned text
    """
    # Convert to lowercase
    text = text.lower()
    
    # Remove special characters and numbers, keep letters and spaces
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text


def build_tfidf_features(train_texts, test_texts, max_features=1000):
    """
    Convert text data to TF-IDF feature vectors.
    
    TF-IDF (Term Frequency-Inverse Document Frequency) weighs words by:
    - How often they appear in a document (TF)
    - How rare they are across all documents (IDF)
    
    This helps identify words that are important for classification.
    
    Args:
        train_texts: Training text data
        test_texts: Test text data
        max_features: Maximum number of features to extract
        
    Returns:
        tuple: (train_features, test_features, fitted_vectorizer)
    """
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        stop_words='english',  # Remove common words like 'the', 'is', 'at'
        ngram_range=(1, 2),    # Use both single words and word pairs
        min_df=2,              # Ignore terms that appear in fewer than 2 documents
        max_df=0.95            # Ignore terms that appear in more than 95% of documents
    )
    
    # Fit on training data and transform both train and test
    train_features = vectorizer.fit_transform(train_texts)
    test_features = vectorizer.transform(test_texts)
    
    return train_features, test_features, vectorizer


def train_classifier(X_train, y_train):
    """
    Train a logistic regression classifier.
    
    Logistic regression works well for text classification because:
    - It handles high-dimensional sparse data (like TF-IDF) efficiently
    - It's interpretable (you can see which words influence predictions)
    - It's fast to train and predict
    
    Args:
        X_train: Training features (TF-IDF matrix)
        y_train: Training labels
        
    Returns:
        LogisticRegression: Trained classifier
    """
    classifier = LogisticRegression(
        max_iter=1000,      # Increase iterations for convergence
        random_state=42,
        C=1.0               # Regularization strength
    )
    
    classifier.fit(X_train, y_train)
    
    return classifier


def evaluate_model(classifier, X_test, y_test):
    """
    Evaluate classifier performance with multiple metrics.
    
    Args:
        classifier: Trained classifier
        X_test: Test features
        y_test: True test labels
        
    Returns:
        dict: Dictionary of evaluation metrics
    """
    # Make predictions
    y_pred = classifier.predict(X_test)
    
    # Calculate metrics
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred)
    }
    
    return metrics, y_pred


def plot_confusion_matrix(y_test, y_pred, save_path='confusion_matrix.png'):
    """
    Create and save a confusion matrix visualization.
    
    Args:
        y_test: True labels
        y_pred: Predicted labels
        save_path: Path to save the figure
    """
    cm = confusion_matrix(y_test, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm, 
        annot=True, 
        fmt='d', 
        cmap='Blues',
        xticklabels=['Negative', 'Positive'],
        yticklabels=['Negative', 'Positive']
    )
    plt.title('Confusion Matrix - RMP Sentiment Classification')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    
    print(f"Confusion matrix saved to {save_path}")


def get_top_features(vectorizer, classifier, n=10):
    """
    Extract the most influential words for each sentiment class.
    
    This shows which words the model associates most strongly with
    positive or negative reviews.
    
    Args:
        vectorizer: Fitted TF-IDF vectorizer
        classifier: Trained classifier
        n: Number of top features to return
        
    Returns:
        tuple: (top_positive_words, top_negative_words)
    """
    feature_names = vectorizer.get_feature_names_out()
    coefficients = classifier.coef_[0]
    
    # Get indices of top positive and negative coefficients
    top_positive_idx = np.argsort(coefficients)[-n:][::-1]
    top_negative_idx = np.argsort(coefficients)[:n]
    
    top_positive = [(feature_names[i], coefficients[i]) for i in top_positive_idx]
    top_negative = [(feature_names[i], coefficients[i]) for i in top_negative_idx]
    
    return top_positive, top_negative


def predict_sentiment(text, vectorizer, classifier):
    """
    Predict sentiment for a new review.
    
    Args:
        text: Review text to classify
        vectorizer: Fitted TF-IDF vectorizer
        classifier: Trained classifier
        
    Returns:
        tuple: (prediction, probability)
    """
    # Preprocess the text
    cleaned_text = preprocess_text(text)
    
    # Transform to TF-IDF features
    features = vectorizer.transform([cleaned_text])
    
    # Get prediction and probability
    prediction = classifier.predict(features)[0]
    probability = classifier.predict_proba(features)[0]
    
    sentiment = "Positive" if prediction == 1 else "Negative"
    confidence = probability[prediction]
    
    return sentiment, confidence


def main():
    """
    Main function to run the sentiment classification pipeline.
    """
    print("=" * 60)
    print("Rate My Professor Sentiment Classifier")
    print("=" * 60)
    print()
    
    # Step 1: Load and explore data
    print("Loading dataset...")
    df = create_dataset()
    print(f"Total reviews: {len(df)}")
    print(f"Positive reviews: {sum(df['label'] == 1)}")
    print(f"Negative reviews: {sum(df['label'] == 0)}")
    print()
    
    # Step 2: Preprocess text
    print("Preprocessing text...")
    df['cleaned_review'] = df['review'].apply(preprocess_text)
    print("Sample cleaned review:")
    print(f"  Original: {df['review'].iloc[0][:80]}...")
    print(f"  Cleaned:  {df['cleaned_review'].iloc[0][:80]}...")
    print()
    
    # Step 3: Split data
    print("Splitting data into train/test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        df['cleaned_review'],
        df['label'],
        test_size=0.2,
        random_state=42,
        stratify=df['label']  # Maintain class balance in splits
    )
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print()
    
    # Step 4: Build TF-IDF features
    print("Building TF-IDF features...")
    X_train_tfidf, X_test_tfidf, vectorizer = build_tfidf_features(
        X_train, X_test, max_features=500
    )
    print(f"Feature dimensions: {X_train_tfidf.shape[1]} features")
    print()
    
    # Step 5: Train classifier
    print("Training logistic regression classifier...")
    classifier = train_classifier(X_train_tfidf, y_train)
    print("Training complete!")
    print()
    
    # Step 6: Evaluate model
    print("Evaluating model performance...")
    metrics, y_pred = evaluate_model(classifier, X_test_tfidf, y_test)
    print()
    print("Classification Metrics:")
    print(f"  Accuracy:  {metrics['accuracy']:.2%}")
    print(f"  Precision: {metrics['precision']:.2%}")
    print(f"  Recall:    {metrics['recall']:.2%}")
    print(f"  F1-Score:  {metrics['f1']:.2%}")
    print()
    
    # Step 7: Create visualizations
    print("Generating confusion matrix...")
    plot_confusion_matrix(y_test, y_pred)
    print()
    
    # Step 8: Show top features
    print("Top predictive words:")
    top_positive, top_negative = get_top_features(vectorizer, classifier, n=10)
    
    print("\n  Words indicating POSITIVE reviews:")
    for word, coef in top_positive:
        print(f"    {word}: {coef:.3f}")
    
    print("\n  Words indicating NEGATIVE reviews:")
    for word, coef in top_negative:
        print(f"    {word}: {coef:.3f}")
    print()
    
    # Step 9: Demo predictions
    print("=" * 60)
    print("Demo: Predicting sentiment on new reviews")
    print("=" * 60)
    
    test_reviews = [
        "Great professor! Really helped me understand the material.",
        "Terrible class. Don't take this professor if you can avoid it.",
        "Lectures were okay but the exams were really hard.",
    ]
    
    for review in test_reviews:
        sentiment, confidence = predict_sentiment(review, vectorizer, classifier)
        print(f"\nReview: \"{review}\"")
        print(f"Prediction: {sentiment} (confidence: {confidence:.2%})")
    
    print()
    print("=" * 60)
    print("Pipeline complete!")
    print("=" * 60)
    
    return vectorizer, classifier


if __name__ == "__main__":
    vectorizer, classifier = main()
