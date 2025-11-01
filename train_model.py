"""
Diabetes Prediction Model Training Script

This script trains a Random Forest Classifier on the Pima Indians Diabetes Dataset
and saves the trained model for use in the Streamlit app.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import os

def load_diabetes_data():
    """
    Load the Pima Indians Diabetes Dataset.
    
    The dataset contains 768 samples with 8 features:
    - Pregnancies: Number of times pregnant
    - Glucose: Plasma glucose concentration
    - BloodPressure: Diastolic blood pressure (mm Hg)
    - SkinThickness: Triceps skin fold thickness (mm)
    - Insulin: 2-Hour serum insulin (mu U/ml)
    - BMI: Body mass index (weight in kg/(height in m)^2)
    - DiabetesPedigreeFunction: Diabetes pedigree function
    - Age: Age (years)
    - Outcome: Class variable (0 or 1) - 1 means diabetes
    """
    
    # URL to the Pima Indians Diabetes Dataset
    url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
    
    # Column names for the dataset
    column_names = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
                    'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']
    
    try:
        # Try to load from URL
        df = pd.read_csv(url, names=column_names)
        print("✓ Dataset loaded successfully from URL")
    except:
        # If URL fails, create sample data for demonstration
        print("⚠ Could not load from URL, creating sample dataset...")
        np.random.seed(42)
        n_samples = 768
        
        df = pd.DataFrame({
            'Pregnancies': np.random.randint(0, 17, n_samples),
            'Glucose': np.random.randint(0, 200, n_samples),
            'BloodPressure': np.random.randint(0, 122, n_samples),
            'SkinThickness': np.random.randint(0, 99, n_samples),
            'Insulin': np.random.randint(0, 846, n_samples),
            'BMI': np.random.uniform(0, 67, n_samples),
            'DiabetesPedigreeFunction': np.random.uniform(0.078, 2.42, n_samples),
            'Age': np.random.randint(21, 81, n_samples),
            'Outcome': np.random.randint(0, 2, n_samples)
        })
    
    return df

def train_model():
    """Train the diabetes prediction model."""
    
    print("\n" + "="*60)
    print("DIABETES PREDICTION MODEL TRAINING")
    print("="*60 + "\n")
    
    # Load data
    print("Step 1: Loading dataset...")
    df = load_diabetes_data()
    
    print(f"Dataset shape: {df.shape}")
    print(f"Features: {df.columns.tolist()}")
    print(f"\nDataset info:")
    print(df.describe())
    
    # Separate features and target
    X = df.drop('Outcome', axis=1)
    y = df['Outcome']
    
    print(f"\nClass distribution:")
    print(f"  No Diabetes (0): {sum(y == 0)} samples ({sum(y == 0)/len(y)*100:.1f}%)")
    print(f"  Diabetes (1): {sum(y == 1)} samples ({sum(y == 1)/len(y)*100:.1f}%)")
    
    # Split data
    print("\nStep 2: Splitting data (80% train, 20% test)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    
    # Train model
    print("\nStep 3: Training Random Forest Classifier...")
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    print("✓ Model training completed")
    
    # Evaluate model
    print("\nStep 4: Evaluating model performance...")
    
    # Training accuracy
    train_pred = model.predict(X_train)
    train_accuracy = accuracy_score(y_train, train_pred)
    
    # Test accuracy
    test_pred = model.predict(X_test)
    test_accuracy = accuracy_score(y_test, test_pred)
    
    print(f"\nTraining Accuracy: {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")
    print(f"Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
    
    # Cross-validation
    print("\nPerforming 5-fold cross-validation...")
    cv_scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')
    print(f"Cross-validation scores: {cv_scores}")
    print(f"Mean CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(y_test, test_pred, target_names=['No Diabetes', 'Diabetes']))
    
    # Confusion matrix
    print("Confusion Matrix:")
    cm = confusion_matrix(y_test, test_pred)
    print(cm)
    
    # Feature importance
    print("\nFeature Importance:")
    feature_importance = pd.DataFrame({
        'Feature': X.columns,
        'Importance': model.feature_importances_
    }).sort_values('Importance', ascending=False)
    
    for idx, row in feature_importance.iterrows():
        print(f"  {row['Feature']:<30} {row['Importance']:.4f}")
    
    # Save model
    print("\nStep 5: Saving model...")
    model_filename = 'diabetes_model.pkl'
    joblib.dump(model, model_filename)
    print(f"✓ Model saved as '{model_filename}'")
    
    # Save feature names
    feature_names_filename = 'feature_names.pkl'
    joblib.dump(X.columns.tolist(), feature_names_filename)
    print(f"✓ Feature names saved as '{feature_names_filename}'")
    
    print("\n" + "="*60)
    print("MODEL TRAINING COMPLETED SUCCESSFULLY!")
    print("="*60 + "\n")
    
    return model, test_accuracy

if __name__ == "__main__":
    model, accuracy = train_model()
    print(f"\n🎉 Your diabetes prediction model is ready with {accuracy*100:.2f}% accuracy!")
    print("You can now run the Streamlit app: streamlit run streamlit_app.py")
