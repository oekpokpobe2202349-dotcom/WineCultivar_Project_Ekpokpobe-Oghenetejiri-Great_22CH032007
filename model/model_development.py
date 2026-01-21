
import pandas as pd
import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import os

def main():
    print("--- Wine Cultivar Origin Prediction Model Development ---")

    # 1. Load Dataset
    print("Loading Wine dataset...")
    data = load_wine()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df['target'] = data.target

    # Select specific 6 features as per plan
    # alcohol, flavanoids, color_intensity, hue, od280/od315_of_diluted_wines, proline
    selected_features = [
        'alcohol', 
        'flavanoids', 
        'color_intensity', 
        'hue', 
        'od280/od315_of_diluted_wines', 
        'proline'
    ]
    
    print(f"Selected Features: {selected_features}")
    
    X = df[selected_features]
    y = df['target']

    # 2. Preprocessing
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Scaling
    print("Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 3. Model Training
    print("Training Random Forest Classifier...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train_scaled, y_train)

    # 4. Evaluation
    print("Evaluating model...")
    y_pred = model.predict(X_test_scaled)
    
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=data.target_names))

    # 5. Save Model and Scaler
    if not os.path.exists('model'):
        os.makedirs('model')
        
    model_path = os.path.join('model', 'wine_cultivar_model.pkl')
    scaler_path = os.path.join('model', 'scaler.pkl') # Important to save the scaler!

    print(f"Saving model to {model_path}...")
    joblib.dump(model, model_path)
    
    print(f"Saving scaler to {scaler_path}...")
    joblib.dump(scaler, scaler_path)
    
    print("Model development complete.")

if __name__ == "__main__":
    main()
