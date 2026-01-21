
from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import os
import numpy as np

app = Flask(__name__)

# Load Model and Scaler
MODEL_PATH = os.path.join('model', 'wine_cultivar_model.pkl')
SCALER_PATH = os.path.join('model', 'scaler.pkl')

model = None
scaler = None

if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
    try:
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        print("Model and Scaler loaded successfully.")
    except Exception as e:
        print(f"Error loading model/scaler: {e}")
else:
    print(f"Warning: Model or Scaler not found at {MODEL_PATH}")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if not model or not scaler:
        return render_template('index.html', error="Model not loaded. Please contact administrator.")
    
    try:
        # Expected features in specific order
        feature_names = [
            'alcohol', 
            'flavanoids', 
            'color_intensity', 
            'hue', 
            'od280/od315_of_diluted_wines', 
            'proline'
        ]
        
        features = []
        for name in feature_names:
            val = request.form.get(name)
            if not val:
                raise ValueError(f"Missing value for {name}")
            features.append(float(val))
            
        # Reshape and Scale because model expects scaled input
        features_array = np.array([features])
        features_scaled = scaler.transform(features_array)
        
        prediction = model.predict(features_scaled)[0]
        
        # Target names: class_0, class_1, class_2 (mapped to Cultivars 1, 2, 3 usually)
        # The dataset target values are 0, 1, 2. Let's map them to "Cultivar 1", "Cultivar 2", "Cultivar 3"
        cultivar_map = {0: "Cultivar 1", 1: "Cultivar 2", 2: "Cultivar 3"}
        result_str = cultivar_map.get(prediction, f"Class {prediction}")
        
        return render_template('index.html', prediction=result_str, input_data=zip(feature_names, features))
        
    except ValueError as ve:
        return render_template('index.html', error=str(ve))
    except Exception as e:
        return render_template('index.html', error=f"An error occurred: {str(e)}")

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5003))
    app.run(debug=True, host='0.0.0.0', port=port)
