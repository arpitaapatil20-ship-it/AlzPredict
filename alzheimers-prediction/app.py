from flask import Flask, render_template, request, jsonify
import numpy as np
import joblib
import os

app = Flask(__name__)

MODEL_PATH = 'model/alzheimer_rf_model.pkl'
SCALER_PATH = 'model/scaler.pkl'
FEATURES_PATH = 'model/feature_names.pkl'

print("Loading model files...")
try:
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    feature_names = joblib.load(FEATURES_PATH)
    print("✓ Model loaded successfully!")
except Exception as e:
    print(f"ERROR loading model: {e}")
    model = None
    scaler = None
    feature_names = None

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        
        if model is None or scaler is None:
            return jsonify({
                'error': 'Model not loaded',
                'success': False
            }), 500
        
        age = float(data.get('age', 0))
        gender = data.get('gender', 'M')
        education = float(data.get('education', 0))
        ses = float(data.get('ses', 0))
        mmse = float(data.get('mmse', 0))
        cdr = float(data.get('cdr', 0))
        etiv = float(data.get('etiv', 0))
        nwbv = float(data.get('nwbv', 0))
        asf = float(data.get('asf', 0))
        
        gender_numeric = 1 if gender.upper() == 'M' else 0
        
        features = np.array([[age, gender_numeric, education, ses, 
                            mmse, cdr, etiv, nwbv, asf]])
        
        features_scaled = scaler.transform(features)
        
        prediction = model.predict(features_scaled)[0]
        probability = model.predict_proba(features_scaled)[0]
        
        dementia_prob = probability[1] * 100
        
        if dementia_prob >= 70:
            risk_level = "High Risk"
            risk_class = "high"
        elif dementia_prob >= 40:
            risk_level = "Moderate Risk"
            risk_class = "moderate"
        else:
            risk_level = "Low Risk"
            risk_class = "low"
        
        response = {
            'success': True,
            'prediction': int(prediction),
            'prediction_label': 'Dementia' if prediction == 1 else 'No Dementia',
            'risk_level': risk_level,
            'risk_class': risk_class,
            'probability': {
                'no_dementia': round(probability[0] * 100, 2),
                'dementia': round(probability[1] * 100, 2)
            },
            'input_data': {
                'age': age,
                'gender': gender,
                'education': education,
                'ses': ses,
                'mmse': mmse,
                'cdr': cdr,
                'etiv': etiv,
                'nwbv': nwbv,
                'asf': asf
            }
        }
        
        return jsonify(response), 200
        
    except Exception as e:
        return jsonify({
            'error': str(e),
            'success': False
        }), 400

@app.route('/health')
def health():
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None
    }), 200

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🧠 Starting Alzheimer's Disease Prediction API")
    print("="*60)
    print("Visit: http://127.0.0.1:5000")
    print("Press CTRL+C to stop the server")
    print("="*60 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
