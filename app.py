# app.py
from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np

app = Flask(__name__)

# Load the trained model and scaler
with open('diabetes_model.pkl', 'rb') as model_file:
    model = pickle.load(model_file)

with open('scaler.pkl', 'rb') as scaler_file:
    scaler = pickle.load(scaler_file)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get the input features from the form
        pregnancies = float(request.form['pregnancies'])
        glucose = float(request.form['glucose'])
        blood_pressure = float(request.form['blood_pressure'])
        skin_thickness = float(request.form['skin_thickness'])
        insulin = float(request.form['insulin'])
        bmi = float(request.form['bmi'])
        diabetes_pedigree_function = float(request.form['diabetes_pedigree_function'])
        age = float(request.form['age'])

        # Prepare the features for prediction
        features = np.array([pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, diabetes_pedigree_function, age])
        features_scaled = scaler.transform([features])

        # Predict the outcome
        prediction = model.predict(features_scaled)

        if prediction == 1:
            result = "Positive"
        else:
            result = "Negative"
        
        return render_template('index.html', prediction_text=f"Diabetes Prediction: {result}")

    except Exception as e:
        return render_template('index.html', prediction_text="Error in prediction. Please try again.")

if __name__ == '__main__':
    app.run(debug=True, port=5001)


