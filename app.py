
from flask import Flask, request, jsonify
import pickle
import numpy as np

app = Flask(__name__)

# Load trained model
model = pickle.load(open('insurance_model.pkl', 'rb'))

# Load scaler
scaler = pickle.load(open('scaler.pkl', 'rb'))

# Model accuracy score
accuracy = 0.7345240790812606

@app.route('/predict', methods=['POST'])
def predict():

    # Get JSON data from Postman
    data = request.get_json()

    # Scale BMI because BMI was standardized during training
    bmi_scaled = scaler.transform([[data['bmi']]])[0][0]

    # Create input array
    input_data = np.array([[
        data['age'],
        data['sex'],
        bmi_scaled,
        data['children'],
        data['smoker'],
        data['region']
    ]])

    # Predict insurance charges
    prediction = model.predict(input_data)

    # Return JSON response
    return jsonify({
        'prediction': float(prediction[0]),
        'model_score': accuracy
    })

# Run Flask app
if __name__ == '__main__':
    app.run(debug=True)