from flask import Flask, request, render_template
import pickle
import pandas as pd
import os

app = Flask(__name__)

# Load model
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, 'model.pkl')

with open(model_path, 'rb') as file:
    model = pickle.load(file)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.form.to_dict()

    # Convert numeric fields properly
    data['Hours Studied'] = float(data['Hours Studied'])
    data['Previous Scores'] = float(data['Previous Scores'])
    data['Sleep Hours'] = float(data['Sleep Hours'])
    data['Sample Question Papers Practiced'] = float(data['Sample Question Papers Practiced'])

    input_df = pd.DataFrame([data])

    prediction = model.predict(input_df)[0]

    return render_template('index.html',
                           prediction_text=f'Predicted Performance Index: {round(prediction,2)}')

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)