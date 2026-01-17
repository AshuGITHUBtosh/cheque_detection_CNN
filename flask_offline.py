from flask import Flask, request, jsonify
from offline_date import predict_date_from_cheque
from offline_amount import predict_amount_from_cheque
from all_amount import extract_handwritten_amount
import os
from werkzeug.utils import secure_filename

app = Flask(__name__)

UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

@app.route('/')
def home():
    return "Cheque OCR API is Running 🚀"

@app.route('/predict', methods=['POST'])
def predict_cheques_batch():
    if 'images' not in request.files:
        return jsonify({"error": "No images uploaded"}), 400

    files = request.files.getlist('images')
    if not files:
        return jsonify({"error": "No files selected"}), 400

    results = []
    for file in files:
        if file.filename == '':
            continue

        filename = secure_filename(file.filename)
        image_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(image_path)

        try:
            date_result = predict_date_from_cheque(image_path)
            amount_result = predict_amount_from_cheque(image_path)
            account_result = predict_amount_from_cheque(image_path)

            results.append({
                "filename": filename,
                "predicted_date": date_result,
                "predicted_account": amount_result,
                "predicted_amount": account_result
            })
        except Exception as e:
            results.append({
                "filename": filename,
                "error": str(e)
            })

    return jsonify(results)

if __name__ == '__main__':
    app.run(debug=True, port=5000)
