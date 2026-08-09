from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename
import os
import gradcam

app = Flask(__name__)

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    f = request.files["file"]

    if f.filename == "":
        return jsonify({"error": "No file selected"}), 400

    if not allowed_file(f.filename):
        return jsonify({"error": "Unsupported file type. Use PNG or JPG."}), 400

    filename = secure_filename(f.filename)
    file_path = os.path.join(UPLOAD_DIR, filename)
    f.save(file_path)

    try:
        # gradcam.run() applies the SAME preprocessing (circle_crop) used during
        # training, predicts the class, and builds the Grad-CAM visualization
        # (heatmap + bounding box) for the predicted class in one pass.
        result = gradcam.run(file_path)
    except Exception as e:
        os.remove(file_path)
        return jsonify({"error": str(e)}), 500

    os.remove(file_path)

    return jsonify(result)


if __name__ == "__main__":
    app.run(debug=True)
