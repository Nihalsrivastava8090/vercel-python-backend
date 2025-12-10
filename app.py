from flask import Flask, request, jsonify
from flask_cors import CORS
from deepface import DeepFace
import os

app = Flask(__name__)
CORS(app)

@app.route("/api/emotion/detect", methods=["POST"])
def detect_emotion():
    try:
        # Get uploaded image
        if "image" not in request.files:
            return jsonify({"error": "No image uploaded"}), 400

        image_file = request.files["image"]
        image_path = "temp_image.jpg"
        image_file.save(image_path)

        # DeepFace analysis
        result = DeepFace.analyze(
            img_path=image_path,
            actions=["emotion"],
            enforce_detection=False
        )

        # DeepFace returns a LIST now → extract first element
        emotion = result[0].get("dominant_emotion", "unknown")

        # Remove temp file
        if os.path.exists(image_path):
            os.remove(image_path)

        return jsonify({"emotion": emotion}), 200

    except Exception as e:
        print("🔥 DeepFace Error:", e)
        return jsonify({"emotion": "error", "details": str(e)}), 500


if __name__ == "__main__":
    # REQUIRED for Render hosting
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
