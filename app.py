from flask import Flask, request, jsonify
from flask_cors import CORS
from deepface import DeepFace
import os

app = Flask(__name__)
CORS(app)

@app.route("/api/emotion/detect", methods=["POST"])
def detect_emotion():
    try:
        # Save uploaded image
        image_file = request.files["image"]
        image_path = "temp.jpg"
        image_file.save(image_path)

        # Analyze emotion (DeepFace returns a LIST now)
        result = DeepFace.analyze(
            img_path=image_path,
            actions=["emotion"],
            enforce_detection=False
        )

        # Extract emotion from first element
        emotion = result[0]["dominant_emotion"]

        # Remove temporary file
        os.remove(image_path)

        return jsonify({"emotion": emotion}), 200

    except Exception as e:
        print("🔥 DeepFace Error:", e)
        return jsonify({"emotion": "error", "details": str(e)}), 500


if __name__ == "__main__":
    app.run(port=5000, debug=True)
