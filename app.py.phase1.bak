from flask import Flask, request, jsonify
from flask_cors import CORS  
from model import get_aircraft_result

app = Flask(__name__)
CORS(app)   

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    aircraft_id = int(data["aircraft_id"])

    result = get_aircraft_result(aircraft_id)

    return jsonify(result)

if __name__ == "__main__":
    app.run(debug=True)