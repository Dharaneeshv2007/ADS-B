
# ✈️ ADS-B Anomaly Detection System using Machine Learning

<p align="center">

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=for-the-badge&logo=python)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Isolation%20Forest-orange?style=for-the-badge)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-red?style=for-the-badge&logo=scikitlearn)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-black?style=for-the-badge&logo=pandas)
![NumPy](https://img.shields.io/badge/NumPy-Numerical%20Computing-blue?style=for-the-badge&logo=numpy)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-green?style=for-the-badge)

</p>

---

## 📖 Overview

The **ADS-B Anomaly Detection System** is a machine learning project designed to detect abnormal aircraft behavior from ADS-B (Automatic Dependent Surveillance–Broadcast) flight data.

The system analyzes aircraft movement patterns such as **latitude, longitude, altitude, speed, heading, and vertical rate** to identify unusual flight trajectories using **unsupervised anomaly detection** techniques.

---

## 🎯 Objectives

- ✈️ Detect abnormal aircraft movements
- 📊 Analyze real-world ADS-B flight data
- 🤖 Identify anomalies using Machine Learning
- 📈 Visualize flight trajectories and detected outliers
- 🛡️ Improve aviation safety through anomaly detection

---

## 🚀 Features

- ✅ Data preprocessing and cleaning
- ✅ Feature engineering
- ✅ Feature scaling
- ✅ Isolation Forest based anomaly detection
- ✅ Flight trajectory visualization
- ✅ Outlier detection
- ✅ Performance evaluation
- ✅ Easy to extend with additional ML models

---

## 🛠️ Technologies Used

| Category | Technologies |
|----------|--------------|
| Programming | Python |
| Machine Learning | Scikit-Learn |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib |
| Notebook | Jupyter Notebook |
| Version Control | Git & GitHub |

---

## 📂 Dataset

The project uses ADS-B flight data containing aircraft movement information.

### Dataset Features

- Timestamp
- Latitude
- Longitude
- Altitude
- Ground Speed
- Heading
- Vertical Rate
- ICAO24
- Callsign

---

## ⚙️ Machine Learning Workflow

```
ADS-B Flight Data
        │
        ▼
Data Cleaning
        │
        ▼
Feature Engineering
        │
        ▼
Feature Scaling
        │
        ▼
Isolation Forest
        │
        ▼
Anomaly Detection
        │
        ▼
Visualization & Analysis
```

---

## 🧠 Machine Learning Model

### Isolation Forest

Isolation Forest is an **unsupervised anomaly detection algorithm** that isolates abnormal observations instead of profiling normal behavior.

### Why Isolation Forest?

- Fast on large datasets
- No labeled anomalies required
- Effective for outlier detection
- Suitable for aviation trajectory analysis

---

## 📊 Verification status

- The system loads and reuses the saved Isolation Forest, scaler, and imputer.
- The historical dashboard has 269-observation and one-observation browser/API coverage.
- Automated pytest coverage includes new observations, invalid measurements, historical categories, exports, unknown IDs, and concurrent requests.
- Independent ground truth is not available, so detection accuracy is not claimed.
- Model flags are statistical observations and require operational review.

---

## 📁 Project Structure

```
ADS-B/
├── app.py                  # Flask application and API routes
├── wsgi.py                 # Production entry point
├── model.py                # Compatibility analysis entry point
├── input_validation.py
├── services/               # Prediction, history, model, and hybrid services
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
├── data/
│   ├── tartanaviation_adsb_19k_clean.csv
│   └── derived ADS-B CSV outputs
├── ml/
│   ├── adsb_preprocessing.py
│   ├── train_pipeline.py
│   └── feature_config.json
├── artifacts/              # Saved model and preprocessing artifacts
├── reports/                # Data quality and model evaluation reports
├── visualizations/         # Generated evaluation plots
├── tests/
├── docs/
├── requirements.txt
└── Dockerfile
```

---

## ▶️ Installation

### Clone the Repository

```bash
git clone https://github.com/Dharaneeshv2007/ADS-B.git
```

### Navigate to the Project Directory

```bash
cd ADS-B
```

### Install Required Dependencies

```bash
pip install -r requirements.txt
```

### Run locally

```bash
python -m pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000`.

### Run tests

```bash
pytest -q
python -m unittest discover -s tests -v
node --check frontend/script.js
python -m compileall -q app.py services tests wsgi.py
```

### Run production locally

Windows:

```powershell
set FLASK_ENV=production
set FLASK_DEBUG=0
set CORS_ORIGINS=http://127.0.0.1:5000
waitress-serve --host=127.0.0.1 --port=5000 wsgi:application
```

Linux/container:

```bash
export FLASK_ENV=production
export FLASK_DEBUG=0
export CORS_ORIGINS=https://your-domain.example
waitress-serve --host=0.0.0.0 --port=5000 wsgi:application
```

Or:

```bash
docker build -t ads-b-monitor .
docker run --rm -p 5000:5000 ads-b-monitor
```

## Configuration

Copy `.env.example` and set `CORS_ORIGINS` to exact allowed browser origins. `MAX_REQUEST_BYTES` limits JSON request size. `FLASK_DEBUG` is not enabled by the production entry point. Keep model artifacts and the source CSV in the deployment image or mount them read-only.

## 📈 Future Improvements

- Independent labelled anomaly validation
- Real-time ADS-B ingestion
- Persistent request/audit logging
- Authentication for restricted deployments
- SHAP or native tree explanations where compatible
- Automated browser test suite

See `FINAL_PROJECT_REPORT.md`, `API.md`, and `PIPELINE.md` for architecture, limitations, validation, and API details.

---

## 💡 Applications

- Air Traffic Monitoring
- Aviation Safety
- Aircraft Surveillance
- Flight Path Analysis
- Cybersecurity in Aviation
- Airspace Security

---

## 📚 Libraries Used

- Pandas
- NumPy
- Scikit-Learn
- Matplotlib

---

## 👨‍💻 Author

**Dharaneesh V**

B.Tech – Artificial Intelligence & Data Science

GitHub: https://github.com/Dharaneeshv2007

---

## ⭐ Support

If you found this project useful,

⭐ **Star this repository**

🍴 **Fork the project**

🤝 **Contribute to improve it**

---

<p align="center">

### ✈️ "Enhancing Aviation Safety through Intelligent ADS-B Anomaly Detection"

</p>
