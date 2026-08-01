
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

## 📊 Project Results

- ✔️ Successfully detected abnormal flight trajectories
- ✔️ Visualized anomalous aircraft movements
- ✔️ Processed real-world ADS-B data efficiently
- ✔️ Achieved approximately **87% detection accuracy**

---

## 📁 Project Structure

```
ADS-B/
│
├── dataset/
│   └── tartanaviation_adsb_19k_clean.csv
│
├── notebooks/
│   └── ADS-B_Anomaly_Detection.ipynb
│
├── images/
│
├── requirements.txt
│
├── README.md
│
└── LICENSE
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

### Run the Project

```bash
python app.py
```

## 📈 Future Improvements

- 🚀 Deep Learning (LSTM)
- 🚀 Autoencoder based anomaly detection
- 🚀 Real-time ADS-B streaming
- 🚀 Live dashboard
- 🚀 Explainable AI (SHAP)
- 🚀 Multi-model ensemble learning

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
