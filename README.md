# 💰 DsDe_thb_usd: AI-Powered FX Forecasting Pipeline

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![Airflow](https://img.shields.io/badge/Airflow-2.9-orange.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-Forecasting-red.svg)
![Docker](https://img.shields.io/badge/Docker-Containerized-blue)
![GCP](https://img.shields.io/badge/GCP-BigQuery-green)

An end-to-end **Data Engineering & Data Science** project for forecasting the **THB/USD** exchange rate. This system orchestrates a complete ETL pipeline, trains advanced AI models (TFT), and visualizes predictions via a live dashboard.

---

## 🚀 Key Features

*   **⚡ Automated ETL Pipeline**: Managed by **Apache Airflow** on a daily schedule.
*   **🏗 Data Lakehouse Architecture on BigQuery**:
    *   **🥉 Bronze**: Raw daily ingestion from external APIs.
    *   **🥈 Silver**: Cleaned, deduplicated, and validated data.
    *   **🥇 Gold**: Feature-rich analytic table for AI models.
*   **🤖 Advanced AI Models**:
    *   **Temporal Fusion Transformer (TFT)**: State-of-the-art deep learning for time-series forecasting.
    *   **Walk-Forward Validation**: Robust backtesting strategy to prevent overfitting.
*   **📊 Interactive Dashboard**: Built with **Streamlit** to monitor FX trends and AI predictions.
*   **🐳 Fully Containerized**: Seamless deployment with Docker Compose.

---

## 🛠 Tech Stack

| Component | Technology |
| :--- | :--- |
| **Orchestration** | Apache Airflow 2.9 |
| **Data Warehouse** | Google BigQuery |
| **Model Training** | PyTorch Forecasting (TFT), PyTorch Lightning |
| **Dashboard** | Streamlit |
| **Containerization** | Docker, Docker Compose |
| **Language** | Python 3.9+ |

---

## 🏛 Architecture

```mermaid
flowchart LR
    subgraph Sources["📡 Yahoo Finance API"]
        T1["THB/USD"]
        T2["Gold & Oil"]
        T3["DXY & Bonds"]
        T4["S&P500 & SET"]
    end

    subgraph Airflow["⚡ Apache Airflow"]
        DAG[Daily Pipeline]
    end

    subgraph BigQuery["☁️ BigQuery Lakehouse"]
        Bronze["🥉 Bronze\n(Raw Data)"]
        Silver["🥈 Silver\n(Cleaned)"]
        Gold["🥇 Gold\n(Features)"]
    end

    subgraph ML["🤖 ML Pipeline"]
        TFT["TFT Model\n(Walk-Forward CV)"]
        Predict["Predictions"]
    end

    subgraph Output["📊 Output"]
        Dashboard[Streamlit]
        BQ_Pred[(fx_predictions)]
    end

    T1 --> DAG
    T2 --> DAG
    T3 --> DAG
    T4 --> DAG
    DAG --> Bronze --> Silver --> Gold
    Gold --> TFT --> Predict
    Predict --> BQ_Pred --> Dashboard
```

---

## 📈 Model Performance

| Metric | Fold 1 | Fold 2 | Average |
| :--- | :---: | :---: | :---: |
| **Direction Accuracy** | 63.54% ✅ | 37.78% | 50.66% |
| **MASE** | 0.49 ✅ | 1.77 | 1.13 |
| **Profit Factor** | 1.35 ✅ | 0.50 | 0.93 |
| **MAE** | 0.0625 | 0.2196 | 0.1410 |

> **Validation Strategy**: Walk-Forward Cross-Validation (2 folds, 60 trading days each)

---

## 📂 Directory Structure

```text
DsDe_thb_usd/
├── dags/                   # Airflow DAGs
│   └── pipeline_dag.py     # Main ETL & AI Pipeline Definition
├── src/                    # Application Source Code
│   ├── de/                 # Data Engineering (ETL)
│   │   ├── raw_data.py     # Bronze Layer (Ingestion)
│   │   ├── cleaning_data.py# Silver Layer (Cleaning)
│   │   └── date.py         # Date Dimension
│   ├── ds/                 # Data Science (AI)
│   │   ├── feature_data.py # Gold Layer (Feature Eng.)
│   │   └── models/         # Model Training Scripts
│   │       └── train_tft.py# Main TFT Model Script
├── dashboard/              # Streamlit Dashboard
│   └── app.py              # Dashboard Application
├── docker-compose.yaml     # Container Orchestration
├── Dockerfile              # Custom Airflow Image
└── requirements.txt        # Python Dependencies
```

---

## ⚡ Getting Started

### 1. Prerequisites
*   **Docker** & **Docker Compose** installed.
*   **Google Cloud Platform (GCP)** Service Account Key (`gcp_key.json`) with access to BigQuery.

### 2. Installation
Clone the repository and place your GCP key in the root directory:
```bash
git clone <repository_url>
cd DsDe_thb_usd
# Copy your GCP Service Account Key
cp /path/to/your/key.json ./gcp_key.json
```

### 3. Start Services
Run the following command to build and start the entire stack:
```bash
docker-compose up -d --build
```

### 4. Access Interfaces
*   **🌀 Airflow UI**: [http://localhost:8080](http://localhost:8080)
    *   *User/Pass*: `airflow` / `airflow` (or check logs if different)
*   **📊 Streamlit Dashboard**: [http://localhost:8501](http://localhost:8501)

---

## 🔄 Automated Pipeline Workflow

The pipeline runs automatically (**Mon-Fri at 04:00 UTC**) or can be triggered manually.

1.  **`ingest_raw_data`**: Fetches FX rates, Oil prices, Bond yields, etc. -> **BigQuery Bronze**
2.  **`clean_silver_data`**: Cleans missing values, handles outliers. -> **BigQuery Silver**
3.  **`build_gold_features`**: Generates technical indicators (RSI, MACD) and lags. -> **BigQuery Gold**
4.  **`train_and_predict_model`**:
    *   Loads Gold data.
    *   Trains **TFT Model** with Walk-Forward Validation.
    *   Predicts **Next Day's Rate**.
    *   Uploads forecast to **BigQuery**.

---

## 📈 Dashboard

The Streamlit dashboard (`localhost:8501`) provides:
*   **Latest Exchange Rate**: Real-time visualization.
*   **AI Prediction**: What the model predicts for tomorrow.
*   **Historical Trends**: Interactive charts of FX rates and improved AI confidence.

---

## 📝 License
[MIT](https://choosealicense.com/licenses/mit/)
