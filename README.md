# DsDe_thb_usd: THB/USD Exchange Rate Forecasting

This project is an end-to-end Data Engineering and Data Science solution for forecasting the THB/USD exchange rate. It utilizes **Apache Airflow** for orchestrating the ETL pipeline and employs advanced machine learning models including **LSTM**, **Temporal Fusion Transformer (TFT)**, and **XGBoost** for time-series forecasting.

## 🚀 Key Features

*   **Automated ETL Pipeline**: Orchestrated by Airflow to ingest, clean, and feature-engineer data.
*   **Data Lakehouse Architecture**:
    *   **Bronze**: Raw data ingestion.
    *   **Silver**: Cleaned and processed data.
    *   **Gold**: Feature-rich data ready for modeling.
*   **Advanced Forecasting Models**:
    *   Long Short-Term Memory (LSTM)
    *   Temporal Fusion Transformer (TFT)
    *   XGBoost
*   **Containerized Environment**: Fully Dockerized setup for easy deployment and reproducibility.
*   **Cloud Integration**: Ready for Google Cloud Platform (BigQuery/Storage) integration.

## 🛠 Tech Stack

*   **Orchestration**: Apache Airflow 2.9.0
*   **Containerization**: Docker, Docker Compose
*   **Database**: PostgreSQL (for Airflow metadata)
*   **Languages**: Python 3.9+
*   **ML Libraries**: PyTorch, PyTorch Forecasting, PyTorch Lightning, XGBoost, Scikit-learn
*   **Data Libraries**: Pandas, Numpy, SQLAlchemy, YFinance

## 📂 Directory Structure

```text
DsDe_thb_usd/
├── dags/                   # Airflow DAGs
│   └── pipeline_dag.py     # Main ETL pipeline definition
├── src/                    # Source code
│   ├── de/                 # Data Engineering modules
│   │   ├── raw_data.py     # Bronze layer: Data ingestion
│   │   ├── cleaning_data.py# Silver layer: Data cleaning
│   │   └── date.py         # Calendar dimension generation
│   └── ds/                 # Data Science modules
│       ├── feature_data.py # Gold layer: Feature engineering
│       └── models/         # Model training scripts
│           ├── train_lstm.py
│           ├── train_tft.py
│           └── train_xgboost.py
├── data/                   # Local data storage (mounted to containers)
├── logs/                   # Airflow logs
├── Dockerfile              # Custom Airflow image definition
├── docker-compose.yaml     # Service orchestration
└── requirements.txt        # Python dependencies
```

## ⚡ Getting Started

### Prerequisites

*   **Docker** and **Docker Compose** installed on your machine.
*   **Git** for version control.

### Installation & Setup

1.  **Clone the repository:**
    ```bash
    git clone <repository_url>
    cd DsDe_thb_usd
    ```

2.  **Environment Setup:**
    Ensure you have your Google Cloud credentials (`gcp_key.json`) placed in the root directory if you are using GCP features.
    *(Note: The `docker-compose.yaml` expects `gcp_key.json` to exist.)*

3.  **Build and Start Services:**
    Run the following command to build the image and start Airflow services:
    ```bash
    docker-compose up -d --build
    ```
    This will spin up:
    *   `postgres`: Metadata database.
    *   `airflow-webserver`: The Airflow UI (port 8080).
    *   `airflow-scheduler`: Task scheduler.

4.  **Access Airflow:**
    Open your browser and navigate to `http://localhost:8080`.
    *   **Username**: `admin` (default per Airflow image) or check `docker-compose.yaml` for specific user creation if customized (default in this compose uses `airflow` user for internal ops, web login might probably be `airflow` / `airflow` or `admin`/`admin`).
    *   *Tip: If no login is created, you may need to run `docker-compose exec airflow-webserver airflow users create ...`*

## 🏃 Usage

### Running the Pipeline
1.  Go to the Airflow UI (`localhost:8080`).
2.  Enable the DAG named `fx_data_pipeline_only`.
3.  Trigger the DAG manually or wait for the scheduled run (configured for 04:00 AM BKK time on weekdays).
    *   **Workflow**: `ingest_raw_data` & `load_calendar_dim` -> `clean_silver_data` -> `build_gold_features`.

### Training Models
Model training is currently set up as standalone scripts located in `src/ds/models/`. You can run them inside the Airflow container or a local environment with dependencies installed.

**Running inside container (Recommended):**
```bash
docker-compose exec airflow-scheduler python /opt/airflow/plugins/src/ds/models/train_lstm.py
# OR
docker-compose exec airflow-scheduler python /opt/airflow/plugins/src/ds/models/train_xgboost.py
# OR
docker-compose exec airflow-scheduler python /opt/airflow/plugins/src/ds/models/train_tft.py
```

## 🤝 Contributing

1.  Fork the project.
2.  Create your feature branch (`git checkout -b feature/AmazingFeature`).
3.  Commit your changes (`git commit -m 'Add some AmazingFeature'`).
4.  Push to the branch (`git push origin feature/AmazingFeature`).
5.  Open a Pull Request.

## 📝 License

[MIT](https://choosealicense.com/licenses/mit/)
