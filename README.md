
# FinGuard AI

### Intelligent Credit Card Fraud Detection and Risk Analytics System

## Project Overview

FinGuard AI is an end-to-end machine learning application designed to detect potentially fraudulent credit card transactions, analyze transaction risks, and visualize financial data through an interactive web dashboard.

The project combines machine learning, data analytics, full-stack development, REST APIs, database management, and automated software testing.

## Key Features

- Machine learning-based fraud detection
- Individual transaction prediction
- Bulk CSV transaction analysis
- Intelligent risk scoring
- Risk classification and suspicious transaction alerts
- Interactive analytics dashboard
- MySQL transaction history management
- Transaction search and filtering
- Machine learning model comparison
- Downloadable CSV reports
- Responsive web interface
- Automated software testing

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python, JavaScript, SQL |
| Frontend | HTML5, CSS3, Chart.js |
| Backend | Flask, REST APIs |
| Database | MySQL |
| Machine Learning | Scikit-learn, XGBoost, SMOTE |
| Data Analytics | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Testing | Pytest, Flask Test Client |
| Version Control | Git, GitHub |
| Development Tools | VS Code, MySQL Workbench |

## Machine Learning Models

- Logistic Regression
- Random Forest
- XGBoost

The models are compared using validation average precision. Hyperparameter tuning is performed using RandomizedSearchCV, and SMOTE is used within the training pipeline to address class imbalance.

## Dataset

Credit Card Fraud Detection Dataset

- Original transactions: 284,807
- Legitimate transactions: 284,315
- Fraudulent transactions: 492
- Input features: 30
- Target variable: Class

Dataset:

https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

## Machine Learning Workflow

1. Data collection
2. Data preprocessing
3. Exploratory data analysis
4. Stratified data splitting
5. Feature scaling
6. Class imbalance handling
7. Model training
8. Hyperparameter tuning
9. Model evaluation
10. Model selection
11. Flask application integration

## System Architecture

```mermaid
flowchart TD
    A[Credit Card Dataset] --> B[Data Preprocessing]
    B --> C[Exploratory Data Analysis]
    B --> D[Model Training]
    D --> E[Model Evaluation]
    E --> F[Selected ML Model]
    F --> G[Flask REST API]
    H[Web Interface] --> G
    G --> I[Fraud Prediction]
    I --> J[Risk Classification]
    J --> K[MySQL Database]
    K --> L[Analytics Dashboard]
    K --> M[Transaction History]
```

## Model Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1 Score
- ROC AUC
- Average Precision
- Confusion Matrix
- Precision-Recall Curve

## Risk Classification

| Risk Score | Risk Level |
|---|---|
| 0 to below 20 | Low |
| 20 to below 50 | Medium |
| 50 to below 80 | High |
| 80 to 100 | Critical |

Risk scores are derived from model outputs and are not calibrated fraud probabilities.

## Application Screenshots

### 1. Home Page

![Home Page](screenshots/Homepage.png)

### 2. Analytics Dashboard

![Analytics Dashboard](screenshots/AnalysisDashboard.png)

### 3. Fraud Detection

![Fraud Detection](screenshots/Frauddetection.png)

![Fraud Detection Results](screenshots/FraudDetection1.png)

### 4. Transaction History

![Transaction History](screenshots/TransactionHistory.png)

### 5. Model Analytics and Reports

![Report 1](screenshots/report1.png)

![Report 2](screenshots/report2.png)

![Report 3](screenshots/report3.png)

![Report 4](screenshots/report4.png)

## Project Structure

```text
FinGuard-AI/
├── data/
├── database/
├── models/
├── notebooks/
├── reports/
├── screenshots/
├── src/
├── static/
├── templates/
├── tests/
├── app.py
├── config.py
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Create a Virtual Environment

Python 3.12 is recommended.

```bash
python -m venv venv
```

### 2. Activate the Virtual Environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure MySQL Database

Create a database named finguard_ai and execute database/schema.sql.

Create a .env file using .env.example as a template.

Never commit actual database credentials.

### 5. Download the Dataset

Download creditcard.csv from Kaggle and place it inside data/raw/.

### 6. Preprocess the Dataset

```bash
python src/preprocessing.py
```

### 7. Generate Visualizations

```bash
python src/eda.py
```

### 8. Train Machine Learning Models

```bash
python src/train_model.py
```

### 9. Perform Hyperparameter Tuning

```bash
python src/tune_model.py
```

### 10. Evaluate the Model

```bash
python src/evaluate.py
```

### 11. Run the Application

```bash
python app.py
```

Open the application:

http://127.0.0.1:5001/

## REST API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | /api/health | System health |
| POST | /api/predict | Fraud prediction |
| POST | /api/bulk-predict | Bulk prediction |
| GET | /api/dashboard | Dashboard analytics |
| GET | /api/history | Transaction history |
| GET | /api/alerts | Suspicious alerts |
| GET | /api/risk-distribution | Risk distribution |
| GET | /api/model-performance | Model performance |
| GET | /api/download-report | Download CSV report |

## Software Testing

The project includes automated tests for:

- Model loading
- Prediction functionality
- Input validation
- Risk score validation
- Flask routes
- REST API responses
- Error handling

Run automated tests:

```bash
python -m pytest tests/ -v
```

## Future Enhancements

- Real-time transaction monitoring
- User authentication and authorization
- Explainable AI
- Calibrated fraud probabilities
- Email notifications
- Cloud deployment
- Docker containerization

## Limitations

This project is designed for educational and demonstration purposes. It uses anonymized historical transaction data and is not a production banking fraud detection system.

## Author

**Utkarsha Sonawane**

BE Computer Engineering Student

Technical Interests:

- Software Development
- Python Development
- Artificial Intelligence
- Machine Learning
- Data Analytics
- Full Stack Development
- Software Testing

## Acknowledgements

- Kaggle
- Scikit-learn
- XGBoost
- Flask
- MySQL
- Open-source Python community
