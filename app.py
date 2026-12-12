
from flask import (
    Flask,
    render_template,
    request,
    jsonify,
    send_file
)

import pandas as pd
import io

from pathlib import Path

from src.predict import predict_transaction, load_model

from database.db import (
    save_transaction,
    get_transactions,
    get_dashboard_stats,
    get_alerts,
    get_risk_distribution
)


app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent

app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024


# 1. Home page
@app.route("/")
def home():
    return render_template("index.html")


# 2. Dashboard page
@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")


# 3. Prediction page
@app.route("/predict")
def predict_page():
    return render_template("predict.html")


# 4. Transaction history page
@app.route("/history")
def history():
    return render_template("history.html")


# 5. Reports page
@app.route("/reports")
def reports():
    return render_template("reports.html")


# 6. System health check
@app.route("/api/health")
def health():

    try:
        model, features = load_model()
        get_dashboard_stats()

        return jsonify({
            "status": "success",
            "message": "FinGuard AI is running",
            "model": "Loaded",
            "database": "Connected",
            "total_features": len(features)
        })

    except Exception:
        app.logger.exception("Health check failed")

        return jsonify({
            "status": "error",
            "message": "System connection failed"
        }), 503


# 7. Single transaction prediction
@app.route("/api/predict", methods=["POST"])
def api_predict():

    try:

        transaction = request.get_json(silent=True)

        if not isinstance(transaction, dict):
            return jsonify({
                "error": "Invalid transaction data"
            }), 400

        result = predict_transaction(transaction)

        transaction_id = save_transaction(
            result,
            source="Manual"
        )

        result["transaction_id"] = transaction_id

        return jsonify(result)

    except (ValueError, TypeError) as error:

        return jsonify({
            "error": str(error)
        }), 400

    except Exception:

        app.logger.exception("Prediction failed")

        return jsonify({
            "error": "Prediction failed"
        }), 500


# 8. Bulk CSV fraud prediction
@app.route("/api/bulk-predict", methods=["POST"])
def bulk_predict():

    try:

        if "file" not in request.files:
            return jsonify({
                "error": "No file uploaded"
            }), 400

        file = request.files["file"]

        if not file.filename.lower().endswith(".csv"):
            return jsonify({
                "error": "Please upload a CSV file"
            }), 400

        df = pd.read_csv(file, nrows=1001)

        if df.empty:
            return jsonify({
                "error": "CSV file is empty"
            }), 400

        if len(df) > 1000:
            return jsonify({
                "error": "Maximum 1000 transactions allowed"
            }), 400

        model, features = load_model()

        missing = [
            feature for feature in features
            if feature not in df.columns
        ]

        if missing:
            return jsonify({
                "error": "Missing required columns",
                "missing_columns": missing
            }), 400

        results = []

        # Validate and predict before saving
        for _, row in df.iterrows():

            result = predict_transaction(
                row.to_dict()
            )

            results.append(result)

        # Save prediction history
        for result in results:

            result["transaction_id"] = save_transaction(
                result,
                source="CSV"
            )

        fraud_count = sum(
            result["prediction"] == 1
            for result in results
        )

        return jsonify({
            "total_transactions": len(results),
            "fraud_transactions": fraud_count,
            "legitimate_transactions":
                len(results) - fraud_count,
            "results": results
        })

    except (ValueError, TypeError) as error:

        return jsonify({
            "error": str(error)
        }), 400

    except Exception:

        app.logger.exception("Bulk prediction failed")

        return jsonify({
            "error": "Bulk prediction failed"
        }), 500


# 9. Dashboard statistics API
@app.route("/api/dashboard")
def api_dashboard():

    stats = get_dashboard_stats()

    stats = {
        key: float(value) if value is not None else 0
        for key, value in stats.items()
    }

    total = stats["total_transactions"]

    stats["fraud_rate"] = round(
        stats["fraud_transactions"] / total * 100,
        2
    ) if total else 0

    return jsonify(stats)


# 10. Transaction history API
@app.route("/api/history")
def api_history():

    return jsonify(get_transactions())


# 11. Suspicious transaction alerts API
@app.route("/api/alerts")
def api_alerts():

    return jsonify(get_alerts())


# 12. Risk distribution API
@app.route("/api/risk-distribution")
def api_risk_distribution():

    return jsonify(get_risk_distribution())


# 13. Download transaction history report
@app.route("/api/download-report")
def download_report():

    transactions = get_transactions()

    if not transactions:
        return jsonify({
            "error": "No transactions available"
        }), 404

    df = pd.DataFrame(transactions)

    csv_data = df.to_csv(index=False)

    buffer = io.BytesIO(
        csv_data.encode("utf-8")
    )

    buffer.seek(0)

    return send_file(
        buffer,
        mimetype="text/csv",
        as_attachment=True,
        download_name="FinGuard_AI_Report.csv"
    )


# 14. Model performance API
@app.route("/api/model-performance")
def model_performance():

    report_path = (
        BASE_DIR / "reports/model_comparison.csv"
    )

    if not report_path.exists():
        return jsonify({
            "error": "Model report not found"
        }), 404

    df = pd.read_csv(report_path)

    return jsonify(
        df.to_dict(orient="records")
    )


# Display model evaluation images
@app.route("/api/visualizations/<filename>")
def serve_visualization(filename):

    allowed_files = {
        "confusion_matrix.png",
        "roc_curve.png",
        "precision_recall_curve.png",
        "model_comparison.png"
    }

    if filename not in allowed_files:
        return jsonify({
            "error": "Invalid visualization"
        }), 404

    file_path = (
        BASE_DIR / "reports" /
        "visualizations" / filename
    )

    if not file_path.exists():
        return jsonify({
            "error": "Visualization not found"
        }), 404

    return send_file(
        file_path,
        mimetype="image/png"
    )


# Download machine learning reports
@app.route("/api/reports/<filename>")
def download_ml_report(filename):

    allowed_files = {
        "model_comparison.csv",
        "classification_report.csv",
        "tuning_results.csv"
    }

    if filename not in allowed_files:
        return jsonify({
            "error": "Invalid report"
        }), 404

    file_path = BASE_DIR / "reports" / filename

    if not file_path.exists():
        return jsonify({
            "error": "Report not found"
        }), 404

    return send_file(
        file_path,
        mimetype="text/csv",
        as_attachment=True,
        download_name=filename
    )


# Run Flask application
if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5001,
        debug=False
    )
