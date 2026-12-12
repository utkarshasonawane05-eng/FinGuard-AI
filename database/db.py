
import os
import mysql.connector

from pathlib import Path
from dotenv import load_dotenv


# Project base directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load environment variables
load_dotenv(BASE_DIR / ".env", override=True)


# 1. Database connection
def get_db_connection():

    return mysql.connector.connect(
        host=os.getenv("DB_HOST", "127.0.0.1"),
        port=int(os.getenv("DB_PORT", 3306)),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        database=os.getenv("DB_NAME")
    )


# 2. Save transaction prediction
def save_transaction(result, source="Manual"):

    connection = get_db_connection()
    cursor = connection.cursor()

    try:

        query = """
            INSERT INTO transactions (
                transaction_amount,
                prediction,
                status,
                fraud_score,
                risk_score,
                risk_level,
                alert,
                source
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        """

        values = (
            result["amount"],
            result["prediction"],
            result["status"],
            result["fraud_score"],
            result["risk_score"],
            result["risk_level"],
            result["alert"],
            source
        )

        cursor.execute(query, values)

        connection.commit()

        return cursor.lastrowid

    except Exception:

        connection.rollback()
        raise

    finally:

        cursor.close()
        connection.close()


# 3. Retrieve transaction history
def get_transactions():

    connection = get_db_connection()
    cursor = connection.cursor(dictionary=True)

    try:

        cursor.execute("""
            SELECT *
            FROM transactions
            ORDER BY created_at DESC, id DESC
        """)

        return cursor.fetchall()

    finally:

        cursor.close()
        connection.close()


# 4. Dashboard statistics
def get_dashboard_stats():

    connection = get_db_connection()
    cursor = connection.cursor(dictionary=True)

    try:

        cursor.execute("""
            SELECT
                COUNT(*) AS total_transactions,

                COALESCE(SUM(prediction = 1), 0)
                    AS fraud_transactions,

                COALESCE(SUM(prediction = 0), 0)
                    AS legitimate_transactions,

                COALESCE(SUM(transaction_amount), 0)
                    AS total_amount,

                COALESCE(SUM(
                    CASE
                        WHEN prediction = 1
                        THEN transaction_amount
                        ELSE 0
                    END
                ), 0) AS fraud_amount,

                COALESCE(AVG(risk_score), 0)
                    AS average_risk_score

            FROM transactions
        """)

        return cursor.fetchone()

    finally:

        cursor.close()
        connection.close()


# 5. Retrieve suspicious transaction alerts
def get_alerts():

    connection = get_db_connection()
    cursor = connection.cursor(dictionary=True)

    try:

        cursor.execute("""
            SELECT *
            FROM transactions
            WHERE alert = TRUE
            ORDER BY created_at DESC, id DESC
        """)

        return cursor.fetchall()

    finally:

        cursor.close()
        connection.close()


# 6. Risk level distribution
def get_risk_distribution():

    connection = get_db_connection()
    cursor = connection.cursor(dictionary=True)

    try:

        cursor.execute("""
            SELECT
                risk_level,
                COUNT(*) AS total
            FROM transactions
            GROUP BY risk_level
        """)

        return cursor.fetchall()

    finally:

        cursor.close()
        connection.close()
