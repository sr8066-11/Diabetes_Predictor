import os
from flask import Flask, render_template, request, send_from_directory
import pandas as pd
import joblib
import psycopg2

app = Flask(__name__)
model = joblib.load("diabetes_logreg_pipeline.joblib")

COLUMNS = [
    "gender", "age", "hypertension", "heart_disease",
    "smoking_history", "bmi", "HbA1c_level", "blood_glucose_level"
]

def get_db_url():
    url = os.environ.get("DATABASE_URL")
    if not url and os.path.exists(".env"):
        with open(".env") as f:
            for line in f:
                if line.strip().startswith("DATABASE_URL="):
                    url = line.strip().split("=", 1)[1].strip().strip('"').strip("'")
    return url

DATABASE_URL = get_db_url()

def get_conn():
    return psycopg2.connect(DATABASE_URL)

def init_db():
    if not DATABASE_URL:
        return
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS predictions (
                    id SERIAL PRIMARY KEY,
                    patient_name VARCHAR(100),
                    gender VARCHAR(20),
                    age FLOAT,
                    hypertension INT,
                    heart_disease INT,
                    smoking_history VARCHAR(30),
                    bmi FLOAT,
                    hba1c_level FLOAT,
                    blood_glucose_level FLOAT,
                    prediction INT,
                    probability FLOAT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)

try:
    init_db()
except Exception as e:
    print("DB Init Warning:", e)

@app.route("/", methods=["GET", "POST"])
def index():
    result = prob = error = None
    if request.method == "POST":
        try:
            patient_name = request.form.get("patient_name", "").strip() or "Anonymous Patient"
            gender = request.form["gender"]
            age = float(request.form["age"])
            hypertension = int(request.form["hypertension"])
            heart_disease = int(request.form["heart_disease"])
            smoking_history = request.form["smoking_history"]
            bmi = float(request.form["bmi"])
            hba1c = float(request.form["hba1c"])
            glucose = float(request.form["glucose"])

            row = [[gender, age, hypertension, heart_disease, smoking_history, bmi, hba1c, glucose]]
            data = pd.DataFrame(row, columns=COLUMNS)
            pred = int(model.predict(data)[0])
            prob = round(float(model.predict_proba(data)[0][1]) * 100, 1)
            result = pred

            if DATABASE_URL:
                with get_conn() as conn:
                    with conn.cursor() as cur:
                        cur.execute("""
                            INSERT INTO predictions 
                            (patient_name, gender, age, hypertension, heart_disease, smoking_history, bmi, hba1c_level, blood_glucose_level, prediction, probability)
                            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        """, (patient_name, gender, age, hypertension, heart_disease, smoking_history, bmi, hba1c, glucose, pred, prob))
        except Exception as e:
            error = str(e)

    history = []
    if DATABASE_URL:
        try:
            with get_conn() as conn:
                with conn.cursor() as cur:
                    cur.execute("""
                        SELECT patient_name, gender, age, bmi, hba1c_level, blood_glucose_level, prediction, probability, created_at
                        FROM predictions ORDER BY id DESC LIMIT 10
                    """)
                    history = cur.fetchall()
        except Exception as e:
            if not error:
                error = f"Database fetch error: {e}"

    return render_template("index.html", result=result, prob=prob, error=error, history=history)

@app.route("/sw.js")
def sw():
    return send_from_directory("static", "sw.js")

if __name__ == "__main__":
    app.run(debug=True)
