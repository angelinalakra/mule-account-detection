"""
app.py — FraudGuard 360
Full-featured Flask API with:
  - Multi-model prediction
  - Real-time transaction stream (SSE)
  - SHAP / feature importance explanations
  - Anomaly detection
  - SQLite-backed analytics
"""

import os
import sys
import json
import time
import numpy as np
import joblib
from datetime import datetime
from flask import Flask, request, jsonify, render_template, Response, g
from flask_cors import CORS

from backend.models.predict import PredictionEngine
from backend.models.explainer import FraudExplainer
from backend.models.anomaly_detector import AnomalyDetector
from backend.data_engineering.stream_simulator import TransactionSimulator
from backend.data_engineering.feature_engine import scale_single_transaction
from backend.utils.db import Database

# ---------------------------------------------------------------------------
# Initialise
# ---------------------------------------------------------------------------
app = Flask(__name__)
CORS(app)

db = Database("predictions.db")
engine = PredictionEngine()
simulator = TransactionSimulator()

# Set up explainer with the best available model
_best = engine.comparison.get("_best_model", "random_forest")
_model_for_explain = engine.models.get(_best, next(iter(engine.models.values()), None))
explainer = FraudExplainer(_model_for_explain, engine.feature_names) if _model_for_explain else None

# Anomaly detector (loaded if previously trained)
anomaly_detector = AnomalyDetector()

print(f"[APP] Models: {engine.get_available_models()}")
print(f"[APP] Best model for explanations: {_best}")

# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------

@app.route("/")
def dashboard():
    return render_template("dashboard.html")


@app.route("/analytics")
def analytics():
    return render_template("analytics.html")


@app.route("/mobile")
def mobile():
    return render_template("mobile.html")

# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

@app.route("/health")
def health():
    return jsonify({
        "status": "healthy",
        "models_loaded": engine.get_available_models(),
        "features_expected": len(engine.feature_names),
        "comparison": engine.get_comparison(),
    })

# ---------------------------------------------------------------------------
# Predict
# ---------------------------------------------------------------------------

@app.route("/predict", methods=["POST"])
def predict():
    """Predict with a single model (default: best)."""
    try:
        data = request.get_json(force=True)
        model_name = data.pop("_model", _best)

        # Validate features
        for name in engine.feature_names:
            if name not in data:
                return jsonify({"error": f"Missing feature: {name}"}), 400

        pred, proba, used_model = engine.predict(data, model_name)

        # Store in DB
        txn_id = data.get("_txn_id", f"MAN-{int(time.time()*1000)}")
        db.store_prediction(data, pred, proba, used_model, txn_id)

        counts = db.get_counts()

        return jsonify({
            "prediction": pred,
            "label": "Fraud" if pred == 1 else "Legitimate",
            "fraud_probability": round(proba, 6),
            "model_used": used_model,
            "counts": counts,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/predict/all", methods=["POST"])
def predict_all():
    """Run prediction with every loaded model."""
    try:
        data = request.get_json(force=True)
        for name in engine.feature_names:
            if name not in data:
                return jsonify({"error": f"Missing feature: {name}"}), 400

        results = engine.predict_all_models(data)
        return jsonify(results)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ---------------------------------------------------------------------------
# Explain
# ---------------------------------------------------------------------------

@app.route("/explain", methods=["POST"])
def explain():
    """Explain why a transaction was flagged."""
    try:
        if explainer is None:
            return jsonify({"error": "No explainer available"}), 500
        data = request.get_json(force=True)
        vec = scale_single_transaction(data, engine.feature_names)
        explanation = explainer.explain(vec)
        return jsonify(explanation)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/feature-importance")
def feature_importance():
    """Global feature importance ranking."""
    if explainer is None:
        return jsonify({})
    return jsonify(explainer.get_global_importance())

# ---------------------------------------------------------------------------
# Models info
# ---------------------------------------------------------------------------

@app.route("/models")
def list_models():
    """List available models and their metrics."""
    return jsonify({
        "available": engine.get_available_models(),
        "comparison": engine.get_comparison(),
        "best": _best,
    })

# ---------------------------------------------------------------------------
# Counts & history
# ---------------------------------------------------------------------------

@app.route("/counts")
def counts():
    return jsonify(db.get_counts())


@app.route("/stats")
def stats():
    return jsonify(db.get_stats())


@app.route("/history")
def history():
    n = request.args.get("n", 30, type=int)
    return jsonify(db.get_recent(n))


@app.route("/hourly")
def hourly():
    return jsonify(db.get_hourly_counts())

# ---------------------------------------------------------------------------
# Real-time stream (Server-Sent Events)
# ---------------------------------------------------------------------------

@app.route("/stream")
def stream():
    """SSE endpoint — pushes a new simulated transaction every 2 s."""
    def generate():
        while True:
            txn = simulator.generate_transaction(fraud_probability=0.08)
            # Run prediction on the simulated transaction
            features = {k: v for k, v in txn.items() if not k.startswith("_")}
            try:
                pred, proba, model_used = engine.predict(features, _best)
                txn["prediction"] = pred
                txn["label"] = "Fraud" if pred == 1 else "Legitimate"
                txn["probability"] = round(proba, 6)
                txn["model"] = model_used
                # Store stream predictions
                db.store_prediction(
                    features, pred, proba, model_used,
                    txn.get("_txn_id"), is_stream=True
                )
            except Exception as e:
                txn["error"] = str(e)

            yield f"data: {json.dumps(txn)}\n\n"
            time.sleep(2)

    return Response(generate(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

# ---------------------------------------------------------------------------
# Anomaly detection
# ---------------------------------------------------------------------------

@app.route("/anomaly/detect", methods=["POST"])
def anomaly_detect():
    """Check if a single transaction is anomalous."""
    try:
        data = request.get_json(force=True)
        vec = scale_single_transaction(data, engine.feature_names)
        result = anomaly_detector.detect_single(vec)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ---------------------------------------------------------------------------
# Start
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    db.init_db()
    app.run(host="0.0.0.0", port=5000, debug=True, threaded=True)
