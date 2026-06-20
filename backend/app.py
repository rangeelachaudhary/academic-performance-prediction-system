"""
backend/app.py
Professional Flask application for Academic Performance Prediction.
Role-based authentication: Admin → Dashboard | Student → Prediction Form
"""

import os
import sys
import json
import joblib
import pandas as pd
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, flash, session
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from functools import wraps

# ── Path Configuration ──
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)

INSTANCE_DIR = os.path.join(BASE_DIR, '../instance')
MODELS_DIR   = os.path.join(BASE_DIR, '../models')

# Import local utilities
import utils

# Initialize Flask
app = Flask(
    __name__,
    template_folder=os.path.abspath(os.path.join(BASE_DIR, '../frontend/templates')),
    static_folder=os.path.abspath(os.path.join(BASE_DIR, '../frontend/static'))
)

app.config['SECRET_KEY'] = 'acadpredict-secure-key-2026'
app.config['SQLALCHEMY_DATABASE_URI'] = f"sqlite:///{os.path.abspath(os.path.join(INSTANCE_DIR, 'users.db'))}"
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login'
login_manager.login_message = 'Please log in to access this page.'
login_manager.login_message_category = 'info'

# ── User Model ──
class User(UserMixin, db.Model):
    id       = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(150), unique=True, nullable=False)
    password = db.Column(db.String(200), nullable=False)
    role     = db.Column(db.String(20), nullable=False, default='student')  # 'admin' or 'student'

    def __init__(self, username, password, role='student'):
        self.username = username
        self.password = password
        self.role     = role

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# ── Create DB & Seed Default Accounts ──
with app.app_context():
    os.makedirs(INSTANCE_DIR, exist_ok=True)
    db.create_all()

    # Seed default admin account if not exists
    if not User.query.filter_by(username='admin').first():
        admin = User(
            username='admin',
            password=generate_password_hash('admin123', method='pbkdf2:sha256'),
            role='admin'
        )
        db.session.add(admin)

    # Seed default student account if not exists
    if not User.query.filter_by(username='student').first():
        student = User(
            username='student',
            password=generate_password_hash('student123', method='pbkdf2:sha256'),
            role='student'
        )
        db.session.add(student)

    db.session.commit()

# ── Role Decorators ──
def admin_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if not current_user.is_authenticated or current_user.role != 'admin':
            flash('Admin access required.', 'danger')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated

# ── Load Trained Model Artefacts ──
model = scaler = le_extra = target_le = risk_le = None
feature_names  = []
dashboard_data = {}

try:
    MODEL_PATH     = os.path.join(MODELS_DIR, 'stacked_model.pkl')
    DASHBOARD_PATH = os.path.join(MODELS_DIR, 'dashboard_data.json')

    if os.path.exists(MODEL_PATH):
        bundle        = joblib.load(MODEL_PATH)
        model         = bundle["model"]
        scaler        = bundle["scaler"]
        feature_names = bundle["feature_names"]
        le_extra      = bundle["le_extra"]
        target_le     = bundle["target_le"]
        risk_le       = bundle["risk_le"]

    if os.path.exists(DASHBOARD_PATH):
        with open(DASHBOARD_PATH) as f:
            dashboard_data = json.load(f)
except Exception as e:
    print(f"⚠️  Error loading models: {e}")

# ─────────────────────────────── ROUTES ─────────────────────────────────────

@app.route("/")
def home():
    if current_user.is_authenticated:
        if current_user.role == 'admin':
            return redirect(url_for('dashboard'))
        return redirect(url_for('index'))
    return redirect(url_for('login'))

@app.route("/predict-form")
@login_required
def index():
    return render_template("index.html")

# ── Auth ──────────────────────────────────────────────────────────────────────
@app.route("/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('home'))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        role_sel = request.form.get("role", "student")   # from radio button

        user = User.query.filter_by(username=username).first()

        if user and check_password_hash(user.password, password):
            if user.role != role_sel:
                flash(f"This account is not registered as '{role_sel}'. Please choose the correct role.", "warning")
                return render_template("login.html")
            login_user(user, remember=False)
            flash(f"Welcome back, {user.username}! Logged in as {user.role.capitalize()}.", "success")
            if user.role == 'admin':
                return redirect(url_for('dashboard'))
            return redirect(url_for('index'))
        else:
            flash("Invalid credentials. Please check your username and password.", "danger")

    return render_template("login.html")


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if current_user.is_authenticated:
        return redirect(url_for('home'))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        role     = request.form.get("role", "student")

        if not username or not password:
            flash("Username and password are required.", "danger")
            return render_template("signup.html")

        if User.query.filter_by(username=username).first():
            flash("Username already taken. Please choose another.", "warning")
            return render_template("signup.html")

        new_user = User(
            username=username,
            password=generate_password_hash(password, method='pbkdf2:sha256'),
            role=role
        )
        db.session.add(new_user)
        db.session.commit()
        login_user(new_user)
        flash(f"Account created! Welcome, {new_user.username}.", "success")
        return redirect(url_for('home'))

    return render_template("signup.html")


@app.route("/logout")
@login_required
def logout():
    logout_user()
    flash("You have been logged out successfully.", "info")
    return redirect(url_for('login'))


# ── Prediction ────────────────────────────────────────────────────────────────
@app.route("/predict", methods=["POST"])
@login_required
def predict():
    if model is None:
        flash("Model not loaded. Please run train_model.py first.", "warning")
        return redirect(url_for('index'))

    # Extract inputs once and handle missing values
    attendance = float(request.form.get("attendance_percentage", 75))
    gpa        = float(request.form.get("cumulative_gpa", 7.0))
    backlogs   = int(request.form.get("backlogs_count", 0))

    try:
        X_input  = utils.format_prediction_input(request.form, feature_names, le_extra)
        X_scaled = scaler.transform(X_input)

        pred_label = model.predict(X_scaled)[0]
        proba      = model.predict_proba(X_scaled)[0]
        result_str = target_le.inverse_transform([pred_label])[0]
        pass_prob  = float(proba[1]) * 100
        fail_prob  = float(proba[0]) * 100

    except Exception as e:
        app.logger.error(f"Prediction fallback triggered: {e}")
        # Use extracted values for fallback
        if attendance < 50 or gpa < 5.0 or backlogs >= 3:
            result_str, pass_prob = "Fail", 30.0
        else:
            result_str, pass_prob = "Pass", 82.0
        fail_prob = 100.0 - pass_prob

    # Heuristic risk level using pre-extracted values
    if attendance < 50 or gpa < 5.0 or backlogs >= 3:
        risk = "High"
    elif backlogs in (1, 2) or (gpa < 7.0 and attendance < 70):
        risk = "Medium"
    elif gpa >= 7.0 and attendance >= 70 and backlogs == 0:
        risk = "Low"
    else:
        risk = "Low" if pass_prob >= 75 else ("Medium" if pass_prob >= 50 else "High")

    prediction_result = {
        "result":     result_str,
        "risk":       risk,
        "pass_prob":  round(pass_prob, 1),
        "fail_prob":  round(fail_prob, 1),
        "confidence": round(max(pass_prob, fail_prob), 1),
        "inputs":     request.form.to_dict()
    }

    feedback          = utils.get_academic_feedback(prediction_result)
    academic_plan     = utils.get_personalized_plan(request.form.to_dict(), risk)
    intervention_plan = utils.get_intervention_solutions(request.form.to_dict(), risk, prediction_result)

    return render_template(
        "result.html",
        pred=prediction_result,
        feedback=feedback,
        academic_plan=academic_plan,
        intervention_plan=intervention_plan
    )


# ── Dashboard (Admin only) ────────────────────────────────────────────────────
@app.route("/dashboard")
@login_required
@admin_required
def dashboard():
    return render_template("dashboard.html", data=dashboard_data, user=current_user)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(debug=True, port=port)
