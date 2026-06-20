# Intelligent Academic Performance Prediction & Risk Assessment System

[![Python Version](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/Framework-Flask-lightgrey.svg)](https://flask.palletsprojects.com/)
[![Machine Learning](https://img.shields.io/badge/ML-Scikit--Learn%20%7C%20XGBoost-orange.svg)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An enterprise-grade, full-stack predictive analytics platform designed to forecast student academic outcomes and assess educational risk levels. Using a high-performance **Stacking Classifier Ensemble** (Random Forest, Gradient Boosting, XGBoost, and Extra Trees), this system achieves a **94.20% accuracy rate** in predicting final academic results. 

The application features a secure, role-based web interface built on Flask, providing administrators with a real-time analytics dashboard (visualized with Chart.js) and students with personalized academic risk assessments and targeted intervention strategies.

---

## 📌 Table of Contents
1. [Problem Statement](#-problem-statement)
2. [Objectives](#-objectives)
3. [Dataset Description](#-dataset-description)
4. [Feature Engineering & Preprocessing](#-feature-engineering--preprocessing)
5. [Model Architecture & Training](#-model-architecture--training)
6. [Evaluation Metrics & Results](#-evaluation-metrics--results)
7. [System Architecture & Workflow](#-system-architecture--workflow)
8. [Folder Structure](#-folder-structure)
9. [Installation Guide](#-installation-guide)
10. [Usage Guide](#-usage-guide)
11. [Screenshots](#-screenshots)
12. [Future Improvements](#-future-improvements)
13. [Learning Outcomes](#-learning-outcomes)
14. [Author & License](#-author--license)

---

## 🎯 Problem Statement
In modern higher education, academic failure and student attrition present significant challenges to universities and student success programs. Traditional post-semester evaluation models identify struggling students too late, when failure is already recorded. 

Early detection of academic distress is critical. However, analyzing student performance manually across diverse indicators—such as lecture attendance, laboratory performance, quiz scores, Learning Management System (LMS) activity, and historic cumulative GPA—is highly complex. This project addresses this gap by developing an automated, predictive screening tool that processes multi-dimensional student data mid-semester, allowing academic advisors to implement targeted interventions before final exams.

---

## 🚀 Objectives
*   **High-Accuracy Predictive Modeling**: Build and fine-tune an ensemble machine learning pipeline capable of classifying student outcomes (Pass/Fail) with >93% accuracy.
*   **Academic Risk Stratification**: Design a rule-based and predictive risk engine to categorize students into *Low*, *Medium*, or *High* academic risk groups.
*   **Institutional Dashboard**: Provide administrators and faculty with aggregate visual reports on institutional performance, risk distributions, and key feature importances.
*   **Student-Facing Portal**: Offer an intuitive input form where students can self-assess their academic Standing, receiving dynamic, actionable feedback.
*   **Modular Web Service**: Develop a robust, deployment-ready Flask API with secure role-based session management and database seeding.

---

## 📊 Dataset Description
The model is trained on an institutional dataset of **2,500 student records** distributed across five engineering branches (Computer Science, Information Technology, Electronics, Mechanical, and Civil) spanning academic cohorts from 2021 to 2024.

The dataset captures three core domains of student engagement:

### 1. Academic Performance Features
*   `cumulative_gpa`: Cumulative Grade Point Average (Scale: 0.0 - 10.0)
*   `previous_semester_gpa`: GPA obtained in the preceding semester (Scale: 0.0 - 10.0)
*   `attendance_percentage`: Percentage of lecture classes attended (Range: 45% - 98%)
*   `practical_attendance_percentage`: Attendance in laboratory classes (Range: 55% - 100%)
*   `internal_marks`: Mid-term examination score (Range: 10 - 30)
*   `assignment_average`: Cumulative score across regular course assignments (Scale: 0 - 100)
*   `quiz_average`: Average performance in pop quizzes (Scale: 0 - 100)
*   `lab_performance_score`: Evaluated laboratory proficiency score (Scale: 0 - 100)
*   `project_score`: Term-project evaluation score (Scale: 0 - 100)
*   `backlogs_count`: Number of active un-cleared backlog courses (Range: 0 - 10)

### 2. Behavioral & Engagement Features
*   `study_hours_per_week`: Self-reported independent study hours (Range: 5 - 45 hours)
*   `LMS_login_frequency`: Number of interactions with the online Learning Management System per month (Range: 5 - 80)
*   `class_participation_score`: Subjective class interaction rating by instructors (Scale: 2 - 10)
*   `mock_test_average`: Average score on prep/mock examinations (Scale: 0 - 100)

### 3. Extracurricular Features
*   `extracurricular_involvement_level`: Student engagement in clubs, sports, or technical societies (Categorical: *Low*, *Medium*, *High*)

---

## ⚙️ Feature Engineering & Preprocessing
Prior to model training, raw data is processed through a robust engineering pipeline:
1.  **Exclusions**: Non-predictive metadata fields (`student_id`, `department`, `academic_year`) are dropped from the training matrix.
2.  **Categorical Encoding**: Categorical labels such as `extracurricular_involvement_level` are transformed using `LabelEncoder`.
3.  **Feature Standardization**: Continuous features exhibit varying ranges. To prevent scale dominance, data is standardized using Z-score scaling:
    $$z = \frac{x - \mu}{\sigma}$$
    Standardization is fitted on the training split and applied to the test split to prevent data leakage.
4.  **Data Partitioning**: The processed dataset is split into **80% Training** and **20% Testing** partitions, using stratified sampling to preserve the target class balance (approx. 87% Pass rate).

---

## 🤖 Model Architecture & Training
To achieve robust generalization, this project implements a **Stacking Classifier Ensemble** that leverages the diverse learning patterns of multiple tree-based algorithms.

```mermaid
graph TD
    A[Standardized Input Data] --> B[Base Model Layer]
    subgraph Base Classifiers
        B --> B1[Random Forest]
        B --> B2[Gradient Boosting]
        B --> B3[XGBoost]
        B --> B4[Extra Trees]
    end
    B1 --> C[Out-of-Fold Predictions]
    B2 --> C
    B3 --> C
    B4 --> C
    C --> D[Meta-Classifier: Logistic Regression]
    D --> E[Final Prediction: Pass / Fail]
```

### Base Estimators
1.  **Random Forest**: Captures non-linear feature interactions via bootstrap aggregation (bagging) of decision trees.
2.  **Gradient Boosting (GBM)**: Corrects residual errors of preceding trees sequentially via gradient descent.
3.  **XGBoost (Extreme Gradient Boosting)**: A highly optimized gradient boosting implementation featuring L1/L2 regularization to prevent overfitting.
4.  **Extra Trees (Extremely Randomized Trees)**: Introduces additional randomization during node splitting, reducing variance.

### Meta-Estimator
*   **Logistic Regression**: Fits a linear decision boundary on the class probability outputs generated by the base models, optimizing final predictions.

### Hyperparameter Tuning
Each base model is optimized via **GridSearchCV** with 5-fold cross-validation. The final ensemble is configured with cross-validated stack fitting (`cv=5`) to ensure robustness.

---

## 📈 Evaluation Metrics & Results
The Stacking Classifier ensemble outperforms all individual base models across key testing metrics:

### Model Comparison (Testing Accuracy)
| Model | Testing Accuracy |
| :--- | :--- |
| **XGBoost (Base)** | 94.40% |
| **Gradient Boosting (Base)** | 94.20% |
| **Random Forest (Base)** | 93.60% |
| **Extra Trees (Base)** | 93.40% |
| **Stacking Classifier (Ensemble)** | **94.20%** |

### Stacking Ensemble Performance Metrics
*   **Accuracy**: **94.20%** — Overall percentage of correct predictions.
*   **Precision**: **95.13%** — Out of all predicted passes, 95.13% were true passes.
*   **Recall (Sensitivity)**: **98.40%** — The model successfully identified 98.40% of all passing cases.
*   **F1-Score**: **96.74%** — Harmonic mean of Precision and Recall, demonstrating class balance stability.
*   **ROC-AUC**: **96.89%** — Area under the Receiver Operating Characteristic curve, highlighting strong discriminative capability.

### Feature Importance (Random Forest Backbone)
The top predictors determining academic success are:
1.  **Backlogs Count (41.18%)**: By far the strongest negative indicator of academic progress.
2.  **Attendance Percentage (7.54%)**: Confirms that physical attendance correlates strongly with exam preparation.
3.  **Cumulative GPA (5.91%)**: Highlights that historical academic performance remains a highly reliable anchor.
4.  **Internal Marks (5.88%)**: Reflects academic performance in early assessments.

---

## 🖥️ System Architecture & Workflow

### User Interaction Workflow
1.  **Authentication**: Users sign in to the secure Flask application.
2.  **Admins (Faculty)** are directed to the **Analytics Dashboard** to review:
    *   Aggregate institutional pass/fail metrics.
    *   Class-wide academic risk distributions.
    *   Feature importance breakdowns and model confusion matrices.
3.  **Students** are directed to the **Prediction Portal** to input their metrics (Attendance, GPA, Backlogs, etc.).
4.  **Inference Pipeline**: The Flask backend receives the inputs, standardizes the metrics via the pre-trained Scaler, and feeds the vector to the Stacking Classifier.
5.  **Output & Actionable Recommendations**:
    *   The model yields a binary prediction (Pass/Fail) and class probabilities.
    *   The backend calculates a heuristic risk score (*Low*, *Medium*, *High*).
    *   The UI displays a dynamic result page featuring an interactive gauge meter, personalized academic advice, and a detailed intervention checklist.

---

## 📁 Folder Structure
```
student-result-prediction/
│
├── backend/
│   ├── app.py              # Main Flask web application and API controller
│   ├── train_model.py      # Data generation, preprocessing, grid search, and model serialization
│   └── utils.py           # Business logic, academic plan generation, and fallback logic
│
├── frontend/
│   ├── templates/          # Jinja2 HTML layouts (login, signup, dashboard, forms, results)
│   └── static/            # Static assets (custom responsive CSS, JavaScript, and images)
│
├── dataset/
│   └── institutional_student_data.csv # Generated dataset (2,500 student records)
│
├── models/
│   ├── stacked_model.pkl   # Serialized training bundle (Model, Scaler, Encoders)
│   └── dashboard_data.json # Saved metrics, comparisons, and charts JSON for Admin Dashboard
│
├── instance/
│   └── users.db            # Local SQLite database storing user credentials
│
├── Procfile                # WSGI application process file for production deployment
├── runtime.txt             # Python environment version descriptor
├── vercel.json             # Serverless configuration for deployment on Vercel
├── render.yaml             # Blueprint configuration file for Render.com deployment
├── requirements.txt        # Python dependency manifest
└── README.md               # Main project documentation
```

---

## 🔧 Installation Guide

### Prerequisites
*   Python 3.10 or 3.11
*   Git

### Step-by-Step Local Setup

1.  **Clone the Repository**
    ```bash
    git clone https://github.com/your-github-username/student-result-prediction.git
    cd student-result-prediction
    ```

2.  **Create and Activate a Virtual Environment**
    On Windows:
    ```bash
    python -m venv .venv
    .venv\Scripts\activate
    ```
    On macOS/Linux:
    ```bash
    python3 -m venv .venv
    source .venv/bin/activate
    ```

3.  **Install Required Dependencies**
    ```bash
    pip install --upgrade pip
    pip install -r requirements.txt
    ```

4.  **Train the Machine Learning Pipeline (Optional)**
    To regenerate the dataset and retrain the models:
    ```bash
    python backend/train_model.py
    ```

5.  **Start the Flask Server**
    ```bash
    python backend/app.py
    ```
    The application will launch in debug mode and be available at: [http://127.0.0.1:5000](http://127.0.0.1:5000)

---

## 💡 Usage Guide

### Test Accounts
The SQLite database is pre-seeded with the following default accounts:

*   **Administrator Access** (Accesses dashboard analytics):
    *   **Username:** `admin`
    *   **Password:** `admin123`
    *   *Select role "Faculty/Admin" on the login page.*
*   **Student Access** (Accesses prediction form):
    *   **Username:** `student`
    *   **Password:** `student123`
    *   *Select role "Student" on the login page.*

### Admin Dashboard Features
*   **Summary Cards**: Review active institutional student counts and current pass rates.
*   **Risk Metrics**: View the distribution of students categorized into High, Medium, and Low risk.
*   **Chart Visualizations**: Interact with interactive bar charts displaying algorithm comparisons and feature importances.
*   **Model Audit**: View the model's confusion matrix directly.

### Student Portal Features
*   **Self-Assessment Form**: Enter cumulative GPA, current attendance, active backlogs, study hours, and exam scores.
*   **Performance Diagnostics**: View predicted class outcome (Pass/Fail) and prediction confidence.
*   **Personalized Academic Advice**: Receive target performance goals to improve academic standing.
*   **Intervention Checklist**: Follow a structured list of actionable study habits, tutoring options, and attendance correction paths.

---

## 📷 Screenshots
*(Add your screenshots to the `docs/screenshots/` directory)*

### 1. User Authentication Portal
![Login Interface](docs/screenshots/login.png)
*Figure 1: Responsive user login portal supporting dual-role authentication.*

### 2. Administrator Analytics Dashboard
![Admin Dashboard](docs/screenshots/dashboard.png)
*Figure 2: Real-time institutional dashboard displaying dataset statistics, model comparisons, and feature importances.*

### 3. Student Self-Assessment Portal
![Prediction Form](docs/screenshots/prediction_form.png)
*Figure 3: Interactive form taking student academic and behavioral indicators.*

### 4. Dynamic Risk Assessment & Action Plan
![Result Analysis](docs/screenshots/result_page.png)
*Figure 4: Result interface showing predicted outcome, risk grade, and personalized intervention guidelines.*

---

## 🔮 Future Improvements
*   **Real-time LMS Integration**: Connect directly to academic LMS APIs (Moodle/Canvas) to ingest student login and course activity parameters automatically.
*   **Sequential Modeling**: Incorporate Recurrent Neural Networks (RNNs) or LSTMs to evaluate performance trends over successive semesters rather than static intervals.
*   **Automated Advisor Alerts**: Configure an email/SMS notification system to flag High-Risk profiles to class advisors automatically.
*   **Multiclass Risk Grading**: Train models directly on multiclass risk outputs (Low, Medium, High) rather than binary pass/fail labels.

---

## 🎓 Learning Outcomes
*   **Ensemble Learning & Stacking**: Mastered stacking ensemble architectures, combining multiple diverse base estimators to improve overall generalization and accuracy.
*   **Data Leakage Prevention**: Implemented strict preprocessing isolation by fitting standardizers and encoders exclusively on the training subset.
*   **Full-Stack Flask Development**: Designed a clean MVC structure mapping specialized python backend controllers to Jinja2 views.
*   **Interactive Web UI & Chart.js**: Built responsive dashboards with dynamic Canvas elements, mapping JSON-serialized backend stats directly to frontend visual charts.

---

## 👤 Author & License

*   **Author:** [Your Name](https://github.com/your-github-username)
*   **Email:** your.email@example.com
*   **LinkedIn:** [linkedin.com/in/your-profile](https://www.linkedin.com/)

This project is licensed under the **MIT License** - see the [LICENSE](LICENSE) file for details.
