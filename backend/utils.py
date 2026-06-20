"""
backend/utils.py
Helper functions for academic evaluations and prediction processing.
"""

import pandas as pd
import numpy as np

def get_academic_feedback(pred_data):
    """
    Generate professional academic feedback based on student's performance data and prediction.
    """
    feedback = []
    
    attendance = float(pred_data["inputs"]["attendance_percentage"])
    gpa = float(pred_data["inputs"]["cumulative_gpa"])
    backlogs = int(pred_data["inputs"]["backlogs_count"])
    probability = pred_data["pass_prob"]
    risk = pred_data["risk"]
    
    if risk == "High":
        feedback.append("Urgent Academic Intervention Required: Your current performance indicators suggest a high risk of failure.")
        if attendance < 75:
            feedback.append("Attendance Alert: Your attendance is below the institutional requirement. Prioritize class participation.")
        if backlogs > 0:
            feedback.append(f"Backlog Management: You have {backlogs} active backlogs. Focus on clearing these in the upcoming supplementary exams.")
    
    elif risk == "Medium":
        feedback.append("Performance Monitoring Advised: You are currently in a stable but vulnerable position.")
        if gpa < 7.0:
            feedback.append("GPA Enhancement: A target GPA of 7.5+ is recommended for better career opportunities.")
        if attendance < 85:
            feedback.append("Engagement Tip: Increasing class attendance to 90%+ can significantly boost your understanding and grades.")
            
    else: # Low Risk
        feedback.append("Excellent Academic Standing: Maintain your current study habits and engagement levels.")
        feedback.append("Career Pathing: Since your academic risk is low, consider taking up advanced certifications or research projects.")

    if probability > 90:
        feedback.append("Projected Outcome: Strong chance of graduating with honors.")
    elif probability < 40:
        feedback.append("Recommendation: Meeting with an academic counselor is highly recommended this week.")

    return feedback

def get_personalized_plan(form_data, risk_level):
    """
    Generate a professional structured improvement plan based on specific weak features.
    """
    plan = {
        "Attendance-Based Suggestions": [],
        "GPA-Based Suggestions": [],
        "Backlogs-Based Suggestions": [],
        "Internal Marks Suggestions": [],
        "Study Habit Suggestions": [],
        "Digital Engagement Suggestions": [],
        "Mock Test Predictions": [],
        "Reinforcement": []
    }

    # Extract values for logic
    attendance = float(form_data.get("attendance_percentage", 100))
    gpa = float(form_data.get("cumulative_gpa", 10))
    backlogs = int(form_data.get("backlogs_count", 0))
    internals = float(form_data.get("internal_marks", 50))
    study_hours = float(form_data.get("study_hours_per_week", 20))
    lms_activity = int(form_data.get("LMS_login_frequency", 50))
    mock_test = float(form_data.get("mock_test_average", 70))

    # 1. Attendance
    if attendance < 60:
        plan["Attendance-Based Suggestions"] = [
            "Improve attendance above 75% to meet institutional standards",
            "Avoid unnecessary leave and prioritize core lectures",
            "Attend mandatory revision sessions",
            "Active participation in classroom discussions"
        ]

    # 2. GPA
    if gpa < 6:
        plan["GPA-Based Suggestions"] = [
            "Focus intensively on core engineering/foundation subjects",
            "Allocate minimum 2 hours daily for dedicated revision",
            "Practice previous year question papers",
            "Seek personalized faculty guidance during office hours"
        ]

    # 3. Backlogs
    if backlogs >= 2:
        plan["Backlogs-Based Suggestions"] = [
            "Prioritize backlog subjects in your current study schedule",
            "Create a realistic weekly recovery plan",
            "Attend specialized remedial classes",
            "Schedule extra doubt-clearing sessions with tutors"
        ]

    # 4. Internal Marks
    if internals < 25:
        plan["Internal Marks Suggestions"] = [
            "Improve class test performance through micro-revision",
            "Ensure all assignments are submitted on time for full credit",
            "Revise weekly modules instead of last-minute intensive study"
        ]

    # 5. Study Hours
    if study_hours < 15:
        plan["Study Habit Suggestions"] = [
            "Increase dedicated study time to 20–25 hours per week",
            "Implement the Pomodoro technique for better focus",
            "Create a distraction-free study environment"
        ]

    # 6. LMS Activity
    if lms_activity < 20:
        plan["Digital Engagement Suggestions"] = [
            "Access the LMS portal daily for resource updates",
            "Review all uploaded lecture materials and videos",
            "Attempt practice quizzes available online"
        ]

    # 7. Mock Test Score
    if mock_test < 50:
        plan["Mock Test Predictions"] = [
            "Systematically analyze mistakes after each mock exam",
            "Improve time management during practice sessions",
            "Take consistency-based weekly practice exams"
        ]

    # 8. Reinforcement (For Low Risk Students)
    if risk_level == "Low":
        plan["Reinforcement"] = [
            "Maintain your current consistent study habits",
            "Continue active participation in institutional activities",
            "Aim for a GPA above 8.5 for excellence",
            "Consider taking up leadership roles in student chapters"
        ]

    # Filter out empty sections
    return {k: v for k, v in plan.items() if v}

def get_intervention_solutions(form_data, risk_level, pred_result):
    """
    Generate high-priority intervention strategies for students at high risk.
    """
    if risk_level != "High":
        return []

    interventions = [
        {
            "priority": "CRITICAL",
            "action": "Schedule an immediate meeting with the Academic Dean and Department Head.",
            "detail": "This is necessary to discuss a formal recovery path and avoid potential academic suspension."
        },
        {
            "priority": "HIGH",
            "action": "Enroll in the 'Intensive Academic Recovery Program' (IARP).",
            "detail": "Mandatory 10-hour weekly supervised study sessions focusing on core concepts."
        },
        {
            "priority": "HIGH",
            "action": "Assign a Senior Student Mentor for daily peer-to-peer learning.",
            "detail": "Research shows peer-led learning improves conceptual clarity in technical subjects."
        },
        {
            "priority": "MEDIUM",
            "action": "Psychometric and Stress Management Counseling.",
            "detail": "Assessment to identify if external factors are hindering academic focus."
        },
        {
            "priority": "URGENT",
            "action": "Parent-Faculty Consultation.",
            "detail": "Formal alignment between guardians and the institution to support the student's study environment."
        }
    ]
    
    return interventions

def format_prediction_input(form_data, feature_names, le_extra, BACKLOG_MAP=None):
    """
    Convert form dictionary to the format expected by the model.
    """
    # Mapping for categorical features if not handled by form values
    EXTRA_MAP = {"Low": 0, "Medium": 1, "High": 2} # Default if le_extra fails or for direct mapping
    
    # Try using the label encoder
    try:
        extra_level = le_extra.transform([form_data["extracurricular_involvement_level"]])[0]
    except:
        extra_level = EXTRA_MAP.get(form_data["extracurricular_involvement_level"], 1)

    raw = {
        "attendance_percentage": float(form_data["attendance_percentage"]),
        "internal_marks": float(form_data["internal_marks"]),
        "assignment_average": float(form_data["assignment_average"]),
        "quiz_average": float(form_data["quiz_average"]),
        "lab_performance_score": float(form_data["lab_performance_score"]),
        "project_score": float(form_data["project_score"]),
        "previous_semester_gpa": float(form_data["previous_semester_gpa"]),
        "cumulative_gpa": float(form_data["cumulative_gpa"]),
        "backlogs_count": int(form_data["backlogs_count"]),
        "study_hours_per_week": float(form_data["study_hours_per_week"]),
        "LMS_login_frequency": int(form_data["LMS_login_frequency"]),
        "class_participation_score": float(form_data["class_participation_score"]),
        "mock_test_average": float(form_data["mock_test_average"]),
        "practical_attendance_percentage": float(form_data["practical_attendance_percentage"]),
        "extracurricular_involvement_level": extra_level
    }
    
    return pd.DataFrame([raw], columns=feature_names)
