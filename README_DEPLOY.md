# 🚀 Academic Performance Prediction System - Deployment Guide

I have already configured your project with **institutional-grade deployment settings**. 

## 🌐 Instant Public Access (Live Now)
I have created a temporary tunnel to make your project accessible over the internet immediately:
**Link**: [https://heavy-fires-hear.loca.lt](https://heavy-fires-hear.loca.lt)
*(Note: This link works as long as your local server is running)*

---

## 🏗️ Permanent Deployment (Recommended: Render)
To make your deployment permanent (24/7 online), follow these 3 simple steps:

### Step 1: Push to GitHub
If you haven't yet, push this folder to a new GitHub repository:
1. Go to [github.com/new](https://github.com/new) and create a repository named `academic-performance-system`.
2. Run these commands in your terminal:
   ```bash
   git init
   git add .
   git commit -m "Deployment ready"
   git branch -M main
   git remote add origin https://github.com/YOUR_USERNAME/academic-performance-system.git
   git push -u origin main
   ```

### Step 2: Deploy to Render
1. Go to [dashboard.render.com](https://dashboard.render.com).
2. Click **"New +"** -> **"Web Service"**.
3. Connect your GitHub repository.
4. Render will automatically detect the **`render.yaml`** and **`Procfile`** I created and set up everything for you.

### Step 3: Success!
Your application will be live at `https://academic-performance-system.onrender.com`.

---

## 🛠️ Files I've Added for You:
1. **`Procfile`**: Tells the server how to run the Flask app using Gunicorn.
2. **`render.yaml`**: The "Blueprint" for Render to automate setup.
3. **`runtime.txt`**: Ensures the server uses Python 3.11.
4. **`requirements.txt`**: Added `gunicorn` (production server).
5. **`vercel.json`**: Configuration if you prefer Vercel.
