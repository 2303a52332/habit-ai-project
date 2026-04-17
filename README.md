# 🧠 AI-Powered Habit Tracker with Behavioral Prediction

> A college-level Machine Learning project that predicts daily habit success using behavioral data and provides personalized recommendations.

---

## 📌 Project Overview

This project combines **habit tracking** with **machine learning** to predict whether a user will successfully complete a habit on any given day. It uses a **Random Forest Classifier** trained on synthetic behavioral data, wrapped in a clean **Streamlit** web interface backed by **SQLite**.

The system analyzes factors like sleep hours, mood, stress level, screen time, and previous streak to give a real-time success probability and actionable recommendations.

---

## ✨ Features

- ✅ Log daily habits with rich behavioral context
- 🤖 Predict success probability using a trained Random Forest model
- 💡 Get personalized recommendations based on your inputs
- 📊 View analytics: success rates, weekly trends, streak distribution, sleep averages
- 🗄️ All records stored in SQLite and viewable/downloadable in-app
- 🏃 Fully offline – no internet or API key required

---

## 🛠️ Tech Stack

| Layer        | Technology                          |
|--------------|-------------------------------------|
| Frontend     | Streamlit                           |
| ML Model     | scikit-learn (Random Forest)        |
| Data         | pandas, numpy (synthetic data)      |
| Visualization| matplotlib                          |
| Storage      | SQLite (sqlite3)                    |
| Model I/O    | joblib                              |
| Language     | Python 3.10+                        |

---

## 📁 Folder Structure

```
habit_ai_project/
│
├── app.py              # Main Streamlit application
├── train_model.py      # Model training script
├── generate_data.py    # Synthetic dataset generator
├── database.py         # SQLite operations
├── utils.py            # Prediction, recommendations, charts
│
├── requirements.txt    # Python dependencies
├── README.md           # This file
│
├── habit_data.csv      # Generated dataset (created by generate_data.py)
├── habit_tracker.db    # SQLite database (auto-created by app.py)
└── model.pkl           # Trained model (created by train_model.py)
```

---

## ⚙️ Installation

### 1. Clone or download the project

```bash
cd habit_ai_project
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## 🚀 How to Run in VS Code

### Step 1 – Generate the dataset

```bash
python generate_data.py
```

This creates `habit_data.csv` with 2000 synthetic habit records.

### Step 2 – Train the model

```bash
python train_model.py
```

This trains the Random Forest model and saves it as `model.pkl`.  
It also prints accuracy, confusion matrix, and classification report to the terminal.

### Step 3 – Launch the Streamlit app

```bash
streamlit run app.py
```

The app will open automatically at `http://localhost:8501`.

---

## 📖 How to Use the App

| Page                  | What to do                                                    |
|-----------------------|---------------------------------------------------------------|
| 🏠 Home               | Overview of the project                                       |
| 📝 Log Habit & Predict| Fill in habit + behavioral form → get prediction + tips       |
| 📊 Dashboard          | View charts and analytics of all logged entries               |
| 🗄️ Database Records   | Browse, filter, and download your stored records              |

---

## 📊 Sample Output

After training you should see something like:

```
Accuracy : 0.8150 (81.50%)

Confusion Matrix:
[[148  32]
 [ 42 178]]

Classification Report:
               precision    recall  f1-score
Failure (0)       0.78      0.82      0.80
Success (1)       0.85      0.81      0.83
```

The Streamlit app shows:
- A green **"Likely to Succeed"** badge or red **"At Risk"** badge
- A confidence percentage bar
- 3–8 personalized recommendation cards

---

## 🔮 ML Model Details

- **Algorithm**: Random Forest Classifier
- **Features**: 12 (habit name, mood as categoricals; 10 numeric behavioral features)
- **Target**: `success_today` (1 = success, 0 = failure)
- **Preprocessing**: OrdinalEncoder for categoricals via ColumnTransformer Pipeline
- **Split**: 80% train / 20% test, stratified

---

## 🧩 Common Errors and Fixes

| Error | Fix |
|-------|-----|
| `model.pkl not found` | Run `python train_model.py` first |
| `habit_data.csv not found` | Run `python generate_data.py` first |
| `ModuleNotFoundError: streamlit` | Run `pip install -r requirements.txt` |
| Port 8501 already in use | Run `streamlit run app.py --server.port 8502` |
| Database locked error | Close any other app instance accessing the DB |

---

## 👨‍💻 Author

Built as a BTech AI/ML college project demonstrating end-to-end ML application development.
