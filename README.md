# 🎓 Student Performance Mining AI

An AI-powered academic analytics dashboard that predicts students' academic risk using machine learning and explores student performance data through interactive visualizations.

<p align="center">
  <a href="https://student-performance-mining.streamlit.app/">
    <img src="https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Live Demo"/>
  </a>
  <img src="https://img.shields.io/badge/Python-3.11-blue?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/Machine%20Learning-scikit--learn-orange?style=for-the-badge" alt="Machine Learning"/>
</p>

## 🚀 Live Demo

**Try the application here:** https://student-performance-mining.streamlit.app/

## 📌 Project Overview

Student Performance Mining AI uses student-related academic and social attributes to estimate the risk of poor academic performance. It provides an interactive dashboard for exploring the dataset, comparing machine learning models, reviewing feature importance, and testing risk predictions.

This project is developed for educational and data mining purposes. Predictions are estimates and should not be used as the sole basis for decisions about students.

## ✨ Features

- 📊 **Dashboard Overview** — summary metrics and academic risk overview.
- 🎯 **Student Risk Prediction** — enter student attributes and estimate risk probability.
- 🤖 **Model Comparison** — compare Logistic Regression, Decision Tree, and Random Forest.
- 🔍 **Feature Importance** — explore features influencing the selected model.
- 🗂️ **Dataset Explorer** — search, filter, visualize, and download dataset records.
- 📈 **Interactive Visualizations** — charts and plots for data exploration.
- 📱 **Responsive UI** — dashboard designed for desktop and mobile screens.

## 🧠 Machine Learning

The project experiments with the following classification models:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

The target label is derived from the final math grade (`G3`): a grade below 10 is labeled as at-risk; otherwise, the student is labeled lower-risk. Grade columns `G1`, `G2`, and `G3` are excluded from input predictors to prevent grade leakage.

### Example evaluation results

| Model | Accuracy | At-Risk F1 Score | At-Risk Recall |
|---|---:|---:|---:|
| Logistic Regression | 66.39% | 0.38 | — |
| Decision Tree | 71.43% | 0.55 | 0.54 |
| Random Forest | 71.43% | 0.53 | 0.49 |

*Results are from a project evaluation run and may vary depending on the split and configuration. Add or update the metrics if your final evaluation differs.*

## 🛠️ Tech Stack

- **Language:** Python
- **Dashboard:** Streamlit
- **Data Processing:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn
- **Dataset:** UCI Student Performance dataset (Math subset)

## 📁 Project Structure

```text
Student_Performance_Mining/
├── app.py
├── requirements.txt
├── README.md
├── data/
│   └── student-mat.csv
└── notebooks/
    └── analysis.ipynb
```

*Your repository may contain additional scripts or model files; update this structure to match the actual files.*

## ⚙️ Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/Rajsurmeda/Student-Performance-Mining-AI.git
cd Student-Performance-Mining-AI
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Start the Streamlit app

```bash
streamlit run app.py
```

The app should open in your browser, usually at `http://localhost:8501`.

## 📚 Dataset

The project uses the UCI Student Performance dataset, specifically the Mathematics course dataset (`student-mat.csv`). It contains student attributes and academic records for analysis.

## 🎯 Project Goals

- Apply data mining techniques to student performance data.
- Train and evaluate classification models.
- Estimate academic risk from available student attributes.
- Present model and dataset insights through a user-friendly dashboard.

## ⚠️ Disclaimer

This application is an academic project. Its predictions are probabilistic estimates based on the dataset and model. They may be inaccurate, may reflect limitations in the data, and are not a substitute for educators' professional judgment or student support.

## 👨‍💻 Author

**Raj Surmeda**

- GitHub: [@Rajsurmeda](https://github.com/Rajsurmeda)
- Live Project: [Student Performance Mining AI](https://student-performance-mining.streamlit.app/)

---

⭐ If you find this project interesting, consider giving the repository a star.
