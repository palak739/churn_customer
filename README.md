📉 Customer Churn Prediction with GUI Alert System
This project uses machine learning to predict customer churn based on historical telecom data. It also identifies high-risk customers and visually alerts the user via a desktop GUI built with Tkinter.

🎯 Project Objective
Predict which telecom customers are likely to leave the company (churn).

Identify high-risk customers using a trained Random Forest model.

Display churn probability alerts in a user-friendly Graphical User Interface (GUI) using Tkinter.

📂 Project Files
File	Description
main.py	Core Python script for data preprocessing, training, evaluating the model, and showing GUI alerts
Telco-Customer-Churn.csv	Dataset from IBM Sample Data on telecom churn
churn_model.pkl	Saved Random Forest model after training
scaler.pkl	StandardScaler used to scale the features
README.md	Project overview and instructions (this file)

🛠️ Technologies Used
Python

Pandas & NumPy

Scikit-learn (Random Forest, Label Encoding, Scaling)

Matplotlib & Seaborn (Data visualization)

Tkinter (Python GUI library)

Joblib (Model persistence)

📈 Workflow Summary
Load and clean the telecom dataset

Convert categorical variables using LabelEncoder

Scale numerical values with StandardScaler

Train a RandomForestClassifier

Evaluate model using accuracy and confusion matrix

Predict churn probabilities for all customers

Display GUI alert for high-risk customers (probability > 0.5)


