import numpy as np
import pandas as pd
import tkinter as tk
from tkinter import ttk
from tkinter.messagebox import showinfo

# give you file path here
dataset = pd.read_csv(r'C:\\Users\\DELL\\Downloads\\customer_churn\\Telco-Customer-Churn.csv')

dataset.head()

print(dataset.isnull().sum())
print(dataset.describe())

import seaborn as sns
import matplotlib.pyplot as plt

print(dataset['Churn'].value_counts())
sns.countplot(x='Churn', data=dataset, palette='coolwarm')
plt.title('Churn Distribution')
plt.xlabel('Churn (0 = No, 1 = Yes)')
plt.ylabel('Count')
plt.show()

dataset['TotalCharges'] = pd.to_numeric(dataset['TotalCharges'], errors='coerce')
dataset['TotalCharges'].fillna(dataset['TotalCharges'].median(), inplace=True)

from sklearn.preprocessing import LabelEncoder

labelencoder = LabelEncoder()
categorical_cols = ['gender', 'Partner', 'Dependents', 'PhoneService', 'MultipleLines', 'InternetService', 
                    'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 
                    'StreamingMovies', 'Contract', 'PaperlessBilling', 'PaymentMethod', 'Churn']
for col in categorical_cols:
    dataset[col] = labelencoder.fit_transform(dataset[col])

    from sklearn.model_selection import train_test_split

X = dataset.drop(['customerID', 'Churn'], axis=1)
y = dataset['Churn']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

from joblib import dump

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

dump(scaler, 'scaler.pkl')

from sklearn.ensemble import RandomForestClassifier

clf = RandomForestClassifier()

clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)

from sklearn.metrics import accuracy_score
import joblib

accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy:.2f}")

joblib.dump(clf, 'churn_model.pkl')

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No Churn", "Churn"])
disp.plot(cmap="coolwarm")
plt.title('Confusion Matrix')
plt.show()

# === NEW FUNCTIONALITY TO IDENTIFY CHURN RISK AND DISPLAY IN GUI ===

# Load the trained model and scaler
loaded_model = joblib.load('churn_model.pkl')
loaded_scaler = joblib.load('scaler.pkl')

# Prepare data for prediction (use the same features as training)
feature_columns = X.columns.tolist()  # Get the feature columns used during training
X_full = dataset[feature_columns]       # Select these columns from the full dataset
X_full_scaled = loaded_scaler.transform(X_full)  # Scale the features

# Predict churn probabilities for the entire dataset
churn_probabilities = loaded_model.predict_proba(X_full_scaled)[:, 1]  # Probability of churning (class 1)

# Define threshold for high churn risk
threshold = 0.5

# Identify customers at high risk of churning
high_risk_indices = churn_probabilities > threshold
high_risk_customers = dataset[high_risk_indices].copy()
high_risk_customers['Churn_Probability'] = churn_probabilities[high_risk_indices]

# Display the number of high-risk customers
print(f"\nNumber of customers identified as high risk of churning (probability > {threshold}): {len(high_risk_customers)}")

# Function to display high-risk customers in a GUI window
def display_gui_alert(high_risk_customers):
    """
    Function to display high-risk customers in a GUI window.
    """
    # Create the main window
    root = tk.Tk()
    root.title("High Churn Risk Alert")
    root.geometry("800x400")

    # Create a frame for the Treeview
    frame = ttk.Frame(root)
    frame.pack(pady=20)

    # Create a Treeview widget
    tree = ttk.Treeview(frame, columns=("Customer ID", "Churn Probability"), show="headings")
    tree.heading("Customer ID", text="Customer ID")
    tree.heading("Churn Probability", text="Churn Probability")
    tree.column("Customer ID", width=200)
    tree.column("Churn Probability", width=200)

    # Insert data into the Treeview
    for index, row in high_risk_customers.iterrows():
        customer_id = row['customerID']
        churn_probability = row['Churn_Probability']
        tree.insert("", "end", values=(customer_id, f"{churn_probability:.2f}"))

    # Add a scrollbar
    scrollbar = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
    tree.configure(yscroll=scrollbar.set)
    scrollbar.pack(side="right", fill="y")
    tree.pack()

    # Run the application
    root.mainloop()

# Display GUI alert for high-risk customers
print("\nDisplaying GUI alert for high-risk customers:")
display_gui_alert(high_risk_customers)

