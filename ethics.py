import pandas as pd
import joblib
from sklearn.model_selection import train_test_split

# 1. Load Data
df = pd.read_csv('data/WA_Fn-UseC_-Telco-Customer-Churn.csv')
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.drop('customerID', axis=1, inplace=True)
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

X = df.drop('Churn', axis=1)
y = df['Churn']
# 2. Use the exact same split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# 3. Load the exact tuned model saved by 02_models.py
final_rf_model = joblib.load('best_rf_model.joblib')

# 4. Generate Predictions for the test set
X_test_copy = X_test.copy()
X_test_copy['Actual'] = y_test
X_test_copy['Predicted'] = final_rf_model.predict(X_test)      
# 5. Audit Function (Demographic Parity and Equal Opportunity)
def audit_fairness(group_col):
    print(f"\n=== FAIRNESS AUDIT: {group_col.upper()} ===")
    groups = X_test_copy[group_col].unique()
    
    for group in groups:
        subset = X_test_copy[X_test_copy[group_col] == group]
        
        # Measure 1: Demographic Parity (Prediction Rate)
        selection_rate = subset['Predicted'].mean()
        
        # Measure 2: Equal Opportunity (True Positive Rate / Recall)
        actual_churners = subset[subset['Actual'] == 1]
        tpr = actual_churners['Predicted'].mean() if len(actual_churners) > 0 else 0.0
            
        print(f"Group {group}: Selection Rate = {selection_rate:.3f} | True Positive Rate (Recall) = {tpr:.3f}")

# Run the audits
audit_fairness('gender')
audit_fairness('SeniorCitizen')                                