import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create folder for outputs
if not os.path.exists('figures'):
    os.makedirs('figures')
    # 1. Load and clean data
df = pd.read_csv('data/WA_Fn-UseC_-Telco-Customer-Churn.csv')
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())
df.drop('customerID', axis=1, inplace=True)
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

# 2. Print Insights for the Report
print("=== EDA INSIGHTS ===")
print(f"1. Class Imbalance: Churn rate is {df['Churn'].mean()*100:.1f}%. This requires balanced class weights or SMOTE.")
print(f"2. Tenure: Mean tenure for churners is {df[df['Churn']==1]['tenure'].mean():.1f} months, vs {df[df['Churn']==0]['tenure'].mean():.1f} months for non-churners.")
print(f"3. Charges: Mean monthly charge for churners is ${df[df['Churn']==1]['MonthlyCharges'].mean():.2f}, vs ${df[df['Churn']==0]['MonthlyCharges'].mean():.2f} for non-churners.")
print(f"4. Contract: Month-to-month churn rate is {df[df['Contract']=='Month-to-month']['Churn'].mean()*100:.1f}%, vs {df[df['Contract']=='Two year']['Churn'].mean()*100:.1f}% for two-year contracts.\n")
# 3. Generate and save figures
plt.figure(figsize=(6, 4)); sns.countplot(x='Churn', data=df); plt.title('Class Distribution'); plt.savefig('figures/01_class_distribution.png', bbox_inches='tight'); plt.close()
plt.figure(figsize=(6, 4)); sns.boxplot(x='Churn', y='tenure', data=df); plt.title('Tenure by Churn'); plt.savefig('figures/02_tenure_churn.png', bbox_inches='tight'); plt.close()
plt.figure(figsize=(6, 4)); sns.boxplot(x='Churn', y='MonthlyCharges', data=df); plt.title('Charges by Churn'); plt.savefig('figures/03_charges_churn.png', bbox_inches='tight'); plt.close()
plt.figure(figsize=(6, 4)); sns.countplot(x='Contract', hue='Churn', data=df); plt.title('Churn by Contract'); plt.savefig('figures/04_contract_churn.png', bbox_inches='tight'); plt.close()
plt.figure(figsize=(6, 4)); sns.countplot(x='InternetService', hue='Churn', data=df); plt.title('Churn by Internet Service'); plt.savefig('figures/05_internet_churn.png', bbox_inches='tight'); plt.close()
plt.figure(figsize=(8, 4)); sns.countplot(x='PaymentMethod', hue='Churn', data=df); plt.xticks(rotation=15); plt.title('Churn by Payment Method'); plt.savefig('figures/06_payment_churn.png', bbox_inches='tight'); plt.close()
plt.figure(figsize=(6, 4)); sns.heatmap(df[['tenure', 'MonthlyCharges', 'TotalCharges', 'Churn']].corr(), annot=True, cmap='coolwarm', fmt=".2f"); plt.title('Correlation Heatmap'); plt.savefig('figures/07_correlation_heatmap.png', bbox_inches='tight'); plt.close()

print("EDA completed. Figures saved.")