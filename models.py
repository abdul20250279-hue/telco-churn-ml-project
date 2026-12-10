import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix, roc_curve
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

if not os.path.exists('figures'):
    os.makedirs('figures')

# 1. Load Data
df = pd.read_csv('data/WA_Fn-UseC_-Telco-Customer-Churn.csv')
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.drop('customerID', axis=1, inplace=True)
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

X = df.drop('Churn', axis=1)
y = df['Churn']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# 2. Preprocessing
numeric_features = ['tenure', 'MonthlyCharges', 'TotalCharges']
categorical_features = [c for c in X.columns if c not in numeric_features]

numeric_transformer = Pipeline(steps=[('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())])
preprocessor = ColumnTransformer(transformers=[
    ('num', numeric_transformer, numeric_features), 
    ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
])
# 3. Pipelines
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
knn_pipe = ImbPipeline([('prep', preprocessor), ('smote', SMOTE(random_state=42)), ('clf', KNeighborsClassifier())])
lr_pipe = Pipeline([('prep', preprocessor), ('clf', LogisticRegression(class_weight='balanced', max_iter=1000))])
rf_pipe = Pipeline([('prep', preprocessor), ('clf', RandomForestClassifier(class_weight='balanced', random_state=42))])

knn_grid = {'clf__n_neighbors': [3, 7, 11], 'clf__weights': ['uniform', 'distance']}
lr_grid = {'clf__C': [0.1, 1.0, 10.0]}
rf_grid = {'clf__n_estimators': [100, 200], 'clf__max_depth': [10, 20]}

def evaluate_model(model, name, is_baseline=False):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    report = classification_report(y_test, y_pred, output_dict=True)
    setting = "Baseline" if is_baseline else "Tuned"
    return {'Model': f"{name} ({setting})", 'Accuracy': report['accuracy'], 'Precision': report['1']['precision'],
            'Recall': report['1']['recall'], 'F1-Score': report['1']['f1-score'], 'ROC-AUC': roc_auc_score(y_test, y_prob)}

# 4. Train & Tune
results = []
tuned_models = {}
cms = []
models_to_tune = [("KNN", knn_pipe, knn_grid), ("Logistic Regression", lr_pipe, lr_grid), ("Random Forest", rf_pipe, rf_grid)]

for name, pipe, grid in models_to_tune:
    pipe.fit(X_train, y_train)
    results.append(evaluate_model(pipe, name, is_baseline=True))
    
    gs = GridSearchCV(pipe, grid, cv=cv, scoring='roc_auc', n_jobs=-1)
    gs.fit(X_train, y_train)
    best_model = gs.best_estimator_
    tuned_models[name] = best_model
    
    print(f"\nBest Hyperparameters for {name}: {gs.best_params_}")
    results.append(evaluate_model(best_model, name, is_baseline=False))
    cms.append((name, confusion_matrix(y_test, best_model.predict(X_test))))

# Save the RF model
joblib.dump(tuned_models["Random Forest"], 'best_rf_model.joblib')

# 5. Save Results
results_df = pd.DataFrame(results).set_index('Model')
print("\n=== FINAL COMPARISON ===")
print(results_df.round(3))
results_df.to_csv('figures/model_comparison.csv')
# 3. Pipelines
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
knn_pipe = ImbPipeline([('prep', preprocessor), ('smote', SMOTE(random_state=42)), ('clf', KNeighborsClassifier())])
lr_pipe = Pipeline([('prep', preprocessor), ('clf', LogisticRegression(class_weight='balanced', max_iter=1000))])
rf_pipe = Pipeline([('prep', preprocessor), ('clf', RandomForestClassifier(class_weight='balanced', random_state=42))])

knn_grid = {'clf__n_neighbors': [3, 7, 11], 'clf__weights': ['uniform', 'distance']}
lr_grid = {'clf__C': [0.1, 1.0, 10.0]}
rf_grid = {'clf__n_estimators': [100, 200], 'clf__max_depth': [10, 20]}

def evaluate_model(model, name, is_baseline=False):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    report = classification_report(y_test, y_pred, output_dict=True)
    setting = "Baseline" if is_baseline else "Tuned"
    return {'Model': f"{name} ({setting})", 'Accuracy': report['accuracy'], 'Precision': report['1']['precision'],
            'Recall': report['1']['recall'], 'F1-Score': report['1']['f1-score'], 'ROC-AUC': roc_auc_score(y_test, y_prob)}

# 4. Train & Tune
results = []
tuned_models = {}
cms = []
models_to_tune = [("KNN", knn_pipe, knn_grid), ("Logistic Regression", lr_pipe, lr_grid), ("Random Forest", rf_pipe, rf_grid)]

for name, pipe, grid in models_to_tune:
    pipe.fit(X_train, y_train)
    results.append(evaluate_model(pipe, name, is_baseline=True))
    
    gs = GridSearchCV(pipe, grid, cv=cv, scoring='roc_auc', n_jobs=-1)
    gs.fit(X_train, y_train)
    best_model = gs.best_estimator_
    tuned_models[name] = best_model
    
    print(f"\nBest Hyperparameters for {name}: {gs.best_params_}")
    results.append(evaluate_model(best_model, name, is_baseline=False))
    cms.append((name, confusion_matrix(y_test, best_model.predict(X_test))))

# Save the RF model
joblib.dump(tuned_models["Random Forest"], 'best_rf_model.joblib')

# 5. Save Results
results_df = pd.DataFrame(results).set_index('Model')
print("\n=== FINAL COMPARISON ===")
print(results_df.round(3))
results_df.to_csv('figures/model_comparison.csv')
# 6. Plot ALL Confusion Matrices as Figures
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, (name, cm) in zip(axes, cms):
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
    ax.set_title(f'Confusion Matrix: {name} (Tuned)')
    ax.set_ylabel('Actual')
    ax.set_xlabel('Predicted')
plt.tight_layout()
plt.savefig('figures/08_confusion_matrices.png', bbox_inches='tight')
plt.close()

# 7. Plot Combined ROC Curves
plt.figure(figsize=(8, 6))
for name, model in tuned_models.items():
    y_prob = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc = roc_auc_score(y_test, y_prob)
    plt.plot(fpr, tpr, label=f'{name} (AUC = {auc:.3f})')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curves for Tuned Models')
plt.legend()
plt.savefig('figures/09_roc_curves.png', bbox_inches='tight')
plt.close()

# 8. Feature Importance for Random Forest
final_rf = tuned_models["Random Forest"]
ohe = final_rf.named_steps['prep'].named_transformers_['cat']
cat_names = ohe.get_feature_names_out(categorical_features)
all_features = numeric_features + list(cat_names)
importances = final_rf.named_steps['clf'].feature_importances_
feat_imp = pd.Series(importances, index=all_features).sort_values(ascending=False)

plt.figure(figsize=(10, 6))
feat_imp.head(10).plot(kind='barh')
plt.title('Top 10 Feature Importances (Tuned Random Forest)')
plt.gca().invert_yaxis()
plt.savefig('figures/10_feature_importance.png', bbox_inches='tight')
plt.close()

print("\nAll models trained. Figures saved successfully.")