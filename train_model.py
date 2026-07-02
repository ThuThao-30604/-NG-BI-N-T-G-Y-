import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
import joblib
import os

# Set paths
DATA_DIR = r"c:\Users\dell\OneDrive\Desktop\BÀI TẬP CÁ NHÂN MÔN TRỰC QUAN HÓA"
desires_path = os.path.join(DATA_DIR, "domain_worker_desires.csv")
expert_path = os.path.join(DATA_DIR, "expert_rated_technological_capability.csv")
metadata_path = os.path.join(DATA_DIR, "domain_worker_metadata.csv")
tasks_path = os.path.join(DATA_DIR, "task_statement_with_metadata.csv")

print("Loading datasets...")
df_desires = pd.read_csv(desires_path)
df_expert = pd.read_csv(expert_path)
df_metadata = pd.read_csv(metadata_path)
df_tasks = pd.read_csv(tasks_path)

print(f"Desires shape: {df_desires.shape}")
print(f"Expert ratings shape: {df_expert.shape}")

# Define Computer Science (CS) Occupations
cs_keywords = [
    "computer", "programmer", "developer", "software", "network", 
    "database", "information technology", "systems manager", "analyst"
]

def is_cs_occupation(occ_title):
    if not isinstance(occ_title, str):
        return False
    occ_lower = occ_title.lower()
    return any(kw in occ_lower for kw in cs_keywords)

# Apply filter to datasets
df_desires['Is_CS'] = df_desires['Occupation (O*NET-SOC Title)'].apply(is_cs_occupation)
df_expert['Is_CS'] = df_expert['Occupation (O*NET-SOC Title)'].apply(is_cs_occupation)

df_desires_cs = df_desires[df_desires['Is_CS'] == True].copy()
df_expert_cs = df_expert[df_expert['Is_CS'] == True].copy()

print(f"CS Desires shape: {df_desires_cs.shape}")
print(f"CS Expert ratings shape: {df_expert_cs.shape}")

# Compute average expert ratings per Task ID
expert_agg = df_expert.groupby('Task ID').agg({
    'Automation Capacity Rating': 'mean',
    'Human Agency Scale Rating': 'mean'
}).rename(columns={
    'Automation Capacity Rating': 'Expert_Capacity',
    'Human Agency Scale Rating': 'Expert_HAS'
}).reset_index()

# Merge expert aggregates into worker desires
df_merged = pd.merge(df_desires_cs, expert_agg, on='Task ID', how='inner')
print(f"Merged CS data shape: {df_merged.shape}")

# Label Engineering: Collaboration Breakdown (Y)
# 1. Adoption Resistance: AI is capable (C >= 4) but worker desires low automation (D <= 2) or wants human control (HAS_W >= 4)
# 2. Failure Prone: AI is weak (C <= 2) but worker desires high automation (D >= 4) or wants AI control (HAS_W <= 2)
# 3. Agency Gap Mismatch: Gap between Worker HAS and Expert HAS is >= 2

df_merged['Adoption_Resistance'] = (df_merged['Expert_Capacity'] >= 4) & ((df_merged['Automation Desire Rating'] <= 2) | (df_merged['Human Agency Scale Rating'] >= 4))
df_merged['Failure_Prone'] = (df_merged['Expert_Capacity'] <= 2) & ((df_merged['Automation Desire Rating'] >= 4) | (df_merged['Human Agency Scale Rating'] <= 2))
df_merged['Agency_Mismatch'] = (df_merged['Human Agency Scale Rating'] - df_merged['Expert_HAS']).abs() >= 2

df_merged['Collaboration_Breakdown'] = (
    df_merged['Adoption_Resistance'] | 
    df_merged['Failure_Prone'] | 
    df_merged['Agency_Mismatch']
).astype(int)

# Breakdown distribution
breakdown_counts = df_merged['Collaboration_Breakdown'].value_counts()
print("Collaboration Breakdown distribution:")
print(breakdown_counts)

# Features and Target
# Features: 4 micro-characteristics + Expert AI Capacity
features = [
    'Physical Action Requirement', 
    'Involved Uncertainty', 
    'Domain Expertise Requirement', 
    'Interpersonal Communication Requirement',
    'Expert_Capacity'
]
target = 'Collaboration_Breakdown'

X = df_merged[features].dropna()
y = df_merged.loc[X.index, target]

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print("Training Random Forest Classifier...")
rf_model = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42, class_weight='balanced')
rf_model.fit(X_train, y_train)

y_pred_rf = rf_model.predict(X_test)
y_prob_rf = rf_model.predict_proba(X_test)[:, 1]
print("\nRandom Forest Report:")
print(classification_report(y_test, y_pred_rf))
print(f"ROC-AUC: {roc_auc_score(y_test, y_prob_rf):.4f}")

print("Training Logistic Regression...")
lr_model = LogisticRegression(class_weight='balanced', random_state=42)
lr_model.fit(X_train, y_train)

y_pred_lr = lr_model.predict(X_test)
y_prob_lr = lr_model.predict_proba(X_test)[:, 1]
print("\nLogistic Regression Report:")
print(classification_report(y_test, y_pred_lr))
print(f"ROC-AUC: {roc_auc_score(y_test, y_prob_lr):.4f}")

# Save models and data for Streamlit app
save_data = {
    'rf_model': rf_model,
    'lr_model': lr_model,
    'features': features,
    'df_merged': df_merged,
    'cs_occupations': df_merged['Occupation (O*NET-SOC Title)'].unique().tolist(),
    'model_metrics': {
        'rf_auc': roc_auc_score(y_test, y_prob_rf),
        'lr_auc': roc_auc_score(y_test, y_prob_lr)
    }
}

joblib.dump(save_data, os.path.join(DATA_DIR, "model_artifacts.joblib"))
print("Model and preprocessing artifacts saved successfully to model_artifacts.joblib!")
