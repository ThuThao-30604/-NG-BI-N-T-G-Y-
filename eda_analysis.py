import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns

# Set paths
DATA_DIR = os.path.dirname(os.path.abspath(__file__))
desires_path = os.path.join(DATA_DIR, "domain_worker_desires.csv")
expert_path = os.path.join(DATA_DIR, "expert_rated_technological_capability.csv")
tasks_path = os.path.join(DATA_DIR, "task_statement_with_metadata.csv")

print("--- EDA Analysis for Software Engineering Tasks ---")

# Load data
df_desires = pd.read_csv(desires_path)
df_expert = pd.read_csv(expert_path)

# Filter for Software Developers and Computer Programmers
se_occupations = ["Software Developers", "Computer Programmers"]
df_desires_se = df_desires[df_desires['Occupation (O*NET-SOC Title)'].isin(se_occupations)].copy()
df_expert_se = df_expert[df_expert['Occupation (O*NET-SOC Title)'].isin(se_occupations)].copy()

print(f"Number of Software Engineering worker responses: {df_desires_se.shape[0]}")
print(f"Number of Software Engineering expert ratings: {df_expert_se.shape[0]}")

# Basic statistics of micro-characteristics
features = [
    'Physical Action Requirement', 
    'Involved Uncertainty', 
    'Domain Expertise Requirement', 
    'Interpersonal Communication Requirement'
]

print("\n--- Descriptive Statistics of Task Micro-characteristics (Worker Rated) ---")
print(df_desires_se[features].describe())

# Aggregate Expert Capability per Task ID
expert_agg = df_expert_se.groupby('Task ID').agg({
    'Automation Capacity Rating': 'mean',
    'Human Agency Scale Rating': 'mean'
}).rename(columns={
    'Automation Capacity Rating': 'Expert_Capacity',
    'Human Agency Scale Rating': 'Expert_HAS'
}).reset_index()

df_merged = pd.merge(df_desires_se, expert_agg, on='Task ID', how='inner')

# Calculate label distributions
df_merged['Adoption_Resistance'] = (df_merged['Expert_Capacity'] >= 4) & ((df_merged['Automation Desire Rating'] <= 2) | (df_merged['Human Agency Scale Rating'] >= 4))
df_merged['Failure_Prone'] = (df_merged['Expert_Capacity'] <= 2) & ((df_merged['Automation Desire Rating'] >= 4) | (df_merged['Human Agency Scale Rating'] <= 2))
df_merged['Agency_Mismatch'] = (df_merged['Human Agency Scale Rating'] - df_merged['Expert_HAS']).abs() >= 2

df_merged['Collaboration_Breakdown'] = (
    df_merged['Adoption_Resistance'] | 
    df_merged['Failure_Prone'] | 
    df_merged['Agency_Mismatch']
).astype(int)

print("\n--- Collaboration Breakdown Labels Distribution ---")
print(df_merged['Collaboration_Breakdown'].value_counts(normalize=True))
print(df_merged['Collaboration_Breakdown'].value_counts())

# Generate descriptive static plots for documentation/reports
plt.figure(figsize=(10, 6))
sns.set_theme(style="whitegrid")
melted_features = df_merged[features].melt()
sns.boxplot(data=melted_features, x='variable', y='value', palette="Set2")
plt.title("Distribution of Task Micro-characteristics for Software Engineers")
plt.ylabel("Rating (1-5)")
plt.xlabel("Characteristics")
plot_path_box = os.path.join(DATA_DIR, "se_micro_characteristics_box.png")
plt.savefig(plot_path_box, dpi=300, bbox_inches='tight')
print(f"\nSaved boxplot of characteristics to: {plot_path_box}")

plt.figure(figsize=(8, 6))
sns.heatmap(df_merged[features + ['Expert_Capacity', 'Automation Desire Rating']].corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Matrix of Task Attributes")
plot_path_corr = os.path.join(DATA_DIR, "se_correlation_matrix.png")
plt.savefig(plot_path_corr, dpi=300, bbox_inches='tight')
print(f"Saved correlation heatmap to: {plot_path_corr}")

print("\nEDA Completed successfully!")
