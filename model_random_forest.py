# Train the Random Forest model on the csv file

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# UPDATE: Import Random Forest instead of XGBoost
from sklearn.ensemble import RandomForestClassifier

csv_path = "final_cheating_dataset_1&2.csv"
df = pd.read_csv(csv_path)

x = df.drop(columns=['image_name', 'original_class', 'binary_label', 'overlap_score']) #Dropping irrelevant columns
y = df['binary_label'].astype(int) # Target Labels

X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.20, random_state=42, stratify=y) #stratify = y -> equal ration of 1/0 target labels in the split

print(f"train dataset: {len(X_train)} and test dataset: {len(X_test)}")

model = RandomForestClassifier(
    n_estimators=150, 
    max_depth=6, 
    class_weight='balanced', # Automatically scales to counter imbalance
    max_features='sqrt',     # Similar to colsample_bytree in XGBoost
    random_state=42,
    n_jobs=-1                # Uses all CPU cores for faster training
)

print("\nTraining Random Forest Model...")
model.fit(X_train,y_train)

print("Model Evaluation: ")
y_pred = model.predict(X_test)
print(y_pred)
print(f"Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%\n")
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Normal (0)", "Cheating (1)"])) #0 - normal , 1 - Cheating

# UPDATE: Plotting Feature Importances (Custom matplotlib code since Sklearn doesn't have plot_importance)
print("Plotting Feature Importances...")
importances = model.feature_importances_
indices = np.argsort(importances)[-15:] # Get top 15 features
features = x.columns

plt.figure(figsize=(10, 8))
plt.barh(range(len(indices)), importances[indices], color='b', align='center')
plt.yticks(range(len(indices)), [features[i] for i in indices])
plt.xlabel('Relative Importance')
plt.title('Top 15 Most Important Features for Cheating Detection (Random Forest)')
plt.tight_layout()
plt.show()

# UPDATE: Save the model using joblib (Standard for Sklearn models)
import joblib
model_save_path = "random_forest_cheating_model.joblib"
joblib.dump(model, model_save_path)
print(f"\nModel successfully saved to {model_save_path}")