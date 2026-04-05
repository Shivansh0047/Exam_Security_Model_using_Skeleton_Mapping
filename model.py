# Train the Xg Boost models on the csv file

import pandas as pd
import numpy as np
import xgboost as xgb
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

csv_path = "final_cheating_dataset_1&2.csv"
df = pd.read_csv(csv_path)

x = df.drop(columns=['image_name', 'original_class', 'binary_label', 'overlap_score']) #Dropping irrelevant columns
y = df['binary_label'].astype(int) # Target Labels

X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.20, random_state=42, stratify=y) #stratify = y -> equal ration of 1/0 target labels in the split

print(f"train dataset: {len(X_train)} and test dataset: {len(X_test)}")

# Scaling to counter imbalance
count_neg = (y_train == 0).sum()
count_pos = (y_train == 1).sum()
scale_weight = count_neg / count_pos
print(f"Class Weight: {scale_weight:.3f}") 

# `missing=np.nan` to natively handle the missing arms/ears
model = xgb.XGBClassifier(scale_pos_weight = scale_weight, missing=np.nan, max_depth=3,learning_rate=0.1,n_estimators=150,subsample = 0.8, colsample_bytree=0.8,eval_metric='logloss',random_state=42 )

model.fit(X_train,y_train)

print("Model Evaluation: ")
y_pred = model.predict(X_test)
print(y_pred)
print(f"Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%\n")
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Normal (0)", "Cheating (1)"])) #0 - normal , 1 - Cheating

# Feature Importance
print("Plotting Feature Importances...")
plt.figure(figsize=(10, 8))
xgb.plot_importance(model, max_num_features=15, height=0.5)
plt.title("Top 15 Most Important Features for Cheating Detection")
plt.tight_layout()
plt.show()

model_save_path = "xgboost_cheating_model.json"
model.save_model(model_save_path)
print(f"\nModel successfully saved to {model_save_path}")