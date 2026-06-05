import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import joblib  

df = pd.read_csv('diabetes.csv')

subset_zeros = ['Glucose','BloodPressure','SkinThickness','Insulin','BMI']
df[subset_zeros] = df[subset_zeros].replace(0, np.nan)
df[subset_zeros] = df[subset_zeros].fillna(df[subset_zeros].median())

X = df.drop(columns=['Outcome'])
y = df['Outcome']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

models = {
    'RandomForest': RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42),
    'LogisticRegression': LogisticRegression(),
    'KNeighbour': KNeighborsClassifier()
}

fig, axes = plt.subplots(1, len(models), figsize=(15, 4))

best_model = None
best_name = None
best_acc = 0

for i, (name, model) in enumerate(models.items()):
    model.fit(X_train_smote, y_train_smote)
    prediction = model.predict(X_test)
    accuracy = accuracy_score(y_test, prediction)

    print(f"{name} trained successfully")
    print(f"{name} Accuracy: {accuracy:.4f}")
    print(classification_report(y_test, prediction))

    sns.heatmap(confusion_matrix(y_test, prediction), annot=True, fmt="g", ax=axes[i])
    axes[i].set_title(name)
    axes[i].set_xlabel("Predicted")
    axes[i].set_ylabel("True")

    if accuracy > best_acc:
        best_acc = accuracy
        best_model = model
        best_name = name

plt.tight_layout()
plt.show()

# ---------------- SAVE TO JOBLIB ----------------
joblib.dump(best_model, "best_model.joblib")
joblib.dump(scaler, "scaler.joblib")
print(f"Saved {best_name} as best_model.joblib and scaler.joblib")