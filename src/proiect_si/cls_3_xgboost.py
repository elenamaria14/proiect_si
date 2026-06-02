import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, f1_score
from xgboost import XGBClassifier
from sklearn.tree import DecisionTreeClassifier


df = pd.read_csv("Teen_Mental_Health_Dataset.csv")


le = LabelEncoder()
for col in df.select_dtypes(include=['object']).columns:
    df[col] = le.fit_transform(df[col].astype(str))


y = df['depression_label']
X = df.drop(columns=['depression_label'])


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


model = XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42, use_label_encoder=False, eval_metric='logloss')
model_name = "XGBoost"

model.fit(X_train, y_train)
preds = model.predict(X_test)


acc = accuracy_score(y_test, preds)
f1 = f1_score(y_test, preds, average='weighted')
print(f"REZULTATE CLASIFICARE {model_name}:")
print(f"Acuratete: {acc*100:.2f}%")
print(f"F1-Score: {f1:.4f}")

plt.figure(figsize=(10, 6))
importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
sns.barplot(x=importances, y=importances.index, palette="viridis")
plt.title(f"Importanta Atributelor - {model_name}")
plt.tight_layout()
plt.savefig(f"cls_importanta_{model_name.lower()}.png")
print(f"Graficul salvat ca 'cls_importanta_{model_name.lower()}.png'")