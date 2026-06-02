import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from catboost import CatBoostClassifier

df = pd.read_csv("Teen_Mental_Health_Dataset.csv")

y = df['depression_label']
X = df.drop(columns=['depression_label'])


cat_features = X.select_dtypes(include=['object']).columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


model = CatBoostClassifier(iterations=100, learning_rate=0.1, depth=3, random_state=42, verbose=0, cat_features=cat_features)
model_name = "CatBoost"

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