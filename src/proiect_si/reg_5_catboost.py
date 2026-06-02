import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from catboost import CatBoostRegressor

df = pd.read_csv("Teen_Mental_Health_Dataset.csv")

if 'depression_label' in df.columns:
    df = df.drop(columns=['depression_label'])

y = df['stress_level']
X = df.drop(columns=['stress_level'])

cat_features = X.select_dtypes(include=['object']).columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = CatBoostRegressor(iterations=100, learning_rate=0.1, depth=3, random_state=42, verbose=0, cat_features=cat_features)
model_name = "CatBoost_Regresie"

model.fit(X_train, y_train)
preds = model.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test, preds))
print(f"REZULTATE REGRESIE {model_name}:")
print(f"RMSE (Eroarea Patratica Medie): {rmse:.4f}")

plt.figure(figsize=(10, 6))
importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
sns.barplot(x=importances, y=importances.index, palette="magma")
plt.title(f"Importanta Atributelor Regresie - {model_name}")
plt.tight_layout()
plt.savefig(f"reg_importanta_{model_name.lower()}.png")
print(f"Graficul salvat ca 'reg_importanta_{model_name.lower()}.png'")