import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_squared_error, accuracy_score
from sklearn.ensemble import AdaBoostRegressor
from sklearn.tree import DecisionTreeRegressor


df = pd.read_csv("Teen_Mental_Health_Dataset.csv")


if 'depression_label' in df.columns:
    df = df.drop(columns=['depression_label'])


le = LabelEncoder()
for col in df.select_dtypes(include=['object']).columns:
    df[col] = le.fit_transform(df[col].astype(str))

y = df['stress_level']
X = df.drop(columns=['stress_level'])


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


model = AdaBoostRegressor(estimator=DecisionTreeRegressor(max_depth=3), n_estimators=50, random_state=42)
model_name = "AdaBoost_Regresie"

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