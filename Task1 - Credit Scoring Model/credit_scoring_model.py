import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

np.random.seed(42)
df = pd.DataFrame({
    'Income': np.random.normal(50000, 15000, 1000),
    'Age': np.random.randint(21, 65, 1000),
    'Debt': np.random.normal(10000, 5000, 1000),
    'Payment_History': np.random.randint(0, 10, 1000)
})
score = (df['Income']/10000) + df['Payment_History'] - (df['Debt']/5000)
df['Creditworthiness'] = (score > 10).astype(int)

X_train, X_test, y_train, y_test = train_test_split(df.drop('Creditworthiness', axis=1), df['Creditworthiness'], test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [None, 10, 20]
}

rf = RandomForestClassifier(random_state=42, class_weight='balanced')
grid_search = GridSearchCV(estimator=rf, param_grid=param_grid, cv=3, scoring='f1', n_jobs=-1)

print("Searching best parameters")
grid_search.fit(X_train, y_train)
grid_search.fit(X_train_scaled, y_train)
best_model = grid_search.best_estimator_

print(f"Най-добри параметри: {grid_search.best_params_}")
print("\nClassification Report:\n", classification_report(y_test, best_model.predict(X_test_scaled)))