import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV
import joblib

# Load dataset
df = pd.read_csv("house_price_model.csv")

# Remove missing values
df.dropna(inplace=True)

# Features and target
X = df.drop("median_house_value", axis=1)
y = df["median_house_value"]

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Improved Random Forest Model
rf = RandomForestRegressor(random_state=42)

# Hyperparameter tuning
param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [10, 20, None],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2]
}

grid_search = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    cv=3,
    n_jobs=-1,
    verbose=2
)

# Train model
grid_search.fit(X_train, y_train)

# Best model
model = grid_search.best_estimator_

# Prediction
y_pred = model.predict(X_test)

# Evaluation
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n✅ Model Trained Successfully")
print("Best Parameters:", grid_search.best_params_)
print("MSE:", mse)
print("R2 Score:", r2)

# Save model
joblib.dump(model, "house_price_model.pkl")

print("✅ Model saved as house_price_model.pkl")
