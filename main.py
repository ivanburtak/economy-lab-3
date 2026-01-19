# Крок 2

import pandas as pd

data = pd.read_csv("software_projects.csv")
print(data.head())
print(data.info())

print(data.isnull().sum())


# Крок 3

# Видаляємо Project_ID
data = data.drop("Project_ID", axis=1)

# One-Hot Encoding для категоріальних змінних
data = pd.get_dummies(data, columns=["Complexity", "Technology"], drop_first=True)

# Перевірка на пропуски
print("\nКількість пропусків у даних:")
print(data.isnull().sum())


# Крок 4

from sklearn.model_selection import train_test_split

X = data.drop("Man_Hours", axis=1)
y = data["Man_Hours"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# Крок 5

# Лінійна регресія
from sklearn.linear_model import LinearRegression

lr_model = LinearRegression()
lr_model.fit(X_train, y_train)

# Випадковий ліс
from sklearn.ensemble import RandomForestRegressor

rf_model = RandomForestRegressor(n_estimators=200, random_state=42)
rf_model.fit(X_train, y_train)

# Градієнтний бустинг
from sklearn.ensemble import GradientBoostingRegressor

gb_model = GradientBoostingRegressor(random_state=42)
gb_model.fit(X_train, y_train)


# Крок 6

from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

models = {
    "Лінійна регресія": lr_model,
    "Випадковий ліс": rf_model,
    "Градієнтний бустинг": gb_model,
}

print("\nРезультати оцінки моделей:")
for name, model in models.items():
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    print(f"{name}: MAE = {mae:.2f}, RMSE = {rmse:.2f}")
