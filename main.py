import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ============================================
# 1. ГЕНЕРАЦИЯ ДАННЫХ
# ============================================
np.random.seed(42)
n = 1000

data = pd.DataFrame({
    'area':            np.random.randint(25, 160, n),      # м²
    'rooms':           np.random.randint(1, 6, n),
    'floor':           np.random.randint(1, 26, n),
    'total_floors':    25,
    'distance_center': np.random.randint(1, 40, n),        # км
    'year_built':      np.random.randint(1960, 2024, n),
    'has_parking':     np.random.randint(0, 2, n),
    'has_elevator':    np.random.randint(0, 2, n),
})

# "Настоящая" цена (логика + шум)
data['price'] = (
    data['area'] * 9000
    + data['rooms'] * 250_000
    - data['distance_center'] * 60_000
    - (2023 - data['year_built']) * 4_000
    + data['has_parking'] * 500_000
    + data['has_elevator'] * 300_000
    + np.random.normal(0, 400_000, n)
).clip(1_500_000).round(-3)

print("Первые 5 строк:")
print(data.head())
print(f"\nРазмер: {data.shape}")

# ============================================
# 2. РАЗВЕДОЧНЫЙ АНАЛИЗ (EDA)
# ============================================
print("\n--- Статистика цены ---")
print(data['price'].describe())

# Цена vs площадь
sns.scatterplot(data=data, x='area', y='price', alpha=0.5)
plt.title('Площадь vs Цена')
plt.xlabel('Площадь, м²')
plt.ylabel('Цена, ₽')
plt.show()

# Цена vs удалённость от центра
sns.scatterplot(data=data, x='distance_center', y='price', alpha=0.5)
plt.title('Удалённость от центра vs Цена')
plt.show()

# Корреляционная матрица
plt.figure(figsize=(10, 6))
sns.heatmap(data.corr(), annot=True, fmt='.2f', cmap='coolwarm')
plt.title('Корреляции признаков')
plt.show()

# ============================================
# 3. ПОДГОТОВКА ДАННЫХ
# ============================================
X = data.drop('price', axis=1)
y = data['price']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"\nTrain: {X_train.shape}, Test: {X_test.shape}")

# ============================================
# 4. БАЗОВАЯ МОДЕЛЬ (baseline)
# ============================================
baseline = LinearRegression()
baseline.fit(X_train, y_train)
y_pred_base = baseline.predict(X_test)

print("\n=== LinearRegression ===")
print(f"MAE:  {mean_absolute_error(y_test, y_pred_base):,.0f} ₽")
print(f"RMSE: {np.sqrt(mean_squared_error(y_test, y_pred_base)):,.0f} ₽")
print(f"R²:   {r2_score(y_test, y_pred_base):.3f}")

# ============================================
# 5. ОСНОВНАЯ МОДЕЛЬ — Random Forest
# ============================================
model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("\n=== RandomForestRegressor ===")
mae  = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2   = r2_score(y_test, y_pred)
print(f"MAE:  {mae:,.0f} ₽")
print(f"RMSE: {rmse:,.0f} ₽")
print(f"R²:   {r2:.3f}")

# ============================================
# 6. КРОСС-ВАЛИДАЦИЯ (надёжнее, чем один split)
# ============================================
cv_scores = cross_val_score(model, X, y, cv=5, scoring='r2')
print(f"\nR² по 5 фолдам: {cv_scores.round(3)}")
print(f"Средний R²:     {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

# ============================================
# 7. ВАЖНОСТЬ ПРИЗНАКОВ
# ============================================
importances = pd.Series(model.feature_importances_, index=X.columns)
importances = importances.sort_values()

plt.figure(figsize=(8, 5))
importances.plot(kind='barh', color='steelblue')
plt.title('Важность признаков')
plt.xlabel('Вклад в предсказание')
plt.show()

print("\nВажность признаков:")
print(importances.sort_values(ascending=False).round(3))

# ============================================
# 8. ПРЕДСКАЗАНИЕ ДЛЯ НОВОЙ КВАРТИРЫ
# ============================================
new_flat = pd.DataFrame([{
    'area': 65,
    'rooms': 2,
    'floor': 7,
    'total_floors': 25,
    'distance_center': 5,
    'year_built': 2020,
    'has_parking': 1,
    'has_elevator': 1,
}])

predicted_price = model.predict(new_flat)[0]
print(f"\n🏠 Прогноз цены для квартиры 65 м², 2 комнаты, 5 км от центра:")
print(f"   ≈ {predicted_price:,.0f} ₽")
