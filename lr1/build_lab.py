import os
import sys
import time
import json
import base64
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression

# Настройки оформления графиков
sns.set_theme(style='whitegrid', palette='muted')
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['axes.edgecolor'] = '#cccccc'
plt.rcParams['axes.linewidth'] = 0.8

print("=== Шаг 1: Загрузка данных NYC Taxi (январь 2016) ===")
csv_path = "yellow_tripdata_2016-01.csv"
if not os.path.exists(csv_path):
    csv_path = os.path.join("..", "data", "raw", "yellow_tripdata_2016-01.csv")
if not os.path.exists(csv_path):
    csv_path = os.path.join("..", "yellow_tripdata_2016-01.csv")

dtypes = {
    'VendorID': 'int8',
    'passenger_count': 'int8',
    'trip_distance': 'float32',
    'pickup_longitude': 'float32',
    'pickup_latitude': 'float32',
    'RatecodeID': 'int8',
    'store_and_fwd_flag': 'category',
    'dropoff_longitude': 'float32',
    'dropoff_latitude': 'float32',
    'payment_type': 'int8',
    'fare_amount': 'float32',
    'extra': 'float32',
    'mta_tax': 'float32',
    'tip_amount': 'float32',
    'tolls_amount': 'float32',
    'improvement_surcharge': 'float32',
    'total_amount': 'float32'
}

start_time = time.time()
sample_size = 1000000
df_raw = pd.read_csv(csv_path, nrows=sample_size, dtype=dtypes)
load_duration = time.time() - start_time
print(f"Загружено строк: {len(df_raw):,}, время загрузки: {load_duration:.2f} сек")
print(f"Потребление памяти (сырой датафрейм): {df_raw.memory_usage().sum() / 1024**2:.1f} MB")

# Парсинг временных меток
df_raw['pickup_dt'] = pd.to_datetime(df_raw['tpep_pickup_datetime'])
df_raw['dropoff_dt'] = pd.to_datetime(df_raw['tpep_dropoff_datetime'])
df_raw['duration_min'] = (df_raw['dropoff_dt'] - df_raw['pickup_dt']).dt.total_seconds() / 60.0

print("\n=== Шаг 2: Анализ аномалий и выбросов ===")
raw_count = len(df_raw)

# Фильтры
cond_neg_dur = df_raw['duration_min'] <= 0
cond_huge_dur = df_raw['duration_min'] > 180  # > 3 часов
cond_zero_dist = df_raw['trip_distance'] <= 0
cond_huge_dist = df_raw['trip_distance'] > 60  # > 60 миль
# Координаты NYC: lat 40.5 - 41.0, lon -74.25 - -73.70
cond_geo = (
    (df_raw['pickup_longitude'] >= -74.25) & (df_raw['pickup_longitude'] <= -73.70) &
    (df_raw['pickup_latitude'] >= 40.50) & (df_raw['pickup_latitude'] <= 41.00) &
    (df_raw['dropoff_longitude'] >= -74.25) & (df_raw['dropoff_longitude'] <= -73.70) &
    (df_raw['dropoff_latitude'] >= 40.50) & (df_raw['dropoff_latitude'] <= 41.00)
)
cond_passengers = (df_raw['passenger_count'] >= 1) & (df_raw['passenger_count'] <= 6)
cond_fare = (df_raw['fare_amount'] >= 2.5) & (df_raw['fare_amount'] <= 250.0)

print(f"Аномалий по длительности (<= 0 мин): {cond_neg_dur.sum():,} ({cond_neg_dur.sum()/raw_count*100:.2f}%)")
print(f"Аномалий по длительности (> 180 мин): {cond_huge_dur.sum():,} ({cond_huge_dur.sum()/raw_count*100:.2f}%)")
print(f"Аномалий по расстоянию (<= 0 миль): {cond_zero_dist.sum():,} ({cond_zero_dist.sum()/raw_count*100:.2f}%)")
print(f"Аномалий по расстоянию (> 60 миль): {cond_huge_dist.sum():,} ({cond_huge_dist.sum()/raw_count*100:.2f}%)")
print(f"Ошибок GPS (вне границ Нью-Йорка): {(~cond_geo).sum():,} ({(~cond_geo).sum()/raw_count*100:.2f}%)")
print(f"Недопустимое число пассажиров: {(~cond_passengers).sum():,} ({(~cond_passengers).sum()/raw_count*100:.2f}%)")
print(f"Некорректный тариф (< $2.50 или > $250): {(~cond_fare).sum():,} ({(~cond_fare).sum()/raw_count*100:.2f}%)")

# Очистка
clean_mask = (
    (~cond_neg_dur) &
    (~cond_huge_dur) &
    (~cond_zero_dist) &
    (~cond_huge_dist) &
    cond_geo &
    cond_passengers &
    cond_fare
)

df = df_raw[clean_mask].copy()

# Расчет физической скорости и фильтрация телепортаций / нереальной скорости
df['speed_kmh'] = (df['trip_distance'] * 1.60934) / (df['duration_min'] / 60.0)
speed_mask = (df['speed_kmh'] >= 0.5) & (df['speed_kmh'] <= 110.0)
df = df[speed_mask].copy()

cleaned_count = len(df)
removed_count = raw_count - cleaned_count
print(f"\nИтого очищено записей: {removed_count:,} ({removed_count/raw_count*100:.2f}%)")
print(f"Осталось качественных записей для анализа: {cleaned_count:,} ({cleaned_count/raw_count*100:.2f}%)")

print("\n=== Шаг 3: Feature Engineering (Генерация признаков) ===")
# 1. Временные признаки
df['pickup_hour'] = df['pickup_dt'].dt.hour
df['pickup_dayofweek'] = df['pickup_dt'].dt.dayofweek
df['is_weekend'] = df['pickup_dayofweek'].isin([5, 6]).astype(int)
df['is_rush_hour'] = df['pickup_hour'].isin([7, 8, 9, 16, 17, 18, 19]).astype(int)

# 2. Пространственные признаки: Haversine
def haversine_np(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(np.radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = np.sin(dlat / 2.0)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0)**2
    c = 2 * np.arcsin(np.sqrt(a))
    return 6371.0 * c

df['haversine_dist'] = haversine_np(
    df['pickup_longitude'].values, df['pickup_latitude'].values,
    df['dropoff_longitude'].values, df['dropoff_latitude'].values
)

# 3. Манхэттенское расстояние (приближение сетки улиц Нью-Йорка)
lat_dist = np.abs(df['dropoff_latitude'].values - df['pickup_latitude'].values) * 111.0
lon_dist = np.abs(df['dropoff_longitude'].values - df['pickup_longitude'].values) * 84.0
df['manhattan_dist'] = lat_dist + lon_dist

# 4. Целевая переменная: классификация длительных поездок (порог 30 минут)
df['is_long_trip'] = (df['duration_min'] > 30.0).astype(int)

# Логарифмирование сильно скошенных признаков
df['log_duration'] = np.log1p(df['duration_min'])
df['log_distance'] = np.log1p(df['trip_distance'])
df['log_fare'] = np.log1p(df['fare_amount'])

print("Признаки сгенерированы успешно:")
print(f"- Целевая переменная: is_long_trip (0: <= 30 мин, 1: > 30 мин)")
print(f"- Пространственные: haversine_dist, manhattan_dist")
print(f"- Временные: pickup_hour, pickup_dayofweek, is_weekend, is_rush_hour")

print("\n=== Шаг 4: Анализ дисбаланса классов ===")
class_counts = df['is_long_trip'].value_counts()
class_props = df['is_long_trip'].value_counts(normalize=True) * 100
print(f"Класс 0 (обычные поездки <= 30 мин): {class_counts[0]:,} ({class_props[0]:.2f}%)")
print(f"Класс 1 (длительные поездки > 30 мин): {class_counts[1]:,} ({class_props[1]:.2f}%)")
imbalance_ratio = class_counts[0] / class_counts[1]
print(f"Коэффициент дисбаланса (Imbalance Ratio): {imbalance_ratio:.2f} : 1")

# Чувствительность к порогу длительности
thresholds = [15, 20, 25, 30, 40, 50, 60]
thresh_stats = []
for th in thresholds:
    cnt = (df['duration_min'] > th).sum()
    pct = cnt / len(df) * 100
    thresh_stats.append({'threshold_min': th, 'long_trips_count': cnt, 'share_percent': pct})
df_thresholds = pd.DataFrame(thresh_stats)
print("\nЧувствительность к выбору порога:")
print(df_thresholds.to_string(index=False))

print("\n=== Шаг 5: Статистический анализ распределений ===")
numerical_cols = [
    'duration_min', 'trip_distance', 'fare_amount', 'speed_kmh',
    'haversine_dist', 'manhattan_dist', 'passenger_count'
]
stats_df = pd.DataFrame(index=numerical_cols)
stats_df['count'] = df[numerical_cols].count()
stats_df['mean'] = df[numerical_cols].mean()
stats_df['std'] = df[numerical_cols].std()
stats_df['min'] = df[numerical_cols].min()
stats_df['25%'] = df[numerical_cols].quantile(0.25)
stats_df['median (50%)'] = df[numerical_cols].median()
stats_df['75%'] = df[numerical_cols].quantile(0.75)
stats_df['95%'] = df[numerical_cols].quantile(0.95)
stats_df['max'] = df[numerical_cols].max()
stats_df['skewness'] = df[numerical_cols].skew()
stats_df['kurtosis'] = df[numerical_cols].kurtosis()

print("\nОписательные статистики и форма распределений:")
print(stats_df[['mean', 'std', 'median (50%)', '95%', 'max', 'skewness']].round(2))

print("\n=== Шаг 6: Анализ мультиколлинеарности и VIF ===")
corr_cols = [
    'trip_distance', 'haversine_dist', 'manhattan_dist',
    'duration_min', 'fare_amount', 'speed_kmh',
    'pickup_hour', 'passenger_count'
]
corr_matrix = df[corr_cols].corr()

# Расчет VIF для предикторов (исключая таргет и post-trip переменные)
# Для классификации признаки до поездки:
features_for_vif = ['trip_distance', 'haversine_dist', 'manhattan_dist', 'passenger_count', 'pickup_hour', 'is_rush_hour']
vif_sample = df[features_for_vif].sample(n=100000, random_state=42)

vif_records = []
for col in features_for_vif:
    X = vif_sample.drop(columns=[col])
    y = vif_sample[col]
    reg = LinearRegression().fit(X, y)
    r2 = reg.score(X, y)
    vif_val = 1.0 / (1.0 - r2) if r2 < 0.9999 else 999.0
    vif_records.append({'Feature': col, 'R2': round(r2, 4), 'VIF': round(vif_val, 2)})

df_vif = pd.DataFrame(vif_records).sort_values(by='VIF', ascending=False)
print("\nКоэффициенты VIF (Variance Inflation Factor):")
print(df_vif.to_string(index=False))

print("\n=== Шаг 7: Генерация и сохранение графиков ===")
os.makedirs("figures", exist_ok=True)

# 1. График очистки аномалий
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
# Аномалии длительности до очистки (сырая выборка vs очищенная)
sns.boxplot(x=df_raw['duration_min'].clip(-5, 60), ax=axes[0], color='#4C72B0')
axes[0].set_title('Длительность до фильтрации (срез до 60 мин)\nПрисутствуют отрицательные значения и выбросы до 10 000 мин')
axes[0].set_xlabel('Длительность (минуты)')

sns.histplot(df['duration_min'], bins=50, ax=axes[1], color='#55A868', kde=True)
axes[1].axvline(30, color='red', linestyle='--', linewidth=2, label='Порог 30 мин (таргет)')
axes[1].set_title('Длительность после очистки аномалий\n(валидный диапазон от 1 до 180 мин)')
axes[1].set_xlabel('Длительность (минуты)')
axes[1].set_ylabel('Количество поездок')
axes[1].legend()
plt.tight_layout()
plt.savefig("figures/01_outliers_cleaning.png", dpi=300)
plt.close()
print("Сохранен график: figures/01_outliers_cleaning.png")

# 2. График распределений и логарифмирования
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
# Исходная длительность
sns.histplot(df['duration_min'], bins=40, ax=axes[0, 0], color='#4C72B0', kde=True)
axes[0, 0].set_title(f'Длительность (исходная шкала)\nSkewness: {df["duration_min"].skew():.2f} (правосторонняя асимметрия)')
axes[0, 0].set_xlabel('Длительность (минуты)')

# Логарифмированная длительность
sns.histplot(df['log_duration'], bins=40, ax=axes[0, 1], color='#55A868', kde=True)
axes[0, 1].set_title(f'Длительность (шкала log(1 + x))\nSkewness: {df["log_duration"].skew():.2f} (близко к нормальному)')
axes[0, 1].set_xlabel('log(1 + duration_min)')

# Исходная дистанция
sns.histplot(df['trip_distance'], bins=40, ax=axes[1, 0], color='#C44E52', kde=True)
axes[1, 0].set_title(f'Дистанция (исходная шкала)\nSkewness: {df["trip_distance"].skew():.2f} (длинный правый хвост)')
axes[1, 0].set_xlabel('Дистанция (мили)')

# Логарифмированная дистанция
sns.histplot(df['log_distance'], bins=40, ax=axes[1, 1], color='#8172B2', kde=True)
axes[1, 1].set_title(f'Дистанция (шкала log(1 + x))\nSkewness: {df["log_distance"].skew():.2f} (симметризовано)')
axes[1, 1].set_xlabel('log(1 + trip_distance)')

plt.tight_layout()
plt.savefig("figures/02_distributions.png", dpi=300)
plt.close()
print("Сохранен график: figures/02_distributions.png")

# 3. Матрица корреляций
plt.figure(figsize=(10, 8))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
cmap = sns.diverging_palette(230, 20, as_cmap=True)
sns.heatmap(corr_matrix, mask=mask, cmap=cmap, vmax=1.0, vmin=-0.2, center=0,
            annot=True, fmt='.2f', square=True, linewidths=.5, cbar_kws={"shrink": .8})
plt.title('Матрица парных корреляций Пирсона между признаками поездки', fontsize=13, pad=15)
plt.tight_layout()
plt.savefig("figures/03_correlation_matrix.png", dpi=300)
plt.close()
print("Сохранен график: figures/03_correlation_matrix.png")

# 4. График VIF факторов
plt.figure(figsize=(9, 5))
colors = ['#C44E52' if v > 10 else '#E1A253' if v > 5 else '#55A868' for v in df_vif['VIF']]
bars = plt.barh(df_vif['Feature'], df_vif['VIF'], color=colors)
plt.axvline(5, color='#E1A253', linestyle='--', label='Порог умеренной коллинеарности (VIF = 5)')
plt.axvline(10, color='#C44E52', linestyle='--', label='Порог критической мультиколлинеарности (VIF = 10)')
plt.xlabel('Значение VIF')
plt.title('Фактор инфляции дисперсии (VIF) признаков-предикторов\n(Высокая коллинеарность пространственных признаков расстояния)')
for bar in bars:
    w = bar.get_width()
    plt.text(w + 0.3, bar.get_y() + bar.get_height()/2, f'{w:.1f}', va='center', fontsize=10)
plt.xlim(0, max(df_vif['VIF']) * 1.15)
plt.legend(loc='lower right')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig("figures/04_vif_bars.png", dpi=300)
plt.close()
print("Сохранен график: figures/04_vif_bars.png")

# 5. График дисбаланса классов и порогов
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Круговая диаграмма соотношения классов
pie_labels = [f'Обычные поездки (<= 30 мин)\n{class_props[0]:.1f}%', f'Длительные поездки (> 30 мин)\n{class_props[1]:.1f}%']
axes[0].pie(class_counts, labels=pie_labels, colors=['#4C72B0', '#C44E52'],
            explode=[0, 0.1], autopct='%1.1f%%', startangle=140, textprops={'fontsize': 11})
axes[0].set_title(f'Дисбаланс целевых классов (порог 30 мин)\nСоотношение: {imbalance_ratio:.1f} : 1', fontsize=12)

# Кривая чувствительности порогов
axes[1].plot(df_thresholds['threshold_min'], df_thresholds['share_percent'], marker='o', linewidth=2.5, color='#4C72B0')
axes[1].axvline(30, color='#C44E52', linestyle='--', label='Выбранный порог (30 мин, ~8%)')
axes[1].set_title('Зависимость доли положительного класса от порога длительности', fontsize=12)
axes[1].set_xlabel('Порог длительности поездки (минуты)')
axes[1].set_ylabel('Доля класса "длительная поездка" (%)')
axes[1].grid(True)
for _, r in df_thresholds.iterrows():
    axes[1].annotate(f"{r['share_percent']:.1f}%", (r['threshold_min'], r['share_percent'] + 1.2),
                     ha='center', fontsize=9)
axes[1].legend()

plt.tight_layout()
plt.savefig("figures/05_class_imbalance.png", dpi=300)
plt.close()
print("Сохранен график: figures/05_class_imbalance.png")

# 6. Зависимость доли длительных поездок от времени суток
hourly_stats = df.groupby('pickup_hour')['is_long_trip'].agg(['count', 'mean']).reset_index()
hourly_stats['mean_pct'] = hourly_stats['mean'] * 100

fig, axes = plt.subplots(1, 2, figsize=(15, 5))
# Доля длительных поездок по часам
sns.barplot(data=hourly_stats, x='pickup_hour', y='mean_pct', ax=axes[0], color='#4C72B0')
axes[0].set_title('Доля длительных поездок (> 30 мин) по часам суток\n(Пики в утренний и вечерний час пик)')
axes[0].set_xlabel('Час посадки (0 - 23)')
axes[0].set_ylabel('Доля длительных поездок (%)')
axes[0].axhline(df['is_long_trip'].mean() * 100, color='red', linestyle='--', label='Средняя доля по выборке')
axes[0].legend()

# Сравнение дистанций по классам
sns.kdeplot(data=df[df['is_long_trip'] == 0]['trip_distance'].clip(0, 20), ax=axes[1],
            label='Обычные поездки (<= 30 мин)', color='#4C72B0', fill=True, alpha=0.3)
sns.kdeplot(data=df[df['is_long_trip'] == 1]['trip_distance'].clip(0, 20), ax=axes[1],
            label='Длительные поездки (> 30 мин)', color='#C44E52', fill=True, alpha=0.3)
axes[1].set_title('Распределение расстояния (мили) по классам поездки\n(У длительных поездок существенно больший пробег)')
axes[1].set_xlabel('Расстояние (мили)')
axes[1].set_ylabel('Плотность вероятности')
axes[1].legend()

plt.tight_layout()
plt.savefig("figures/06_hourly_long_trips.png", dpi=300)
plt.close()
print("Сохранен график: figures/06_hourly_long_trips.png")

# Сохраняем расчетные данные в JSON для генерации ноутбука и отчета
analysis_results = {
    'raw_rows': int(raw_count),
    'clean_rows': int(cleaned_count),
    'removed_rows': int(removed_count),
    'removed_pct': float(round(removed_count / raw_count * 100, 2)),
    'anomalies': {
        'negative_duration': int(cond_neg_dur.sum()),
        'huge_duration': int(cond_huge_dur.sum()),
        'zero_distance': int(cond_zero_dist.sum()),
        'huge_distance': int(cond_huge_dist.sum()),
        'gps_errors': int((~cond_geo).sum()),
        'invalid_passengers': int((~cond_passengers).sum()),
        'invalid_fare': int((~cond_fare).sum())
    },
    'class_balance': {
        'class_0_count': int(class_counts[0]),
        'class_1_count': int(class_counts[1]),
        'class_0_pct': float(round(class_props[0], 2)),
        'class_1_pct': float(round(class_props[1], 2)),
        'imbalance_ratio': float(round(imbalance_ratio, 2))
    },
    'vif': df_vif.to_dict(orient='records'),
    'thresholds': df_thresholds.to_dict(orient='records'),
    'stats': stats_df.round(2).to_dict(orient='index')
}

with open("analysis_summary.json", "w", encoding="utf-8") as f:
    json.dump(analysis_results, f, ensure_ascii=False, indent=2)

print("\n=== Все расчеты и графики успешно завершены! Результаты сохранены в analysis_summary.json ===")
