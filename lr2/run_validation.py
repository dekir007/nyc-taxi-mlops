import os
import sys
import time
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

import great_expectations as gx
import great_expectations.expectations as gxe

# Настройки графиков
sns.set_theme(style='whitegrid', palette='muted')
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['figure.figsize'] = (10, 6)

print("=== Шаг 1: Загрузка выборки данных NYC Taxi ===")
csv_path = "../data/raw/yellow_tripdata_2016-01.csv"
if not os.path.exists(csv_path):
    csv_path = "../yellow_tripdata_2016-01.csv"
if not os.path.exists(csv_path):
    csv_path = "yellow_tripdata_2016-01.csv"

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

sample_size = 1000000
t0 = time.time()
df_raw = pd.read_csv(csv_path, nrows=sample_size, dtype=dtypes)
print(f"Загружено записей: {len(df_raw):,} за {time.time()-t0:.2f} сек")

# Расчет длительности и скорости для сырого батча (базовый расчет без фильтрации)
pickup_dt = pd.to_datetime(df_raw['tpep_pickup_datetime'])
dropoff_dt = pd.to_datetime(df_raw['tpep_dropoff_datetime'])
df_raw['duration_min'] = (dropoff_dt - pickup_dt).dt.total_seconds() / 60.0

# Чтобы не делить на ноль в скорости при duration_min <= 0
safe_duration = df_raw['duration_min'].copy()
safe_duration[safe_duration <= 0] = np.nan
df_raw['speed_kmh'] = (df_raw['trip_distance'] * 1.60934) / (safe_duration / 60.0)

print("\n=== Шаг 2: Инициализация Great Expectations и создание Expectation Suite ===")
context = gx.get_context(mode='ephemeral')
source = context.data_sources.add_pandas('taxi_source')
asset = source.add_dataframe_asset('taxi_asset')
batch_def = asset.add_batch_definition_whole_dataframe('taxi_batch_def')

suite = context.suites.add(gx.ExpectationSuite(name='nyc_taxi_quality_contract'))

# 1. Проверки на отсутствие Null в критических колонках
suite.add_expectation(gxe.ExpectColumnValuesToNotBeNull(column='tpep_pickup_datetime'))
suite.add_expectation(gxe.ExpectColumnValuesToNotBeNull(column='tpep_dropoff_datetime'))
suite.add_expectation(gxe.ExpectColumnValuesToNotBeNull(column='passenger_count'))
suite.add_expectation(gxe.ExpectColumnValuesToNotBeNull(column='trip_distance'))
suite.add_expectation(gxe.ExpectColumnValuesToNotBeNull(column='fare_amount'))

# 2. Перенос выводов EDA: Число пассажиров [1, 6]
suite.add_expectation(gxe.ExpectColumnValuesToBeBetween(column='passenger_count', min_value=1, max_value=6))

# 3. Перенос выводов EDA: Пробег от 0.05 до 60 миль
suite.add_expectation(gxe.ExpectColumnValuesToBeBetween(column='trip_distance', min_value=0.05, max_value=60.0))

# 4. Перенос выводов EDA: Тариф от $2.50 до $250.0
suite.add_expectation(gxe.ExpectColumnValuesToBeBetween(column='fare_amount', min_value=2.50, max_value=250.0))

# 5. Перенос выводов EDA: GPS границы Нью-Йорка
suite.add_expectation(gxe.ExpectColumnValuesToBeBetween(column='pickup_longitude', min_value=-74.25, max_value=-73.70))
suite.add_expectation(gxe.ExpectColumnValuesToBeBetween(column='pickup_latitude', min_value=40.50, max_value=41.00))
suite.add_expectation(gxe.ExpectColumnValuesToBeBetween(column='dropoff_longitude', min_value=-74.25, max_value=-73.70))
suite.add_expectation(gxe.ExpectColumnValuesToBeBetween(column='dropoff_latitude', min_value=40.50, max_value=41.00))

# 6. Перенос выводов EDA: Длительность поездки от 1 до 180 минут
suite.add_expectation(gxe.ExpectColumnValuesToBeBetween(column='duration_min', min_value=1.0, max_value=180.0))

# 7. Перенос выводов EDA: Физическая скорость в городе от 0.5 до 110 км/ч
suite.add_expectation(gxe.ExpectColumnValuesToBeBetween(column='speed_kmh', min_value=0.5, max_value=110.0))

# 8. Перенос выводов EDA: Допустимые идентификаторы и типы оплаты
suite.add_expectation(gxe.ExpectColumnValuesToBeInSet(column='payment_type', value_set=[1, 2, 3, 4, 5, 6]))
suite.add_expectation(gxe.ExpectColumnValuesToBeInSet(column='VendorID', value_set=[1, 2]))

print(f"Контракт данных успешно сформирован! Всего ожиданий в Suite: {len(suite.expectations)}")

validation_def = context.validation_definitions.add(
    gx.ValidationDefinition(name='taxi_validation_def', data=batch_def, suite=suite)
)

print("\n=== Шаг 3: Валидация сырого датасета (Raw Data Validation) ===")
res_raw = validation_def.run(batch_parameters={'dataframe': df_raw})
print(f"Статус валидации сырых данных: {'SUCCESS (PASS)' if res_raw.success else 'FAILED (БЛОКИРОВКА ВЫБОРКИ)'}")

raw_failures = []
for r in res_raw.results:
    col = r.expectation_config.kwargs.get('column', 'table')
    exp_type = r.expectation_config.type
    success = r.success
    unexpected_count = r.result.get('unexpected_count', 0)
    unexpected_pct = r.result.get('unexpected_percent', 0.0)
    partial_examples = r.result.get('partial_unexpected_list', [])[:5]
    
    raw_failures.append({
        'column': col,
        'expectation': exp_type,
        'success': success,
        'unexpected_count': unexpected_count,
        'unexpected_pct': round(unexpected_pct, 3),
        'examples': str(partial_examples)
    })

df_raw_res = pd.DataFrame(raw_failures)
print("\nСводка проверок по сырым данным:")
print(df_raw_res[['column', 'expectation', 'success', 'unexpected_count', 'unexpected_pct']].to_string(index=False))

print("\n=== Шаг 4: Программная очистка данных (Data Cleaning Pipeline) ===")
# Фильтры очистки, строго соответствующие контракту
cond_passenger = (df_raw['passenger_count'] >= 1) & (df_raw['passenger_count'] <= 6)
cond_distance = (df_raw['trip_distance'] >= 0.05) & (df_raw['trip_distance'] <= 60.0)
cond_fare = (df_raw['fare_amount'] >= 2.50) & (df_raw['fare_amount'] <= 250.0)
cond_geo = (
    (df_raw['pickup_longitude'] >= -74.25) & (df_raw['pickup_longitude'] <= -73.70) &
    (df_raw['pickup_latitude'] >= 40.50) & (df_raw['pickup_latitude'] <= 41.00) &
    (df_raw['dropoff_longitude'] >= -74.25) & (df_raw['dropoff_longitude'] <= -73.70) &
    (df_raw['dropoff_latitude'] >= 40.50) & (df_raw['dropoff_latitude'] <= 41.00)
)
cond_duration = (df_raw['duration_min'] >= 1.0) & (df_raw['duration_min'] <= 180.0)
cond_speed = (df_raw['speed_kmh'] >= 0.5) & (df_raw['speed_kmh'] <= 110.0)
cond_vendor = df_raw['VendorID'].isin([1, 2])
cond_payment = df_raw['payment_type'].isin([1, 2, 3, 4, 5, 6])

clean_mask = (
    cond_passenger & cond_distance & cond_fare & cond_geo &
    cond_duration & cond_speed & cond_vendor & cond_payment
)

df_clean = df_raw[clean_mask].copy()
removed_rows = len(df_raw) - len(df_clean)
print(f"Отфильтровано невалидных строк: {removed_rows:,} ({removed_rows/len(df_raw)*100:.2f}%)")
print(f"Сохранено очищенных строк: {len(df_clean):,} ({len(df_clean)/len(df_raw)*100:.2f}%)")

print("\n=== Шаг 5: Валидация очищенного датасета (Clean Data Validation) ===")
res_clean = validation_def.run(batch_parameters={'dataframe': df_clean})
print(f"Статус валидации очищенных данных: {'SUCCESS (PASS) - ДОПУЩЕНО В МОДЕЛИ' if res_clean.success else 'FAILED'}")

clean_failures = []
for r in res_clean.results:
    col = r.expectation_config.kwargs.get('column', 'table')
    exp_type = r.expectation_config.type
    success = r.success
    unexpected_count = r.result.get('unexpected_count', 0)
    unexpected_pct = r.result.get('unexpected_percent', 0.0)
    
    clean_failures.append({
        'column': col,
        'expectation': exp_type,
        'success': success,
        'unexpected_count': unexpected_count,
        'unexpected_pct': round(unexpected_pct, 3)
    })

df_clean_res = pd.DataFrame(clean_failures)
print("\nСводка проверок по очищенным данным:")
print(df_clean_res[['column', 'expectation', 'success', 'unexpected_count', 'unexpected_pct']].to_string(index=False))

print("\n=== Шаг 6: Построение и сохранение графиков ===")
os.makedirs("figures", exist_ok=True)

# 1. График числа нарушений по признакам в сырых данных
df_failed = df_raw_res[~df_raw_res['success']].copy().sort_values(by='unexpected_count', ascending=True)

plt.figure(figsize=(10, 6))
bars = plt.barh(df_failed['column'], df_failed['unexpected_count'], color='#C44E52')
plt.title('Количество нарушений контракта данных в сырой выборке (1 000 000 строк)', fontsize=13, pad=15)
plt.xlabel('Количество бракованных строк (unexpected count)')
plt.ylabel('Проверяемый признак')

for bar in bars:
    w = bar.get_width()
    pct = (w / len(df_raw)) * 100
    plt.text(w + 150, bar.get_y() + bar.get_height()/2, f'{int(w):,} ({pct:.2f}%)', va='center', fontsize=10)

plt.xlim(0, max(df_failed['unexpected_count']) * 1.25)
plt.tight_layout()
plt.savefig("figures/01_validation_failures_bar.png", dpi=300)
plt.close()
print("Сохранен график: figures/01_validation_failures_bar.png")

# 2. График сравнения статусов тестов: Raw vs Clean
test_compare = pd.DataFrame({
    'Набор данных': ['Сырые данные (Raw)', 'Очищенные данные (Clean)'],
    'Пройдено проверок': [(df_raw_res['success']).sum(), (df_clean_res['success']).sum()],
    'Провалено проверок': [(~df_raw_res['success']).sum(), (~df_clean_res['success']).sum()]
})

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Столбчатая диаграмма тестов
test_compare.plot(x='Набор данных', y=['Пройдено проверок', 'Провалено проверок'], kind='bar',
                  stacked=True, color=['#55A868', '#C44E52'], ax=axes[0], rot=0)
axes[0].set_title('Результаты прогона набора ожиданий (15 проверок)', fontsize=12)
axes[0].set_ylabel('Количество ожиданий')
axes[0].legend(loc='center right')
for p in axes[0].patches:
    h = p.get_height()
    if h > 0:
        axes[0].annotate(f'{int(h)}', (p.get_x() + p.get_width()/2., p.get_y() + h/2.),
                         ha='center', va='center', color='white', fontweight='bold')

# Круговая диаграмма брака в строках
axes[1].pie([len(df_clean), removed_rows], labels=[f'Валидные данные\n{len(df_clean):,} ({len(df_clean)/len(df_raw)*100:.1f}%)',
                                                    f'Отсеянный брак\n{removed_rows:,} ({removed_rows/len(df_raw)*100:.1f}%)'],
            colors=['#55A868', '#C44E52'], explode=[0, 0.1], autopct='%1.1f%%', startangle=140)
axes[1].set_title('Доля отсеянных строк после применения контракта данных', fontsize=12)

plt.tight_layout()
plt.savefig("figures/02_raw_vs_clean_validation.png", dpi=300)
plt.close()
print("Сохранен график: figures/02_raw_vs_clean_validation.png")

# Сохранение итогов в JSON
summary = {
    'sample_size': len(df_raw),
    'clean_size': len(df_clean),
    'removed_rows': removed_rows,
    'removed_pct': round(removed_rows / len(df_raw) * 100, 2),
    'raw_success': bool(res_raw.success),
    'clean_success': bool(res_clean.success),
    'total_expectations': len(suite.expectations),
    'raw_passed_expectations': int((df_raw_res['success']).sum()),
    'raw_failed_expectations': int((~df_raw_res['success']).sum()),
    'clean_passed_expectations': int((df_clean_res['success']).sum()),
    'clean_failed_expectations': int((~df_clean_res['success']).sum()),
    'raw_results': df_raw_res.to_dict(orient='records'),
    'clean_results': df_clean_res.to_dict(orient='records')
}

with open("validation_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

print("\n=== Выполнение успешно завершено! Данные сохранены в validation_summary.json ===")
