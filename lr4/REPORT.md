# Лабораторная работа №4
# Разработка базовой модели (Baseline) и интеграция платформы трекинга экспериментов (MLflow)

**Дисциплина:** Интеллектуальный анализ данных / Машинное обучение (MLOps)  
**Задача:** Бинарная классификация длительных поездок NYC Yellow Taxi (`is_long_trip`, длительность $> 30$ минут)  
**Платформа трекинга:** Локальный MLflow (`sqlite:///mlflow.db`, эксперимент `nyc_taxi_long_trip_baseline`)

---

## 1. Архитектура решения

Поверх конвейера данных из ЛР3 добавлена 5-я стадия `train` в [`dvc.yaml`](../dvc.yaml):
- **Модуль обучения:** [`src/models/train.py`](../src/models/train.py)
- **Конфигурация:** секция `train` в [`params.yaml`](../params.yaml)
- **Обучающие/тестовые данные:** `data/processed/train.parquet` (776 775 строк) и `data/processed/test.parquet` (194 194 строки), 12 признаков без утечек данных
- **Выходные артефакты:** `models/baseline_model.joblib` (под контролем DVC), `reports/train_metrics.json`, графики в `lr4/figures/`

---

## 2. Сравнение базовых моделей в MLflow

| Модель | ROC-AUC | PR-AUC | F1-score | Precision | Recall | Accuracy | RMSE (prob) | Время (с) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`dummy`** (`most_frequent`) | 0.5000 | 0.0462 | 0.0000 | 0.0000 | 0.0000 | **0.9538** | 0.2149 | 0.09 |
| **`logreg`** (`balanced`) | 0.9461 | 0.5641 | 0.4902 | 0.3429 | 0.8595 | 0.9174 | 0.2666 | 1.02 |
| **`hgb`** (`HistGradientBoosting`, `balanced`) | **0.9696** | **0.7907** | **0.5123** | **0.3573** | **0.9053** | 0.9204 | 0.2413 | 10.94 |

![Сравнение базовых моделей](figures/01_baseline_models_comparison.png)

### Ключевые выводы:
1. **Парадокс точности подтверждён:** `dummy` показывает `Accuracy = 95.38%`, но `F1 = 0.0000` и `Recall = 0.0000`.
2. **Лучшая модель — `HistGradientBoostingClassifier` (`hgb`):** `ROC-AUC = 0.9696`, `PR-AUC = 0.7907`, `Recall = 90.53%`. Модель сохранена в `models/baseline_model.joblib`.
3. **MLflow UI:** для просмотра всех запусков, параметров, графиков и артефактов модели:
   ```bash
   .\.venv\Scripts\mlflow.exe ui --backend-store-uri sqlite:///mlflow.db
   ```
