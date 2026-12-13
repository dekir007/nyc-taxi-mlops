# Лабораторная работа №5
# Автоматизация контроля качества и непрерывной интеграции (CI пайплайн)

**Дисциплина:** Интеллектуальный анализ данных / Машинное обучение (MLOps)  
**Платформа CI:** GitHub Actions (`.github/workflows/ci.yml`)  
**Инструменты контроля качества:** Ruff (`ruff check src tests`), Pytest (`pytest -v`), Great Expectations (`tests/test_data_contract.py`)

---

## 1. Архитектура CI-пайплайна

При каждом `push` и `pull_request` в ветки `master` и `main` автоматически запускается workflow **`MLOps CI Pipeline`** (`.github/workflows/ci.yml`) на `ubuntu-latest` (Python 3.13):

1. Установка облегчённых зависимостей из [`requirements-ci.txt`](../requirements-ci.txt).
2. **Линтер кода:** `ruff check src tests` (правила `E`, `F`, `I`, `W`, `B` в [`pyproject.toml`](../pyproject.toml)).
3. **Автотесты (`pytest -v`):**
   - [`tests/test_pipeline.py`](../tests/test_pipeline.py) — юнит-тесты очистки аномалий, `haversine_dist` и исключения утечек данных;
   - [`tests/test_train.py`](../tests/test_train.py) — юнит-тесты моделей и метрик;
   - [`tests/test_data_contract.py`](../tests/test_data_contract.py) — тесты контракта качества данных из ЛР2 (блокировка грязного батча и 16/16 PASS на очищенном батче).

Для локальной эмуляции CI перед коммитом добавлен скрипт [`scripts/run_ci_local.ps1`](../scripts/run_ci_local.ps1).

![Схема CI-пайплайна](figures/01_ci_pipeline_flow.png)

---

## 2. Результаты проверок

- **`ruff check src tests`:** `All checks passed!` (0 ошибок; 3 ошибки сортировки импортов исправлены через `--fix`).
- **`pytest -v`:** **10 passed in 30.94s** (все тесты предобработки, обучения и контракта данных Great Expectations пройдены).
