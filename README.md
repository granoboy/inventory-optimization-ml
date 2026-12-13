# Прогнозирование спроса и управление запасами автозапчастей

Учебный прототип ВКР: подбор уровня сервиса II рода (УС2) для связки SKU + склад с помощью CatBoost. Предназначен для аналитиков товарных запасов и проверки подхода к ML-оптимизации. Предусмотрены открытый демонстрационный сценарий на синтетических данных и отдельный исследовательский сценарий на закрытом снимке реальных данных; на выходе — рекомендации УС2 и сравнение методов в CSV.

**Статус:** исследовательский прототип, не промышленная ИС. Расчётные кривые ForecastNOW импортируются из отчётов; рекомендации не применяются автоматически. Открытый Quick Start использует только синтетические данные.

## Quick Start
Python 3.11, Git, виртуальное окружение. Выполнить из корня скачанного или клонированного репозитория.

macOS / Linux:
```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m src.pipeline
python -m pytest -q
```
Windows PowerShell:
```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip check
.venv\Scripts\python.exe -m src.pipeline
.venv\Scripts\python.exe -m pytest -q
```
## Ожидаемый результат
`Saved reports for 60 SKU-warehouse pairs to reports`
- `reports/us2_recommendations.csv` — 60 рекомендаций в диапазоне 70–99%.
- `reports/model_comparison.csv` — три метода: условные заводские настройки, упрощённая ручная аппроксимация и CatBoost.

## Методика
ОТЗ — оптимальный товарный запас. Метка УС2 выбирается по ближайшему к целевому ОТЗ значению синтетической кривой. Модель использует характеристики SKU и целевой ОТЗ, но не саму кривую. Обучение: ранний срез 240 SKU; тест: поздний срез 60 других SKU. Метрики: MAE УС2 (п.п.), доля ошибок не более 1 п.п., средняя относительная ошибка ОТЗ (%). Последняя рассчитывается по синтетической кривой, а не по фактическому уровню сервиса.

## Структура
```text
 data/raw/       исходный демонстрационный CSV
 data/README.md  описание данных
 src/            генерация, признаки, обучение, оценка, pipeline
 notebooks/      исследовательский ноутбук
 reports/        демонстрационные результаты
 tests/          тест основного сценария
 docs/           архитектура и ограничения
 .github/        автоматическая проверка
```
## Воспроизведение
Данные включены в репозиторий. Для повторной генерации: `python -m src.generate_data`. Затем `python -m src.pipeline`. Версии прямых зависимостей зафиксированы в requirements.txt; транзитивные зависимости не зафиксированы. Ноутбук необязателен для запуска.

## Данные, безопасность и лицензия
См. [описание данных](data/README.md) и [архитектуру](docs/architecture.md). Не загружайте корпоративные данные, пароли или токены. Лицензия MIT. Вопросы и ошибки — через Issues этого репозитория.

## Загрузка и подготовка реальных данных

Реализованы модули загрузки исходных данных в DuckDB,
проверки их целостности и формирования рабочего слоя.

Подробное описание архитектуры, структуры данных,
конфигурации и порядка запуска приведено
в [технической документации](docs/data_pipeline.md).

Коммерческие данные не публикуются.
Автоматизированное тестирование выполняется
на синтетических данных.

### Восстановление дневных временных рядов

Модуль формирования непрерывных дневных рядов продаж
и свободных товарных остатков:

- [Описание алгоритма и технической реализации](docs/time_series.md)
- `src/time_series.py` — программная реализация;
- `tests/test_time_series.py` — автоматизированные тесты.

Запуск:

    python -m src.time_series


### Предобработка спроса

Модуль `src/demand_preprocessing.py` классифицирует дефицитные
дни по скользящему среднему и формирует восстановленный ряд
фиксированной длины (30 дней на месяц анализа).
Подробности и ограничения: [Предобработка спроса](docs/demand_preprocessing.md).

После изменения даты или глубины истории сначала выполняется:

    python -m src.time_series
    python -m src.demand_preprocessing
    python -m pytest -q

### Фильтрация выбросов

Модуль `src/outlier_filtering.py` ограничивает верхние значения
восстановленного ряда продаж на основе параметров SKU, сохраняя
исходные наблюдения. Описание: [Фильтрация выбросов](docs/outlier_filtering.md).

После восстановления спроса:

    python -m src.outlier_filtering
    python -m pytest -q

### Учёт понедельной сезонности

Модуль `src/seasonality.py` нормализует восстановленные и
отфильтрованные ряды по недельным коэффициентам и рассчитывает
характеристики сезонности горизонта прогнозирования.
Описание: [Учёт сезонности](docs/seasonality.md).

После фильтрации выбросов:

    python -m src.seasonality
    python -m pytest -q

### Проверка пригодности для сбора кривых УС2–ОТЗ

Модуль `src/demand_eligibility.py` формирует основной и резервный
пулы кандидатов для ручного сбора отчётов с учётом достаточности
истории и актуальности продаж.
Описание: [Проверка достаточности спроса](docs/demand_eligibility.md).

После обработки сезонности:

    python -m src.demand_eligibility
    python -m pytest -q

### Пространство признаков для отбора SKU

Модуль `src/sku_features.py` формирует численные характеристики
подготовленного спроса и горизонта покрытия по основному и
резервному пулам. Описание: [Пространство признаков](docs/sku_features.md).

    python -m src.sku_features
    python -m pytest -q

### Последовательный отбор SKU для сбора кривых

Модуль `src/sku_selection.py` масштабирует признаки и строит
вложенную последовательность представителей с обязательным
покрытием групп. Описание: [Отбор SKU](docs/sku_selection.md).

    python -m src.sku_selection
    python -m pytest -q

Рейтинг и диагностика сохраняются локально в reports/private/.

## ForecastNOW curve modeling and stock correction

The implemented prototype includes:

- Import and validation of FN demand forecast reports.
- Reconstruction of OTZ–US2 curves.
- SKU-grouped model development and learning experiments.
- Statistical baselines and hybrid CatBoost models.
- Independent validation on a separate control sample.
- Independent historical target stock assessment.
- Estimation of shortage and persistent excess stock.
- Generation of US2 adjustment recommendations.

### Experimental results

- Historical records: 23,051,755.
- Working SKU population: 43,189.
- Development curves: 372.
- Independent control curves: 100.
- Primary model: hybrid_operating.
- Control MAE in the US2 range of 70–99%:
  3.7494 percentage points.
- Frozen-snapshot forecast start: 2027-03-15 (history end: 2026-12-04).
- Experimental decision deadband: 1 percentage point.
- Predicted SKU–warehouse pairs: 17,540.
- Recommended US2 decreases: 1,497.
- Recommended US2 increases: 778.
- Successful inverse OTZ estimates: 2,168 of 2,275 recommendations.
- Automated tests: 365 passed, 7 subtests passed.

Reproduce the conditional snapshot experiment with:

    python -m src.march_economic_experiment

See [economic experiment methodology](docs/march_economic_experiment.md).
The default operational correction module is unchanged; commercial economic
outputs are saved locally, not published.

### Limitations

The model was developed using March forecast curves.
Operational recommendations outside the development
feature ranges are blocked.

Estimated actual US2 is an independent approximation
based on historical sales and stock availability.

Recommendations are generated for decision support only.
The prototype does not modify ForecastNOW parameters.

Economic effects require subsequent operational validation.

Detailed methodology and experiment descriptions are
available in the docs/ directory.

Private business data, FN reports, trained model files,
and operational recommendations are not published.
