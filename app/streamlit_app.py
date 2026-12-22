"""Русскоязычный интерфейс Streamlit для имитационной модели.

Запуск из корня проекта:
    streamlit run app/streamlit_app.py

Интерфейс состоит из вкладок: «Сеть», «Прогноз», «Настройки», «Запуск»,
«Результаты» и «Один повтор». Одна кнопка «Запустить» на вкладке «Запуск»
считает сразу основной расчёт и анализ чувствительности, а вкладка
«Результаты» показывает и то, и другое. Вся математика и подготовка таблиц
вынесены в app/ui_data.py и модули ядра src/, здесь только отображение
и хранение состояния сессии.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib

# Agg нужен, чтобы графики рисовались и в браузере, и в тестах без экрана.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

_APP_DIR = Path(__file__).resolve().parent
_SRC_DIR = _APP_DIR.parent / "src"
for _path in (_SRC_DIR, _APP_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import ui_data

import config
from demo_data import build_demo_model
from sensitivity import (
    SENSITIVITY_COMBINATION_COLUMN,
    SENSITIVITY_MEAN_COLUMN,
    SENSITIVITY_PARAMETER_COLUMN,
    SENSITIVITY_PARAMETER_K1,
    SENSITIVITY_PARAMETER_K2,
    SENSITIVITY_VALUE_COLUMN,
    run_sensitivity,
)
from simulation import (
    Combination,
    MethodsConfig,
    SimulationResults,
    run_simulation,
)
from structures import DemandForecast, Network
from validation import ValidationError

# Ключи состояния сессии: в одном месте, чтобы не опечататься в разных вкладках.
RESOURCES_KEY = "resources_df"
PRODUCTS_KEY = "products_df"
INCIDENCE_KEY = "incidence_df"
NU_KEY = "nu_df"
SIGMA_KEY = "sigma_df"
METHODS_KEY = "selected_methods"
OPTIMIZERS_KEY = "selected_optimizers"
EMSR_KEY = "selected_emsr"
REPLICATIONS_KEY = "replications"
SEED_KEY = "seed"
RESULT_KEY = "results"
RESULT_SIGNATURE_KEY = "result_signature"
SINGLE_VIEW_KEY = "single_view"
# Сценарий спроса, под который генерируется прогноз на вкладке «Прогноз»
# и подбирается автопрогноз нового продукта на вкладке «Сеть».
DEMAND_SCENARIO_KEY = "demand_scenario"
# Модель реального спроса и расчёт чувствительности.
REAL_DEMAND_K1_KEY = "real_demand_k1"
REAL_DEMAND_K2_KEY = "real_demand_k2"
SENSITIVITY_RESULT_KEY = "sensitivity_results"
SENSITIVITY_SIGNATURE_KEY = "sensitivity_signature"
# Связка «оптимизатор + правило EMSR» для кривых чувствительности. Задаётся
# на вкладке «Настройки» и не зависит от комбинаций основного расчёта.
SENSITIVITY_OPTIMIZER_KEY = "sensitivity_optimizer"
SENSITIVITY_EMSR_KEY = "sensitivity_emsr"
# Выбор комбинации, номера повтора, среза и рейса блока лимитов, а также
# фильтры журнала на вкладке «Один повтор».
SINGLE_COMBINATION_SELECT_KEY = "single_combination_select"
SINGLE_REPLICATION_NUMBER_KEY = "single_replication_number"
SINGLE_WINDOW_SELECT_KEY = "single_window_select"
SINGLE_FLIGHT_SELECT_KEY = "single_flight_select"
SINGLE_LOG_PRODUCT_FILTER_KEY = "single_log_product_filter"
SINGLE_LOG_DECISION_FILTER_KEY = "single_log_decision_filter"
EDITOR_VERSION_KEY = "editor_version"
INITIALIZED_KEY = "ui_initialized"

PRODUCT_COLUMN = ui_data.PRODUCT_NAME_COLUMN
RESOURCE_COLUMN = ui_data.RESOURCE_NAME_COLUMN


def _relabel_product_table(
    table: pd.DataFrame,
    product_names: list[str],
) -> pd.DataFrame:
    """Переименовывает строки таблицы продуктов по позиции.

    Входы:
        table: таблица с первым столбцом «Продукт» и строками продуктов.
        product_names: актуальные имена продуктов.
    Выходы:
        Копия таблицы с обновлёнными именами; если число строк не совпадает,
        возвращается исходная таблица без изменений.
    """
    result = table.copy()
    if len(result) != len(product_names) or PRODUCT_COLUMN not in result.columns:
        return result
    result[PRODUCT_COLUMN] = product_names
    return result


def _load_model_into_state(
    network: Network,
    forecast: DemandForecast,
) -> None:
    """Загружает сеть и прогноз в таблицы сессии.

    Входы:
        network, forecast: модель.
    Выходы:
        None. Увеличивает версию редакторов, чтобы Streamlit пересоздал
        таблицы с новыми данными.
    """
    resources, products, incidence = ui_data.network_to_tables(network)
    nu_df, sigma_df = ui_data.forecast_to_tables(network, forecast)
    st.session_state[RESOURCES_KEY] = resources
    st.session_state[PRODUCTS_KEY] = products
    st.session_state[INCIDENCE_KEY] = incidence
    st.session_state[NU_KEY] = nu_df
    st.session_state[SIGMA_KEY] = sigma_df
    st.session_state[EDITOR_VERSION_KEY] = (
        int(st.session_state.get(EDITOR_VERSION_KEY, 0)) + 1
    )
    st.session_state.pop(SINGLE_VIEW_KEY, None)


def _initialize_state() -> None:
    """Один раз заполняет состояние сессии демо-сетью и настройками.

    Входы: нет.
    Выходы: None (меняет st.session_state).
    """
    if st.session_state.get(INITIALIZED_KEY, False):
        return
    network, forecast = build_demo_model()
    _load_model_into_state(network, forecast)
    st.session_state[METHODS_KEY] = list(config.DEFAULT_COMPARED_METHODS)
    st.session_state[OPTIMIZERS_KEY] = list(config.ALL_OPTIMIZERS)
    st.session_state[EMSR_KEY] = list(config.ALL_EMSR_RULES)
    st.session_state[REPLICATIONS_KEY] = config.DEFAULT_REPLICATIONS
    st.session_state[SEED_KEY] = ui_data.DEFAULT_UI_SEED
    st.session_state[DEMAND_SCENARIO_KEY] = config.DEFAULT_DEMAND_SCENARIO
    st.session_state[REAL_DEMAND_K1_KEY] = float(config.DEFAULT_REAL_DEMAND_K1)
    st.session_state[REAL_DEMAND_K2_KEY] = float(config.DEFAULT_REAL_DEMAND_K2)
    st.session_state[SENSITIVITY_OPTIMIZER_KEY] = config.DEFAULT_SENSITIVITY_OPTIMIZER
    st.session_state[SENSITIVITY_EMSR_KEY] = config.DEFAULT_SENSITIVITY_EMSR_RULE
    st.session_state[INITIALIZED_KEY] = True


def _conditional_widget_defaults() -> dict[str, object]:
    """Возвращает значения по умолчанию виджетов, которые видны не всегда.

    Часть виджетов показывается только в подходящем режиме: переключатель
    сценария спроса — только когда готова сеть, выбор повтора и фильтры
    журнала — только когда есть что показать. Streamlit удаляет ключ
    скрытого виджета из состояния сессии, поэтому значение такого ключа
    может отсутствовать. Здесь собраны запасные значения для безопасного
    чтения и для восстановления (см. _keep_conditional_widget_values).

    Входы: нет.
    Выходы:
        dict: ключ виджета → значение, которое используется, если ключа нет
        в состоянии сессии.
    """
    return {
        DEMAND_SCENARIO_KEY: config.DEFAULT_DEMAND_SCENARIO,
        SINGLE_COMBINATION_SELECT_KEY: 0,
        SINGLE_REPLICATION_NUMBER_KEY: 1,
        SINGLE_WINDOW_SELECT_KEY: 0,
        SINGLE_FLIGHT_SELECT_KEY: 0,
        SINGLE_LOG_PRODUCT_FILTER_KEY: ui_data.LOG_ALL_LABEL,
        SINGLE_LOG_DECISION_FILTER_KEY: ui_data.request_log_decisions()[0],
    }


def _conditional_value(key: str) -> object:
    """Читает значение условного виджета, не падая на скрытом ключе.

    Входы:
        key: ключ виджета из _conditional_widget_defaults.
    Выходы:
        Значение из st.session_state, а если ключа нет (виджет скрыт в
        прошлом проходе) — запасное значение по умолчанию.
    """
    return st.session_state.get(key, _conditional_widget_defaults()[key])


def _keep_conditional_widget_values() -> None:
    """Сохраняет значения условно показываемых виджетов между проходами.

    Особенность Streamlit: значение виджета с key живёт в st.session_state
    только пока виджет отрисован в текущем проходе. Если виджет скрыт
    (например, поле матрицы при переключении на другой способ ввода),
    Streamlit в конце прохода удаляет его ключ. Тогда следующий
    проход, который читает это значение для расчёта, падает с KeyError,
    а вернувшись в прежний режим, пользователь видит значение по умолчанию
    вместо своего.

    Чтобы значения не терялись, в начале каждого прохода переписываем их
    как обычные значения сессии (до отрисовки любых виджетов). Публичное
    значение переживает скрытие виджета, а когда виджет снова отрисован,
    Streamlit берёт его из состояния сессии.

    Входы: нет.
    Выходы: None (меняет st.session_state).
    """
    for key, default in _conditional_widget_defaults().items():
        st.session_state[key] = st.session_state.get(key, default)


def _editor_key(prefix: str) -> str:
    """Возвращает ключ data_editor с учётом версии пересоздания таблиц.

    Входы:
        prefix: короткое имя таблицы.
    Выходы:
        str — уникальный ключ виджета.
    """
    version = int(st.session_state.get(EDITOR_VERSION_KEY, 0))
    return f"{prefix}_editor_{version}"


def _product_names_from_state() -> list[str]:
    """Читает имена продуктов из таблицы продуктов в состоянии сессии.

    Входы: нет.
    Выходы:
        list[str] — имена без пробелов по краям.
    """
    products_df = st.session_state[PRODUCTS_KEY]
    if PRODUCT_COLUMN not in products_df.columns:
        return []
    return [str(value).strip() for value in products_df[PRODUCT_COLUMN]]


def _network_table_counts() -> tuple[int, int]:
    """Возвращает число строк ресурсов и продуктов в таблицах сессии.

    Входы: нет.
    Выходы:
        (число ресурсов, число продуктов).
    """
    resources_df = st.session_state.get(RESOURCES_KEY)
    products_df = st.session_state.get(PRODUCTS_KEY)
    resource_count = len(resources_df) if isinstance(resources_df, pd.DataFrame) else 0
    product_count = len(products_df) if isinstance(products_df, pd.DataFrame) else 0
    return resource_count, product_count


def _network_is_ready() -> bool:
    """Проверяет, что в сети есть хотя бы один ресурс и один продукт.

    Входы: нет.
    Выходы:
        bool — True, если можно показывать расчёты и запускать симуляцию.
    """
    resource_count, product_count = _network_table_counts()
    return resource_count > 0 and product_count > 0


def _network_is_completely_empty() -> bool:
    """Проверяет, что в таблицах сети нет ни ресурсов, ни продуктов.

    Входы: нет.
    Выходы:
        bool — True для полностью пустой сети.
    """
    resource_count, product_count = _network_table_counts()
    return resource_count == 0 and product_count == 0


def _aligned_incidence_from_state() -> pd.DataFrame:
    """Возвращает матрицу A с заголовками продуктов по таблице продуктов.

    Столбцы сопоставляются по позиции, как в network_from_tables, поэтому
    переименование продукта не требует правки заголовков A.

    Входы: нет (читает состояние сессии).
    Выходы:
        pd.DataFrame «Ресурс» + столбцы продуктов.
    """
    incidence_df = st.session_state[INCIDENCE_KEY].copy()
    product_names = _product_names_from_state()
    if incidence_df.shape[1] - 1 == len(product_names):
        incidence_df.columns = [RESOURCE_COLUMN] + product_names
    return incidence_df


def _network_from_state() -> Network:
    """Собирает и проверяет сеть из таблиц состояния сессии.

    Входы: нет.
    Выходы:
        Network — проверенная сеть (ресурсы, продукты, C, r, A).
    Исключения:
        ValidationError: таблицы сети не согласованы или нарушают инварианты.
    """
    return ui_data.network_from_tables(
        st.session_state[RESOURCES_KEY],
        st.session_state[PRODUCTS_KEY],
        _aligned_incidence_from_state(),
    )


def _model_from_state() -> tuple[Network, DemandForecast]:
    """Собирает и проверяет модель из таблиц состояния сессии.

    Входы: нет.
    Выходы:
        (network, forecast) — проверенная validate_model модель.
    Исключения:
        ValidationError: таблицы не согласованы или нарушают инварианты.
    """
    network = _network_from_state()
    product_names = list(network.product_names)
    nu_df = _relabel_product_table(
        st.session_state[NU_KEY], product_names
    )
    sigma_df = _relabel_product_table(
        st.session_state[SIGMA_KEY], product_names
    )
    forecast = ui_data.forecast_from_tables(network, nu_df, sigma_df)
    return network, forecast


def _demand_params_from_state():
    """Собирает и проверяет коэффициенты реального спроса k1 и k2.

    Входы: нет.
    Выходы:
        RealDemandParams — проверенные k1 и k2 из виджетов вкладки «Настройки».
    Исключения:
        ValidationError: значения вне допустимых границ.
    """
    k1 = float(
        st.session_state.get(REAL_DEMAND_K1_KEY, config.DEFAULT_REAL_DEMAND_K1)
    )
    k2 = float(
        st.session_state.get(REAL_DEMAND_K2_KEY, config.DEFAULT_REAL_DEMAND_K2)
    )
    params = ui_data.RealDemandParams(k1=k1, k2=k2)
    params.validate()
    return params


def _combinations_from_state():
    """Собирает выбранные комбинации методов из состояния сессии.

    Входы: нет.
    Выходы:
        list[Combination] в каноническом порядке.
    Исключения:
        ValidationError: не выбран метод или не хватает оптимизаторов/EMSR.
    """
    return ui_data.build_combinations(
        st.session_state[OPTIMIZERS_KEY],
        st.session_state[EMSR_KEY],
        st.session_state[METHODS_KEY],
    )


def _store_after_model_change(
    network: Network,
    forecast: DemandForecast,
) -> None:
    """Сохраняет модель после add/remove и пересоздаёт таблицы интерфейса.

    Входы:
        network, forecast: изменённая модель.
    Выходы:
        None. Увеличивает версию редакторов; вызывающий код делает rerun.
    """
    resources, products, incidence = ui_data.network_to_tables(network)
    nu_df, sigma_df = ui_data.forecast_to_tables(network, forecast)
    st.session_state[RESOURCES_KEY] = resources
    st.session_state[PRODUCTS_KEY] = products
    st.session_state[INCIDENCE_KEY] = incidence
    st.session_state[NU_KEY] = nu_df
    st.session_state[SIGMA_KEY] = sigma_df
    st.session_state[EDITOR_VERSION_KEY] = (
        int(st.session_state.get(EDITOR_VERSION_KEY, 0)) + 1
    )
    st.session_state.pop(SINGLE_VIEW_KEY, None)


def _clear_network_in_state() -> None:
    """Полностью очищает сеть и прогноз.

    Результаты последнего запуска не удаляются: их подпись перестаёт
    совпадать с подписью пустой сети, поэтому интерфейс помечает результаты
    устаревшими. Пустая сеть остаётся валидной для чтения таблиц, чтобы
    вкладки не падали и показывали подсказку.

    Входы: нет.
    Выходы:
        None. Меняет st.session_state и увеличивает версию редакторов.
    """
    number_of_windows = len(config.DCP_NAMES)
    empty_network = Network(
        resource_names=[],
        product_names=[],
        C=np.zeros((0,), dtype=int),
        r=np.zeros((0,), dtype=float),
        A=np.zeros((0, 0), dtype=int),
    )
    empty_forecast = DemandForecast(
        nu=np.zeros((number_of_windows, 0), dtype=float),
        sigma=np.zeros((number_of_windows, 0), dtype=float),
    )
    resources, products, incidence = ui_data.network_to_tables(empty_network)
    nu_df, sigma_df = ui_data.forecast_to_tables(empty_network, empty_forecast)
    st.session_state[RESOURCES_KEY] = resources
    st.session_state[PRODUCTS_KEY] = products
    st.session_state[INCIDENCE_KEY] = incidence
    st.session_state[NU_KEY] = nu_df
    st.session_state[SIGMA_KEY] = sigma_df
    # Убираем выбранные ранее индексы ресурсов, чтобы виджет не ссылался
    # на уже несуществующие строки.
    st.session_state.pop("new_product_resources_input", None)
    st.session_state[EDITOR_VERSION_KEY] = (
        int(st.session_state.get(EDITOR_VERSION_KEY, 0)) + 1
    )
    st.session_state.pop(SINGLE_VIEW_KEY, None)


def _safe_run_signature() -> str | None:
    """Пытается посчитать подпись текущих настроек, не падая на ошибках.

    Входы: нет.
    Выходы:
        str — SHA-256 подпись или None, если таблицы сейчас невалидны.
    """
    try:
        network, forecast = _model_from_state()
        combinations = _combinations_from_state()
        demand_params = _demand_params_from_state()
        replications = int(
            st.session_state.get(REPLICATIONS_KEY, config.DEFAULT_REPLICATIONS)
        )
        seed = int(st.session_state.get(SEED_KEY, ui_data.DEFAULT_UI_SEED))
        return ui_data.build_run_signature(
            network,
            forecast,
            combinations,
            replications,
            seed,
            demand_params,
        )
    except ValidationError:
        return None


def _sensitivity_combinations() -> list[Combination]:
    """Собирает связку «оптимизатор + правило EMSR» для графиков чувствительности.

    Входы: нет.
    Выходы:
        list[Combination] — две комбинации с выбранной на вкладке «Настройки»
        связкой: 1DCP (лимиты считаются один раз на старте) и 4DCP (пересчёт
        на каждом срезе DCP). FCFS добавляет сам run_sensitivity.
    """
    optimizer_name = str(
        st.session_state.get(
            SENSITIVITY_OPTIMIZER_KEY, config.DEFAULT_SENSITIVITY_OPTIMIZER
        )
    )
    emsr_name = str(
        st.session_state.get(SENSITIVITY_EMSR_KEY, config.DEFAULT_SENSITIVITY_EMSR_RULE)
    )
    return [
        Combination(config.METHOD_ONE_SHOT, optimizer_name, emsr_name),
        Combination(config.METHOD_REOPT_EACH_DCP, optimizer_name, emsr_name),
    ]


def _sensitivity_signature() -> str:
    """Считает подпись текущих настроек расчёта чувствительности.

    Входы: нет.
    Выходы:
        str — SHA-256 подпись: модель, связка для графиков, сетки k1 и k2 из
        config, число повторов на точку и базовый seed.
    Исключения:
        ValidationError: таблицы модели сейчас не проходят проверку.
    """
    network, forecast = _model_from_state()
    return ui_data.build_sensitivity_signature(
        network,
        forecast,
        _sensitivity_combinations(),
        list(config.SENSITIVITY_K1_GRID),
        list(config.SENSITIVITY_K2_GRID),
        int(config.SENSITIVITY_REPLICATIONS_PER_POINT),
        int(st.session_state.get(SEED_KEY, ui_data.DEFAULT_UI_SEED)),
    )


def _safe_sensitivity_signature() -> str | None:
    """Пытается посчитать подпись чувствительности, не падая на ошибках.

    Входы: нет.
    Выходы:
        str — SHA-256 подпись или None, если таблицы модели сейчас невалидны.
    """
    try:
        return _sensitivity_signature()
    except ValidationError:
        return None


def _stored_results_are_stale() -> bool:
    """Проверяет, устарел ли сохранённый запуск относительно текущих настроек.

    Устаревание считается отдельно для основного расчёта и для
    чувствительности: они зависят от разных наборов настроек (у основного
    расчёта свои комбинации и коэффициенты k1/k2, у чувствительности — своя
    связка). Если сохранённого результата нет, он не может быть устаревшим.

    Входы: нет.
    Выходы:
        bool — True, если подпись сохранённого результата не совпадает с
        подписью текущих настроек.
    """
    main_results = st.session_state.get(RESULT_KEY)
    main_is_stale = main_results is not None and (
        _safe_run_signature() != st.session_state.get(RESULT_SIGNATURE_KEY)
    )
    sensitivity_table = st.session_state.get(SENSITIVITY_RESULT_KEY)
    sensitivity_is_stale = sensitivity_table is not None and (
        _safe_sensitivity_signature() != st.session_state.get(SENSITIVITY_SIGNATURE_KEY)
    )
    return main_is_stale or sensitivity_is_stale


def _products_key_suffix() -> str:
    """Короткий стабильный суффикс ключа виджета по именам продуктов.

    Входы: нет.
    Выходы:
        str — суффикс, меняющийся при переименовании или добавлении
        продуктов, чтобы таблицы прогноза перерисовались.
    """
    return str(abs(hash(tuple(_product_names_from_state()))))


def _render_network_source_controls() -> None:
    """Рисует кнопки загрузки демо-сети и очистки сети.

    Входы: нет.
    Выходы: None. При нажатии меняет таблицы сессии и делает rerun.
    """
    st.subheader("Загрузка сети")
    st.write(
        "Можно загрузить демонстрационную сеть авиакомпании "
        "или очистить текущую сеть."
    )
    with st.expander("Демо-сеть", expanded=False):
        col_demo, col_clear = st.columns(2)
        with col_demo:
            if st.button("Загрузить демо-сеть", key="load_demo_button"):
                network, forecast = build_demo_model()
                _load_model_into_state(network, forecast)
                st.rerun()
        with col_clear:
            if st.button("Очистить сеть", key="clear_network_button"):
                _clear_network_in_state()
                st.rerun()


def _render_network_editors() -> None:
    """Рисует редактируемые таблицы ресурсов, продуктов и матрицы A.

    Входы: нет.
    Выходы: None (сохраняет отредактированные таблицы в состояние сессии).
    """
    st.subheader("Рейсы и их вместимость (C)")
    resources_df = st.data_editor(
        st.session_state[RESOURCES_KEY],
        key=_editor_key("resources"),
        num_rows="fixed",
        column_config={
            RESOURCE_COLUMN: st.column_config.TextColumn("Ресурс"),
            ui_data.CAPACITY_COLUMN: st.column_config.NumberColumn(
                "Вместимость (C)", min_value=0, step=1, format="%d"
            ),
        },
    )
    st.session_state[RESOURCES_KEY] = resources_df

    st.subheader("Продукты и их цены r")
    products_df = st.data_editor(
        st.session_state[PRODUCTS_KEY],
        key=_editor_key("products"),
        num_rows="fixed",
        column_config={
            PRODUCT_COLUMN: st.column_config.TextColumn("Продукт"),
            ui_data.PRICE_COLUMN: st.column_config.NumberColumn(
                "Цена", min_value=0.0, step=1.0, format="%.2f"
            ),
        },
    )
    st.session_state[PRODUCTS_KEY] = products_df

    incidence_df = _aligned_incidence_from_state()
    display_incidence = incidence_df.copy()
    for column in display_incidence.columns[1:]:
        display_incidence[column] = display_incidence[column].astype(bool)
    incidence_config: dict[str, object] = {
        RESOURCE_COLUMN: st.column_config.TextColumn("Ресурс")
    }
    for column in display_incidence.columns[1:]:
        incidence_config[column] = st.column_config.CheckboxColumn(column)
    st.subheader("Матрица принадлежности A: какой продукт использует ресурс")
    st.caption(
        "Галочка означает, что продукт занимает место ресурса (A[i][j] = 1). "
        "Столбцы сопоставляются продуктам по порядку слева направо."
    )
    edited_incidence = st.data_editor(
        display_incidence,
        key=_editor_key("incidence") + "_" + _products_key_suffix(),
        num_rows="fixed",
        disabled=[RESOURCE_COLUMN],
        column_config=incidence_config,
    )
    st.session_state[INCIDENCE_KEY] = edited_incidence


def _render_network_add_controls() -> None:
    """Рисует кнопки добавления ресурса и продукта.

    Входы: нет.
    Выходы: None. При нажатии меняет модель и делает rerun.
    """
    st.subheader("Добавить ресурс или продукт")
    col_resource, col_product = st.columns(2)
    with col_resource:
        new_resource_name = st.text_input(
            "Имя нового ресурса", key="new_resource_name_input"
        )
        new_resource_capacity = int(
            st.number_input(
                "Ёмкость нового ресурса",
                min_value=0,
                step=1,
                value=100,
                key="new_resource_capacity_input",
            )
        )
        if st.button("Добавить ресурс", key="add_resource_button"):
            try:
                network, forecast = _model_from_state()
                ui_data.add_resource_and_refresh(
                    network,
                    forecast,
                    new_resource_capacity,
                    name=new_resource_name or None,
                )
                _store_after_model_change(network, forecast)
            except ValidationError as error:
                st.error(f"Не удалось добавить ресурс: {error}")
            else:
                st.rerun()
    with col_product:
        new_product_name = st.text_input(
            "Имя нового продукта", key="new_product_name_input"
        )
        new_product_price = float(
            st.number_input(
                "Цена нового продукта",
                min_value=1.0,
                step=1.0,
                value=100.0,
                key="new_product_price_input",
            )
        )
        resource_names = [
            str(value)
            for value in st.session_state[RESOURCES_KEY][RESOURCE_COLUMN]
        ]
        selected_resources = st.multiselect(
            "Ресурсы нового продукта",
            options=list(range(len(resource_names))),
            format_func=lambda index: resource_names[index],
            key="new_product_resources_input",
        )
        if st.button(
            "Добавить продукт",
            key="add_product_button",
            help=(
                "Прогноз нового продукта подбирается под сценарий спроса, "
                "выбранный на вкладке «Прогноз». Прогноз уже существующих "
                "продуктов не меняется."
            ),
        ):
            try:
                network, forecast = _model_from_state()
                ui_data.add_product_and_refresh(
                    network,
                    forecast,
                    new_product_price,
                    selected_resources,
                    name=new_product_name or None,
                    scenario_key=str(_conditional_value(DEMAND_SCENARIO_KEY)),
                )
                _store_after_model_change(network, forecast)
            except ValidationError as error:
                st.error(f"Не удалось добавить продукт: {error}")
            else:
                st.rerun()


def _render_network_remove_controls() -> None:
    """Рисует кнопки удаления ресурса и продукта.

    Входы: нет.
    Выходы: None. При нажатии меняет модель и делает rerun.
    """
    st.subheader("Удалить ресурс или продукт")
    col_resource, col_product = st.columns(2)
    resource_names = [
        str(value) for value in st.session_state[RESOURCES_KEY][RESOURCE_COLUMN]
    ]
    product_names = _product_names_from_state()
    with col_resource:
        if resource_names:
            resource_index = st.selectbox(
                "Ресурс для удаления",
                options=list(range(len(resource_names))),
                format_func=lambda index: resource_names[index],
                key="remove_resource_select",
            )
            if st.button("Удалить ресурс", key="remove_resource_button"):
                try:
                    network, forecast = _model_from_state()
                    ui_data.remove_resource_and_refresh(
                        network, forecast, int(resource_index)
                    )
                    _store_after_model_change(network, forecast)
                except ValidationError as error:
                    st.error(f"Не удалось удалить ресурс: {error}")
                else:
                    st.rerun()
        else:
            st.caption("Ресурсов пока нет.")
    with col_product:
        if product_names:
            product_index = st.selectbox(
                "Продукт для удаления",
                options=list(range(len(product_names))),
                format_func=lambda index: product_names[index],
                key="remove_product_select",
            )
            if st.button("Удалить продукт", key="remove_product_button"):
                try:
                    network, forecast = _model_from_state()
                    ui_data.remove_product_and_refresh(
                        network, forecast, int(product_index)
                    )
                    _store_after_model_change(network, forecast)
                except ValidationError as error:
                    st.error(f"Не удалось удалить продукт: {error}")
                else:
                    st.rerun()
        else:
            st.caption("Продуктов пока нет.")


def _render_network_tab() -> None:
    """Собирает вкладку «Сеть» целиком.

    Входы: нет.
    Выходы: None.
    """
    st.header("Сеть")
    _render_network_source_controls()
    if _network_is_completely_empty():
        # Пустую сеть не показываем редакторами: без строк data_editor
        # выглядит пустым, а подсказка объясняет, что делать дальше.
        st.info(ui_data.EMPTY_NETWORK_HINT)
    else:
        _render_network_editors()
    _render_network_add_controls()
    if not _network_is_completely_empty():
        _render_network_remove_controls()


def _render_forecast_table(
    table: pd.DataFrame,
    key_prefix: str,
    product_names: list[str],
    value_title: str,
) -> pd.DataFrame:
    """Рисует одну таблицу прогноза (nu или sigma) и возвращает правку.

    Входы:
        table: сохраняемая таблица «Продукт» × DCP.
        key_prefix: префикс ключа виджета.
        product_names: актуальные имена продуктов для строк.
        value_title: подпись числового значения (для колонок DCP).
    Выходы:
        pd.DataFrame — отредактированная таблица.
    """
    display = _relabel_product_table(table, product_names)
    column_config: dict[str, object] = {
        PRODUCT_COLUMN: st.column_config.TextColumn("Продукт")
    }
    for dcp_name in ui_data.DCP_COLUMNS:
        column_config[dcp_name] = st.column_config.NumberColumn(
            ui_data.DCP_COLUMN_LABELS.get(dcp_name, dcp_name),
            min_value=0.0,
            step=1.0,
            format="%.2f",
        )
    st.caption(f"{value_title}: строки — продукты, столбцы — срезы DCP.")
    return st.data_editor(
        display,
        key=_editor_key(key_prefix) + "_" + _products_key_suffix(),
        num_rows="fixed",
        disabled=[PRODUCT_COLUMN],
        hide_index=True,
        column_config=column_config,
    )


def _render_forecast_tab() -> None:
    """Рисует вкладку «Прогноз»: сценарий спроса, таблицы nu и sigma по DCP.

    Входы: нет.
    Выходы: None (сохраняет правки таблиц в состояние сессии).
    """
    st.header("Прогноз")
    if not _network_is_ready():
        st.info(ui_data.EMPTY_NETWORK_HINT)
        return
    st.write(
        "Срезы DCP идут в хронологическом порядке от дальних продаж (dcp3) "
        "к вылету (dcp0)."
    )
    st.subheader("Сценарий спроса")
    st.radio(
        "Сценарий спроса",
        options=list(ui_data.DEMAND_SCENARIO_KEYS),
        format_func=lambda key: ui_data.DEMAND_SCENARIO_LABELS.get(key, key),
        key=DEMAND_SCENARIO_KEY,
        help=(
            "Сценарий задаёт целевую загрузку рейсов в прогнозе: какую "
            "долю вместимости C занимает прогнозный спрос."
        ),
    )
    st.caption(
        "Переключатель сам прогноз не меняет: сценарий используется "
        "кнопкой генерации ниже и автоподбором прогноза нового продукта "
        "на вкладке «Сеть»."
    )
    if st.button(
        "Сгенерировать прогноз для текущей сети",
        key="generate_forecast_button",
        help=(
            "Заменит текущие nu и sigma прогнозом под выбранный сценарий. "
            "Прежний демо-прогноз возвращает кнопка «Загрузить демо-сеть» "
            "на вкладке «Сеть»."
        ),
    ):
        try:
            network = _network_from_state()
            nu_df, sigma_df, _ = ui_data.generate_scenario_forecast_tables(
                network,
                str(_conditional_value(DEMAND_SCENARIO_KEY)),
                int(st.session_state.get(SEED_KEY, ui_data.DEFAULT_UI_SEED)),
            )
        except ValidationError as error:
            st.error(f"Не удалось сгенерировать прогноз: {error}")
        else:
            st.session_state[NU_KEY] = nu_df
            st.session_state[SIGMA_KEY] = sigma_df
            st.session_state[EDITOR_VERSION_KEY] = (
                int(st.session_state.get(EDITOR_VERSION_KEY, 0)) + 1
            )
            st.session_state.pop(SINGLE_VIEW_KEY, None)
            st.rerun()
    st.caption(
        "Заменит текущие значения; ячейки можно затем править вручную"
    )
    product_names = _product_names_from_state()
    nu_df = _render_forecast_table(
        st.session_state[NU_KEY], "nu", product_names, "Средний спрос nu"
    )
    st.session_state[NU_KEY] = nu_df
    sigma_df = _render_forecast_table(
        st.session_state[SIGMA_KEY],
        "sigma",
        product_names,
        "Стандартное отклонение sigma",
    )
    st.session_state[SIGMA_KEY] = sigma_df


def _render_combination_settings() -> None:
    """Рисует выбор методов, оптимизаторов и правил EMSR.

    Входы: нет.
    Выходы: None (виджеты пишут выбор в состояние сессии).
    """
    st.subheader("Сравниваемые методы и комбинации")
    st.multiselect(
        "Методы управления",
        options=list(config.ALL_METHODS),
        format_func=lambda value: ui_data.METHOD_LABELS.get(value, value),
        key=METHODS_KEY,
        help=(
            "4DCP пересчитывает лимиты на каждом срезе DCP; 1DCP считает "
            "лимиты один раз на старте; FCFS продаёт без лимитов."
        ),
    )
    st.multiselect(
        "Оптимизаторы для методов с лимитами",
        options=list(config.ALL_OPTIMIZERS),
        format_func=lambda value: ui_data.OPTIMIZER_LABELS.get(value, value),
        key=OPTIMIZERS_KEY,
    )
    st.multiselect(
        "Правила EMSR для методов с лимитами",
        options=list(config.ALL_EMSR_RULES),
        format_func=lambda value: ui_data.EMSR_RULE_LABELS.get(value, value),
        key=EMSR_KEY,
    )
    try:
        combinations = _combinations_from_state()
    except ValidationError as error:
        st.warning(str(error))
        return
    labels = ", ".join(combination.label for combination in combinations)
    st.caption(
        f"Будет рассчитано комбинаций: {len(combinations)} — {labels}."
    )


def _render_real_demand_settings() -> None:
    """Рисует коэффициенты k1 и k2 модели реального спроса.

    Входы: нет.
    Выходы: None (виджеты сами пишут значения в ключи состояния сессии).
    """
    st.subheader("Модель реального спроса")
    col_k1, col_k2 = st.columns(2)
    with col_k1:
        st.number_input(
            "Коэффициент k1 (среднее спроса)",
            min_value=float(config.MIN_REAL_DEMAND_K1),
            max_value=float(config.MAX_REAL_DEMAND_K1),
            step=0.05,
            format="%.2f",
            key=REAL_DEMAND_K1_KEY,
            help="mean_real = k1 · μ, диапазон 0.1..3.0",
        )
    with col_k2:
        st.number_input(
            "Коэффициент k2 (разброс спроса)",
            min_value=float(config.MIN_REAL_DEMAND_K2),
            max_value=float(config.MAX_REAL_DEMAND_K2),
            step=0.1,
            format="%.2f",
            key=REAL_DEMAND_K2_KEY,
            help="std_real = k2 · √μ, диапазон 0..10",
        )


def _render_sensitivity_pair_settings() -> None:
    """Рисует выбор связки «оптимизатор + правило EMSR» для графиков чувствительности.

    Связка не зависит от комбинаций основного расчёта: даже если в основном
    расчёте выбраны другие методы, кривые чувствительности строятся для этой
    пары (плюс FCFS как базовая линия). Сетки k1 и k2 и число повторов на
    точку заданы константами config.

    Входы: нет.
    Выходы: None (виджеты пишут выбор в состояние сессии).
    """
    st.subheader("Связка для графиков чувствительности")
    col_optimizer, col_emsr = st.columns(2)
    with col_optimizer:
        st.selectbox(
            "Оптимизатор для кривых чувствительности",
            options=list(config.ALL_OPTIMIZERS),
            format_func=lambda value: ui_data.OPTIMIZER_LABELS.get(value, value),
            key=SENSITIVITY_OPTIMIZER_KEY,
            help=(
                "Кривые строятся для 1DCP и 4DCP с этой связкой; FCFS "
                "добавляется автоматически как базовая линия."
            ),
        )
    with col_emsr:
        st.selectbox(
            "Правило EMSR для кривых чувствительности",
            options=list(config.ALL_EMSR_RULES),
            format_func=lambda value: ui_data.EMSR_RULE_LABELS.get(value, value),
            key=SENSITIVITY_EMSR_KEY,
        )
    st.caption(
        f"Сетки фиксированы: {len(config.SENSITIVITY_K1_GRID)} значений k1 и "
        f"{len(config.SENSITIVITY_K2_GRID)} значений k2, по "
        f"{int(config.SENSITIVITY_REPLICATIONS_PER_POINT)} повторов на точку. "
        "Число повторов основного расчёта на чувствительность не влияет."
    )


def _render_settings_tab() -> None:
    """Рисует вкладку «Настройки»: k1/k2, набор методов и связку чувствительности.

    Входы: нет.
    Выходы: None.
    """
    st.header("Настройки")
    _render_real_demand_settings()
    _render_combination_settings()
    _render_sensitivity_pair_settings()


def _validate_current_state() -> tuple[
    Network | None, DemandForecast | None, list | None
]:
    """Пробует собрать и проверить текущие входы без запуска симуляции.

    Входы: нет.
    Выходы:
        Кортеж (network, forecast, combinations); любой элемент равен None,
        если проверка не прошла (текст ошибки уже показан).
    """
    try:
        network, forecast = _model_from_state()
        combinations = _combinations_from_state()
    except ValidationError as error:
        st.error(f"Проверьте входные данные: {error}")
        return None, None, None
    return network, forecast, combinations


def _run_and_store_all_results(
    network: Network,
    forecast: DemandForecast,
    combinations: list,
) -> None:
    """Одной кнопкой считает основной расчёт и чувствительность и сохраняет оба итога.

    Оба этапа идут в одном проходе под общей полосой прогресса: сначала
    основной расчёт по выбранным комбинациям, затем чувствительность по
    фиксированным сеткам k1 и k2 из config. Если любой этап не прошёл,
    в состояние сессии ничего не пишется: старые результаты остаются как были.

    Единица работы для полосы прогресса — один повтор одной комбинации
    (примерно одинаковое время). Основной расчёт делает
    R · (число комбинаций) таких единиц, чувствительность —
    (число точек k1 + число точек k2) · R_точки. Поэтому длинный этап
    чувствительности занимает в полосе пропорционально больше места.

    Входы:
        network, forecast, combinations: проверенные входы основного расчёта.
    Выходы:
        None. При успехе пишет результаты, таблицу чувствительности и их
        подписи в состояние сессии.
    """
    replications = int(
        st.session_state.get(REPLICATIONS_KEY, config.DEFAULT_REPLICATIONS)
    )
    seed = int(st.session_state.get(SEED_KEY, ui_data.DEFAULT_UI_SEED))
    sensitivity_combinations = _sensitivity_combinations()
    k1_grid = list(config.SENSITIVITY_K1_GRID)
    k2_grid = list(config.SENSITIVITY_K2_GRID)
    sensitivity_replications = int(config.SENSITIVITY_REPLICATIONS_PER_POINT)

    main_units = float(replications * len(combinations))
    sensitivity_units = float(
        (len(k1_grid) + len(k2_grid)) * sensitivity_replications
    )
    total_units = main_units + sensitivity_units
    progress_bar = st.progress(0.0, text="Расчёт: подготовка...")

    def show_progress(units_done: float, stage_label: str) -> None:
        """Показывает долю работы по обоим этапам сразу."""
        fraction = 0.0 if total_units <= 0 else min(1.0, units_done / total_units)
        progress_bar.progress(fraction, text=stage_label)

    def update_main_progress(done: int, total: int) -> None:
        """Обновляет полосу после очередного повтора основного расчёта."""
        fraction = 1.0 if total <= 0 else min(1.0, float(done) / float(total))
        show_progress(
            main_units * fraction,
            f"Основной расчёт: повтор {done} из {total}",
        )

    def update_sensitivity_progress(done: int, total: int) -> None:
        """Обновляет полосу после очередного шага расчёта чувствительности."""
        fraction = 1.0 if total <= 0 else min(1.0, float(done) / float(total))
        show_progress(
            main_units + sensitivity_units * fraction,
            f"Чувствительность: шаг {done} из {total}",
        )

    try:
        demand_params = _demand_params_from_state()
        results = run_simulation(
            network,
            forecast,
            MethodsConfig(combinations=list(combinations)),
            replications,
            seed,
            progress_callback=update_main_progress,
            demand_params=demand_params,
        )
        signature = ui_data.build_run_signature(
            network,
            forecast,
            list(combinations),
            replications,
            seed,
            demand_params,
        )
        sensitivity_started_at = time.perf_counter()
        sensitivity_table = run_sensitivity(
            network,
            forecast,
            MethodsConfig(combinations=sensitivity_combinations),
            k1_grid,
            k2_grid,
            sensitivity_replications,
            seed,
            progress_callback=update_sensitivity_progress,
        )
        sensitivity_elapsed_seconds = time.perf_counter() - sensitivity_started_at
        sensitivity_signature = ui_data.build_sensitivity_signature(
            network,
            forecast,
            sensitivity_combinations,
            k1_grid,
            k2_grid,
            sensitivity_replications,
            seed,
        )
    except (ValidationError, RuntimeError) as error:
        progress_bar.empty()
        st.error(f"Расчёт не выполнен: {error}")
        return
    progress_bar.empty()
    st.session_state[RESULT_KEY] = results
    st.session_state[RESULT_SIGNATURE_KEY] = signature
    st.session_state[SENSITIVITY_RESULT_KEY] = sensitivity_table
    st.session_state[SENSITIVITY_SIGNATURE_KEY] = sensitivity_signature
    st.session_state.pop(SINGLE_VIEW_KEY, None)
    st.success(
        f"Готово: основной расчёт — {results.replications} повторов, "
        f"{len(results.combinations)} комбинаций за "
        f"{results.elapsed_seconds:.2f} с; чувствительность — "
        f"{len(k1_grid)} значений k1 и {len(k2_grid)} значений k2 по "
        f"{sensitivity_replications} повторов на точку за "
        f"{sensitivity_elapsed_seconds:.2f} с."
    )


def _render_run_tab() -> None:
    """Рисует вкладку «Запуск»: параметры повторов и кнопка расчёта.

    Входы: нет.
    Выходы: None.
    """
    st.header("Запуск")
    col_replications, col_seed = st.columns(2)
    with col_replications:
        st.number_input(
            "Число независимых повторов R",
            min_value=int(ui_data.MIN_UI_REPLICATIONS),
            max_value=int(ui_data.MAX_UI_REPLICATIONS),
            step=1,
            key=REPLICATIONS_KEY,
        )
    with col_seed:
        st.number_input(
            "Базовый seed",
            min_value=0,
            step=1,
            key=SEED_KEY,
        )
    st.caption(
        "Один и тот же случайный поток запросов используется для всех "
        "комбинаций внутри повтора, поэтому сравнение парное."
    )
    network_ready = _network_is_ready()
    if not network_ready:
        st.info(ui_data.EMPTY_NETWORK_HINT)
        st.warning(
            "Запуск недоступен, пока в сети нет хотя бы одного рейса "
            "(ресурса) и хотя бы одного продукта. Добавьте их на вкладке "
            "«Сеть» — после этого кнопка «Запустить» станет активной."
        )
    else:
        try:
            combinations = _combinations_from_state()
            replications = int(
                st.session_state.get(REPLICATIONS_KEY, config.DEFAULT_REPLICATIONS)
            )
            estimate = ui_data.estimate_run_seconds(
                replications, len(combinations)
            )
        except ValidationError as error:
            st.error(f"Нельзя оценить запуск: {error}")
        else:
            st.info(
                f"Выбрано комбинаций: {len(combinations)}, повторов: "
                f"{replications}. Ориентировочное время основного расчёта: "
                f"{estimate:.1f} с (оценка линейна по числу повторов и "
                "комбинаций). Полный запуск вместе с чувствительностью "
                "занимает больше."
            )
    st.caption(
        "Кнопка «Запустить» считает сразу два блока: основной расчёт по "
        "выбранным комбинациям и анализ чувствительности к коэффициентам "
        f"k1 и k2 (по {int(config.SENSITIVITY_REPLICATIONS_PER_POINT)} повторов "
        "на точку, связка задаётся на вкладке «Настройки»)."
    )

    if st.button(
        "Запустить",
        type="primary",
        key="run_button",
        disabled=not network_ready,
    ):
        network, forecast, combinations = _validate_current_state()
        if (
            network is not None
            and forecast is not None
            and combinations is not None
        ):
            _run_and_store_all_results(network, forecast, combinations)

    if _stored_results_are_stale():
        st.warning(
            "Настройки изменились после последнего запуска: "
            "результаты на вкладке «Результаты» устарели."
        )


def _render_optimizer_diagnostics(results: SimulationResults) -> None:
    """Показывает предупреждения о нулевом эталонном оптимуме и статусах.

    Входы:
        results: результат run_simulation.
    Выходы: None.
    """
    if results.zero_oracle_replications > 0:
        st.warning(
            "Повторов с нулевым эталонным оптимумом: "
            f"{results.zero_oracle_replications}. В таких повторах "
            "эффективность по правилу модели равна 1.0 (метод тоже ничего "
            "не заработал), поэтому средняя эффективность может быть "
            "завышена."
        )
    counts = results.optimizer_non_optimal_counts
    non_optimal_total = sum(int(value) for value in counts.values())
    if non_optimal_total > 0:
        counts_text = ", ".join(
            f"{name}: {int(value)}"
            for name, value in counts.items()
            if int(value) > 0
        )
        st.warning(
            "Оптимизаторы вернули неоптимальный статус "
            f"{non_optimal_total} раз(а) ({counts_text}). Лимиты в этих "
            "расчётах построены по запасному плану оптимизатора."
        )


def _render_results_tab() -> None:
    """Рисует вкладку «Результаты»: основной расчёт и чувствительность.

    Входы: нет.
    Выходы: None.
    """
    st.header("Результаты")
    results = st.session_state.get(RESULT_KEY)
    sensitivity_table = st.session_state.get(SENSITIVITY_RESULT_KEY)
    if not _network_is_ready():
        st.info(ui_data.EMPTY_NETWORK_HINT)
        if results is not None or sensitivity_table is not None:
            st.warning(
                "Результаты последнего запуска устарели: сеть очищена. "
                "Загрузите или создайте сеть и нажмите «Запустить» заново."
            )
        return
    if results is None:
        st.info(
            "Результатов пока нет. Перейдите на вкладку «Запуск» и нажмите "
            "«Запустить»: одной кнопкой посчитаются основной расчёт и "
            "чувствительность к коэффициентам k1 и k2."
        )
        return
    current_signature = _safe_run_signature()
    stored_signature = st.session_state.get(RESULT_SIGNATURE_KEY)
    if current_signature is None:
        st.warning(
            "Текущие настройки не проходят проверку, поэтому нельзя "
            "подтвердить актуальность показанных результатов."
        )
    elif current_signature != stored_signature:
        st.warning(
            "Настройки изменились после последнего запуска: показанные "
            "ниже результаты устарели. Нажмите «Запустить» заново."
        )

    col_r, col_seed, col_time, col_zero = st.columns(4)
    col_r.metric("Повторов R", int(results.replications))
    col_seed.metric("Seed", int(results.seed))
    col_time.metric("Время, с", f"{results.elapsed_seconds:.2f}")
    col_zero.metric(
        "Повторов с нулевым эталонным оптимумом",
        int(results.zero_oracle_replications),
    )
    _render_optimizer_diagnostics(results)

    st.subheader("Сравнительная таблица комбинаций")
    st.dataframe(ui_data.summary_display_table(results), hide_index=True)
    st.caption(
        "Эффективность = выручка комбинации / выручка эталонного оптимума "
        "на том же потоке запросов. Средние значения считаются по повторам."
    )

    st.subheader("Средняя воронка запросов за один повтор")
    st.dataframe(ui_data.request_funnel_display_table(results), hide_index=True)

    if results.notes:
        st.subheader("Примечания запуска")
        for note in results.notes:
            st.info(str(note))

    _render_sensitivity_section()


def _sensitivity_curve_labels(table: pd.DataFrame) -> list[str]:
    """Возвращает подписи кривых чувствительности в порядке отрисовки.

    FCFS идёт первой как базовая линия без лимитов, остальные комбинации —
    в том порядке, в каком они встретились в таблице (то есть 1DCP, затем
    4DCP для выбранной на вкладке «Настройки» связки).

    Входы:
        table: таблица run_sensitivity.
    Выходы:
        list[str] — подписи комбинаций без повторов.
    """
    labels: list[str] = []
    for label in table[SENSITIVITY_COMBINATION_COLUMN].tolist():
        if label not in labels:
            labels.append(label)
    fcfs_label = Combination(config.METHOD_FCFS).label
    if fcfs_label in labels:
        labels.remove(fcfs_label)
        labels.insert(0, fcfs_label)
    return labels


def _render_sensitivity_charts(
    table: pd.DataFrame,
    labels: list[str],
) -> None:
    """Рисует две панели чувствительности: по k1 и по k2.

    Обе панели используют один и тот же диапазон оси Y (его считает
    ui_data.sensitivity_y_range по всей таблице), поэтому кривые на панелях
    сравнимы между собой по высоте.

    Входы:
        table: таблица run_sensitivity.
        labels: подписи кривых в порядке отрисовки (FCFS первой).
    Выходы: None. Выводит графики в Streamlit.
    """
    y_min, y_max = ui_data.sensitivity_y_range(table)
    panels = [
        (
            SENSITIVITY_PARAMETER_K1,
            "Чувствительность к k1 (при k2 = 0)",
            "k1",
        ),
        (
            SENSITIVITY_PARAMETER_K2,
            "Чувствительность к k2 (при k1 = 1)",
            "k2",
        ),
    ]
    columns = st.columns(2)
    for column, (parameter, title, x_label) in zip(columns, panels):
        with column:
            figure, axis = plt.subplots(figsize=(6.4, 4.2))
            subset = table[table[SENSITIVITY_PARAMETER_COLUMN] == parameter]
            for index, label in enumerate(labels):
                curve = subset[
                    subset[SENSITIVITY_COMBINATION_COLUMN] == label
                ].sort_values(SENSITIVITY_VALUE_COLUMN)
                if curve.empty:
                    continue
                color = ui_data.SENSITIVITY_COLORS[
                    index % len(ui_data.SENSITIVITY_COLORS)
                ]
                values = curve[SENSITIVITY_VALUE_COLUMN].to_numpy(dtype=float)
                means = curve[SENSITIVITY_MEAN_COLUMN].to_numpy(dtype=float)
                axis.plot(
                    values,
                    means,
                    marker="o",
                    linestyle="-",
                    linewidth=1.2,
                    color=color,
                    label=label,
                )
            axis.set_ylim(y_min, y_max)
            axis.set_xlabel(x_label)
            axis.set_ylabel("Средняя эффективность")
            axis.set_title(title)
            axis.grid(alpha=0.3)
            axis.legend(fontsize=8)
            st.pyplot(figure)
            plt.close(figure)


def _render_sensitivity_section() -> None:
    """Рисует блок чувствительности на вкладке «Результаты».

    Кривые строятся для связки «оптимизатор + правило EMSR», выбранной на
    вкладке «Настройки» (1DCP и 4DCP), плюс FCFS как базовая линия. Сетки
    k1 и k2 и число повторов на точку — константы config. Если таблица
    посчитана по другим настройкам, блок предупреждает, что кривые устарели.

    Входы: нет.
    Выходы: None.
    """
    st.subheader("Чувствительность к ошибке прогноза")
    st.caption(
        "Средняя эффективность при отклонении реального спроса от прогноза: "
        "ось k1 меняет среднее реального спроса (среднее = k1 · μ) при "
        "k2 = 0, ось k2 меняет разброс (отклонение = k2 · √μ) при k1 = 1. "
        f"По {int(config.SENSITIVITY_REPLICATIONS_PER_POINT)} повторов на "
        "точку; связка «оптимизатор + правило EMSR» задаётся на вкладке "
        "«Настройки»."
    )
    table = st.session_state.get(SENSITIVITY_RESULT_KEY)
    if table is None or table.empty:
        st.info(
            "Кривые чувствительности появятся здесь после нажатия "
            "«Запустить» на вкладке «Запуск»."
        )
        return
    current_signature = _safe_sensitivity_signature()
    if current_signature != st.session_state.get(SENSITIVITY_SIGNATURE_KEY):
        st.warning(
            "Настройки чувствительности изменились после последнего запуска: "
            "кривые ниже устарели. Нажмите «Запустить» заново."
        )
    labels = _sensitivity_curve_labels(table)
    _render_sensitivity_charts(table, labels)
    with st.expander("Числовые значения точек", expanded=False):
        for parameter, title in (
            (SENSITIVITY_PARAMETER_K1, "Ось k1 (k2 = 0)"),
            (SENSITIVITY_PARAMETER_K2, "Ось k2 (k1 = 1)"),
        ):
            st.markdown(f"**{title}**")
            st.dataframe(
                ui_data.sensitivity_points_table(table, parameter, labels)
            )


def _limits_table_column_config() -> dict[str, object]:
    """Оформляет столбцы таблицы продуктов в блоке «Как получены лимиты».

    Аналитика столбцов нужна только двум столбцам с неочевидным смыслом:
    скорректированной выручке и лимиту. К заголовкам добавлены всплывающие
    подсказки (help), чтобы длинные пояснения не занимали места под таблицей.

    Входы: нет.
    Выходы:
        dict для параметра column_config у st.dataframe: «Скорректированная
        выручка (r_adj)» — число с подсказкой, «Лимит» — текст с подсказкой
        (в столбце встречается и «0 (закрыт)», поэтому это текст).
    """
    return {
        ui_data.ADJUSTED_REVENUE_COLUMN: st.column_config.NumberColumn(
            ui_data.ADJUSTED_REVENUE_COLUMN,
            help=ui_data.ADJUSTED_REVENUE_HELP,
        ),
        ui_data.LIMIT_COLUMN: st.column_config.TextColumn(
            ui_data.LIMIT_COLUMN,
            help=ui_data.LIMIT_HELP,
        ),
    }


def _render_single_replication_tab() -> None:
    """Рисует вкладку «Один повтор» с деталями выбранной комбинации.

    Входы: нет.
    Выходы: None.
    """
    st.header("Один повтор")
    st.write(
        "Повтор воспроизводит ту же случайную реализацию спроса, что и строка "
        "с тем же номером в таблице повторов запуска: видно, как из потока "
        "запросов получилась выручка выбранной комбинации."
    )
    if not _network_is_ready():
        st.info(ui_data.EMPTY_NETWORK_HINT)
        return
    try:
        combinations = _combinations_from_state()
    except ValidationError as error:
        st.error(f"Сначала исправьте выбор комбинаций: {error}")
        return
    if not combinations:
        st.warning("Выберите хотя бы одну комбинацию на вкладке «Настройки».")
        return

    col_combination, col_number = st.columns(2)
    with col_combination:
        selected_index = st.selectbox(
            "Комбинация",
            options=list(range(len(combinations))),
            format_func=lambda index: combinations[index].label,
            key=SINGLE_COMBINATION_SELECT_KEY,
        )
    with col_number:
        # Явное value=1 не задаём: минимум равен 1, поэтому значение по
        # умолчанию и так 1, а без value= не появляется предупреждение
        # Streamlit о виджете, значение которого уже лежит в состоянии сессии.
        replication_number = int(
            st.number_input(
                "Номер повтора",
                min_value=ui_data.MIN_UI_REPLICATIONS,
                max_value=ui_data.MAX_UI_REPLICATIONS,
                step=1,
                key=SINGLE_REPLICATION_NUMBER_KEY,
            )
        )
    st.caption(ui_data.REPLICATION_NUMBER_NOTE)

    if st.button("Показать один повтор", key="single_run_button"):
        try:
            network, forecast = _model_from_state()
            demand_params = _demand_params_from_state()
            view = ui_data.run_single_replication(
                network,
                forecast,
                combinations[int(selected_index)],
                int(st.session_state.get(SEED_KEY, ui_data.DEFAULT_UI_SEED)),
                replication_number,
                demand_params,
            )
        except (ValidationError, RuntimeError) as error:
            st.error(f"Не удалось показать повтор: {error}")
        else:
            st.session_state[SINGLE_VIEW_KEY] = view

    view = st.session_state.get(SINGLE_VIEW_KEY)
    if view is None:
        st.info("Нажмите кнопку, чтобы увидеть внутренние таблицы повтора.")
        return

    st.subheader(
        f"Повтор {view.replication_number}: {view.combination_label}"
    )
    col_revenue, col_oracle, col_efficiency, col_requests = st.columns(4)
    col_revenue.metric(
        "Выручка метода",
        f"{view.revenue:.2f}",
        help="сумма цен всех принятых запросов этого повтора",
    )
    col_oracle.metric(
        "Выручка эталонного оптимума",
        f"{view.oracle_revenue:.2f}",
        help="максимум выручки при точном знании всех реализовавшихся заявок",
    )
    col_efficiency.metric(
        "Эффективность",
        f"{view.efficiency:.4f}",
        help="выручка метода, делённая на выручку эталонного оптимума",
    )
    col_requests.metric(
        "Всего запросов",
        int(view.num_requests),
        help="сколько запросов пришло за весь горизонт продаж",
    )

    st.subheader("Сверка по продуктам")
    st.dataframe(view.reconciliation_table, hide_index=True)

    st.subheader("Загрузка рейсов в этом повторе")
    st.dataframe(view.flight_load_table, hide_index=True)

    with st.expander("Как получены лимиты"):
        if not view.limits_windows:
            st.write(ui_data.NO_LIMITS_TEXT)
        else:
            col_window, col_flight = st.columns(2)
            with col_window:
                window_index = st.selectbox(
                    "Срез DCP",
                    options=list(range(len(view.limits_windows))),
                    format_func=lambda index: view.limits_windows[index].label,
                    key=SINGLE_WINDOW_SELECT_KEY,
                )
            selected_window = view.limits_windows[int(window_index)]
            flight_names = list(selected_window.flight_tables)
            with col_flight:
                flight_index = st.selectbox(
                    "Рейс",
                    options=list(range(len(flight_names))),
                    format_func=lambda index: flight_names[index],
                    key=SINGLE_FLIGHT_SELECT_KEY,
                )
            selected_flight = flight_names[int(flight_index)]
            st.write(ui_data.dual_prices_line(selected_window))
            st.dataframe(
                selected_window.flight_tables[selected_flight],
                hide_index=True,
                column_config=_limits_table_column_config(),
            )
            st.write(ui_data.LIMITS_EXPLANATION_TEXT)

    with st.expander("Журнал запросов"):
        log_table = view.request_log_table
        if log_table.empty:
            st.write("В этом повторе не было ни одного запроса.")
        else:
            col_product_filter, col_decision_filter = st.columns(2)
            with col_product_filter:
                product_options = [ui_data.LOG_ALL_LABEL] + list(
                    dict.fromkeys(
                        str(name)
                        for name in log_table[ui_data.PRODUCT_NAME_COLUMN]
                    )
                )
                selected_product = st.selectbox(
                    "Продукт",
                    options=product_options,
                    key=SINGLE_LOG_PRODUCT_FILTER_KEY,
                )
            with col_decision_filter:
                selected_decision = st.selectbox(
                    "Решение",
                    options=ui_data.request_log_decisions(),
                    key=SINGLE_LOG_DECISION_FILTER_KEY,
                )
            filtered_log = ui_data.filter_request_log(
                log_table, selected_product, selected_decision
            )
            st.dataframe(filtered_log, hide_index=True)
            st.caption(
                f"Показано строк: {len(filtered_log)} из {len(log_table)}."
            )


def main() -> None:
    """Точка входа Streamlit-приложения.

    Входы: нет.
    Выходы: None. Рисует заголовок и шесть вкладок интерфейса.
    """
    st.set_page_config(
        page_title="Имитационная модель процесса продаж авиабилетов",
        layout="wide",
    )
    _initialize_state()
    # Возвращаем значения условных виджетов до отрисовки: Streamlit удаляет
    # ключи виджетов, которые не были показаны в прошлом проходе.
    _keep_conditional_widget_values()
    st.title(
        "Имитационная модель процесса продаж авиабилетов "
        "с управлением лимитами бронирования"
    )
    tabs = st.tabs(
        [
            "Сеть",
            "Прогноз",
            "Настройки",
            "Запуск",
            "Результаты",
            "Один повтор",
        ]
    )
    with tabs[0]:
        _render_network_tab()
    with tabs[1]:
        _render_forecast_tab()
    with tabs[2]:
        _render_settings_tab()
    with tabs[3]:
        _render_run_tab()
    with tabs[4]:
        _render_results_tab()
    with tabs[5]:
        _render_single_replication_tab()


if __name__ == "__main__":
    main()
