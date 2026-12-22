"""Подготовка данных для интерфейса Streamlit.

Модуль не импортирует Streamlit: здесь только чистые функции над pandas,
numpy и модулями ядра. Благодаря этому преобразования таблиц ↔ модель,
подготовка таблиц результатов и разбор одного повтора тестируются
обычным pytest без запуска браузера.

Обозначения модели сохранены: C — ёмкости ресурсов, r — цены продуктов,
A — матрица инцидентности, nu и sigma — параметры прогноза спроса по срезам
DCP.
"""

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

import config
from booking_limits import BookingLimits
from cashdesk import (
    DECISION_ACCEPTED,
    DECISION_REJECTED_BY_LIMIT,
    DECISION_REJECTED_NO_SEATS,
    LOG_DECISION_KEY,
    LOG_LIMIT_KEY,
    LOG_MINUTE_KEY,
    LOG_PRODUCT_KEY,
    LOG_WINDOW_KEY,
    normalize_method_name,
    run_method,
)
from forecast_generation import (
    ScenarioForecastResult,
    generate_scenario_forecast,
    generate_scenario_product_forecast,
)
from network_tools import (
    add_product,
    add_resource,
    remove_product,
    remove_resource,
)
from oracle import compute_efficiency, solve_oracle
from request_stream import RealDemandParams, generate_replication_demand
from sensitivity import (
    SENSITIVITY_COMBINATION_COLUMN,
    SENSITIVITY_MEAN_COLUMN,
    SENSITIVITY_PARAMETER_COLUMN,
    SENSITIVITY_VALUE_COLUMN,
)
from simulation import (
    ACCEPTED_PREFIX,
    COMBINATION_COLUMN,
    NUM_REQUESTS_COLUMN,
    REJECTED_BY_LIMIT_PREFIX,
    REJECTED_NO_SEATS_PREFIX,
    Combination,
    SimulationResults,
    build_summary_table,
    compare_combinations,
)
from structures import DemandForecast, MethodResult, Network
from validation import ValidationError, validate_model, validate_network

# Константы интерфейса, которых нет в config.py, потому что это настройки
# отображения, а не математической модели. Число повторов основного расчёта
# по умолчанию и его верхняя граница берутся из config (DEFAULT_REPLICATIONS
# и MAX_REPLICATIONS); здесь только ширина диапазона виджета.
MIN_UI_REPLICATIONS: int = 1
MAX_UI_REPLICATIONS: int = config.MAX_REPLICATIONS
DEFAULT_UI_SEED: int = config.DEFAULT_SEED
UI_REFERENCE_COMBINATIONS: int = 13
# Ориентир времени одного повтора основного расчёта при 13 комбинациях.
# После появления кэша оптимизатора (solve_optimizer в src/optimizers.py)
# одинаковые входы внутри и между повторами не решаются заново, поэтому
# время упало примерно с 0.23 до 0.06 с на повтор (замер: 100 повторов,
# 13 комбинаций — 5.8 с). Оценка нужна только как подсказка в интерфейсе.
UI_REFERENCE_SECONDS_PER_REPLICATION: float = 0.06

# Имена столбцов таблиц, которые пользователь редактирует в интерфейсе.
RESOURCE_NAME_COLUMN: str = "Ресурс"
CAPACITY_COLUMN: str = "Вместимость (C)"
PRODUCT_NAME_COLUMN: str = "Продукт"
PRICE_COLUMN: str = "Цена"
DCP_COLUMNS: list[str] = list(config.DCP_NAMES)
# Подписи горизонтов для заголовков таблиц; внутренние ключи dcp3..dcp0
# остаются прежними, меняется только отображаемый текст столбца.
DCP_COLUMN_LABELS: dict[str, str] = {
    "dcp3": "dcp3 (90–21 дн.)",
    "dcp2": "dcp2 (20–7 дн.)",
    "dcp1": "dcp1 (6–1 дн.)",
    "dcp0": "dcp0 (последние 24 ч)",
}
EMPTY_NETWORK_HINT: str = (
    "Сеть пуста. Добавьте хотя бы один рейс и один продукт ниже"
)
# Сценарии спроса на вкладке «Прогноз»: ключи переключателя и подписи с
# диапазоном загрузки рейсов. Подписи берутся из config, чтобы числа
# диапазонов не дублировались в интерфейсе.
DEMAND_SCENARIO_KEYS: tuple[str, ...] = tuple(
    scenario.key for scenario in config.DEMAND_SCENARIOS
)
DEMAND_SCENARIO_LABELS: dict[str, str] = {
    scenario.key: config.demand_scenario_label(scenario.key)
    for scenario in config.DEMAND_SCENARIOS
}
# Небольшой отступ общей оси Y графиков чувствительности: крайние точки
# кривых не должны прилипать к границе области построения.
SENSITIVITY_Y_PADDING: float = 0.02
# Сетки значений k1 и k2 и число повторов на точку переехали в config
# (SENSITIVITY_K1_GRID, SENSITIVITY_K2_GRID, SENSITIVITY_REPLICATIONS_PER_POINT):
# это параметры расчёта, а не отображения. Цвета кривых остаются здесь.
SENSITIVITY_COLORS: tuple[str, ...] = (
    "#4c72b0",
    "#dd8452",
    "#55a868",
    "#c44e52",
    "#8172b3",
)
# Заголовок столбца значений в компактной таблице точек чувствительности.
SENSITIVITY_VALUE_LABEL: str = "Значение"
NO_LIMIT_LABEL: str = "—"
WINDOW_COLUMN: str = "Срез DCP"
TOTAL_ROW_LABEL: str = "Итого"
WHOLE_HORIZON_LABEL: str = "весь горизонт"
ARRIVED_COLUMN: str = "Пришло"
ACCEPTED_COLUMN: str = "Принято"
# Две причины отказа: из-за лимита бронирования и из-за нехватки мест.
REJECTED_BY_LIMIT_COLUMN: str = "Отклонено из-за лимитов"
REJECTED_NO_SEATS_COLUMN: str = "Отклонено из-за нехватки мест"
REVENUE_COLUMN: str = "Выручка"
# Сколько запросов продукта принял бы эталонный оптимум (полное знание
# потока запросов повтора) — для сравнения со столбцом «Принято».
ORACLE_PLAN_COLUMN: str = "В эталонном оптимуме"

# Воронка запросов на вкладке «Результаты».
FUNNEL_MEASURE_COLUMN: str = "Показатель"
FUNNEL_ARRIVED_LABEL: str = "Всего поступило"
FUNNEL_ACCEPTED_LABEL: str = "Принято"
# Числа воронки на экране показываются с одним знаком после запятой:
# десятые доли запросов на повтор читаются лучше полных средних.
FUNNEL_DISPLAY_DECIMALS: int = 1

# Таблица загрузки рейсов одного повтора.
FLIGHT_COLUMN: str = "Рейс"
CAPACITY_LEFT_COLUMN: str = "Вместимость (C)"
SOLD_COLUMN: str = "Продано мест"
FREE_SEATS_COLUMN: str = "Свободно мест"

# Блок «Как получены лимиты»: иерархия продуктов одного рейса на одном срезе.
ADJUSTED_REVENUE_COLUMN: str = "Скорректированная выручка (r_adj)"
LIMIT_COLUMN: str = "Лимит"
# Так в столбце «Лимит» помечается продукт, закрытый на этом рейсе: лимит 0
# или отрицательная скорректированная выручка r_adj.
LIMIT_CLOSED_LABEL: str = "0 (закрыт)"
# Подсказки к заголовкам столбцов таблицы продуктов (параметр help):
# на экране они не занимают места, но объясняют, откуда взялись числа.
ADJUSTED_REVENUE_HELP: str = (
    "Сколько продукт приносит на этом рейсе: цена билета минус оценки мест "
    "на остальных рейсах продукта. Чем выше, тем выгоднее продукт и тем "
    "больше мест под него защищено"
)
LIMIT_HELP: str = (
    "Продукт продаётся, пока на рейсе продано меньше этого числа мест "
    "(считаются все проданные места рейса: в 4DCP в текущем окне, в 1DCP с "
    "начала продаж). Чем выгоднее продукт, тем выше лимит"
)
# Двойственная оценка места рейса (теневые деньги за одно место).
DUAL_PRICE_COLUMN: str = "Оценка одного места (π)"

# Журнал потока запросов одного повтора.
# Время в журнале показываем не как минуту горизонта от старта продаж, а как
# «сколько минут осталось до вылета»: HORIZON_MINUTES − минута горизонта.
# Так поздние запросы (у самого вылета) видны маленькими числами.
MINUTES_BEFORE_DEPARTURE_COLUMN: str = "Минут до вылета"
LOG_LIMIT_COLUMN: str = "Свободный лимит"
LOG_DECISION_COLUMN: str = "Решение"
LOG_ALL_LABEL: str = "Все"

# Короткая серая строка над кнопкой «Показать один повтор»: она объясняет,
# что номер повтора — это ссылка на строку таблицы повторов того же запуска.
REPLICATION_NUMBER_NOTE: str = (
    "Номер повтора — это номер строки в таблице повторов того же запуска: "
    "тот же seed даёт тот же поток запросов, поэтому повтор можно сверить "
    "с результатами на вкладке «Результаты»."
)
# Сообщение вместо таблиц иерархии у FCFS: лимитов там нет вовсе.
NO_LIMITS_TEXT: str = (
    "У FCFS лимитов нет: место получает тот, кто пришёл раньше."
)
# Один короткий абзац под таблицей иерархии: как читать столбцы блока
# «Как получены лимиты». Длинные пояснения ушли в подсказки к заголовкам.
LIMITS_EXPLANATION_TEXT: str = (
    "Продукты стоят по убыванию скорректированной выручки. Лимит показывает, "
    "до какого числа проданных мест рейса продукт ещё продаётся: чем продукт "
    "выгоднее, тем выше лимит, а часть мест оставляется под более выгодные "
    "продукты."
)

# Человекочитаемые подписи для выпадающих списков и таблиц.
OPTIMIZER_LABELS: dict[str, str] = {
    config.OPTIMIZER_DLP: "DLP — детерминированная линейная задача",
    config.OPTIMIZER_RLP: "RLP — рандомизированная линейная задача",
    config.OPTIMIZER_PNLP: "PNLP — вероятностная нелинейная задача",
}
EMSR_RULE_LABELS: dict[str, str] = {
    config.EMSR_A: "EMSRa — сумма индивидуальных защит Литтлвуда",
    config.EMSR_B: "EMSRb — агрегированная защита Литтлвуда",
}
# Соответствие рабочего имени метода и короткого пользовательского имени
# в обе стороны: рабочее -> короткое и короткое -> рабочее.
METHOD_NAMES: dict[str, str] = {
    **config.METHOD_SHORT_NAMES,
    **config.METHOD_NAMES,
}
METHOD_LABELS: dict[str, str] = {
    config.METHOD_REOPT_EACH_DCP: "4DCP (пересчёт на каждом DCP)",
    config.METHOD_ONE_SHOT: "1DCP (единый расчёт на старте)",
    config.METHOD_FCFS: "FCFS (без лимитов)",
}
# Русские названия столбцов сравнительной таблицы.
COMPARISON_COLUMN_LABELS: dict[str, str] = {
    "combination": "Комбинация",
    "optimizer": "Оптимизатор",
    "emsr": "Правило EMSR",
    "method": "Метод",
    "mean_efficiency": "Средняя эффективность",
    "mean_revenue": "Средняя выручка",
    "efficiency_diff_vs_fcfs": "Разница с FCFS",
}


@dataclass
class LimitsWindowView:
    """Один срез DCP (или весь горизонт) блока «Как получены лимиты».

    Поля:
        label: подпись среза: «dcp3» … «dcp0» или «весь горизонт».
        duals_table: двойственные оценки π: столбцы «Рейс» и «Оценка одного
            места (π)» — по строке на рейс.
        flight_tables: таблица иерархии продуктов по каждому рейсу: ключ —
            имя рейса, значение — таблица из flight_hierarchy_table.
    """

    label: str
    duals_table: pd.DataFrame
    flight_tables: dict[str, pd.DataFrame]


@dataclass
class SingleReplicationView:
    """Все таблицы для вкладки «Один повтор».

    Поля:
        replication_number: номер повтора (с 1).
        combination_label: читаемое имя выбранной комбинации.
        revenue: выручка комбинации в этом повторе.
        oracle_revenue: выручка эталонного оптимума в этом повторе.
        efficiency: эффективность = revenue / oracle_revenue.
        num_requests: общее число запросов в потоке повтора.
        reconciliation_table: сверка по продуктам: пришло / принято / отказы
            по причинам / выручка / сколько принял бы эталонный оптимум.
        flight_load_table: загрузка рейсов этого повтора: C, продано,
            свободно мест.
        request_log_table: поминутный журнал потока запросов (минут до
            вылета, срез DCP, продукт, свободный остаток лимита, решение).
        limits_windows: блок «Как получены лимиты» по срезам: двойственные
            оценки π и иерархия продуктов на каждом рейсе. Для FCFS пусто.
    """

    replication_number: int
    combination_label: str
    revenue: float
    oracle_revenue: float
    efficiency: float
    num_requests: int
    reconciliation_table: pd.DataFrame
    flight_load_table: pd.DataFrame
    request_log_table: pd.DataFrame
    limits_windows: list[LimitsWindowView]


def _require_columns(
    table: pd.DataFrame,
    required_columns: Sequence[str],
    table_label: str,
) -> None:
    """Проверяет, что таблица является DataFrame и содержит нужные столбцы.

    Входы:
        table: проверяемая таблица.
        required_columns: обязательные имена столбцов.
        table_label: название таблицы для текста ошибки.
    Выходы:
        None. При нарушении выбрасывает ValidationError.
    """
    if not isinstance(table, pd.DataFrame):
        raise ValidationError(
            f"Таблица «{table_label}» должна быть pandas.DataFrame, "
            f"получено {type(table).__name__}."
        )
    missing = [column for column in required_columns if column not in table.columns]
    if missing:
        raise ValidationError(
            f"В таблице «{table_label}» нет столбцов: " + ", ".join(missing) + "."
        )


def _to_float(value: object, description: str) -> float:
    """Преобразует значение ячейки таблицы в конечное число.

    Входы:
        value: значение из ячейки data_editor.
        description: описание поля для текста ошибки.
    Выходы:
        float — конечное число.
    Исключения:
        ValidationError: пустое значение, bool или нечисловой текст.
    """
    if value is None or value is pd.NA:
        raise ValidationError(f"{description}: пустое значение.")
    if isinstance(value, (bool, np.bool_)):
        raise ValidationError(f"{description}: ожидается число, получено {value!r}.")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValidationError(
            f"{description}: ожидается число, получено {value!r}."
        ) from None
    if not np.isfinite(number):
        raise ValidationError(
            f"{description}: ожидается конечное число, получено {value!r}."
        )
    return number


def _to_int(value: object, description: str) -> int:
    """Преобразует значение ячейки таблицы в целое число.

    Входы:
        value: значение из ячейки data_editor.
        description: описание поля для текста ошибки.
    Выходы:
        int — целое число.
    Исключения:
        ValidationError: значение не число или не целое.
    """
    number = _to_float(value, description)
    if not float(number).is_integer():
        raise ValidationError(
            f"{description}: ожидается целое число, получено {value!r}."
        )
    return int(number)


def _to_flag(value: object, description: str) -> int:
    """Преобразует ячейку матрицы инцидентности в 0 или 1.

    Входы:
        value: значение из data_editor (bool, 0/1 или пусто).
        description: описание ячейки для текста ошибки.
    Выходы:
        int — 0 или 1.
    Исключения:
        ValidationError: пустое значение или значение, отличное от 0 и 1.
    """
    if isinstance(value, (bool, np.bool_)):
        return int(value)
    if value is None or value is pd.NA:
        raise ValidationError(f"{description}: пустая ячейка, ожидается 0 или 1.")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValidationError(
            f"{description}: ожидается 0 или 1, получено {value!r}."
        ) from None
    if not np.isfinite(number):
        raise ValidationError(
            f"{description}: ожидается 0 или 1, получено {value!r}."
        )
    if number == 0.0:
        return 0
    if number == 1.0:
        return 1
    raise ValidationError(
        f"{description}: ожидается 0 или 1, получено {value!r}."
    )


def _to_name(value: object, description: str) -> str:
    """Преобразует значение ячейки с именем в непустую строку.

    Входы:
        value: значение из ячейки data_editor.
        description: описание поля для текста ошибки.
    Выходы:
        str — имя без пробелов по краям.
    Исключения:
        ValidationError: пустое имя.
    """
    if value is None or value is pd.NA:
        raise ValidationError(f"{description}: имя не может быть пустым.")
    if not isinstance(value, str) and pd.isna(value):
        raise ValidationError(f"{description}: имя не может быть пустым.")
    name = str(value).strip()
    if not name:
        raise ValidationError(f"{description}: имя не может быть пустым.")
    return name


def _check_unique_names(names: Sequence[str], description: str) -> None:
    """Проверяет, что имена в таблице не повторяются.

    Входы:
        names: список имён.
        description: название списка для текста ошибки.
    Выходы:
        None. При повторе выбрасывает ValidationError.
    """
    seen: set[str] = set()
    for name in names:
        if name in seen:
            raise ValidationError(
                f"{description}: имя «{name}» встречается несколько раз."
            )
        seen.add(name)


def network_to_tables(
    network: Network,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Преобразует сеть в три редактируемые таблицы интерфейса.

    Входы:
        network: сеть (ресурсы, продукты, C, r, A).
    Выходы:
        (resources_df, products_df, incidence_df):
            resources_df — столбцы «Ресурс», «Ёмкость» (строки — ресурсы);
            products_df — столбцы «Продукт», «Цена» (строки — продукты);
            incidence_df — «Ресурс» + столбцы продуктов (строки — ресурсы,
            ячейки 0/1 — матрица A).
    """
    C = np.asarray(network.C)
    r = np.asarray(network.r)
    A = np.asarray(network.A)

    # Для пустых таблиц явно задаём типы столбцов: иначе pandas выводит
    # для пустого списка float, и Streamlit не может сделать текстовый столбец.
    resources_df = pd.DataFrame(
        {
            RESOURCE_NAME_COLUMN: pd.Series(
                list(network.resource_names), dtype="object"
            ),
            CAPACITY_COLUMN: pd.Series(
                [int(value) for value in C], dtype="int64"
            ),
        }
    )
    products_df = pd.DataFrame(
        {
            PRODUCT_NAME_COLUMN: pd.Series(
                list(network.product_names), dtype="object"
            ),
            PRICE_COLUMN: pd.Series([float(value) for value in r], dtype="float64"),
        }
    )
    incidence_data: dict[str, pd.Series] = {
        RESOURCE_NAME_COLUMN: pd.Series(
            list(network.resource_names), dtype="object"
        )
    }
    for product_index, product_name in enumerate(network.product_names):
        incidence_data[product_name] = pd.Series(
            [
                int(A[resource_index, product_index])
                for resource_index in range(network.num_resources)
            ],
            dtype="int64",
        )
    incidence_df = pd.DataFrame(incidence_data)
    return resources_df, products_df, incidence_df


def network_from_tables(
    resources_df: pd.DataFrame,
    products_df: pd.DataFrame,
    incidence_df: pd.DataFrame,
) -> Network:
    """Собирает и проверяет сеть из трёх отредактированных таблиц.

    Столбцы таблицы инцидентности сопоставляются продуктам по позиции, а не
    по заголовку: так переименование продукта в таблице продуктов не требует
    синхронной правки заголовков матрицы A в том же кадре.

    Входы:
        resources_df: «Ресурс», «Ёмкость».
        products_df: «Продукт», «Цена».
        incidence_df: «Ресурс» + столбцы продуктов (значения 0/1).
    Выходы:
        Network — проверенная сеть.
    Исключения:
        ValidationError: нет нужных столбцов, нечисловые значения, пустые
            или повторяющиеся имена, неверные размеры, ошибки validate_network.
    """
    _require_columns(
        resources_df,
        [RESOURCE_NAME_COLUMN, CAPACITY_COLUMN],
        "Ресурсы",
    )
    _require_columns(
        products_df,
        [PRODUCT_NAME_COLUMN, PRICE_COLUMN],
        "Продукты",
    )
    if not isinstance(incidence_df, pd.DataFrame):
        raise ValidationError(
            "Таблица «Матрица инцидентности» должна быть pandas.DataFrame, "
            f"получено {type(incidence_df).__name__}."
        )

    resource_names: list[str] = []
    capacities: list[int] = []
    for row_index in range(len(resources_df)):
        name = _to_name(
            resources_df.iloc[row_index][RESOURCE_NAME_COLUMN],
            f"Строка {row_index + 1} таблицы ресурсов",
        )
        resource_names.append(name)
        capacities.append(
            _to_int(
                resources_df.iloc[row_index][CAPACITY_COLUMN],
                f"Ёмкость ресурса «{name}»",
            )
        )

    product_names: list[str] = []
    prices: list[float] = []
    for row_index in range(len(products_df)):
        name = _to_name(
            products_df.iloc[row_index][PRODUCT_NAME_COLUMN],
            f"Строка {row_index + 1} таблицы продуктов",
        )
        product_names.append(name)
        prices.append(
            _to_float(
                products_df.iloc[row_index][PRICE_COLUMN],
                f"Цена продукта «{name}»",
            )
        )

    _check_unique_names(resource_names, "Имена ресурсов")
    _check_unique_names(product_names, "Имена продуктов")

    m = len(resource_names)
    n = len(product_names)
    incidence_values = incidence_df.iloc[:, 1:]
    if incidence_values.shape != (m, n):
        raise ValidationError(
            f"Матрица инцидентности должна иметь {m} строк (ресурсы) и {n} "
            f"столбцов (продукты), получено {incidence_values.shape[0]} строк "
            f"и {incidence_values.shape[1]} столбцов."
        )

    A = np.zeros((m, n), dtype=int)
    for i in range(m):
        for j in range(n):
            A[i, j] = _to_flag(
                incidence_values.iloc[i, j],
                f"Матрица инцидентности, ресурс «{resource_names[i]}», "
                f"продукт «{product_names[j]}»",
            )

    network = Network(
        resource_names=resource_names,
        product_names=product_names,
        C=np.asarray(capacities, dtype=int),
        r=np.asarray(prices, dtype=float),
        A=A,
    )
    validate_network(network)
    return network


def forecast_to_tables(
    network: Network,
    forecast: DemandForecast,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Преобразует прогноз спроса в две таблицы интерфейса.

    Строки обеих таблиц — продукты сети, столбцы — срезы DCP в порядке
    dcp3 → dcp0. В таблице nu лежат средние прогнозы, в sigma — стандартные
    отклонения; каждая строка относится к продукту, а не к срезу.

    Входы:
        network: сеть (даёт имена продуктов).
        forecast: прогноз с массивами nu и sigma формы (K, n).
    Выходы:
        (nu_df, sigma_df) — таблицы «Продукт» + столбцы DCP.
    """
    nu = np.asarray(forecast.nu)
    sigma = np.asarray(forecast.sigma)
    nu_rows: list[dict[str, object]] = []
    sigma_rows: list[dict[str, object]] = []
    for product_index, product_name in enumerate(network.product_names):
        nu_row: dict[str, object] = {PRODUCT_NAME_COLUMN: product_name}
        sigma_row: dict[str, object] = {PRODUCT_NAME_COLUMN: product_name}
        for dcp_index, dcp_name in enumerate(DCP_COLUMNS):
            nu_row[dcp_name] = float(nu[dcp_index, product_index])
            sigma_row[dcp_name] = float(sigma[dcp_index, product_index])
        nu_rows.append(nu_row)
        sigma_rows.append(sigma_row)
    # columns задаём явно, чтобы пустая сеть тоже давала таблицы с нужными
    # заголовками и их можно было прочитать обратно без ошибок.
    table_columns = [PRODUCT_NAME_COLUMN] + DCP_COLUMNS
    return (
        pd.DataFrame(nu_rows, columns=table_columns),
        pd.DataFrame(sigma_rows, columns=table_columns),
    )


def _forecast_matrix_from_table(
    table: pd.DataFrame,
    product_names: Sequence[str],
    table_label: str,
    value_label: str,
) -> np.ndarray:
    """Читает матрицу прогноза (K, n) из таблицы «продукты × DCP».

    Входы:
        table: таблица с «Продукт» и столбцами DCP.
        product_names: ожидаемый порядок продуктов сети.
        table_label: название таблицы для текста ошибки.
        value_label: название величины (для текста ошибки).
    Выходы:
        np.ndarray формы (K, n): строки — срезы DCP, столбцы — продукты.
    Исключения:
        ValidationError: нет столбцов, строк не столько же, порядок продуктов
            не совпадает, значение не число.
    """
    required_columns = [PRODUCT_NAME_COLUMN] + DCP_COLUMNS
    _require_columns(table, required_columns, table_label)
    if len(table) != len(product_names):
        raise ValidationError(
            f"В таблице «{table_label}» должно быть {len(product_names)} строк "
            f"(по числу продуктов), получено {len(table)}."
        )

    matrix = np.zeros((len(DCP_COLUMNS), len(product_names)), dtype=float)
    for row_index, expected_name in enumerate(product_names):
        row = table.iloc[row_index]
        row_name = _to_name(
            row[PRODUCT_NAME_COLUMN],
            f"Строка {row_index + 1} таблицы «{table_label}»",
        )
        if row_name != expected_name:
            raise ValidationError(
                f"Строка {row_index + 1} таблицы «{table_label}» относится к "
                f"продукту «{row_name}», а в сети продукт «{expected_name}». "
                "Обновите таблицу или верните прежнее имя продукта."
            )
        for dcp_index, dcp_name in enumerate(DCP_COLUMNS):
            matrix[dcp_index, row_index] = _to_float(
                row[dcp_name],
                f"{value_label} для продукта «{expected_name}» на срезе {dcp_name}",
            )
    return matrix


def forecast_from_tables(
    network: Network,
    nu_df: pd.DataFrame,
    sigma_df: pd.DataFrame,
) -> DemandForecast:
    """Собирает и проверяет прогноз из двух таблиц интерфейса.

    Входы:
        network: текущая сеть (порядок продуктов должен совпадать со строками).
        nu_df: таблица средних прогнозов «Продукт» + DCP.
        sigma_df: таблица стандартных отклонений «Продукт» + DCP.
    Выходы:
        DemandForecast — проверенный прогноз.
    Исключения:
        ValidationError: ошибки разбора таблиц или validate_model
            (например, sigma > nu или нарушение монотонности по DCP).
    """
    nu = _forecast_matrix_from_table(
        nu_df,
        network.product_names,
        "Прогноз nu",
        "Прогноз nu",
    )
    sigma = _forecast_matrix_from_table(
        sigma_df,
        network.product_names,
        "Прогноз sigma",
        "Прогноз sigma",
    )
    forecast = DemandForecast(nu=nu, sigma=sigma)
    validate_model(network, forecast)
    return forecast


def _validate_nonnegative_seed(seed: int, description: str) -> int:
    """Проверяет, что seed — целое неотрицательное число (не bool).

    Входы:
        seed: значение seed.
        description: название параметра для текста ошибки.
    Выходы:
        int — проверенное целое значение.
    Исключения:
        ValidationError: не целое, bool или отрицательное значение.
    """
    is_integer = isinstance(seed, (int, np.integer))
    if isinstance(seed, bool) or not is_integer or int(seed) < 0:
        raise ValidationError(
            f"{description} должен быть целым неотрицательным числом, "
            f"получено {seed!r}."
        )
    return int(seed)


def generate_scenario_forecast_tables(
    network: Network,
    scenario_key: str,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, ScenarioForecastResult]:
    """Генерирует прогноз под выбранный сценарий спроса и таблицы интерфейса.

    Генератор numpy.random.Generator создаётся внутри
    generate_scenario_forecast из seed, поэтому одинаковые сеть, сценарий и
    seed дают одинаковые таблицы, а глобальный RNG не затрагивается.

    Входы:
        network: текущая проверенная сеть.
        scenario_key: ключ сценария спроса (low, medium, high).
        seed: seed из настроек запуска (целое неотрицательное число).
    Выходы:
        (nu_df, sigma_df, result): таблицы «Продукт» + срезы DCP и результат
        ScenarioForecastResult с загрузкой рейсов и предупреждением.
    Исключения:
        ValidationError: неверный seed, неизвестный сценарий или сеть.
    """
    resolved_seed = _validate_nonnegative_seed(seed, "Seed генерации прогноза")
    result = generate_scenario_forecast(network, scenario_key, resolved_seed)
    validate_model(network, result.forecast)
    nu_df, sigma_df = forecast_to_tables(network, result.forecast)
    return nu_df, sigma_df, result


def build_combinations(
    optimizers: Sequence[str],
    emsr_rules: Sequence[str],
    methods: Sequence[str],
) -> list[Combination]:
    """Собирает список комбинаций методов по выбору в интерфейсе.

    Порядок фиксирован и не зависит от порядка кликов: сначала FCFS, затем
    методы с лимитами (REOPT_EACH_DCP, ONE_SHOT), внутри — оптимизаторы в
    порядке config.ALL_OPTIMIZERS и правила EMSR в порядке
    config.ALL_EMSR_RULES. Псевдонимы 4DCP/1DCP приводятся к рабочим именам
    через normalize_method_name.

    Входы:
        optimizers: выбранные оптимизаторы (DLP, RLP, PNLP).
        emsr_rules: выбранные правила EMSR (EMSRa, EMSRb).
        methods: выбранные методы (FCFS, REOPT_EACH_DCP/4DCP, ONE_SHOT/1DCP).
    Выходы:
        list[Combination] без дублей в каноническом порядке.
    Исключения:
        ValidationError: пустой список методов, неизвестный метод/оптимизатор/
            правило, либо для метода с лимитами не выбран оптимизатор или
            правило EMSR.
    """
    raw_methods = list(methods)
    if not raw_methods:
        raise ValidationError(
            "Выберите хотя бы один метод: FCFS или метод с лимитами."
        )
    resolved_methods: list[str] = []
    for method in raw_methods:
        resolved = normalize_method_name(method)
        if resolved not in resolved_methods:
            resolved_methods.append(resolved)

    selected_optimizers: list[str] = []
    for optimizer in optimizers:
        if optimizer not in config.ALL_OPTIMIZERS:
            raise ValidationError(
                f"Неизвестный оптимизатор «{optimizer}». Допустимые: "
                + ", ".join(config.ALL_OPTIMIZERS)
                + "."
            )
        if optimizer not in selected_optimizers:
            selected_optimizers.append(optimizer)
    ordered_optimizers = [
        optimizer
        for optimizer in config.ALL_OPTIMIZERS
        if optimizer in selected_optimizers
    ]

    selected_emsr: list[str] = []
    for emsr in emsr_rules:
        if emsr not in config.ALL_EMSR_RULES:
            raise ValidationError(
                f"Неизвестное правило EMSR «{emsr}». Допустимые: "
                + ", ".join(config.ALL_EMSR_RULES)
                + "."
            )
        if emsr not in selected_emsr:
            selected_emsr.append(emsr)
    ordered_emsr = [
        emsr for emsr in config.ALL_EMSR_RULES if emsr in selected_emsr
    ]

    uses_limits = any(
        method != config.METHOD_FCFS for method in resolved_methods
    )
    if uses_limits and not ordered_optimizers:
        raise ValidationError(
            "Для методов с лимитами выберите хотя бы один оптимизатор."
        )
    if uses_limits and not ordered_emsr:
        raise ValidationError(
            "Для методов с лимитами выберите хотя бы одно правило EMSR."
        )

    combinations: list[Combination] = []
    if config.METHOD_FCFS in resolved_methods:
        combinations.append(Combination(config.METHOD_FCFS))
    for method in (config.METHOD_REOPT_EACH_DCP, config.METHOD_ONE_SHOT):
        if method not in resolved_methods:
            continue
        for optimizer in ordered_optimizers:
            for emsr in ordered_emsr:
                combinations.append(
                    Combination(method, optimizer, emsr)
                )
    return combinations


def estimate_run_seconds(
    replications: int,
    num_combinations: int,
) -> float:
    """Оценивает время запуска по числу повторов и комбинаций.

    Ориентир измерен на демо-сети: примерно 0.23 секунды на один повтор при
    13 комбинациях на демо-сети. Линейная оценка нужна только для подсказки
    пользователю перед запуском.

    Входы:
        replications: число повторов R.
        num_combinations: число выбранных комбинаций.
    Выходы:
        float — ожидаемое время в секундах.
    Исключения:
        ValidationError: отрицательные значения.
    """
    if replications < 0:
        raise ValidationError(
            f"Число повторов не может быть отрицательным, получено {replications}."
        )
    if num_combinations < 0:
        raise ValidationError(
            "Число комбинаций не может быть отрицательным, "
            f"получено {num_combinations}."
        )
    return (
        float(replications)
        * UI_REFERENCE_SECONDS_PER_REPLICATION
        * float(num_combinations)
        / float(UI_REFERENCE_COMBINATIONS)
    )


def build_run_signature(
    network: Network,
    forecast: DemandForecast,
    combinations: Sequence[Combination],
    replications: int,
    seed: int,
    demand_params: RealDemandParams | None = None,
) -> str:
    """Строит SHA-256 подпись входов запуска для определения устаревания.

    Подпись зависит от сети, прогноза, параметров реального спроса, списка
    комбинаций, числа повторов и seed. Интерфейс сравнивает подпись текущих
    настроек с подписью показанных результатов: если они различаются,
    результаты помечаются как устаревшие.

    Входы:
        network: сеть.
        forecast: прогноз.
        combinations: список комбинаций в порядке запуска.
        replications: число повторов R.
        seed: базовый seed.
        demand_params: k1 и k2 реального спроса (None — значения по умолчанию).
    Выходы:
        str — шестнадцатеричная строка SHA-256.
    """
    params = RealDemandParams() if demand_params is None else demand_params
    payload = {
        "network": {
            "resource_names": list(network.resource_names),
            "product_names": list(network.product_names),
            "C": np.asarray(network.C, dtype=float).tolist(),
            "r": np.asarray(network.r, dtype=float).tolist(),
            "A": np.asarray(network.A, dtype=int).tolist(),
        },
        "forecast": {
            "nu": np.asarray(forecast.nu, dtype=float).tolist(),
            "sigma": np.asarray(forecast.sigma, dtype=float).tolist(),
        },
        "demand_params": {
            "k1": float(params.k1),
            "k2": float(params.k2),
        },
        "combinations": [combination.label for combination in combinations],
        "replications": int(replications),
        "seed": int(seed),
    }
    serialized = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def build_sensitivity_signature(
    network: Network,
    forecast: DemandForecast,
    combinations: Sequence[Combination],
    k1_values: Sequence[float],
    k2_values: Sequence[float],
    replications: int,
    seed: int,
) -> str:
    """Строит подпись расчёта чувствительности для проверки устаревания.

    Входы:
        network, forecast, combinations: параметры модели.
        k1_values, k2_values: сетки значений.
        replications: число повторов R в точке.
        seed: базовый seed.
    Выходы:
        str — шестнадцатеричная строка SHA-256.
    """
    base_signature = build_run_signature(
        network,
        forecast,
        combinations,
        replications,
        seed,
    )
    payload = {
        "base": base_signature,
        "k1_values": [float(value) for value in k1_values],
        "k2_values": [float(value) for value in k2_values],
    }
    serialized = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def sensitivity_y_range(table: pd.DataFrame) -> tuple[float, float]:
    """Возвращает общий диапазон оси Y для двух графиков чувствительности.

    Диапазон берётся по данным всей таблицы (то есть по всем кривым обеих
    осей сразу), поэтому оба графика сравниваются по одной вертикальной
    шкале: верх шкалы — 1.0 (эффективность не больше 1), а если значения
    вышли выше 1, то максимум плюс отступ; низ — минимум минус отступ.

    Входы:
        table: таблица run_sensitivity.
    Выходы:
        (y_min, y_max), где
            y_min = max(0, min(mean_efficiency) - SENSITIVITY_Y_PADDING),
            y_max = 1.0, если max(mean_efficiency) <= 1.0,
                    иначе max(mean_efficiency) + SENSITIVITY_Y_PADDING.
        Для пустой таблицы — (0.0, 1.0).
    """
    if table.empty:
        return 0.0, 1.0
    means = table[SENSITIVITY_MEAN_COLUMN].to_numpy(dtype=float)
    lowest = float(np.min(means))
    highest = float(np.max(means))
    # Ниже нуля эффективность не бывает, поэтому отступ вниз не уводит шкалу
    # в отрицательные значения.
    y_min = max(0.0, lowest - SENSITIVITY_Y_PADDING)
    y_max = 1.0 if highest <= 1.0 else highest + SENSITIVITY_Y_PADDING
    return y_min, y_max


def sensitivity_points_table(
    table: pd.DataFrame,
    parameter: str,
    labels: Sequence[str],
) -> pd.DataFrame:
    """Собирает компактную таблицу точек чувствительности по одной оси.

    Строки — значения параметра по возрастанию, столбцы — выбранные
    комбинации в переданном порядке. В ячейках средняя эффективность,
    округлённая до 4 знаков; если комбинации в точке нет, ячейка пустая.

    Входы:
        table: таблица run_sensitivity.
        parameter: ось чувствительности ("k1" или "k2").
        labels: подписи комбинаций (они же заголовки столбцов).
    Выходы:
        pd.DataFrame со столбцом «Значение» и столбцами комбинаций.
    """
    subset = table[table[SENSITIVITY_PARAMETER_COLUMN] == parameter]
    rows: list[dict[str, object]] = []
    for value in sorted(subset[SENSITIVITY_VALUE_COLUMN].unique()):
        row: dict[str, object] = {
            SENSITIVITY_VALUE_LABEL: round(float(value), 4)
        }
        for label in labels:
            cell = subset[
                (subset[SENSITIVITY_VALUE_COLUMN] == value)
                & (subset[SENSITIVITY_COMBINATION_COLUMN] == label)
            ]
            if cell.empty:
                row[label] = None
            else:
                mean_value = float(cell.iloc[0][SENSITIVITY_MEAN_COLUMN])
                row[label] = round(mean_value, 4)
        rows.append(row)
    return pd.DataFrame(rows, columns=[SENSITIVITY_VALUE_LABEL, *labels])


def method_display_name(method_name: str) -> str:
    """Возвращает короткое пользовательское имя метода для интерфейса.

    Входы:
        method_name: рабочее имя (REOPT_EACH_DCP, ONE_SHOT, FCFS) или
            короткое имя/псевдоним (4DCP, 1DCP).
    Выходы:
        str — «4DCP», «1DCP» или «FCFS».
    Исключения:
        ValueError: имя не относится ни к одному известному методу.
    """
    return config.method_short_name(method_name)


def _label_or_dash(value: object, labels: Mapping[str, str]) -> str:
    """Преобразует техническое имя в подпись или прочерк для пустого места.

    Входы:
        value: значение ячейки (строка или NaN/None для FCFS).
        labels: словарь техническое имя -> русская подпись.
    Выходы:
        str — подпись, исходное имя или «—».
    """
    if value is None or value is pd.NA:
        return NO_LIMIT_LABEL
    if not isinstance(value, str) and pd.isna(value):
        return NO_LIMIT_LABEL
    text = str(value)
    return labels.get(text, text)


def comparison_display_table(results: SimulationResults) -> pd.DataFrame:
    """Готовит сравнительную таблицу комбинаций с русскими заголовками.

    Входы:
        results: результат run_simulation.
    Выходы:
        pd.DataFrame — копия compare_combinations с переименованными
        столбцами; оптимизатор, правило EMSR и метод заменены на подписи
        (для FCFS в оптимизаторе и EMSR стоит «—»).
    Исключения:
        ValidationError: не SimulationResults или нет нужных столбцов
            (проверяется внутри compare_combinations).
    """
    table = compare_combinations(results)
    display = table.rename(columns=COMPARISON_COLUMN_LABELS).copy()
    display[COMPARISON_COLUMN_LABELS["optimizer"]] = [
        _label_or_dash(value, OPTIMIZER_LABELS) for value in table["optimizer"]
    ]
    display[COMPARISON_COLUMN_LABELS["emsr"]] = [
        _label_or_dash(value, EMSR_RULE_LABELS) for value in table["emsr"]
    ]
    display[COMPARISON_COLUMN_LABELS["method"]] = [
        _label_or_dash(value, METHOD_LABELS) for value in table["method"]
    ]
    return display


def summary_display_table(results: SimulationResults) -> pd.DataFrame:
    """Готовит краткую сравнительную таблицу для вкладки «Результаты».

    Возвращает четыре столбца: «Комбинация», «Средняя эффективность»,
    «Средняя выручка», «Прирост к FCFS» (у FCFS стоит «—»).

    Входы:
        results: результат run_simulation.
    Выходы:
        pd.DataFrame из четырёх столбцов.
    Исключения:
        ValidationError: объект не SimulationResults.
    """
    return build_summary_table(results)


def _mean_total_of_columns(
    subset: pd.DataFrame,
    columns: Sequence[str],
) -> float:
    """Среднее по повторам от суммы нескольких столбцов таблицы повторов.

    Для одной комбинации складывает значения столбцов (например, отказы по
    всем продуктам) в каждой строке-повторе, а затем усредняет суммы по
    повторам.

    Входы:
        subset: строки таблицы повторов одной комбинации.
        columns: столбцы, которые надо сложить (по одному на продукт).
    Выходы:
        float — среднее значение суммы на один повтор (0.0, если столбцов нет).
    """
    total = 0.0
    for column in columns:
        total += float(subset[column].mean())
    return total


def request_funnel_table(results: SimulationResults) -> pd.DataFrame:
    """Готовит «воронку» запросов одного повтора по каждой комбинации.

    Строки — этапы воронки: сколько запросов пришло, сколько принято и
    сколько отклонено по каждой причине. Значения — средние на один повтор
    по всем повторам запуска. Для каждой комбинации выполняется баланс
    «поступило = принято + отклонено по лимиту + отклонено из-за нехватки
    мест», потому что каждому запросу касса выносит ровно одно решение.

    Входы:
        results: результат run_simulation.
    Выходы:
        pd.DataFrame: столбец «Показатель» и по столбцу на каждую комбинацию
        (подписи Combination.label). Числа не округляются: округление —
        дело отображения.
    Исключения:
        ValidationError: не SimulationResults или в таблице повторов нет
        нужных столбцов.
    """
    compare = compare_combinations(results)
    labels = [str(value) for value in compare[COMBINATION_COLUMN]]
    table = results.table
    number_of_products = len(results.network.product_names)
    required = [COMBINATION_COLUMN, NUM_REQUESTS_COLUMN]
    for product_index in range(number_of_products):
        required.append(f"{ACCEPTED_PREFIX}{product_index}")
        required.append(f"{REJECTED_BY_LIMIT_PREFIX}{product_index}")
        required.append(f"{REJECTED_NO_SEATS_PREFIX}{product_index}")
    missing = [column for column in required if column not in table.columns]
    if missing:
        raise ValidationError(
            "В таблице повторов нет столбцов для воронки: "
            + ", ".join(missing)
            + "."
        )

    # Индексы продуктов для трёх слагаемых баланса: принято и два вида
    # отказов. Воронка складывает их по всем продуктам.
    accepted_columns = [
        f"{ACCEPTED_PREFIX}{index}" for index in range(number_of_products)
    ]
    rejected_by_limit_columns = [
        f"{REJECTED_BY_LIMIT_PREFIX}{index}"
        for index in range(number_of_products)
    ]
    rejected_no_seats_columns = [
        f"{REJECTED_NO_SEATS_PREFIX}{index}"
        for index in range(number_of_products)
    ]

    arrived_row: dict[str, object] = {FUNNEL_MEASURE_COLUMN: FUNNEL_ARRIVED_LABEL}
    accepted_row: dict[str, object] = {FUNNEL_MEASURE_COLUMN: FUNNEL_ACCEPTED_LABEL}
    by_limit_row: dict[str, object] = {
        FUNNEL_MEASURE_COLUMN: REJECTED_BY_LIMIT_COLUMN
    }
    no_seats_row: dict[str, object] = {
        FUNNEL_MEASURE_COLUMN: REJECTED_NO_SEATS_COLUMN
    }
    for label in labels:
        subset = table[table[COMBINATION_COLUMN].astype(str) == label]
        arrived_row[label] = float(subset[NUM_REQUESTS_COLUMN].mean())
        accepted_row[label] = _mean_total_of_columns(subset, accepted_columns)
        by_limit_row[label] = _mean_total_of_columns(
            subset, rejected_by_limit_columns
        )
        no_seats_row[label] = _mean_total_of_columns(
            subset, rejected_no_seats_columns
        )
    return pd.DataFrame(
        [arrived_row, accepted_row, by_limit_row, no_seats_row],
        columns=[FUNNEL_MEASURE_COLUMN] + labels,
    )


def request_funnel_display_table(results: SimulationResults) -> pd.DataFrame:
    """Готовит воронку для показа на экране: те же числа, округлённые до 0,1.

    Точные средние значения остаются в request_funnel_table (там баланс
    «поступило = принято + отказы» выполняется точно и проверяется тестами);
    округление делается только для экрана, поэтому сумма трёх нижних строк
    сходится с «Всего поступило» приближённо — с точностью округления.

    Входы:
        results: результат run_simulation.
    Выходы:
        pd.DataFrame: столбец «Показатель» и по столбцу на каждую комбинацию
        с числами, округлёнными до FUNNEL_DISPLAY_DECIMALS знаков.
    Исключения:
        ValidationError: не SimulationResults или нет нужных столбцов
        (проверяется внутри request_funnel_table).
    """
    table = request_funnel_table(results)
    display = table.copy()
    for column in display.columns:
        if column == FUNNEL_MEASURE_COLUMN:
            continue
        display[column] = (
            display[column].astype(float).round(FUNNEL_DISPLAY_DECIMALS)
        )
    return display


def _window_labels_for_count(window_count: int) -> list[str]:
    """Возвращает подписи срезов DCP для заданного числа строк.

    Входы:
        window_count: число срезов (обычно K = 4).
    Выходы:
        list[str] — имена срезов; для K = 4 это config.DCP_NAMES, для K = 1
        «весь горизонт», иначе «срез 1», «срез 2», ...
    """
    if window_count == 1:
        return [WHOLE_HORIZON_LABEL]
    if window_count == len(DCP_COLUMNS):
        return list(DCP_COLUMNS)
    return [f"срез {index + 1}" for index in range(window_count)]


def _limits_window_labels(limits_history: Sequence[BookingLimits]) -> list[str]:
    """Подписи срезов для limits_history: для ONE_SHOT — весь горизонт.

    Входы:
        limits_history: история лимитов из MethodResult.
    Выходы:
        list[str] — подписи в порядке истории: для одного расчёта ONE_SHOT
        «весь горизонт», для нескольких — имена срезов DCP.
    """
    history_length = len(limits_history)
    if history_length == 1:
        return [WHOLE_HORIZON_LABEL]
    return _window_labels_for_count(history_length)


def _limit_cell_value(limit_value: float, is_profitable: bool) -> str:
    """Готовит значение столбца «Лимит» для продукта на одном рейсе.

    Продукт закрыт, если его лимит равен 0 или он невыгоден на этом рейсе
    (скорректированная выручка r_adj отрицательна). Такой продукт помечается
    текстом «0 (закрыт)», остальные показываются целым числом мест: иначе
    ноль и закрытый продукт выглядели бы одинаково.

    Столбец целиком текстовый: числа мест тоже печатаются строкой, потому
    что таблица на экране не должна смешивать числа и пометку «закрыт» в
    одном столбце (иначе Streamlit превращает весь столбец в текст сам).

    Входы:
        limit_value: лимит b[i][j] — сколько мест рейса i можно занять под
            продукт j.
        is_profitable: выгоден ли продукт на этом рейсе (r_adj не отрицательна).
    Выходы:
        str: целое число мест строкой («50») либо «0 (закрыт)».
    """
    rounded_limit = round(limit_value)
    if rounded_limit <= 0 or not is_profitable:
        return LIMIT_CLOSED_LABEL
    return str(rounded_limit)


def flight_hierarchy_table(
    limits: BookingLimits,
    network: Network,
    resource_index: int,
) -> pd.DataFrame:
    """Строит таблицу иерархии продуктов одного рейса на одном срезе DCP.

    Продукты идут в том порядке, в каком их выстроила иерархия вложенности:
    сверху самый высокий по скорректированной выручке r_adj, ниже — остальные
    по убыванию. По этой таблице видно, как из цен и двойственных оценок
    получились лимиты: верхний продукт забирает всю ёмкость, каждый следующий
    получает остаток после защит вышестоящих.

    Входы:
        limits: лимиты одного среза DCP (BookingLimits).
        network: сеть (цены r, имена продуктов и рейсов).
        resource_index: номер рейса i в диапазоне 0..m-1.
    Выходы:
        pd.DataFrame: столбцы «Продукт», «Цена», «Скорректированная выручка
        (r_adj)», «Лимит»; по строке на продукт, использующий этот рейс.
        В столбце «Лимит» стоит число мест (текстом), а у продукта, закрытого
        на этом рейсе (лимит 0 или отрицательная r_adj), — «0 (закрыт)».
    Исключения:
        ValidationError: номер рейса вне диапазона, форма матриц r_adj или b
        не совпадает с сетью, в иерархии встретился неизвестный продукт.
    """
    resource_names = list(network.resource_names)
    product_names = list(network.product_names)
    resource_count = len(resource_names)
    product_count = len(product_names)
    if not 0 <= int(resource_index) < resource_count:
        raise ValidationError(
            f"Номер рейса {resource_index} вне диапазона "
            f"0..{resource_count - 1}."
        )
    expected_shape = (resource_count, product_count)
    adjusted = np.asarray(limits.r_adj, dtype=float)
    if adjusted.shape != expected_shape:
        raise ValidationError(
            "Матрица скорректированной выручки r_adj должна иметь форму "
            f"{expected_shape}, получена {adjusted.shape}."
        )
    bounds = np.asarray(limits.b, dtype=float)
    if bounds.shape != expected_shape:
        raise ValidationError(
            f"Матрица лимитов b должна иметь форму {expected_shape}, "
            f"получена {bounds.shape}."
        )
    profitable = np.asarray(limits.is_profitable, dtype=bool)
    prices = np.asarray(network.r, dtype=float)
    order = np.asarray(limits.order_by_resource[int(resource_index)], dtype=int)
    rows: list[dict[str, object]] = []
    for product_index in order:
        if not 0 <= int(product_index) < product_count:
            raise ValidationError(
                f"В иерархии рейса «{resource_names[resource_index]}» "
                f"неизвестный продукт {product_index}."
            )
        is_profitable = bool(profitable[resource_index, product_index])
        limit_value = float(bounds[resource_index, product_index])
        rows.append(
            {
                PRODUCT_NAME_COLUMN: product_names[product_index],
                PRICE_COLUMN: float(prices[product_index]),
                ADJUSTED_REVENUE_COLUMN: float(
                    adjusted[resource_index, product_index]
                ),
                LIMIT_COLUMN: _limit_cell_value(limit_value, is_profitable),
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            PRODUCT_NAME_COLUMN,
            PRICE_COLUMN,
            ADJUSTED_REVENUE_COLUMN,
            LIMIT_COLUMN,
        ],
    )


def _plain_number(value: float) -> str:
    """Печатает число без лишней дробной части: 18.0 → «18», 17.5 → «17.5».

    Входы:
        value: число для показа в тексте интерфейса.
    Выходы:
        str: короткая запись числа.
    """
    number = float(value)
    if number.is_integer():
        return str(int(number))
    return f"{number:g}"


def _money_value(value: float) -> int | float:
    """Возвращает целое число для целых сумм и дробное — для остальных.

    Нужно для таблиц интерфейса: деньги в демо-сети целые, и «600» читается
    лучше, чем «600.0»; если цена или сумма дробная (17.5 * 3 = 52.5),
    число остаётся дробным и ничего не теряется.

    Входы:
        value: сумма или цена в деньгах.
    Выходы:
        int или float: 600.0 → 600, 52.5 → 52.5.
    """
    number = float(value)
    if number.is_integer():
        return int(number)
    return number


def dual_prices_line(window: LimitsWindowView) -> str:
    """Собирает строку с двойственными оценками π всех рейсов одного среза.

    Строка нужна в блоке «Как получены лимиты»: она показывает, сколько
    денег приносит одно место каждого рейса в этом срезе DCP. Именно на
    π остальных рейсов уменьшается цена продукта при расчёте r_adj.

    Входы:
        window: срез из limits_window_views (в нём таблица π по рейсам).
    Выходы:
        str: «Оценка одного места (π): TLL — LED 18, LED — SVO 42» — имя
        рейса и оценка его места без лишних знаков (целое печатается как
        «18», а не «18.0»).
    Исключения:
        ValidationError: в таблице π нет нужных столбцов.
    """
    table = window.duals_table
    _require_columns(table, [FLIGHT_COLUMN, DUAL_PRICE_COLUMN], "Двойственные оценки")
    parts: list[str] = []
    for _, row in table.iterrows():
        flight_name = str(row[FLIGHT_COLUMN])
        price_text = _plain_number(float(row[DUAL_PRICE_COLUMN]))
        parts.append(f"{flight_name} {price_text}")
    return f"{DUAL_PRICE_COLUMN}: " + ", ".join(parts)


def limits_window_views(
    limits_history: Sequence[BookingLimits],
    network: Network,
) -> list[LimitsWindowView]:
    """Собирает содержимое блока «Как получены лимиты» по срезам DCP.

    Входы:
        limits_history: история BookingLimits из MethodResult (для FCFS
            пустая — тогда и список пустой).
        network: сеть, по которой считались лимиты.
    Выходы:
        list[LimitsWindowView]: по элементу на срез; в каждом подпись среза,
        таблица двойственных оценок π по рейсам и таблица иерархии по
        каждому рейсу (см. flight_hierarchy_table).
    Исключения:
        ValidationError: длина вектора duals не совпадает с числом рейсов
        или форма матриц лимитов не совпадает с сетью.
    """
    resource_names = list(network.resource_names)
    labels = _limits_window_labels(limits_history)
    views: list[LimitsWindowView] = []
    for history_index, limits in enumerate(limits_history):
        duals = np.asarray(limits.duals, dtype=float)
        if duals.shape != (len(resource_names),):
            raise ValidationError(
                f"Вектор duals должен иметь длину {len(resource_names)}, "
                f"получена форма {duals.shape}."
            )
        duals_rows: list[dict[str, object]] = []
        for resource_index, resource_name in enumerate(resource_names):
            duals_rows.append(
                {
                    FLIGHT_COLUMN: resource_name,
                    DUAL_PRICE_COLUMN: float(duals[resource_index]),
                }
            )
        flight_tables: dict[str, pd.DataFrame] = {}
        for resource_index, resource_name in enumerate(resource_names):
            flight_tables[resource_name] = flight_hierarchy_table(
                limits, network, resource_index
            )
        views.append(
            LimitsWindowView(
                label=labels[history_index],
                duals_table=pd.DataFrame(
                    duals_rows, columns=[FLIGHT_COLUMN, DUAL_PRICE_COLUMN]
                ),
                flight_tables=flight_tables,
            )
        )
    return views


def reconciliation_table(
    network: Network,
    method_result: MethodResult,
    oracle_plan: np.ndarray,
) -> pd.DataFrame:
    """Готовит сверку по продуктам: пришло, принято, отказы, выручка, эталон.

    Отказы разложены по причинам: «из-за лимитов» (запрос упёрся в лимит
    бронирования) и «из-за нехватки мест» (на рейсе физически не осталось
    мест). Принято плюс оба вида отказов равно числу пришедших запросов
    продукта. Последний столбец показывает, сколько запросов продукта принял
    бы эталонный оптимум (полное знание потока запросов этого повтора) —
    по нему видно, где метод теряет выручку.

    Входы:
        network: сеть (цены r и имена продуктов).
        method_result: результат run_method для одного повтора.
        oracle_plan: план эталонного оптимума x[j] — сколько запросов
            продукта j он принимает, вектор длины n.
    Выходы:
        pd.DataFrame: по строке на продукт и строка «Итого»; выручка продукта
        считается как r[j] * принято[j] (исходная цена). Цена печатается
        коротко (40, а не 40.0) через _plain_number, у строки «Итого» вместо
        цены стоит «—»; выручка остаётся числом и округляется до целого, когда
        она целая.
    Исключения:
        ValidationError: векторы результата или план эталонного оптимума
        не совпадают по длине с числом продуктов сети.
    """
    product_names = list(network.product_names)
    product_count = len(product_names)
    arrived = np.asarray(method_result.requests_by_product, dtype=int)
    accepted = np.asarray(method_result.accepted_by_product, dtype=int)
    rejected_by_limit = np.asarray(
        method_result.rejected_by_limit_by_product, dtype=int
    )
    rejected_no_seats = np.asarray(
        method_result.rejected_no_seats_by_product, dtype=int
    )
    plan = np.asarray(oracle_plan, dtype=float)
    if plan.shape != (product_count,):
        raise ValidationError(
            "План эталонного оптимума должен иметь длину "
            f"{product_count}, получена форма {plan.shape}."
        )
    if arrived.shape != (product_count,):
        raise ValidationError(
            f"Вектор requests_by_product должен иметь длину {product_count}, "
            f"получена форма {arrived.shape}."
        )
    if accepted.shape != (product_count,):
        raise ValidationError(
            f"Вектор accepted_by_product должен иметь длину {product_count}, "
            f"получена форма {accepted.shape}."
        )
    if rejected_by_limit.shape != (product_count,):
        raise ValidationError(
            "Вектор rejected_by_limit_by_product должен иметь длину "
            f"{product_count}, получена форма {rejected_by_limit.shape}."
        )
    if rejected_no_seats.shape != (product_count,):
        raise ValidationError(
            "Вектор rejected_no_seats_by_product должен иметь длину "
            f"{product_count}, получена форма {rejected_no_seats.shape}."
        )
    prices = np.asarray(network.r, dtype=float)
    rows: list[dict[str, object]] = []
    total_arrived = 0
    total_accepted = 0
    total_by_limit = 0
    total_no_seats = 0
    total_revenue = 0.0
    total_oracle = 0
    for product_index in range(product_count):
        arrived_count = int(arrived[product_index])
        accepted_count = int(accepted[product_index])
        by_limit_count = int(rejected_by_limit[product_index])
        no_seats_count = int(rejected_no_seats[product_index])
        # План эталонного оптимума целочисленный (места неделимы), но
        # решатель отдаёт его как float — округляем к целому числу запросов.
        oracle_count = round(float(plan[product_index]))
        revenue = float(prices[product_index]) * accepted_count
        total_arrived += arrived_count
        total_accepted += accepted_count
        total_by_limit += by_limit_count
        total_no_seats += no_seats_count
        total_revenue += revenue
        total_oracle += oracle_count
        rows.append(
            {
                PRODUCT_NAME_COLUMN: product_names[product_index],
                PRICE_COLUMN: _plain_number(prices[product_index]),
                ARRIVED_COLUMN: arrived_count,
                ACCEPTED_COLUMN: accepted_count,
                REJECTED_BY_LIMIT_COLUMN: by_limit_count,
                REJECTED_NO_SEATS_COLUMN: no_seats_count,
                REVENUE_COLUMN: _money_value(revenue),
                ORACLE_PLAN_COLUMN: oracle_count,
            }
        )
    rows.append(
        {
            PRODUCT_NAME_COLUMN: TOTAL_ROW_LABEL,
            PRICE_COLUMN: NO_LIMIT_LABEL,
            ARRIVED_COLUMN: total_arrived,
            ACCEPTED_COLUMN: total_accepted,
            REJECTED_BY_LIMIT_COLUMN: total_by_limit,
            REJECTED_NO_SEATS_COLUMN: total_no_seats,
            REVENUE_COLUMN: _money_value(total_revenue),
            ORACLE_PLAN_COLUMN: total_oracle,
        }
    )
    return pd.DataFrame(
        rows,
        columns=[
            PRODUCT_NAME_COLUMN,
            PRICE_COLUMN,
            ARRIVED_COLUMN,
            ACCEPTED_COLUMN,
            REJECTED_BY_LIMIT_COLUMN,
            REJECTED_NO_SEATS_COLUMN,
            REVENUE_COLUMN,
            ORACLE_PLAN_COLUMN,
        ],
    )


def flight_load_table(
    network: Network,
    method_result: MethodResult,
) -> pd.DataFrame:
    """Готовит таблицу загрузки рейсов одного повтора.

    Показывает, сколько мест каждого рейса продано и сколько осталось
    свободными: по свободным местам видно, принимал ли метод запросы до
    самого вылета или упирался в лимиты.

    Входы:
        network: сеть (вместимости C и имена рейсов).
        method_result: результат run_method для одного повтора.
    Выходы:
        pd.DataFrame: столбцы «Рейс», «Вместимость (C)», «Продано мест»,
        «Свободно мест» — по строке на рейс. Места целые, поэтому вместимость
        округляется к целому числу мест.
    Исключения:
        ValidationError: вектор продаж не совпадает по длине с числом
        рейсов или вместимость не положительна.
    """
    resource_names = list(network.resource_names)
    resource_count = len(resource_names)
    capacities = np.asarray(network.C, dtype=float)
    sold = np.asarray(method_result.sold_by_resource, dtype=int)
    if capacities.shape != (resource_count,):
        raise ValidationError(
            f"Вектор вместимостей C должен иметь длину {resource_count}, "
            f"получена форма {capacities.shape}."
        )
    if sold.shape != (resource_count,):
        raise ValidationError(
            "Вектор sold_by_resource должен иметь длину "
            f"{resource_count}, получена форма {sold.shape}."
        )
    rows: list[dict[str, object]] = []
    for resource_index in range(resource_count):
        capacity = float(capacities[resource_index])
        if capacity <= 0.0:
            raise ValidationError(
                "Вместимость рейса должна быть положительной, "
                f"получено {capacity} у рейса «{resource_names[resource_index]}»."
            )
        sold_count = int(sold[resource_index])
        free_count = round(capacity) - sold_count
        rows.append(
            {
                FLIGHT_COLUMN: resource_names[resource_index],
                CAPACITY_LEFT_COLUMN: round(capacity),
                SOLD_COLUMN: sold_count,
                FREE_SEATS_COLUMN: free_count,
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            FLIGHT_COLUMN,
            CAPACITY_LEFT_COLUMN,
            SOLD_COLUMN,
            FREE_SEATS_COLUMN,
        ],
    )


def request_log_to_dataframe(
    method_result: MethodResult,
    network: Network,
    window_count: int,
) -> pd.DataFrame:
    """Готовит поминутный журнал потока запросов одного повтора.

    Журнал ведётся кассой только при record_log = True (см. cashdesk.run_method):
    каждая строка — один запрос в порядке прихода, со временем до вылета,
    срезом DCP, продуктом, свободным остатком лимита и решением кассы.
    Время показываем как «минут до вылета»: горизонт идёт от 0 (старт продаж)
    до HORIZON_MINUTES (вылет), поэтому минута горизонта переводится как
    HORIZON_MINUTES − минута, и запросы у самого вылета получают малые числа.

    Входы:
        method_result: результат run_method с record_log = True.
        network: сеть (имена продуктов).
        window_count: число срезов (окон) спроса; по нему строятся подписи
            столбца «Срез DCP».
    Выходы:
        pd.DataFrame: столбцы «Минут до вылета», «Срез DCP», «Продукт»,
        «Свободный лимит», «Решение». Для FCFS лимитов нет, поэтому в
        столбце «Свободный лимит» стоит «—» (None в журнале).
    Исключения:
        ValidationError: в журнале неизвестный продукт или срез, минута вне
        горизонта, либо число окон не положительно.
    """
    if window_count < 1:
        raise ValidationError(
            f"Число срезов DCP должно быть положительным, получено {window_count}."
        )
    window_labels = _window_labels_for_count(int(window_count))
    product_names = list(network.product_names)
    rows: list[dict[str, object]] = []
    for record in method_result.request_log:
        product_index = int(record[LOG_PRODUCT_KEY])
        window_index = int(record[LOG_WINDOW_KEY])
        minute = int(record[LOG_MINUTE_KEY])
        if product_index < 0 or product_index >= len(product_names):
            raise ValidationError(
                f"В журнале запросов неизвестный продукт {product_index}."
            )
        if window_index < 0 or window_index >= len(window_labels):
            raise ValidationError(
                f"В журнале запросов неизвестный срез DCP {window_index}."
            )
        if minute < 0 or minute >= config.HORIZON_MINUTES:
            raise ValidationError(
                f"В журнале запросов минута {minute} вне горизонта "
                f"0..{config.HORIZON_MINUTES - 1}."
            )
        available_limit = record[LOG_LIMIT_KEY]
        row: dict[str, object] = {
            MINUTES_BEFORE_DEPARTURE_COLUMN: config.HORIZON_MINUTES - minute,
            WINDOW_COLUMN: window_labels[window_index],
            PRODUCT_NAME_COLUMN: product_names[product_index],
        }
        if available_limit is None:
            row[LOG_LIMIT_COLUMN] = NO_LIMIT_LABEL
        else:
            # Лимиты — целое число мест; показываем их без «.0», если решатель
            # не добавил дробную часть (запасной вариант — оставить float).
            limit_value = float(available_limit)
            if limit_value.is_integer():
                row[LOG_LIMIT_COLUMN] = int(limit_value)
            else:
                row[LOG_LIMIT_COLUMN] = limit_value
        row[LOG_DECISION_COLUMN] = str(record[LOG_DECISION_KEY])
        rows.append(row)
    return pd.DataFrame(
        rows,
        columns=[
            MINUTES_BEFORE_DEPARTURE_COLUMN,
            WINDOW_COLUMN,
            PRODUCT_NAME_COLUMN,
            LOG_LIMIT_COLUMN,
            LOG_DECISION_COLUMN,
        ],
    )


def filter_request_log(
    log_table: pd.DataFrame,
    product_name: str | None = None,
    decision: str | None = None,
) -> pd.DataFrame:
    """Фильтрует журнал запросов по продукту и решению кассы.

    Входы:
        log_table: таблица из request_log_to_dataframe.
        product_name: имя продукта для отбора; None или «Все» — все продукты.
        decision: решение кассы для отбора; None или «Все» — все решения.
    Выходы:
        pd.DataFrame — отфильтрованные строки с прежними столбцами.
    """
    filtered = log_table
    if product_name is not None and product_name != LOG_ALL_LABEL:
        filtered = filtered[filtered[PRODUCT_NAME_COLUMN] == product_name]
    if decision is not None and decision != LOG_ALL_LABEL:
        filtered = filtered[filtered[LOG_DECISION_COLUMN] == decision]
    return filtered.copy()


def request_log_decisions() -> list[str]:
    """Возвращает список возможных решений кассы для выпадающего списка.

    Выходы:
        list[str]: «Все», затем «Принят», «Отклонён по лимиту», «Нет мест».
    """
    return [
        LOG_ALL_LABEL,
        DECISION_ACCEPTED,
        DECISION_REJECTED_BY_LIMIT,
        DECISION_REJECTED_NO_SEATS,
    ]


def _replication_rng_and_optimizer_seed(
    seed: int,
    replication_number: int,
) -> tuple[np.random.Generator, int]:
    """Воспроизводит потоки генераторов повтора так же, как run_simulation.

    Схема: SeedSequence(seed).spawn(replication_number)[-1] даёт тот же
    дочерний поток, что и повтор с номером replication_number в
    run_simulation; затем он делится на поток спроса и поток seed RLP.

    Входы:
        seed: базовый seed запуска (целое неотрицательное).
        replication_number: номер повтора, начиная с 1.
    Выходы:
        (demand_rng, optimizer_seed) — генератор спроса и seed сценариев RLP.
    Исключения:
        ValidationError: нецелые/отрицательные seed или номер повтора,
            bool вместо числа.
    """
    seed_is_integer = isinstance(seed, (int, np.integer))
    if isinstance(seed, bool) or not seed_is_integer or int(seed) < 0:
        raise ValidationError(
            "Базовый seed должен быть целым неотрицательным числом, "
            f"получено {seed!r}."
        )
    number_is_integer = isinstance(
        replication_number, (int, np.integer)
    )
    if (
        isinstance(replication_number, bool)
        or not number_is_integer
        or int(replication_number) < 1
    ):
        raise ValidationError(
            "Номер повтора должен быть целым числом не меньше 1, "
            f"получено {replication_number!r}."
        )
    root_sequence = np.random.SeedSequence(int(seed))
    replication_sequence = root_sequence.spawn(int(replication_number))[-1]
    demand_sequence, optimizer_sequence = replication_sequence.spawn(2)
    demand_rng = np.random.default_rng(demand_sequence)
    optimizer_rng = np.random.default_rng(optimizer_sequence)
    optimizer_seed = int(
        optimizer_rng.integers(
            0, config.REPLICATION_OPTIMIZER_SEED_UPPER_BOUND
        )
    )
    return demand_rng, optimizer_seed


def run_single_replication(
    network: Network,
    forecast: DemandForecast,
    combination: Combination,
    seed: int,
    replication_number: int = 1,
    demand_params: RealDemandParams | None = None,
) -> SingleReplicationView:
    """Повторяет один повтор симуляции и показывает его «внутренности».

    Спрос и seed RLP воспроизводятся так же, как в run_simulation, поэтому
    номер повтора соответствует строке таблицы повторов того же запуска.
    Для выбранной комбинации показываются сверка по продуктам (пришло,
    принято, отказы по причинам, выручка и сколько принял бы эталонный
    оптимум), загрузка рейсов, поминутный журнал потока запросов (касса
    пишется с record_log = True), число запросов по срезам и продуктам, а
    также блок «Как получены лимиты» — двойственные оценки π и иерархия
    продуктов на каждом рейсе по срезам DCP.

    Входы:
        network: сеть.
        forecast: исходный прогноз (по нему считаются лимиты).
        combination: выбранная комбинация (FCFS или метод с лимитами).
        seed: базовый seed запуска.
        replication_number: номер повтора, начиная с 1.
        demand_params: k1 и k2 реального спроса (None — значения по умолчанию).
    Выходы:
        SingleReplicationView со всеми таблицами одного повтора.
    Исключения:
        ValidationError: некорректные сеть, прогноз, комбинация,
            seed или номер повтора.
        RuntimeError: оракул не смог решить задачу.
    """
    validate_model(network, forecast)
    if not isinstance(combination, Combination):
        raise ValidationError(
            "Ожидается Combination для одного повтора, "
            f"получено {combination!r}."
        )

    demand_rng, optimizer_seed = _replication_rng_and_optimizer_seed(
        seed, replication_number
    )
    demand = generate_replication_demand(
        forecast, demand_rng, demand_params
    )
    oracle_result = solve_oracle(network, demand.requests)
    oracle_revenue = float(oracle_result.revenue)

    method_name = normalize_method_name(combination.method_name)
    # Журнал запросов нужен вкладке «Один повтор», поэтому здесь касса
    # пишет его целиком (в многократных повторах журнал не ведётся).
    if method_name == config.METHOD_FCFS:
        method_result = run_method(
            config.METHOD_FCFS,
            network,
            forecast,
            demand.requests,
            seed=optimizer_seed,
            record_log=True,
        )
    else:
        method_result = run_method(
            method_name,
            network,
            forecast,
            demand.requests,
            optimizer_name=combination.optimizer_name,
            emsr_name=combination.emsr_name,
            seed=optimizer_seed,
            record_log=True,
        )

    revenue = float(method_result.revenue)
    efficiency = compute_efficiency(revenue, oracle_revenue)
    # Число срезов DCP берём из числа запросов по окнам: оно совпадает
    # с числом строк таблицы nu прогноза и с подписями срезов.
    window_count = int(np.asarray(demand.request_counts).shape[0])
    return SingleReplicationView(
        replication_number=int(replication_number),
        combination_label=combination.label,
        revenue=revenue,
        oracle_revenue=oracle_revenue,
        efficiency=efficiency,
        num_requests=len(demand.requests),
        reconciliation_table=reconciliation_table(
            network, method_result, oracle_result.x
        ),
        flight_load_table=flight_load_table(network, method_result),
        request_log_table=request_log_to_dataframe(
            method_result, network, window_count
        ),
        limits_windows=limits_window_views(
            method_result.limits_history, network
        ),
    )


def add_resource_and_refresh(
    network: Network,
    forecast: DemandForecast,
    capacity: int,
    name: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Добавляет ресурс через network_tools и возвращает обновлённые таблицы.

    Входы:
        network, forecast: модель (изменяются на месте).
        capacity: ёмкость нового ресурса.
        name: имя ресурса или None (тогда «Ресурс k»).
    Выходы:
        (resources_table, products_table, incidence_table) после добавления
        ресурса.
    Исключения:
        ValidationError: некорректная ёмкость, имя или модель.
    """
    add_resource(network, forecast, capacity, name=name)
    return network_to_tables(network)


def remove_resource_and_refresh(
    network: Network,
    forecast: DemandForecast,
    resource_index: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Удаляет ресурс через network_tools и возвращает обновлённые таблицы.

    Входы:
        network, forecast: модель (изменяются на месте).
        resource_index: индекс удаляемого ресурса.
    Выходы:
        (resources_table, products_table, incidence_table) после удаления
        ресурса.
    Исключения:
        ValidationError: ресурс не найден или используется единственным
            продуктом (network_tools не меняет модель при ошибке).
    """
    remove_resource(network, forecast, resource_index)
    return network_to_tables(network)


def add_product_and_refresh(
    network: Network,
    forecast: DemandForecast,
    price: float,
    resource_indices: Sequence[int],
    name: str | None = None,
    nu: Sequence[float] | None = None,
    sigma: Sequence[float] | None = None,
    scenario_key: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Добавляет продукт через network_tools и возвращает обновлённые таблицы.

    Прогноз нового продукта (nu, sigma) берётся в таком порядке:
    1) явно переданные nu и sigma;
    2) иначе, если задан scenario_key — подбор под сценарий спроса
       (см. generate_scenario_product_forecast);
    3) иначе — правило автозаполнения network_tools.add_product.
    Прогноз уже существующих продуктов не меняется ни в одном из случаев.

    Входы:
        network, forecast: модель (изменяются на месте).
        price: цена продукта.
        resource_indices: индексы ресурсов, которые использует продукт.
        name: имя продукта или None (тогда «Продукт k»).
        nu, sigma: прогноз продукта по срезам DCP.
        scenario_key: ключ сценария спроса (low, medium, high) для
            автоподбора прогноза нового продукта или None.
    Выходы:
        (resources_table, products_table, incidence_table) после добавления
        продукта.
    Исключения:
        ValidationError: пустой список ресурсов, неверный индекс, цена,
            неизвестный сценарий или модель.
    """
    if nu is None and sigma is None and scenario_key is not None:
        generated_nu, generated_sigma = generate_scenario_product_forecast(
            network, price, resource_indices, scenario_key
        )
        nu = [float(value) for value in generated_nu]
        sigma = [float(value) for value in generated_sigma]
    add_product(
        network,
        forecast,
        price,
        resource_indices,
        name=name,
        nu=nu,
        sigma=sigma,
    )
    return network_to_tables(network)


def remove_product_and_refresh(
    network: Network,
    forecast: DemandForecast,
    product_index: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Удаляет продукт через network_tools и возвращает обновлённые таблицы.

    Входы:
        network, forecast: модель (изменяются на месте).
        product_index: индекс удаляемого продукта.
    Выходы:
        (resources_table, products_table, incidence_table) после удаления
        продукта.
    Исключения:
        ValidationError: продукт не найден или модель стала некорректной.
    """
    remove_product(network, forecast, product_index)
    return network_to_tables(network)
