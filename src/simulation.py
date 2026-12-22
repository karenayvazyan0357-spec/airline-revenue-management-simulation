"""Многократные повторы симуляции, агрегаты и сравнение комбинаций.

Схема случайности:
    - базовый seed превращается в R независимых дочерних потоков
      numpy.random.SeedSequence(seed).spawn(R);
    - у каждого повтора свой поток для спроса (реальный спрос по k1 и k2) и
      свой поток для seed сценариев RLP;
    - поэтому результаты повтора зависят только от (seed, номер повтора),
      но не от списка и порядка комбинаций методов.

В одном повторе поток запросов генерируется один раз (generate_replication_demand)
и дальше не меняется: оракул и все комбинации методов работают с одним и тем же
неизменяемым списком запросов. Это создаёт парность: в рамках повтора все
комбинации видят одинаковый спрос, поэтому разности эффективностей по повторам
имеют смысл.
"""

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

import config
from cashdesk import normalize_method_name, run_method
from oracle import compute_efficiency, solve_oracle
from request_stream import RealDemandParams, generate_replication_demand
from structures import DemandForecast, Network
from validation import ValidationError, validate_model

# Имена столбцов таблицы повторов (одна строка на пару повтор × комбинация).
REPLICATION_COLUMN: str = "replication"
COMBINATION_COLUMN: str = "combination"
OPTIMIZER_COLUMN: str = "optimizer"
EMSR_COLUMN: str = "emsr"
METHOD_COLUMN: str = "method"
REVENUE_COLUMN: str = "revenue"
EFFICIENCY_COLUMN: str = "efficiency"
ORACLE_REVENUE_COLUMN: str = "oracle_revenue"
NUM_REQUESTS_COLUMN: str = "num_requests"
ACCEPTED_PREFIX: str = "accepted_product_"
REJECTED_BY_LIMIT_PREFIX: str = "rejected_by_limit_product_"
REJECTED_NO_SEATS_PREFIX: str = "rejected_no_seats_product_"
LOAD_PREFIX: str = "load_resource_"

# Имена столбцов сводной таблицы (агрегаты по комбинациям).
COUNT_COLUMN: str = "count"
MEAN_EFFICIENCY_COLUMN: str = "mean_efficiency"
STD_EFFICIENCY_COLUMN: str = "std_efficiency"
SE_EFFICIENCY_COLUMN: str = "se_efficiency"
MIN_EFFICIENCY_COLUMN: str = "min_efficiency"
MAX_EFFICIENCY_COLUMN: str = "max_efficiency"
MEAN_REVENUE_COLUMN: str = "mean_revenue"
STD_REVENUE_COLUMN: str = "std_revenue"
SE_REVENUE_COLUMN: str = "se_revenue"
MIN_REVENUE_COLUMN: str = "min_revenue"
MAX_REVENUE_COLUMN: str = "max_revenue"
MEAN_ACCEPTED_PREFIX: str = "mean_accepted_product_"
MEAN_REJECTED_BY_LIMIT_PREFIX: str = "mean_rejected_by_limit_product_"
MEAN_REJECTED_NO_SEATS_PREFIX: str = "mean_rejected_no_seats_product_"
MEAN_LOAD_PREFIX: str = "mean_load_resource_"
DIFF_VS_FCFS_COLUMN: str = "efficiency_diff_vs_fcfs"

# Столбцы сравнительной таблицы (compare_combinations).
COMPARE_COLUMNS: tuple[str, ...] = (
    COMBINATION_COLUMN,
    OPTIMIZER_COLUMN,
    EMSR_COLUMN,
    METHOD_COLUMN,
    MEAN_EFFICIENCY_COLUMN,
    MEAN_REVENUE_COLUMN,
    DIFF_VS_FCFS_COLUMN,
)

# Пользовательские названия столбцов сводной таблицы.
SUMMARY_COMBINATION_COLUMN: str = "Комбинация"
SUMMARY_EFFICIENCY_COLUMN: str = "Средняя эффективность"
SUMMARY_REVENUE_COLUMN: str = "Средняя выручка"
SUMMARY_UPLIFT_COLUMN: str = "Прирост к FCFS"
SUMMARY_COLUMNS: tuple[str, ...] = (
    SUMMARY_COMBINATION_COLUMN,
    SUMMARY_EFFICIENCY_COLUMN,
    SUMMARY_REVENUE_COLUMN,
    SUMMARY_UPLIFT_COLUMN,
)

NO_VALUE_LABEL: str = "—"

NOTE_R_ONE: str = (
    "R = 1: стандартное отклонение и стандартная ошибка не считаются (NaN)."
)

@dataclass(frozen=True)
class Combination:
    """Одна комбинация методов для сравнения в симуляции.

    Поля:
        method_name: рабочее имя метода (FCFS, ONE_SHOT, REOPT_EACH_DCP) или
            псевдоним (4DCP, 1DCP); приводится к рабочему имени при создании.
        optimizer_name: оптимизатор (DLP, RLP, PNLP) для методов с лимитами;
            для FCFS должен быть None.
        emsr_name: правило EMSR (EMSRa, EMSRb) для методов с лимитами;
            для FCFS должен быть None.
    """

    method_name: str
    optimizer_name: str | None = None
    emsr_name: str | None = None

    def __post_init__(self) -> None:
        """Приводит имя метода и проверяет согласованность полей."""
        resolved_name = normalize_method_name(self.method_name)
        object.__setattr__(self, "method_name", resolved_name)
        if resolved_name == config.METHOD_FCFS:
            if self.optimizer_name is not None or self.emsr_name is not None:
                raise ValidationError(
                    "Для метода FCFS оптимизатор и правило EMSR не задаются: "
                    "FCFS работает без лимитов."
                )
            return
        short_method_name = config.method_short_name(resolved_name)
        if self.optimizer_name not in config.ALL_OPTIMIZERS:
            raise ValidationError(
                f"Для метода {short_method_name} нужен оптимизатор из "
                f"{list(config.ALL_OPTIMIZERS)}, получено {self.optimizer_name!r}."
            )
        if self.emsr_name not in config.ALL_EMSR_RULES:
            raise ValidationError(
                f"Для метода {short_method_name} нужно правило EMSR из "
                f"{list(config.ALL_EMSR_RULES)}, получено {self.emsr_name!r}."
            )

    @property
    def label(self) -> str:
        """Короткое читаемое имя комбинации для таблиц и отчётов.

        FCFS -> "FCFS"; для остальных: "оптимизатор / правило / метод",
        например "DLP / EMSRb / 1DCP".
        """
        if self.method_name == config.METHOD_FCFS:
            return config.METHOD_FCFS
        short_method_name = config.method_short_name(self.method_name)
        return (
            f"{self.optimizer_name} / {self.emsr_name} / {short_method_name}"
        )


def default_combinations() -> list[Combination]:
    """Полный список комбинаций: FCFS + 12 комбинаций с лимитами.

    Порядок: сначала FCFS, затем все тройки (метод × оптимизатор × правило):
    2 метода × 3 оптимизатора × 2 правила = 12, всего 13 комбинаций.

    Входов нет.
    Возвращает:
        Список из 13 комбинаций Combination.
    """
    combinations = [Combination(config.METHOD_FCFS)]
    for method_name in (config.METHOD_REOPT_EACH_DCP, config.METHOD_ONE_SHOT):
        for optimizer_name in config.ALL_OPTIMIZERS:
            for emsr_name in config.ALL_EMSR_RULES:
                combinations.append(
                    Combination(method_name, optimizer_name, emsr_name)
                )
    return combinations


@dataclass
class MethodsConfig:
    """Настройки набора комбинаций методов для симуляции.

    Поле:
        combinations: список комбинаций Combination. По умолчанию — все
            13 комбинаций из default_combinations(). Пустой список запрещён:
            run_simulation и run_replication выбросят ValidationError.
    """

    combinations: list[Combination] = field(default_factory=default_combinations)


@dataclass
class CombinationOutcome:
    """Результат одной комбинации в одном повторе.

    Поля:
        combination: комбинация Combination, которая дала результат.
        revenue: выручка комбинации (деньги).
        efficiency: эффективность = revenue / oracle_revenue (или 1.0 при
            нулевой выручке оракула, см. compute_efficiency).
        accepted_by_product: массив (n,) принятых запросов по продуктам.
        rejected_by_limit_by_product: массив (n,) запросов, отклонённых
            из-за лимитов бронирования (места физически были). Для FCFS
            нулевой: лимитов у него нет.
        rejected_no_seats_by_product: массив (n,) запросов, отклонённых
            из-за нехватки физических мест.
        load_factor_by_resource: массив (m,) загрузки ресурсов (продано / C).
        optimizer_statuses: кортеж статусов всех расчётов лимитов этой
            комбинации в данном повторе (пустой для FCFS: он оптимизатор
            не вызывает). Нужен, чтобы посчитать неоптимальные расчёты.
    """

    combination: Combination
    revenue: float
    efficiency: float
    accepted_by_product: np.ndarray
    rejected_by_limit_by_product: np.ndarray
    rejected_no_seats_by_product: np.ndarray
    load_factor_by_resource: np.ndarray
    optimizer_statuses: tuple[str, ...] = ()


@dataclass
class ReplicationResult:
    """Результаты одного повтора: оракул и все комбинации на одном спросе.

    Поля:
        oracle_revenue: выручка оракула на потоке запросов этого повтора.
        num_requests: число запросов в потоке этого повтора.
        outcomes: список CombinationOutcome в порядке комбинаций.
    """

    oracle_revenue: float
    num_requests: int
    outcomes: list[CombinationOutcome]


@dataclass
class SampleStatistics:
    """Статистики средней величины по выборке повторов.

    Поля:
        count: размер выборки (число повторов).
        mean: среднее арифметическое.
        std: выборочное стандартное отклонение (ddof=1); NaN при count < 2.
        standard_error: стандартная ошибка среднего std / sqrt(count);
            NaN при count < 2.
        ci_low, ci_high: границы доверительного интервала среднего по
            t-распределению Стьюдента; NaN при count < 2.
    """

    count: int
    mean: float
    std: float
    standard_error: float
    ci_low: float
    ci_high: float


@dataclass
class SimulationResults:
    """Полный результат run_simulation: таблицы, настройки и параметры запуска.

    Поля:
        replications: число повторов R.
        seed: базовый seed запуска.
        combinations: список комбинаций в порядке запуска.
        table: таблица всех повторов (строка на пару повтор × комбинация).
        summary: сводная таблица агрегатов по комбинациям.
        zero_oracle_replications: число повторов с нулевой выручкой оракула.
        optimizer_non_optimal_counts: счётчик расчётов лимитов со статусом
            оптимизатора, отличным от optimal, по каждому имени оптимизатора.
            Ключи — все имена из config.ALL_OPTIMIZERS, значения — число
            таких расчётов по всем повторам и комбинациям.
        network, forecast: копии параметров запуска для выгрузки.
        elapsed_seconds: время всего запуска в секундах.
        notes: текстовые примечания (например, про R = 1).
        real_demand_k1, real_demand_k2: коэффициенты модели реального спроса.
    """

    replications: int
    seed: int
    combinations: list[Combination]
    table: pd.DataFrame
    summary: pd.DataFrame
    zero_oracle_replications: int
    optimizer_non_optimal_counts: dict[str, int]
    network: Network
    forecast: DemandForecast
    elapsed_seconds: float
    notes: list[str]
    real_demand_k1: float = config.DEFAULT_REAL_DEMAND_K1
    real_demand_k2: float = config.DEFAULT_REAL_DEMAND_K2


def _resolve_combinations(
    methods_config: MethodsConfig | None,
) -> list[Combination]:
    """Возвращает проверенный список комбинаций из настроек методов.

    Входы:
        methods_config: MethodsConfig или None (тогда берутся все 13
            комбинаций из default_combinations()).
    Выходы:
        list[Combination] без дублей, в порядке из настроек.
    Исключения:
        ValidationError: неверный тип настроек, пустой список комбинаций,
            элемент не Combination или комбинация повторяется.
    """
    if methods_config is None:
        return default_combinations()
    if not isinstance(methods_config, MethodsConfig):
        raise ValidationError(
            "Ожидается MethodsConfig со списком комбинаций или None, "
            f"получено {methods_config!r}."
        )
    combinations = list(methods_config.combinations)
    if not combinations:
        raise ValidationError(
            "Список комбинаций пуст: выберите хотя бы одну комбинацию "
            "(FCFS или оптимизатор × правило EMSR × метод)."
        )
    seen_labels: set[str] = set()
    for combination in combinations:
        if not isinstance(combination, Combination):
            raise ValidationError(
                f"В списке комбинаций ожидается Combination, получено {combination!r}."
            )
        if combination.label in seen_labels:
            raise ValidationError(
                f"Комбинация «{combination.label}» указана в списке дважды."
            )
        seen_labels.add(combination.label)
    return combinations


def _check_optimizer_seed(optimizer_seed: int | None) -> None:
    """Проверяет seed сценариев RLP для одного повтора.

    Входы:
        optimizer_seed: None или целое неотрицательное число.
    Исключения:
        ValidationError: bool, не целое или отрицательное число.
    """
    if optimizer_seed is None:
        return
    is_integer = isinstance(optimizer_seed, (int, np.integer))
    if isinstance(optimizer_seed, bool) or not is_integer or optimizer_seed < 0:
        raise ValidationError(
            "Seed сценариев RLP (optimizer_seed) должен быть целым "
            f"неотрицательным числом или None, получено {optimizer_seed!r}."
        )


def _check_replications(num_replications: int) -> None:
    """Проверяет число повторов R: целое не меньше 1.

    Входы:
        num_replications: число повторов.
    Исключения:
        ValidationError: bool, не целое или меньше 1.
    """
    is_integer = isinstance(num_replications, (int, np.integer))
    if isinstance(num_replications, bool) or not is_integer or num_replications < 1:
        raise ValidationError(
            "Число повторов R должно быть целым числом не меньше 1, "
            f"получено {num_replications!r}."
        )


def _check_base_seed(seed: int) -> None:
    """Проверяет базовый seed симуляции: целое неотрицательное число.

    Входы:
        seed: базовый seed.
    Исключения:
        ValidationError: bool, не целое или отрицательное число.
    """
    is_integer = isinstance(seed, (int, np.integer))
    if isinstance(seed, bool) or not is_integer or seed < 0:
        raise ValidationError(
            "Базовый seed должен быть целым неотрицательным числом, "
            f"получено {seed!r}."
        )


def _check_progress_callback(
    progress_callback: Callable[[int, int], None] | None,
) -> None:
    """Проверяет, что callback прогресса либо None, либо вызываемый объект.

    Входы:
        progress_callback: функция (сделано, всего) или None.
    Исключения:
        ValidationError: объект задан, но не вызывается.
    """
    if progress_callback is not None and not callable(progress_callback):
        raise ValidationError(
            "progress_callback должен быть вызываемым объектом или None, "
            f"получено {progress_callback!r}."
        )


def run_replication(
    network: Network,
    forecast: DemandForecast,
    methods_config: MethodsConfig | None,
    demand_rng: np.random.Generator,
    optimizer_seed: int | None,
    demand_params: RealDemandParams | None = None,
) -> ReplicationResult:
    """Проводит один повтор: общий спрос, оракул и все комбинации методов.

    Спрос (поток запросов по модели реального спроса) генерируется один раз
    через generate_replication_demand с переданным demand_rng. Полученный
    список запросов не изменяется и используется и оракулом, и каждой
    комбинацией. Комбинации выполняются по одной на этом же потоке, поэтому
    результаты комбинаций парные (одинаковый спрос).

    Входы:
        network: сеть (ёмкости, цены, матрица инцидентности).
        forecast: исходный прогноз спроса (для лимитов).
        methods_config: набор комбинаций MethodsConfig; None — все 13 комбинаций.
        demand_rng: генератор для спроса повтора (numpy.random.Generator).
        optimizer_seed: seed сценариев RLP для этого повтора (или None).
        demand_params: коэффициенты k1/k2 модели реального спроса; None —
            значения по умолчанию из config.
    Выходы:
        ReplicationResult с выручкой оракула, числом запросов и исходами
        комбинаций в порядке из methods_config.
    Исключения:
        ValidationError: некорректная сеть/прогноз/настройки/генератор/seed.
    """
    validate_model(network, forecast)
    combinations = _resolve_combinations(methods_config)
    _check_optimizer_seed(optimizer_seed)

    demand = generate_replication_demand(
        forecast, demand_rng, demand_params
    )
    oracle_result = solve_oracle(network, demand.requests)
    oracle_revenue = float(oracle_result.revenue)

    outcomes: list[CombinationOutcome] = []
    for combination in combinations:
        if combination.method_name == config.METHOD_FCFS:
            method_result = run_method(
                config.METHOD_FCFS,
                network,
                forecast,
                demand.requests,
                seed=optimizer_seed,
            )
        else:
            method_result = run_method(
                combination.method_name,
                network,
                forecast,
                demand.requests,
                optimizer_name=combination.optimizer_name,
                emsr_name=combination.emsr_name,
                seed=optimizer_seed,
            )
        outcomes.append(
            CombinationOutcome(
                combination=combination,
                revenue=float(method_result.revenue),
                efficiency=compute_efficiency(
                    method_result.revenue, oracle_revenue
                ),
                accepted_by_product=np.array(
                    method_result.accepted_by_product, copy=True
                ),
                rejected_by_limit_by_product=np.array(
                    method_result.rejected_by_limit_by_product, copy=True
                ),
                rejected_no_seats_by_product=np.array(
                    method_result.rejected_no_seats_by_product, copy=True
                ),
                load_factor_by_resource=np.array(
                    method_result.load_factor_by_resource, copy=True
                ),
                optimizer_statuses=tuple(
                    one_limits.optimizer_status
                    for one_limits in method_result.limits_history
                ),
            )
        )

    return ReplicationResult(
        oracle_revenue=oracle_revenue,
        num_requests=len(demand.requests),
        outcomes=outcomes,
    )


def sample_statistics(
    values: Sequence[float] | np.ndarray,
    confidence_level: float | None = None,
) -> SampleStatistics:
    """Считает среднее, стандартное отклонение, ошибку и ДИ среднего.

    Формулы (n — число значений, уровень доверия берётся из
    config.CONFIDENCE_LEVEL, если не передан явно):
        mean = сумма(x) / n
        std = sqrt(сумма((x - mean)^2) / (n - 1))   (ddof = 1)
        se = std / sqrt(n)
        ДИ = mean ± t(1 - alpha/2, n - 1) * se, где alpha = 1 - уровень.
    При n = 1 std, se и границы ДИ равны NaN: по одному значению разброс не
    оценить, но среднее считается.

    Входы:
        values: последовательность чисел (значения одной величины по повторам).
        confidence_level: уровень доверия строго между 0 и 1 или None.
    Выходы:
        SampleStatistics(count, mean, std, standard_error, ci_low, ci_high).
    Исключения:
        ValidationError: пустая выборка, nan/inf, нечисловые значения или
            неверный доверительный уровень.
    """
    level = (
        config.CONFIDENCE_LEVEL
        if confidence_level is None
        else confidence_level
    )
    is_number = isinstance(level, (int, float, np.integer, np.floating))
    if isinstance(level, bool) or not is_number or not 0.0 < float(level) < 1.0:
        raise ValidationError(
            "Доверительный уровень должен быть числом строго между 0 и 1, "
            f"получено {level!r}."
        )
    if isinstance(values, (str, bytes)):
        raise ValidationError(
            "Ожидается последовательность чисел, а не строка."
        )
    try:
        array = np.asarray(values, dtype=float).reshape(-1)
    except (TypeError, ValueError) as error:
        raise ValidationError(
            f"Не удалось преобразовать выборку в числа: {error}"
        ) from error
    if array.size == 0:
        raise ValidationError("Выборка пуста: статистики считать не по чему.")
    if not np.all(np.isfinite(array)):
        raise ValidationError(
            "Выборка содержит nan или бесконечность — статистики не считаются."
        )

    count = int(array.size)
    mean = float(np.mean(array))
    if count < 2:
        return SampleStatistics(
            count=count,
            mean=mean,
            std=float("nan"),
            standard_error=float("nan"),
            ci_low=float("nan"),
            ci_high=float("nan"),
        )

    std = float(np.std(array, ddof=1))
    standard_error = std / float(np.sqrt(count))
    alpha = 1.0 - float(level)
    t_critical = float(
        student_t.ppf(1.0 - alpha / 2.0, df=count - 1)
    )
    half_width = t_critical * standard_error
    return SampleStatistics(
        count=count,
        mean=mean,
        std=std,
        standard_error=standard_error,
        ci_low=mean - half_width,
        ci_high=mean + half_width,
    )


def _paired_difference(
    rows: pd.DataFrame,
    base_rows: pd.DataFrame,
    value_column: str,
) -> np.ndarray:
    """Считает парную разность rows - base_rows по совпадающим повторам.

    Строки сопоставляются по столбцу REPLICATION_COLUMN (номер повтора),
    результат упорядочен по номеру повтора.

    Входы:
        rows: строки сравниваемой комбинации.
        base_rows: строки базовой комбинации (например, FCFS).
        value_column: имя столбца со значением (например, "efficiency").
    Выходы:
        np.ndarray разностей (размер — число общих повторов).
    """
    merged = pd.merge(
        rows[[REPLICATION_COLUMN, value_column]],
        base_rows[[REPLICATION_COLUMN, value_column]],
        on=REPLICATION_COLUMN,
        suffixes=("", "_base"),
    )
    merged = merged.sort_values(REPLICATION_COLUMN)
    return np.asarray(
        merged[value_column] - merged[f"{value_column}_base"], dtype=float
    )


def aggregate_replications(table: pd.DataFrame) -> pd.DataFrame:
    """Считает агрегаты по комбинациям по таблице всех повторов.

    Для каждой комбинации (в порядке первого появления в таблице) считаются:
        - число повторов, среднее, std (ddof=1), стандартная ошибка,
          минимум и максимум эффективности и выручки (границы интервалов
          в сводную таблицу не пишутся);
        - средние принятые запросы по продуктам (столбцы с префиксом
          "accepted_product_"), средние отказы по причинам (столбцы с
          префиксами "rejected_by_limit_product_" и
          "rejected_no_seats_product_") и средняя загрузка ресурсов (столбцы
          с префиксом "load_resource_");
        - парная разность эффективности с FCFS по повторам: столбец
          efficiency_diff_vs_fcfs. Если комбинации FCFS в таблице нет,
          этот столбец равен NaN.

    Входы:
        table: таблица повторов (строка на пару повтор × комбинация).
    Выходы:
        pd.DataFrame сводной таблицы (одна строка на комбинацию).
    Исключения:
        ValidationError: таблица не DataFrame, пуста или в ней нет нужных
            столбцов.
    """
    if not isinstance(table, pd.DataFrame):
        raise ValidationError(
            f"Ожидается pandas.DataFrame с повторами, получено {type(table).__name__}."
        )
    required_columns = (
        REPLICATION_COLUMN,
        COMBINATION_COLUMN,
        OPTIMIZER_COLUMN,
        EMSR_COLUMN,
        METHOD_COLUMN,
        REVENUE_COLUMN,
        EFFICIENCY_COLUMN,
    )
    for column in required_columns:
        if column not in table.columns:
            raise ValidationError(
                f"В таблице повторов нет столбца «{column}»."
            )
    if table.empty:
        raise ValidationError("Таблица повторов пуста: агрегаты считать не по чему.")

    accepted_columns = [
        column for column in table.columns if column.startswith(ACCEPTED_PREFIX)
    ]
    rejected_by_limit_columns = [
        column
        for column in table.columns
        if column.startswith(REJECTED_BY_LIMIT_PREFIX)
    ]
    rejected_no_seats_columns = [
        column
        for column in table.columns
        if column.startswith(REJECTED_NO_SEATS_PREFIX)
    ]
    load_columns = [
        column for column in table.columns if column.startswith(LOAD_PREFIX)
    ]
    labels = list(dict.fromkeys(table[COMBINATION_COLUMN].tolist()))
    fcfs_rows = table[table[METHOD_COLUMN] == config.METHOD_FCFS]
    has_fcfs = not fcfs_rows.empty

    summary_rows: list[dict[str, object]] = []
    for label in labels:
        subset = table[table[COMBINATION_COLUMN] == label]
        first_row = subset.iloc[0]
        efficiency_stats = sample_statistics(subset[EFFICIENCY_COLUMN].to_numpy())
        revenue_stats = sample_statistics(subset[REVENUE_COLUMN].to_numpy())

        summary_row: dict[str, object] = {
            COMBINATION_COLUMN: label,
            OPTIMIZER_COLUMN: first_row[OPTIMIZER_COLUMN],
            EMSR_COLUMN: first_row[EMSR_COLUMN],
            METHOD_COLUMN: first_row[METHOD_COLUMN],
            COUNT_COLUMN: efficiency_stats.count,
            MEAN_EFFICIENCY_COLUMN: efficiency_stats.mean,
            STD_EFFICIENCY_COLUMN: efficiency_stats.std,
            SE_EFFICIENCY_COLUMN: efficiency_stats.standard_error,
            MIN_EFFICIENCY_COLUMN: float(subset[EFFICIENCY_COLUMN].min()),
            MAX_EFFICIENCY_COLUMN: float(subset[EFFICIENCY_COLUMN].max()),
            MEAN_REVENUE_COLUMN: revenue_stats.mean,
            STD_REVENUE_COLUMN: revenue_stats.std,
            SE_REVENUE_COLUMN: revenue_stats.standard_error,
            MIN_REVENUE_COLUMN: float(subset[REVENUE_COLUMN].min()),
            MAX_REVENUE_COLUMN: float(subset[REVENUE_COLUMN].max()),
        }
        for column in accepted_columns:
            suffix = column[len(ACCEPTED_PREFIX):]
            summary_row[MEAN_ACCEPTED_PREFIX + suffix] = float(
                subset[column].mean()
            )
        for column in rejected_by_limit_columns:
            suffix = column[len(REJECTED_BY_LIMIT_PREFIX):]
            summary_row[MEAN_REJECTED_BY_LIMIT_PREFIX + suffix] = float(
                subset[column].mean()
            )
        for column in rejected_no_seats_columns:
            suffix = column[len(REJECTED_NO_SEATS_PREFIX):]
            summary_row[MEAN_REJECTED_NO_SEATS_PREFIX + suffix] = float(
                subset[column].mean()
            )
        for column in load_columns:
            suffix = column[len(LOAD_PREFIX):]
            summary_row[MEAN_LOAD_PREFIX + suffix] = float(subset[column].mean())

        if has_fcfs:
            differences = _paired_difference(
                subset, fcfs_rows, EFFICIENCY_COLUMN
            )
            diff_stats = sample_statistics(differences)
            summary_row[DIFF_VS_FCFS_COLUMN] = diff_stats.mean
        else:
            summary_row[DIFF_VS_FCFS_COLUMN] = float("nan")

        summary_rows.append(summary_row)

    return pd.DataFrame(summary_rows)


def _copy_network(network: Network) -> Network:
    """Делает независимую копию сети для сохранения параметров запуска.

    Входы:
        network: исходная сеть.
    Выходы:
        Network с копиями списков имён и массивов C, r, A.
    """
    return Network(
        resource_names=list(network.resource_names),
        product_names=list(network.product_names),
        C=np.array(network.C, dtype=int, copy=True),
        r=np.array(network.r, dtype=float, copy=True),
        A=np.array(network.A, dtype=int, copy=True),
    )


def _copy_forecast(forecast: DemandForecast) -> DemandForecast:
    """Делает независимую копию прогноза для сохранения параметров запуска.

    Входы:
        forecast: исходный прогноз (nu, sigma).
    Выходы:
        DemandForecast с копиями массивов nu и sigma.
    """
    return DemandForecast(
        nu=np.array(forecast.nu, dtype=float, copy=True),
        sigma=np.array(forecast.sigma, dtype=float, copy=True),
    )


def _build_replication_row(
    replication_number: int,
    replication: ReplicationResult,
    outcome: CombinationOutcome,
) -> dict[str, object]:
    """Собирает одну строку таблицы повторов для пары повтор × комбинация.

    Входы:
        replication_number: номер повтора, начиная с 1.
        replication: результат повтора (оракул и число запросов).
        outcome: результат одной комбинации в этом повторе.
    Выходы:
        Словарь {имя столбца: значение} для pd.DataFrame.
    """
    row: dict[str, object] = {
        REPLICATION_COLUMN: int(replication_number),
        COMBINATION_COLUMN: outcome.combination.label,
        OPTIMIZER_COLUMN: outcome.combination.optimizer_name,
        EMSR_COLUMN: outcome.combination.emsr_name,
        METHOD_COLUMN: outcome.combination.method_name,
        REVENUE_COLUMN: float(outcome.revenue),
        EFFICIENCY_COLUMN: float(outcome.efficiency),
        ORACLE_REVENUE_COLUMN: float(replication.oracle_revenue),
        NUM_REQUESTS_COLUMN: int(replication.num_requests),
    }
    for product_index, accepted in enumerate(outcome.accepted_by_product):
        row[f"{ACCEPTED_PREFIX}{product_index}"] = int(accepted)
    for product_index, rejected in enumerate(
        outcome.rejected_by_limit_by_product
    ):
        row[f"{REJECTED_BY_LIMIT_PREFIX}{product_index}"] = int(rejected)
    for product_index, rejected in enumerate(
        outcome.rejected_no_seats_by_product
    ):
        row[f"{REJECTED_NO_SEATS_PREFIX}{product_index}"] = int(rejected)
    for resource_index, load in enumerate(outcome.load_factor_by_resource):
        row[f"{LOAD_PREFIX}{resource_index}"] = float(load)
    return row


def _add_non_optimal_statuses(
    outcome: CombinationOutcome,
    counts: dict[str, int],
) -> None:
    """Увеличивает счётчики неоптимальных расчётов по имени оптимизатора.

    Для FCFS статусов нет (комбинация не вызывает оптимизатор), поэтому она
    ничего не меняет. Для ONE_SHOT в статусах один элемент, для
    REOPT_EACH_DCP — по одному на каждое окно DCP.

    Входы:
        outcome: результат комбинации в одном повторе.
        counts: словарь-счётчик {имя оптимизатора: число неоптимальных
            расчётов}; изменяется на месте.
    Выходы:
        None.
    """
    optimizer_name = outcome.combination.optimizer_name
    if optimizer_name is None:
        return
    for status in outcome.optimizer_statuses:
        if status != config.OPTIMIZER_STATUS_OPTIMAL:
            counts[optimizer_name] += 1


def run_simulation(
    network: Network,
    forecast: DemandForecast,
    methods_config: MethodsConfig | None,
    num_replications: int,
    seed: int,
    progress_callback: Callable[[int, int], None] | None = None,
    demand_params: RealDemandParams | None = None,
) -> SimulationResults:
    """Запускает R независимых повторов и собирает таблицы результатов.

    Схема воспроизводимости:
        корневой поток = numpy.random.SeedSequence(seed);
        дочерние потоки = корневой.spawn(R) — по одному на повтор;
        внутри повтора дочерний поток делится на два: поток спроса и поток
        seed сценариев RLP. Поэтому результаты зависят только от (seed, номер
        повтора) и не зависят от списка и порядка комбинаций методов.

    После каждого повтора вызывается progress_callback(сделано, всего), если
    он передан. По всем повторам строятся:
        - table: все строки (повтор × комбинация);
        - summary: агрегаты по комбинациям (см. aggregate_replications).

    Входы:
        network: сеть (ёмкости, цены, матрица инцидентности).
        forecast: исходный прогноз спроса (для лимитов).
        methods_config: набор комбинаций MethodsConfig; None — все 13 комбинаций.
        num_replications: число повторов R (целое не меньше 1).
        seed: базовый seed (целое неотрицательное число).
        progress_callback: функция (сделано, всего) или None.
        demand_params: коэффициенты k1/k2 модели реального спроса; None —
            значения по умолчанию из config.
    Выходы:
        SimulationResults с таблицами, настройками и временем запуска.
    Исключения:
        ValidationError: некорректные сеть/прогноз/настройки/R/seed/callback.
    """
    validate_model(network, forecast)
    _check_replications(num_replications)
    _check_base_seed(seed)
    _check_progress_callback(progress_callback)
    combinations = _resolve_combinations(methods_config)
    resolved_methods_config = MethodsConfig(combinations=combinations)
    resolved_demand_params = (
        RealDemandParams() if demand_params is None else demand_params
    )
    if not isinstance(resolved_demand_params, RealDemandParams):
        raise ValidationError(
            "Ожидается RealDemandParams или None, "
            f"получено {resolved_demand_params!r}."
        )
    resolved_demand_params.validate()

    start_time = time.perf_counter()
    root_sequence = np.random.SeedSequence(int(seed))
    replication_sequences = root_sequence.spawn(int(num_replications))

    rows: list[dict[str, object]] = []
    zero_oracle_replications = 0
    optimizer_non_optimal_counts: dict[str, int] = {
        optimizer_name: 0 for optimizer_name in config.ALL_OPTIMIZERS
    }
    for replication_index, replication_sequence in enumerate(
        replication_sequences
    ):
        demand_sequence, optimizer_sequence = replication_sequence.spawn(2)
        demand_rng = np.random.default_rng(demand_sequence)
        optimizer_rng = np.random.default_rng(optimizer_sequence)
        optimizer_seed = int(
            optimizer_rng.integers(
                0, config.REPLICATION_OPTIMIZER_SEED_UPPER_BOUND
            )
        )
        replication = run_replication(
            network,
            forecast,
            resolved_methods_config,
            demand_rng,
            optimizer_seed,
            resolved_demand_params,
        )
        if replication.oracle_revenue == 0.0:
            zero_oracle_replications += 1
        for outcome in replication.outcomes:
            _add_non_optimal_statuses(outcome, optimizer_non_optimal_counts)
            rows.append(
                _build_replication_row(
                    replication_index + 1, replication, outcome
                )
            )
        if progress_callback is not None:
            progress_callback(replication_index + 1, int(num_replications))

    table = pd.DataFrame(rows)
    summary = aggregate_replications(table)

    notes: list[str] = []
    if int(num_replications) == 1:
        notes.append(NOTE_R_ONE)
    if zero_oracle_replications > 0:
        notes.append(
            "Повторов с нулевым эталонным оптимумом: "
            f"{zero_oracle_replications} из {num_replications}; "
            "эффективность в них равна 1.0 по определению."
        )
    total_non_optimal = sum(optimizer_non_optimal_counts.values())
    if total_non_optimal > 0:
        notes.append(
            "Оптимизаторы вернули статус, отличный от optimal, "
            f"{total_non_optimal} раз(а); лимиты в этих расчётах построены "
            "по запасному плану оптимизатора."
        )
    elapsed_seconds = time.perf_counter() - start_time

    return SimulationResults(
        replications=int(num_replications),
        seed=int(seed),
        combinations=combinations,
        table=table,
        summary=summary,
        zero_oracle_replications=zero_oracle_replications,
        optimizer_non_optimal_counts=optimizer_non_optimal_counts,
        network=_copy_network(network),
        forecast=_copy_forecast(forecast),
        elapsed_seconds=elapsed_seconds,
        notes=notes,
        real_demand_k1=float(resolved_demand_params.k1),
        real_demand_k2=float(resolved_demand_params.k2),
    )


def _check_results(results: SimulationResults) -> None:
    """Проверяет, что передан результат run_simulation.

    Входы:
        results: объект, который должен быть SimulationResults.
    Исключения:
        ValidationError: передан объект другого типа.
    """
    if not isinstance(results, SimulationResults):
        raise ValidationError(
            "Ожидается SimulationResults (результат run_simulation), "
            f"получено {type(results).__name__}."
        )


def compare_combinations(results: SimulationResults) -> pd.DataFrame:
    """Строит сравнительную таблицу по всем комбинациям запуска.

    Столбцы: комбинация, оптимизатор, правило EMSR, метод, средняя
    эффективность, средняя выручка и парная разница эффективности с FCFS.
    Порядок строк — порядок комбинаций в запуске.

    Входы:
        results: результат run_simulation.
    Выходы:
        pd.DataFrame сравнительной таблицы.
    Исключения:
        ValidationError: не SimulationResults или в сводной таблице нет
            нужных столбцов.
    """
    _check_results(results)
    table = results.summary
    missing = [
        column for column in COMPARE_COLUMNS if column not in table.columns
    ]
    if missing:
        raise ValidationError(
            "В сводной таблице нет столбцов: " + ", ".join(missing) + "."
        )
    return table[list(COMPARE_COLUMNS)].reset_index(drop=True).copy()


def _format_uplift_vs_fcfs(
    mean_revenue: float,
    fcfs_mean_revenue: float | None,
    is_fcfs: bool,
) -> str:
    """Форматирует прирост средней выручки комбинации к FCFS в процентах.

    Формула: прирост = (средняя выручка комбинации / средняя выручка FCFS - 1).
    В таблице показывается со знаком и одним знаком после запятой, например
    «+8,3 %»; для FCFS и при отсутствии FCFS показывается «—».

    Входы:
        mean_revenue: средняя выручка комбинации.
        fcfs_mean_revenue: средняя выручка FCFS или None, если FCFS не считался.
        is_fcfs: True для строки самой FCFS.
    Выходы:
        str — строка вида «+8,3 %», «-2,0 %» или «—».
    """
    if is_fcfs or fcfs_mean_revenue is None:
        return NO_VALUE_LABEL
    if not np.isfinite(mean_revenue) or not np.isfinite(fcfs_mean_revenue):
        return NO_VALUE_LABEL
    if fcfs_mean_revenue <= 0.0:
        return NO_VALUE_LABEL
    uplift_fraction = mean_revenue / fcfs_mean_revenue - 1.0
    percent_text = f"{uplift_fraction * 100.0:+.1f}"
    return percent_text.replace(".", ",") + " %"


def build_summary_table(results: SimulationResults) -> pd.DataFrame:
    """Строит краткую сводную таблицу из четырёх столбцов для UI и экспорта.

    Столбцы: «Комбинация», «Средняя эффективность», «Средняя выручка»,
    «Прирост к FCFS». Прирост считается по средней выручке относительно FCFS;
    у FCFS и при отсутствии FCFS в запуске стоит «—».

    Входы:
        results: результат run_simulation.
    Выходы:
        pd.DataFrame из четырёх столбцов SUMMARY_COLUMNS.
    Исключения:
        ValidationError: объект не SimulationResults.
    """
    _check_results(results)
    compare = compare_combinations(results)
    fcfs_rows = compare[compare[METHOD_COLUMN].astype(str) == config.METHOD_FCFS]
    fcfs_mean_revenue: float | None = None
    if not fcfs_rows.empty:
        fcfs_mean_revenue = float(fcfs_rows.iloc[0][MEAN_REVENUE_COLUMN])
    rows: list[dict[str, object]] = []
    for _, row in compare.iterrows():
        method_name = str(row[METHOD_COLUMN])
        mean_efficiency = float(row[MEAN_EFFICIENCY_COLUMN])
        mean_revenue = float(row[MEAN_REVENUE_COLUMN])
        rows.append(
            {
                SUMMARY_COMBINATION_COLUMN: str(row[COMBINATION_COLUMN]),
                SUMMARY_EFFICIENCY_COLUMN: mean_efficiency,
                SUMMARY_REVENUE_COLUMN: mean_revenue,
                SUMMARY_UPLIFT_COLUMN: _format_uplift_vs_fcfs(
                    mean_revenue,
                    fcfs_mean_revenue,
                    method_name == config.METHOD_FCFS,
                ),
            }
        )
    return pd.DataFrame(rows, columns=list(SUMMARY_COLUMNS))
