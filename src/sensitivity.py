"""Анализ чувствительности эффективности к коэффициентам k1 и k2.

Модуль не зависит от Streamlit: он выполняет расчёты над ядром и возвращает
таблицу pandas. Для каждой точки сетки (k1 или k2) выполняются R повторов
с одинаковым seed и общими z-значениями, поэтому кривые чувствительности
сравнимы между собой. Ось k1 перебирается при k2 = 0, ось k2 — при k1 = 1;
общая точка (1, 0) считается один раз и переиспользуется для обеих осей.
"""

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd

import config
from request_stream import RealDemandParams
from simulation import (
    Combination,
    MethodsConfig,
    _check_base_seed,
    _check_progress_callback,
    _check_replications,
    _resolve_combinations,
    run_replication,
)
from structures import DemandForecast, Network
from validation import ValidationError

SENSITIVITY_PARAMETER_K1: str = "k1"
SENSITIVITY_PARAMETER_K2: str = "k2"

# Фиксированные значения второго коэффициента на осях чувствительности:
# при переборе k1 разброс реальности нулевой (k2 = 0),
# при переборе k2 среднее реальности равно прогнозу (k1 = 1).
SENSITIVITY_K1_AXIS_K2: float = 0.0
SENSITIVITY_K2_AXIS_K1: float = config.DEFAULT_REAL_DEMAND_K1

SENSITIVITY_PARAMETER_COLUMN: str = "parameter"
SENSITIVITY_VALUE_COLUMN: str = "value"
SENSITIVITY_K1_COLUMN: str = "k1"
SENSITIVITY_K2_COLUMN: str = "k2"
SENSITIVITY_COMBINATION_COLUMN: str = "combination"
SENSITIVITY_MEAN_COLUMN: str = "mean_efficiency"
SENSITIVITY_COLUMNS: tuple[str, ...] = (
    SENSITIVITY_PARAMETER_COLUMN,
    SENSITIVITY_VALUE_COLUMN,
    SENSITIVITY_K1_COLUMN,
    SENSITIVITY_K2_COLUMN,
    SENSITIVITY_COMBINATION_COLUMN,
    SENSITIVITY_MEAN_COLUMN,
)


def _normalize_grid(values: Sequence[float], parameter: str) -> list[float]:
    """Проверяет и упорядочивает сетку значений k1 или k2.

    Входы:
        values: значения сетки.
        parameter: "k1" или "k2".
    Выходы:
        Отсортированный список уникальных значений с добавленной базисной 1.0.
    Исключения:
        ValidationError: пустая сетка, нечисловое значение или выход за
            допустимый диапазон config.
    """
    if parameter not in (SENSITIVITY_PARAMETER_K1, SENSITIVITY_PARAMETER_K2):
        raise ValidationError(
            f"Неизвестный параметр чувствительности «{parameter}»."
        )
    if not values:
        raise ValidationError(
            f"Сетка значений {parameter} пуста: задайте хотя бы одно число."
        )
    result: list[float] = [config.DEFAULT_REAL_DEMAND_K1]
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValidationError(
                f"Значения {parameter} должны быть числами, получено {value!r}."
            )
        k1 = (
            float(value)
            if parameter == SENSITIVITY_PARAMETER_K1
            else SENSITIVITY_K2_AXIS_K1
        )
        k2 = (
            float(value)
            if parameter == SENSITIVITY_PARAMETER_K2
            else SENSITIVITY_K1_AXIS_K2
        )
        try:
            config.validate_real_demand_params(k1, k2)
        except ValueError as error:
            raise ValidationError(str(error)) from error
        number = float(value)
        if number not in result:
            result.append(number)
    return sorted(result)


def _ensure_fcfs(combinations: list[Combination]) -> list[Combination]:
    """Добавляет FCFS первой комбинацией, если её нет в списке.

    Входы:
        combinations: проверенные комбинации.
    Выходы:
        Новый список, где FCFS присутствует ровно один раз.
    """
    if any(item.method_name == config.METHOD_FCFS for item in combinations):
        return list(combinations)
    return [Combination(config.METHOD_FCFS)] + list(combinations)


def _evaluate_point(
    network: Network,
    forecast: DemandForecast,
    methods_config: MethodsConfig,
    replication_sequences: list[np.random.SeedSequence],
    k1: float,
    k2: float,
) -> dict[str, list[float]]:
    """Считает эффективности всех комбинаций в точке (k1, k2) по повторам.

    Входы:
        network, forecast: параметры модели.
        methods_config: нормализованный набор комбинаций.
        replication_sequences: дочерние SeedSequence по повторам.
        k1, k2: коэффициенты модели реального спроса.
    Выходы:
        Словарь {подпись комбинации: список эффективностей по повторам}.
    """
    efficiencies: dict[str, list[float]] = {
        combination.label: [] for combination in methods_config.combinations
    }
    params = RealDemandParams(k1=k1, k2=k2)
    for sequence in replication_sequences:
        demand_sequence, optimizer_sequence = sequence.spawn(2)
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
            methods_config,
            demand_rng,
            optimizer_seed,
            params,
        )
        for outcome in replication.outcomes:
            efficiencies[outcome.combination.label].append(
                float(outcome.efficiency)
            )
    return efficiencies


def _rows_for_point(
    parameter: str,
    value: float,
    k1: float,
    k2: float,
    efficiencies: dict[str, list[float]],
) -> list[dict[str, object]]:
    """Превращает эффективности точки в строки итоговой таблицы.

    В таблицу попадает только средняя эффективность по повторам: границы
    случайных колебаний в интерфейс не выводятся.

    Входы:
        parameter: ось чувствительности ("k1" или "k2").
        value: значение на оси.
        k1, k2: фактические коэффициенты точки.
        efficiencies: эффективности по комбинациям и повторам.
    Выходы:
        Список строк для DataFrame.
    """
    rows: list[dict[str, object]] = []
    for label, values in efficiencies.items():
        mean_efficiency = float(np.mean(np.asarray(values, dtype=float)))
        rows.append(
            {
                SENSITIVITY_PARAMETER_COLUMN: parameter,
                SENSITIVITY_VALUE_COLUMN: float(value),
                SENSITIVITY_K1_COLUMN: float(k1),
                SENSITIVITY_K2_COLUMN: float(k2),
                SENSITIVITY_COMBINATION_COLUMN: label,
                SENSITIVITY_MEAN_COLUMN: mean_efficiency,
            }
        )
    return rows


def run_sensitivity(
    network: Network,
    forecast: DemandForecast,
    methods_config: MethodsConfig | None,
    k1_values: Sequence[float],
    k2_values: Sequence[float],
    num_replications: int,
    seed: int,
    progress_callback: Callable[[int, int], None] | None = None,
) -> pd.DataFrame:
    """Считает чувствительность средней эффективности к k1 и k2.

    Ось k1 перебирается при фиксированном k2 = 0 (разброс реальности
    нулевой), ось k2 — при фиксированном k1 = 1 (среднее реальности равно
    прогнозу). Повторы каждой точки используют тот же seed и те же общие
    z-значения, что даёт сравнимые кривые. Точка (1, 0) считается один раз
    и переиспользуется для обеих осей. FCFS автоматически добавляется в
    список комбинаций как базовая линия и от прогноза не зависит.

    Входы:
        network, forecast: проверяемая модель.
        methods_config: выбранные комбинации или None (все 13).
        k1_values, k2_values: сетки значений коэффициентов.
        num_replications: число повторов R в каждой точке.
        seed: базовый seed расчёта.
        progress_callback: функция (сделано, всего) или None.
    Выходы:
        pd.DataFrame со столбцами SENSITIVITY_COLUMNS.
    Исключения:
        ValidationError: неверные сетки, R, seed или callback.
    """
    _check_replications(num_replications)
    _check_base_seed(seed)
    _check_progress_callback(progress_callback)

    grid_k1 = _normalize_grid(k1_values, SENSITIVITY_PARAMETER_K1)
    grid_k2 = _normalize_grid(k2_values, SENSITIVITY_PARAMETER_K2)
    combinations = _ensure_fcfs(_resolve_combinations(methods_config))
    resolved_methods = MethodsConfig(combinations=combinations)

    replication_sequences = list(
        np.random.SeedSequence(int(seed)).spawn(int(num_replications))
    )
    points: list[tuple[str, float, float, float]] = []
    for value in grid_k1:
        points.append(
            (
                SENSITIVITY_PARAMETER_K1,
                value,
                value,
                SENSITIVITY_K1_AXIS_K2,
            )
        )
    for value in grid_k2:
        points.append(
            (
                SENSITIVITY_PARAMETER_K2,
                value,
                SENSITIVITY_K2_AXIS_K1,
                value,
            )
        )

    cache: dict[tuple[float, float], dict[str, list[float]]] = {}
    rows: list[dict[str, object]] = []
    total_steps = len(points) * int(num_replications)
    finished_steps = 0
    for parameter, value, k1, k2 in points:
        key = (round(k1, 12), round(k2, 12))
        if key not in cache:
            cache[key] = _evaluate_point(
                network,
                forecast,
                resolved_methods,
                replication_sequences,
                k1,
                k2,
            )
        if progress_callback is not None:
            for _ in range(int(num_replications)):
                finished_steps += 1
                progress_callback(finished_steps, total_steps)
        rows.extend(_rows_for_point(parameter, value, k1, k2, cache[key]))

    return pd.DataFrame(rows, columns=list(SENSITIVITY_COLUMNS))

