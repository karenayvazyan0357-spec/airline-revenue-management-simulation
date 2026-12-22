"""Оракул (идеальное знание спроса) и эффективность метода (блок 3).

Оракул знает все реализованные запросы заранее и решает целочисленную задачу:
    max sum_j r[j] * x[j]
    при  A x <= C,  0 <= x[j] <= n_j,  x[j] целые,
где n_j — число реальных запросов продукта j. Это верхняя граница выручки
любого метода: касса не может продать больше мест, чем есть, и больше, чем
пришло запросов.

Задача целочисленная, потому что места неделимы: нельзя продать 1.5 билета.
Решаем через scipy.optimize.milp (решатель HiGHS, метод ветвей и границ):
scipy уже используется в проекте (PNLP), новых библиотек добавлять не нужно,
а для 6 продуктов задача решается за доли миллисекунды.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

import config
from structures import Network, Request
from validation import ValidationError, validate_network


@dataclass
class OracleResult:
    """Результат решения задачи оракула.

    Атрибуты:
        revenue: максимальная выручка при полном знании потока запросов
            (деньги): sum_j r[j] * x[j].
        x: целочисленный план по продуктам, вектор длины n: сколько запросов
            каждого продукта принять (целые числа, 0 <= x[j] <= n_j).
    """

    revenue: float
    x: np.ndarray


def solve_oracle(network: Network, requests: Sequence[Request]) -> OracleResult:
    """Решает целочисленную задачу оракула для реализованного потока запросов.

    Задача:
        max sum_j r[j] * x[j]
        при  A x <= C,  0 <= x[j] <= n_j,  x[j] целые,
    где n_j — число запросов продукта j в списке requests.

    Входы:
        network: сеть (ёмкости C, цены r, матрица инцидентности A).
        requests: поток реализованных запросов; для оракула важен только
            номер продукта каждого запроса (минута не влияет на задачу).
    Выходы:
        OracleResult с максимальной выручкой и целым планом x.
    Исключения:
        ValidationError: некорректная сеть или номер продукта в запросе
        вне диапазона 0..n-1 (или нецелый номер).
        RuntimeError: решатель milp не нашёл оптимальное решение или
        завершился ошибкой (запасного плана нет: оракул — эталон).
    """
    validate_network(network)
    number_of_resources = network.num_resources
    number_of_products = network.num_products

    request_counts = np.zeros(number_of_products, dtype=int)
    for request_index, request in enumerate(requests):
        product_id = request.product_id
        if isinstance(product_id, bool) or not isinstance(product_id, (int, np.integer)):
            raise ValidationError(
                f"Запрос {request_index}: номер продукта должен быть целым числом, "
                f"получено {product_id!r}."
            )
        product_index = int(product_id)
        if not 0 <= product_index < number_of_products:
            raise ValidationError(
                f"Запрос {request_index}: номер продукта {product_index} вне "
                f"диапазона 0..{number_of_products - 1}."
            )
        request_counts[product_index] += 1

    if number_of_products == 0:
        return OracleResult(revenue=0.0, x=np.zeros(0, dtype=int))

    if int(np.sum(request_counts)) == 0:
        # Запросов нет: продавать нечего, оптимальный план нулевой.
        return OracleResult(revenue=0.0, x=np.zeros(number_of_products, dtype=int))

    capacities = np.asarray(network.C, dtype=float)
    prices = np.asarray(network.r, dtype=float)
    incidence = np.asarray(network.A, dtype=float)

    # milp минимизирует цель, поэтому берём c = -r (максимум r·x).
    negative_prices = -prices
    variable_bounds = Bounds(
        lb=np.zeros(number_of_products, dtype=float),
        ub=request_counts.astype(float),
    )
    capacity_constraint = LinearConstraint(
        incidence,
        lb=np.full(number_of_resources, -np.inf),
        ub=capacities,
    )

    try:
        solver_result = milp(
            c=negative_prices,
            integrality=np.ones(number_of_products, dtype=int),
            bounds=variable_bounds,
            constraints=capacity_constraint,
        )
    except Exception as error:
        raise RuntimeError(
            "Эталонный оптимум: решатель milp завершился ошибкой: "
            f"{error}"
        ) from error

    if not solver_result.success or solver_result.x is None:
        status = getattr(solver_result, "status", "неизвестен")
        message = getattr(solver_result, "message", "нет сообщения")
        raise RuntimeError(
            "Эталонный оптимум: целочисленная задача не решена "
            f"(status = {status}, сообщение решателя: «{message}»)."
        )

    # Решатель возвращает вещественные значения, близкие к целым:
    # округляем до целых мест и подстраховываем границы 0..n_j.
    plan = np.rint(np.asarray(solver_result.x, dtype=float)).astype(int)
    plan = np.clip(plan, 0, request_counts)
    revenue = float(np.dot(prices, plan))
    return OracleResult(revenue=revenue, x=plan)


def compute_efficiency(method_revenue: float, oracle_revenue: float) -> float:
    """Считает эффективность метода: выручка метода / выручка оракула.

    Формула:
        эффективность = revenue_method / revenue_oracle.
    По смыслу она всегда не больше 1: оракул знает все запросы и выбирает
    лучший целочисленный план, поэтому ни один реальный метод не может
    заработать больше. Значение больше 1 означает ошибку расчёта (метод не
    мог обойти идеальный план) и не скрывается обрезкой: при превышении
    больше чем на config.NUMERIC_TOLERANCE выбрасывается ValueError.

    Особые случаи:
        - oracle_revenue = 0 (нет запросов или нет мест): метод тоже ничего
          не зарабатывает, считаем оптимум достигнутым и возвращаем
          config.EFFICIENCY_WHEN_ORACLE_ZERO (1.0);
        - method_revenue = 0 при oracle_revenue > 0: возвращаем 0.0.

    Входы:
        method_revenue: выручка метода (деньги, неотрицательное число).
        oracle_revenue: выручка оракула (деньги, неотрицательное число).
    Выходы:
        float — эффективность в диапазоне [0; 1].
    Исключения:
        ValidationError: выручки нечисловые (nan/inf) или отрицательные.
        ValueError: выручка метода больше выручки оракула больше чем на
        config.NUMERIC_TOLERANCE (признак ошибки расчёта).
    """
    method = float(method_revenue)
    oracle = float(oracle_revenue)
    if not np.isfinite(method) or not np.isfinite(oracle):
        raise ValidationError(
            f"Выручки должны быть конечными числами, получено "
            f"method_revenue = {method_revenue!r}, oracle_revenue = {oracle_revenue!r}."
        )
    if method < 0.0 or oracle < 0.0:
        raise ValidationError(
            f"Выручки не могут быть отрицательными, получено "
            f"method_revenue = {method_revenue!r}, oracle_revenue = {oracle_revenue!r}."
        )

    tolerance = config.NUMERIC_TOLERANCE
    if method > oracle + tolerance:
        raise ValueError(
            f"Выручка метода ({method:.6g}) больше выручки эталонного "
            f"оптимума ({oracle:.6g}): эффективность не может быть больше 1."
        )

    if oracle == 0.0:
        # Оракул ничего не заработал (нет запросов или нет мест), метод тоже:
        # 0 / 0 по определению считаем равным 1.0.
        return config.EFFICIENCY_WHEN_ORACLE_ZERO

    efficiency = method / oracle
    if efficiency > 1.0:
        # Превышение в пределах NUMERIC_TOLERANCE — шум округления float.
        return 1.0
    return efficiency
