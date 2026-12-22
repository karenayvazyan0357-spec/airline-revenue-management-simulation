"""Оптимизаторы блока 1: DLP, RLP и PNLP.

Все оптимизаторы возвращают единый результат OptimizerResult:
план x по продуктам, двойственные оценки ресурсов duals, статус и сообщение.
Диспетчер solve_optimizer выбирает оптимизатор по имени из config.
"""

from collections import OrderedDict
from dataclasses import dataclass

import cvxpy as cp
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, OptimizeResult, minimize
from scipy.stats import norm

import config
from validation import ValidationError


class OptimizerNotAvailableError(ValueError):
    """Оптимизатор не выбран или ещё не реализован в текущей версии."""


@dataclass
class OptimizerResult:
    """Единый формат результата любого оптимизатора (DLP, RLP, PNLP).

    Атрибуты:
        x: план по продуктам, вектор длины n (сколько мест каждого продукта
            продать за рассматриваемый период).
        duals: двойственные оценки ресурсов pi, вектор длины m, неотрицательные,
            в единицах «деньги за одно место»: на столько вырастет оптимальная
            выручка, если увеличить ёмкость ресурса на одно место.
        status: статус решения, одна из констант config.OPTIMIZER_STATUS_*
            (optimal, infeasible, failed).
        message: понятное человеку сообщение на русском: что произошло,
            каким решателем считали, какой запасной план при неудаче.
    """

    x: np.ndarray
    duals: np.ndarray
    status: str
    message: str


# ---------------------------------------------------------------------------
# Кэш результатов оптимизаторов
# ---------------------------------------------------------------------------
# Зачем кэш. Одна и та же задача оптимизации решается в модели многократно:
# в основном расчёте лимиты на одном срезе DCP пересчитываются в каждом из R
# повторов при одних и тех же C, r, A, nu, sigma (у RLP ещё и seed), а в
# анализе чувствительности те же задачи повторяются на каждой точке сетки
# коэффициентов k1 и k2 — они в задачу оптимизации вообще не входят. Кэш
# возвращает уже найденный результат вместо повторного решения.
#
# Ключ кэша — побайтовое представление float-массивов входов. Поэтому два
# вызова с одинаковыми числами дают одинаковый ключ, а изменение хотя бы
# одного числа — другой ключ. В ключ входят только те поля, которые
# оптимизатор действительно использует: DLP не зависит от sigma и seed, PNLP
# не зависит от seed (см. solve_optimizer).
#
# В кэше лежит копия результата, и наружу тоже отдаётся копия: правка
# массивов x или duals вызывающим кодом не может испортить кэш.
#
# Размер кэша ограничен config.OPTIMIZER_CACHE_MAX_ENTRIES, при переполнении
# вытесняется самая старая запись (порядок FIFO). Блокировка не нужна:
# потоки в проекте не используются, Streamlit выполняет скрипт в одном потоке.
_OPTIMIZER_CACHE: OrderedDict[tuple[object, ...], OptimizerResult] = OrderedDict()


def _cache_key(
    optimizer_name: str,
    C: np.ndarray,
    r: np.ndarray,
    A: np.ndarray,
    nu: np.ndarray,
    sigma: np.ndarray | None,
    seed: int | None,
) -> tuple[object, ...] | None:
    """Строит ключ кэша по точным значениям входов задачи оптимизации.

    Входы:
        optimizer_name: имя оптимизатора (DLP, RLP, PNLP).
        C, r, A, nu, sigma, seed: те же аргументы, что у solve_optimizer.
    Выходы:
        tuple — ключ кэша: имя оптимизатора, байты массивов C, r, A, nu и
        (только для RLP и PNLP) байты sigma, а для RLP ещё и seed сценариев.
        None — если входы нельзя привести к float-массивам или sigma/seed не
        подходят: тогда задача решается без кэша, а понятную ошибку выдаст
        сам оптимизатор.
    """
    try:
        capacities = np.asarray(C, dtype=float)
        prices = np.asarray(r, dtype=float)
        incidence = np.asarray(A, dtype=float)
        demand = np.asarray(nu, dtype=float)
        deviations = (
            None if sigma is None else np.asarray(sigma, dtype=float)
        )
    except (TypeError, ValueError):
        return None

    base_key: tuple[object, ...] = (
        optimizer_name,
        capacities.tobytes(),
        prices.tobytes(),
        incidence.tobytes(),
        demand.tobytes(),
    )
    if optimizer_name == config.OPTIMIZER_DLP:
        # DLP работает только с C, r, A, nu: sigma и seed на результат не влияют.
        return base_key
    if deviations is None:
        # RLP и PNLP без sigma не считаются: пусть ошибку выдаст
        # solve_optimizer, а не кэш.
        return None
    if optimizer_name == config.OPTIMIZER_PNLP:
        # PNLP детерминирован: случайных сценариев и seed у него нет.
        return (*base_key, deviations.tobytes())

    resolved_seed = config.DEFAULT_RLP_SEED if seed is None else seed
    if isinstance(resolved_seed, bool) or not isinstance(resolved_seed, int):
        # Некорректный seed проверит сам RLP; в кэш такой вызов не идёт.
        return None
    return (*base_key, deviations.tobytes(), resolved_seed)


def _copy_result(result: OptimizerResult) -> OptimizerResult:
    """Возвращает копию результата оптимизатора с собственными массивами.

    Входы:
        result: результат оптимизатора (возможно, лежащий в кэше).
    Выходы:
        Новый OptimizerResult с копиями массивов x и duals.
    """
    return OptimizerResult(
        x=np.array(result.x, copy=True),
        duals=np.array(result.duals, copy=True),
        status=result.status,
        message=result.message,
    )


def clear_optimizer_cache() -> None:
    """Очищает кэш результатов оптимизаторов.

    Входы: нет.
    Выходы: None.
    """
    _OPTIMIZER_CACHE.clear()


def optimizer_cache_size() -> int:
    """Возвращает текущее число записей в кэше оптимизаторов.

    Входы: нет.
    Выходы:
        int — число сохранённых результатов.
    """
    return len(_OPTIMIZER_CACHE)


def _remember_result(key: tuple[object, ...], result: OptimizerResult) -> None:
    """Кладёт копию результата в кэш, вытесняя самую старую запись.

    Входы:
        key: ключ кэша из _cache_key.
        result: свежий результат оптимизатора.
    Выходы: None.
    """
    limit = int(config.OPTIMIZER_CACHE_MAX_ENTRIES)
    if limit <= 0:
        return
    while len(_OPTIMIZER_CACHE) >= limit:
        # popitem(last=False) достаёт первую (самую старую) запись: порядок
        # вытеснения — «первым пришёл, первым ушёл».
        _OPTIMIZER_CACHE.popitem(last=False)
    _OPTIMIZER_CACHE[key] = _copy_result(result)


def _check_lp_inputs(
    C: np.ndarray,
    r: np.ndarray,
    A: np.ndarray,
    nu: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Приводит входы линейной задачи к float-массивам и проверяет размерности.

    Знаки ёмкостей и спроса здесь не проверяются: за корректность данных
    отвечает валидация сети (validation.validate_network). Если же в LP всё
    же придёт недопустимая задача (например, отрицательная остаточная ёмкость),
    оптимизатор вернёт статус infeasible, а не исключение.

    Входы:
        C: ёмкости ресурсов, вектор длины m.
        r: цены продуктов, вектор длины n.
        A: матрица инцидентности размера m на n.
        nu: средний спрос по продуктам, вектор длины n.
    Выходы:
        (C, r, A, nu) — те же данные в виде float-массивов numpy.
    Исключения:
        ValidationError: неверные размерности или нечисловые значения (nan, inf).
    """
    capacities = np.asarray(C, dtype=float)
    prices = np.asarray(r, dtype=float)
    incidence = np.asarray(A, dtype=float)
    demand = np.asarray(nu, dtype=float)

    if capacities.ndim != 1:
        raise ValidationError(
            f"Вход C (ёмкости ресурсов) должен быть вектором длины m, "
            f"получена форма {capacities.shape}."
        )
    if prices.ndim != 1:
        raise ValidationError(
            f"Вход r (цены продуктов) должен быть вектором длины n, "
            f"получена форма {prices.shape}."
        )
    if incidence.ndim != 2:
        raise ValidationError(
            f"Вход A (матрица инцидентности) должен быть двумерным (m на n), "
            f"получена форма {incidence.shape}."
        )
    if demand.ndim != 1:
        raise ValidationError(
            f"Вход nu (средний спрос) должен быть вектором длины n, "
            f"получена форма {demand.shape}."
        )

    m = capacities.shape[0]
    n = prices.shape[0]
    if incidence.shape != (m, n):
        raise ValidationError(
            f"Размеры не согласованы: A имеет форму {incidence.shape}, "
            f"ожидалось ({m}, {n}) (m = {m} ресурсов, n = {n} продуктов)."
        )
    if demand.shape[0] != n:
        raise ValidationError(
            f"Длина nu ({demand.shape[0]}) не совпадает с числом продуктов n = {n}."
        )

    named_arrays = (
        ("C", capacities),
        ("r", prices),
        ("A", incidence),
        ("nu", demand),
    )
    for name, array in named_arrays:
        if not np.all(np.isfinite(array)):
            raise ValidationError(
                f"Вход {name} содержит нечисловое значение (nan или бесконечность)."
            )

    return capacities, prices, incidence, demand


def _map_cvxpy_status(cvxpy_status: str) -> str:
    """Переводит статус решателя cvxpy в статус результата из config.

    Входы:
        cvxpy_status: строка problem.status, например "optimal" или "infeasible".
    Выходы:
        config.OPTIMIZER_STATUS_OPTIMAL, если решение найдено (точно или
        приближённо); config.OPTIMIZER_STATUS_INFEASIBLE, если задача
        недопустима; config.OPTIMIZER_STATUS_FAILED во всех остальных случаях.
    """
    if cvxpy_status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        return config.OPTIMIZER_STATUS_OPTIMAL
    if cvxpy_status in (cp.INFEASIBLE, cp.INFEASIBLE_INACCURATE):
        return config.OPTIMIZER_STATUS_INFEASIBLE
    # Неожиданные статусы (например, unbounded) считаем неудачей решателя:
    # вызывающий код получает понятный статус и запасной план, а не исключение.
    return config.OPTIMIZER_STATUS_FAILED


def _fallback_result(
    num_resources: int,
    num_products: int,
    status: str,
    message: str,
) -> OptimizerResult:
    """Собирает запасной результат: план x = 0 и нулевые двойственные оценки.

    Запасной план «ничего не продавать» всегда допустим (0 <= 0 <= nu),
    поэтому модели можно спокойно продолжить работу, даже если решатель
    не справился.

    Входы:
        num_resources: число ресурсов m (длина вектора duals).
        num_products: число продуктов n (длина вектора x).
        status: статус из config.OPTIMIZER_STATUS_*.
        message: понятное сообщение о причине и запасном плане.
    Выходы:
        OptimizerResult с нулевыми x и duals.
    """
    return OptimizerResult(
        x=np.zeros(num_products, dtype=float),
        duals=np.zeros(num_resources, dtype=float),
        status=status,
        message=message,
    )


def solve_dlp(
    C: np.ndarray,
    r: np.ndarray,
    A: np.ndarray,
    nu: np.ndarray,
) -> OptimizerResult:
    """Решает детерминированную линейную задачу DLP (Deterministic LP).

    Формула:
        max  sum_j r[j] * x[j]
        при  A x <= C             — ограничения по ресурсам (строка i: ресурс i);
             0 <= x[j] <= nu[j]   — спрос заменён его средним nu[j].

    Входы:
        C: ёмкости ресурсов, вектор длины m.
        r: цены продуктов, вектор длины n (больше 0).
        A: матрица инцидентности размера m на n (0 и 1).
        nu: средний спрос по продуктам на рассматриваемый период, вектор длины n.
    Выходы:
        OptimizerResult: план x, двойственные оценки pi, статус и сообщение.

    Откуда берутся duals (pi) и почему они равны оценке ресурса:
        У задачи LP каждому ограничению сопоставлена двойственная переменная —
        множитель Лагранжа этого ограничения. Ограничение по ресурсу i имеет
        вид A[i] x <= C[i]; в cvxpy его двойственная переменная лежит в
        dual_value и для задачи максимизации с ограничением «<=» неотрицательна.
        Мы берём dual_value именно у ограничений по ресурсам; у ограничений
        x <= nu и x >= 0 свои двойственные переменные, но это оценки спроса
        и неотрицательности, а не оценка ресурса, поэтому в результат они
        не попадают.

        Двойственная задача: min C·pi + nu·mu при A^T pi + mu >= r, pi >= 0,
        mu >= 0, где mu — двойственные оценки ограничений спроса x <= nu.
        По теореме о дополняющей нежёсткости для оптимального решения
        d(opt)/dC[i] = pi[i]: если увеличить ёмкость ресурса i на одно место,
        оптимальная выручка вырастет на pi[i]. Значит pi[i] — это теневая цена
        (bid price) одного места ресурса i; она измеряется в тех же деньгах,
        что и цены r, то есть «деньги за одно место». По сильной двойственности
        C·pi + nu·mu = r·x: суммарная оценка ёмкостей и спроса равна оптимальной
        выручке. Если спрос не ограничивает продажи (mu = 0, спрос выше ёмкости),
        то C·pi = r·x; если же спрос ограничивает, то часть выручки «приписана»
        спросу, а pi может быть меньше r.

        Теоретически pi[i] >= 0. Отрицательные значения, которые могут появиться
        только как численный шум решателя, обнуляем.

    Поведение при неудаче:
        Если задача недопустима (infeasible) или решатель сообщил об ошибке
        (failed), исключение не выбрасывается: возвращается запасной план
        x = 0, duals = 0 и понятное сообщение. Ошибки в размерностях входов
        ловятся отдельно в _check_lp_inputs и дают ValidationError.
    """
    capacities, prices, incidence, demand = _check_lp_inputs(C, r, A, nu)
    num_resources = capacities.shape[0]
    num_products = prices.shape[0]

    # Пустой список продуктов: продавать нечего, пустое решение оптимально.
    # cvxpy не решает задачу с переменной длины 0, поэтому обрабатываем отдельно.
    if num_products == 0:
        return OptimizerResult(
            x=np.zeros(0, dtype=float),
            duals=np.zeros(num_resources, dtype=float),
            status=config.OPTIMIZER_STATUS_OPTIMAL,
            message="DLP: продуктов нет, продавать нечего, план x пустой.",
        )

    x_variable = cp.Variable(num_products, name="x")

    # Ограничения по ресурсам вынесены в отдельную переменную: именно их
    # двойственные оценки (dual_value) нужны как pi — оценки ресурсов.
    resource_constraints = incidence @ x_variable <= capacities
    demand_constraints = x_variable <= demand
    nonnegativity_constraints = x_variable >= 0

    problem = cp.Problem(
        cp.Maximize(prices @ x_variable),
        [resource_constraints, demand_constraints, nonnegativity_constraints],
    )

    try:
        problem.solve(solver=config.LP_SOLVER_NAME)
    except cp.error.SolverError as error:
        return _fallback_result(
            num_resources,
            num_products,
            config.OPTIMIZER_STATUS_FAILED,
            f"DLP: решатель не смог решить задачу ({error}). "
            "Запасной план: x = 0, двойственные оценки = 0.",
        )

    status = _map_cvxpy_status(problem.status)
    if status == config.OPTIMIZER_STATUS_INFEASIBLE:
        return _fallback_result(
            num_resources,
            num_products,
            config.OPTIMIZER_STATUS_INFEASIBLE,
            f"DLP: задача не имеет допустимого решения (статус решателя "
            f"{problem.status}). Обычно это значит, что в данные попала "
            f"отрицательная ёмкость. Запасной план: x = 0, двойственные оценки = 0.",
        )
    if status == config.OPTIMIZER_STATUS_FAILED:
        return _fallback_result(
            num_resources,
            num_products,
            config.OPTIMIZER_STATUS_FAILED,
            f"DLP: решатель вернул неожиданный статус {problem.status}. "
            f"Запасной план: x = 0, двойственные оценки = 0.",
        )

    # Решатель мог сообщить об успехе, но не вернуть значения — подстрахуемся.
    if x_variable.value is None or resource_constraints.dual_value is None:
        return _fallback_result(
            num_resources,
            num_products,
            config.OPTIMIZER_STATUS_FAILED,
            "DLP: решатель сообщил об успехе, но не вернул план или двойственные "
            "оценки. Запасной план: x = 0, двойственные оценки = 0.",
        )

    # Численный шум на границах: план обязан лежать в [0, nu].
    # HIGHS (симплекс-метод) даёт точную вершину, но обрезка защищает
    # от минус нуля и мельчайших нарушений границ на других решателях.
    plan = np.clip(np.asarray(x_variable.value, dtype=float), 0.0, demand)

    # Двойственные оценки ресурсов: dual_value ограничения A x <= C.
    # Для максимизации с ограничениями «<=» они неотрицательны по теории,
    # отрицательные значения — только численный шум, поэтому обнуляем.
    resource_duals = np.maximum(
        np.asarray(resource_constraints.dual_value, dtype=float),
        0.0,
    )

    solver_name = problem.solver_stats.solver_name
    message = f"DLP решена оптимально (решатель {solver_name})."
    if problem.status == cp.OPTIMAL_INACCURATE:
        message = (
            f"DLP решена приближённо (решатель {solver_name}, "
            f"статус {problem.status})."
        )

    return OptimizerResult(
        x=plan,
        duals=resource_duals,
        status=config.OPTIMIZER_STATUS_OPTIMAL,
        message=message,
    )


def _check_sigma(sigma: np.ndarray, num_products: int) -> np.ndarray:
    """Приводит sigma к float-массиву и проверяет её согласованность с nu.

    Входы:
        sigma: стандартные отклонения спроса по продуктам, вектор длины n.
        num_products: число продуктов n.
    Выходы:
        sigma в виде float-массива numpy.
    Исключения:
        ValidationError: неверная форма, длина, nan/inf или отрицательное значение.
    """
    deviations = np.asarray(sigma, dtype=float)
    if deviations.ndim != 1:
        raise ValidationError(
            f"Вход sigma (стандартные отклонения спроса) должен быть вектором "
            f"длины n, получена форма {deviations.shape}."
        )
    if deviations.shape[0] != num_products:
        raise ValidationError(
            f"Длина sigma ({deviations.shape[0]}) не совпадает с числом "
            f"продуктов n = {num_products}."
        )
    if not np.all(np.isfinite(deviations)):
        raise ValidationError(
            "Вход sigma содержит нечисловое значение (nan или бесконечность)."
        )
    if np.any(deviations < 0):
        raise ValidationError("Вход sigma содержит отрицательное стандартное отклонение.")
    return deviations


def generate_demand_scenarios(
    nu: np.ndarray,
    sigma: np.ndarray,
    num_scenarios: int,
    seed: int,
) -> np.ndarray:
    """Генерирует сценарии спроса для RLP: строки — сценарии, столбцы — продукты.

    Каждый сценарий s — независимый розыгрыш D^s[j] ~ Normal(nu[j], sigma[j]);
    отрицательные значения усекаются до нуля (спрос не может быть отрицательным).
    Используется собственный генератор numpy.random.default_rng(seed), а не
    глобальный: при одинаковых nu, sigma, num_scenarios и seed сценарии
    получаются в точности одинаковыми, а результат RLP воспроизводим.

    Входы:
        nu: средний спрос по продуктам, вектор длины n.
        sigma: стандартные отклонения спроса, вектор длины n (неотрицательные).
        num_scenarios: число сценариев N (целое положительное).
        seed: seed генератора (целое неотрицательное).
    Выходы:
        Массив scenario_demands формы (N, n); строка s — спрос сценария s.
    """
    generator = np.random.default_rng(seed)
    raw_demands = generator.normal(
        loc=nu,
        scale=sigma,
        size=(num_scenarios, len(nu)),
    )
    # Усечение снизу нулём: отрицательный спрос не имеет экономического смысла.
    scenario_demands = np.maximum(raw_demands, 0.0)
    return scenario_demands


def _failed_scenario_solution(
    num_products: int,
    num_resources: int,
    num_scenarios: int,
    status: str,
    reason: str,
) -> tuple[np.ndarray, np.ndarray, str, str]:
    """Запасной результат сценарной LP: нулевые планы и оценки во всех сценариях.

    Входы:
        num_products: число продуктов n (строки планов).
        num_resources: число ресурсов m (строки двойственных оценок).
        num_scenarios: число сценариев N (столбцы планов и оценок).
        status: статус из config.OPTIMIZER_STATUS_*.
        reason: причина неудачи для сообщения.
    Выходы:
        (scenario_plans, scenario_duals, status, reason) с нулевыми матрицами.
    """
    scenario_plans = np.zeros((num_products, num_scenarios), dtype=float)
    scenario_duals = np.zeros((num_resources, num_scenarios), dtype=float)
    return scenario_plans, scenario_duals, status, reason


def _solve_rlp_scenario_lp(
    capacities: np.ndarray,
    prices: np.ndarray,
    incidence: np.ndarray,
    scenario_demands: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, str, str]:
    """Решает по одной LP на сценарий одной общей сценарной задачей cvxpy.

    Для каждого сценария s решается задача
        max  r·x^s
        при  A x^s <= C,  0 <= x^s <= D^s,
    где D^s — строка s матрицы scenario_demands. Все сценарии собраны в одну
    задачу: переменная X размера (n, N), столбец s — это план x^s; ограничение
    A X <= C действует на каждый столбец отдельно. Суммарная выручка равна
    сумме выручек сценариев, а максимум суммы — сумма максимумов, поэтому
    задача эквивалентна N независимым LP, но решается одним вызовом решателя.
    В коде максимизируется сумма выручек сценариев (без деления на N): оптимум
    от этого не меняется, а двойственные оценки A x^s <= C остаются в обычных
    «деньгах за одно место» сценария s.

    Входы:
        capacities: C, вектор длины m (уже проверен).
        prices: r, вектор длины n (уже проверен).
        incidence: A, матрица m на n (уже проверена).
        scenario_demands: D^s, форма (N, n), строка s — спрос сценария s.
    Выходы:
        (scenario_plans, scenario_duals, status, reason):
        scenario_plans формы (n, N): столбец s — оптимальный план x^s;
        scenario_duals формы (m, N): столбец s — двойственные оценки pi^s
            ограничений по ресурсам A x^s <= C в сценарии s;
        status — статус из config.OPTIMIZER_STATUS_*;
        reason — имя решателя при успехе или причина неудачи для сообщения.
        При неудаче матрицы планов и оценок заполнены нулями.
    """
    num_resources = capacities.shape[0]
    num_products = prices.shape[0]
    num_scenarios = scenario_demands.shape[0]

    # Переменная X размера (n, N): столбец s — план x^s для сценария s.
    scenario_variables = cp.Variable((num_products, num_scenarios), name="x_scenarios")

    # Ограничения по ресурсам в каждом сценарии: A x^s <= C. Правую часть
    # C[:, None] формы (m, 1) повторяем по сценариям до (m, N), чтобы у
    # ограничения были двойственные оценки матрицы (m, N): столбец s — pi^s.
    repeated_capacities = np.repeat(capacities[:, None], num_scenarios, axis=1)
    resource_constraints = incidence @ scenario_variables <= repeated_capacities

    # Спрос каждого сценария: строка s матрицы сценариев становится столбцом s.
    demand_constraints = scenario_variables <= scenario_demands.T
    nonnegativity_constraints = scenario_variables >= 0

    # Максимизируем сумму выручек сценариев sum_s r·x^s. Максимум суммы
    # совпадает с максимумом средней выручки (1/N) * sum_s r·x^s: деление
    # на N не меняет оптимальные планы. Зато при целевой функции без 1/N
    # двойственные оценки ограничений A x^s <= C сразу измеряются в обычных
    # деньгах за одно место сценария s (pi^s), а не в 1/N от них.
    total_revenue = cp.sum(prices @ scenario_variables)
    problem = cp.Problem(
        cp.Maximize(total_revenue),
        [resource_constraints, demand_constraints, nonnegativity_constraints],
    )

    try:
        problem.solve(solver=config.LP_SOLVER_NAME)
    except cp.error.SolverError as error:
        return _failed_scenario_solution(
            num_products,
            num_resources,
            num_scenarios,
            config.OPTIMIZER_STATUS_FAILED,
            f"решатель не смог решить задачу ({error})",
        )

    status = _map_cvxpy_status(problem.status)
    if status == config.OPTIMIZER_STATUS_INFEASIBLE:
        return _failed_scenario_solution(
            num_products,
            num_resources,
            num_scenarios,
            config.OPTIMIZER_STATUS_INFEASIBLE,
            f"задача не имеет допустимого решения (статус решателя "
            f"{problem.status}); обычно это значит, что в данные попала "
            f"отрицательная ёмкость",
        )
    if status == config.OPTIMIZER_STATUS_FAILED:
        return _failed_scenario_solution(
            num_products,
            num_resources,
            num_scenarios,
            config.OPTIMIZER_STATUS_FAILED,
            f"решатель вернул неожиданный статус {problem.status}",
        )
    if scenario_variables.value is None or resource_constraints.dual_value is None:
        return _failed_scenario_solution(
            num_products,
            num_resources,
            num_scenarios,
            config.OPTIMIZER_STATUS_FAILED,
            "решатель сообщил об успехе, но не вернул план или двойственные оценки",
        )

    # Численный шум на границах: план сценария неотрицателен, двойственные
    # оценки ресурсов неотрицательны по теории (максимизация при «<=»).
    # Отрицательные значения — только шум решателя, поэтому обнуляем.
    scenario_plans = np.maximum(
        np.asarray(scenario_variables.value, dtype=float),
        0.0,
    )
    scenario_duals = np.maximum(
        np.asarray(resource_constraints.dual_value, dtype=float),
        0.0,
    )

    solver_name = problem.solver_stats.solver_name
    if problem.status == cp.OPTIMAL_INACCURATE:
        reason = f"{solver_name}, решение приближённое (статус {problem.status})"
    else:
        reason = solver_name
    return scenario_plans, scenario_duals, config.OPTIMIZER_STATUS_OPTIMAL, reason


def solve_rlp(
    C: np.ndarray,
    r: np.ndarray,
    A: np.ndarray,
    nu: np.ndarray,
    sigma: np.ndarray,
    num_scenarios: int | None = None,
    seed: int | None = None,
) -> OptimizerResult:
    """Решает рандомизированную линейную задачу RLP (Randomized LP).

    Чем RLP отличается от DLP:
        DLP — детерминированная LP: случайный спрос заменён его средним nu,
        и план x один на все исходы (x <= nu). RLP учитывает распределение
        спроса: генерируются N сценариев D^s ~ max(0, Normal(nu, sigma)),
        и для каждого сценария решается своя LP со своим планом x^s:
            max  (1/N) * sum_s r·x^s
            при  A x^s <= C,  0 <= x^s <= D^s  для каждого сценария s.
        Редкие высокие и низкие реализации спроса попадают в расчёт, поэтому
        RLP реагирует на sigma, а DLP её вообще не использует.

    Что возвращается:
        x — средний по сценариям план: (1/N) * sum_s x^s;
        duals — средние по сценариям двойственные оценки ограничений по
        ресурсам: (1/N) * sum_s pi^s, где pi^s — оценки ресурсов сценария s.
        В среднем плане ограничение x <= nu может слегка нарушаться: из-за
        усечения отрицательных значений E[max(0, D)] > nu. Зато усреднённый
        план допустим по ёмкости: среднее допустимых планов допустимо,
        A x = (1/N) sum_s (A x^s) <= C.

    Выбранный вариант (из двух: усреднить целевую функцию или двойственные):
        усредняем двойственные оценки по сценариям. Цель в коде записана как
        сумма sum_s r·x^s: это тот же оптимум, что и у средней выручки
        (деление на N не меняет планы), но двойственные оценки ограничений
        A x^s <= C не масштабируются на 1/N и сразу равны pi^s. Средний план
        x от выбора варианта не зависит, а усреднение pi^s даёт ожидаемую
        теневую цену места (объяснение ниже).

    Почему усреднение двойственных оценок разумно:
        В каждом сценарии pi^s[i] — теневая цена одного места ресурса i:
        на столько выросла бы выручка сценария при +1 месте ёмкости.
        При случайном спросе эта цена сама случайна: в сценариях с высоким
        спросом ресурс дефицитен и pi^s[i] велика, в сценариях с низким
        спросом ресурс не нужен и pi^s[i] = 0. Среднее pi[i] оценивает
        ожидаемую теневую цену места при данном распределении спроса —
        сколько в среднем стоит дополнительное место. По закону больших
        чисел с ростом N среднее приближается к E[pi[i]] и перестаёт
        зависеть от случайного seed.

    Воспроизводимость:
        Сценарии строятся собственным генератором numpy.random.default_rng(seed),
        а не глобальным генератором numpy. Одинаковые входы и seed дают
        одинаковый результат. По умолчанию:
        num_scenarios = config.DEFAULT_RLP_SCENARIOS, seed = config.DEFAULT_RLP_SEED.

    Входы:
        C: ёмкости ресурсов, вектор длины m.
        r: цены продуктов, вектор длины n (больше 0).
        A: матрица инцидентности размера m на n (0 и 1).
        nu: средний спрос по продуктам, вектор длины n.
        sigma: стандартные отклонения спроса, вектор длины n (неотрицательные).
        num_scenarios: число сценариев N; None — значение из config.
        seed: seed генератора сценариев; None — значение из config.
    Выходы:
        OptimizerResult: средний план x, средние оценки ресурсов duals,
        статус и сообщение.
    Исключения:
        ValidationError: несогласованные размерности, nan/inf, отрицательная
        sigma, неверное число сценариев или seed.
    """
    capacities, prices, incidence, demand = _check_lp_inputs(C, r, A, nu)
    num_resources = capacities.shape[0]
    num_products = prices.shape[0]
    deviations = _check_sigma(sigma, num_products)

    if num_scenarios is None:
        num_scenarios = config.DEFAULT_RLP_SCENARIOS
    if seed is None:
        seed = config.DEFAULT_RLP_SEED

    if isinstance(num_scenarios, bool) or not isinstance(num_scenarios, (int, np.integer)):
        raise ValidationError(
            f"Число сценариев RLP должно быть целым положительным числом, "
            f"получено {num_scenarios!r}."
        )
    num_scenarios = int(num_scenarios)
    if num_scenarios < 1:
        raise ValidationError(
            f"Число сценариев RLP должно быть не меньше 1, получено {num_scenarios}."
        )

    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValidationError(
            f"Seed генератора сценариев RLP должен быть целым числом, получено {seed!r}."
        )
    seed = int(seed)
    if seed < 0:
        raise ValidationError(
            f"Seed генератора сценариев RLP должен быть неотрицательным, получено {seed}."
        )

    # Пустой список продуктов: продавать нечего, пустое решение оптимально.
    # cvxpy не решает задачу с переменной длины 0, поэтому обрабатываем отдельно.
    if num_products == 0:
        return OptimizerResult(
            x=np.zeros(0, dtype=float),
            duals=np.zeros(num_resources, dtype=float),
            status=config.OPTIMIZER_STATUS_OPTIMAL,
            message="RLP: продуктов нет, продавать нечего, план x пустой.",
        )

    scenario_demands = generate_demand_scenarios(
        demand,
        deviations,
        num_scenarios,
        seed,
    )
    scenario_plans, scenario_duals, status, reason = _solve_rlp_scenario_lp(
        capacities,
        prices,
        incidence,
        scenario_demands,
    )

    if status != config.OPTIMIZER_STATUS_OPTIMAL:
        return _fallback_result(
            num_resources,
            num_products,
            status,
            f"RLP: {reason}. Запасной план: x = 0, двойственные оценки = 0.",
        )

    # План и двойственные оценки RLP — средние по сценариям величины.
    plan = np.mean(scenario_plans, axis=1)
    duals = np.mean(scenario_duals, axis=1)

    message = (
        f"RLP решена оптимально: сценариев {num_scenarios}, seed {seed}, "
        f"решатель {reason}."
    )
    return OptimizerResult(
        x=plan,
        duals=duals,
        status=config.OPTIMIZER_STATUS_OPTIMAL,
        message=message,
    )


# ---------------------------------------------------------------------------
# PNLP: вероятностная нелинейная задача на scipy
# ---------------------------------------------------------------------------


def expected_min_demand(
    x: np.ndarray,
    nu: np.ndarray,
    sigma: np.ndarray,
) -> np.ndarray:
    """Считает E[min(D[j], x[j])] для нормального спроса D[j] ~ N(nu[j], sigma[j]).

    Формула (z = (x - nu) / sigma):
        E[min(D, x)] = nu - (nu - x) * (1 - Phi(z)) - sigma * phi(z),
    где Phi — функция распределения, phi — плотность стандартного нормального
    распределения. При sigma = 0 спрос детерминирован и E[min(D, x)] = min(nu, x).

    Усечение спроса и согласование с RLP:
        В RLP сценарии спроса усекаются снизу нулём: D^+ = max(D, 0).
        Здесь D — обычная нормальная величина без усечения. Для любого x >= 0
            min(D^+, x) = min(D, x) + max(-D, 0),
        то есть разница между ожиданиями «с усечением» и «без усечения» равна
        константе E[max(-D, 0)], которая от x не зависит. Она сдвигает целевую
        функцию на константу и не меняет ни оптимальный план, ни двойственные
        оценки. Поэтому в оптимизации можно использовать
        неусечённую формулу, а при сверке значений с RLP эту константу
        нужно добавлять.

    Входы:
        x: план по продуктам, вектор длины n (x >= 0).
        nu: средний спрос по продуктам, вектор длины n.
        sigma: стандартные отклонения спроса, вектор длины n (sigma >= 0).
    Выходы:
        Вектор длины n: E[min(D[j], x[j])] для каждого продукта.
    """
    expected = np.zeros(len(x), dtype=float)
    for j in range(len(x)):
        if sigma[j] > 0:
            z = (x[j] - nu[j]) / sigma[j]
            survival_probability = 1.0 - norm.cdf(z)  # P(D > x) = 1 - Phi(z)
            expected[j] = (
                nu[j]
                - (nu[j] - x[j]) * survival_probability
                - sigma[j] * norm.pdf(z)
            )
        else:
            # sigma = 0: спрос детерминирован, min(nu, x).
            expected[j] = min(nu[j], x[j])
    return expected


def expected_min_demand_derivative(
    x: np.ndarray,
    nu: np.ndarray,
    sigma: np.ndarray,
) -> np.ndarray:
    """Производная E[min(D[j], x[j])] по x[j]: P(D[j] > x[j]) = 1 - Phi(z).

    z = (x - nu) / sigma. Производная равна вероятности того, что спрос
    превысит план x: с такой вероятностью ещё одно проданное место увеличит
    ожидаемую выручку на единицу.

    При sigma = 0 функция min(nu, x) негладкая в точке x = nu, поэтому берём
    субградиент: 1 при x < nu и 0 при x >= nu.

    Входы:
        x: план по продуктам, вектор длины n.
        nu: средний спрос по продуктам, вектор длины n.
        sigma: стандартные отклонения спроса, вектор длины n (sigma >= 0).
    Выходы:
        Вектор длины n: производные d/dx[j] E[min(D[j], x[j])].
    """
    derivative = np.zeros(len(x), dtype=float)
    for j in range(len(x)):
        if sigma[j] > 0:
            z = (x[j] - nu[j]) / sigma[j]
            derivative[j] = 1.0 - norm.cdf(z)
        else:
            derivative[j] = 1.0 if x[j] < nu[j] else 0.0
    return derivative


def _pnlp_upper_bounds(nu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Верхние границы плана PNLP: x[j] <= nu[j] + 5 * sigma[j].

    Без верхней границы задача не ограничена: E[min(D, x)] растёт с x и лишь
    стремится к nu, поэтому продавать «бесконечно много» формально выгодно.
    Граница nu + PNLP_UPPER_BOUND_SIGMAS * sigma отсекает заведомо ненужный
    хвост распределения (при 5 сигмах вероятность спроса выше границы ~3e-7).

    Входы:
        nu: средний спрос, вектор длины n.
        sigma: стандартные отклонения, вектор длины n.
    Выходы:
        Вектор верхних границ длины n.
    """
    return nu + config.PNLP_UPPER_BOUND_SIGMAS * sigma


def _pnlp_negative_revenue(
    x: np.ndarray,
    prices: np.ndarray,
    nu: np.ndarray,
    sigma: np.ndarray,
) -> float:
    """Целевая функция PNLP со знаком минус: -sum_j r[j] * E[min(D[j], x[j])].

    scipy.optimize.minimize ищет минимум, поэтому максимизируемую выручку
    передаём с минусом.

    Входы:
        x: план по продуктам, вектор длины n.
        prices: цены r, вектор длины n.
        nu: средний спрос, вектор длины n.
        sigma: стандартные отклонения, вектор длины n.
    Выходы:
        Значение -выручка (число).
    """
    return -float(np.dot(prices, expected_min_demand(x, nu, sigma)))


def _pnlp_negative_revenue_gradient(
    x: np.ndarray,
    prices: np.ndarray,
    nu: np.ndarray,
    sigma: np.ndarray,
) -> np.ndarray:
    """Градиент функции _pnlp_negative_revenue по x.

    d/dx[j] (-r[j] * E[min(D[j], x[j])]) = -r[j] * P(D[j] > x[j]).

    Входы:
        x: план по продуктам, вектор длины n.
        prices: цены r, вектор длины n.
        nu: средний спрос, вектор длины n.
        sigma: стандартные отклонения, вектор длины n.
    Выходы:
        Вектор градиента длины n.
    """
    return -prices * expected_min_demand_derivative(x, nu, sigma)


def _run_pnlp_slsqp(
    capacities: np.ndarray,
    prices: np.ndarray,
    incidence: np.ndarray,
    demand: np.ndarray,
    deviations: np.ndarray,
    initial_plan: np.ndarray,
) -> OptimizeResult:
    """Один запуск SLSQP для PNLP с явным градиентом целевой функции.

    Задача:
        max  sum_j r[j] * E[min(D[j], x[j])]
        при  A x <= C,  0 <= x[j] <= nu[j] + 5 * sigma[j].
    В minimize передаётся минус выручка, линейное ограничение A x <= C
    (LinearConstraint с верхней границей C), границы переменных Bounds и
    аналитический градиент (jac) — без него SLSQP считал бы производные
    конечными разностями и терял бы точность.

    Вогнутость и глобальность оптимума:
        Каждое слагаемое E[min(D[j], x[j])] вогнуто по x[j], потому что его
        производная P(D[j] > x[j]) = 1 - Phi((x - nu)/sigma) не возрастает
        с ростом x. Сумма вогнутых функций с положительными весами r[j] тоже
        вогнута, а ограничения линейны (выпуклое допустимое множество).
        Для вогнутой максимизации любая точка локального максимума является
        глобальным максимумом, поэтому SLSQP, сходясь к стационарной точке,
        находит глобальный оптимум, а не локальную «ловушку».

    Входы:
        capacities: C, вектор длины m.
        prices: r, вектор длины n.
        incidence: A, матрица m на n.
        demand: nu, вектор длины n.
        deviations: sigma, вектор длины n.
        initial_plan: стартовая точка x0 (план DLP, допустимый для PNLP).
    Выходы:
        scipy OptimizeResult: поля success, message, x, fun, multipliers, nit.
    """
    upper_bounds = _pnlp_upper_bounds(demand, deviations)
    bounds = Bounds(np.zeros(len(demand), dtype=float), upper_bounds)

    # Ограничения по ресурсам: A x <= C, левая граница не задана (-inf).
    resource_constraint = LinearConstraint(incidence, -np.inf, capacities)
    options = {
        "maxiter": config.PNLP_MAX_ITERATIONS,
        "ftol": config.PNLP_FTOL,
    }
    return minimize(
        fun=_pnlp_negative_revenue,
        x0=np.asarray(initial_plan, dtype=float),
        args=(prices, demand, deviations),
        jac=_pnlp_negative_revenue_gradient,
        method=config.PNLP_METHOD,
        bounds=bounds,
        constraints=[resource_constraint],
        options=options,
    )


def _run_pnlp_with_retries(
    capacities: np.ndarray,
    prices: np.ndarray,
    incidence: np.ndarray,
    demand: np.ndarray,
    deviations: np.ndarray,
    initial_plan: np.ndarray,
) -> OptimizeResult:
    """Запускает SLSQP для PNLP, пробуя запасные стартовые точки при неудаче.

    SLSQP численно хрупок: на корректной вогнутой задаче он иногда
    останавливается с «Positive directional derivative for linesearch», причём
    отказ может зависеть от последних знаков входных чисел. Поэтому при
    неудаче первой попытки решатель запускается ещё раз из других допустимых
    стартовых точек:
        1) план DLP (initial_plan) — основная попытка;
        2) нулевой план — всегда допустим (0 >= 0, A*0 <= C);
        3) config.PNLP_RETRY_START_SCALE * initial_plan — тот же план DLP,
           уменьшенный к нулю, то есть подальше от границы допустимого
           множества.
    Задача PNLP — максимизация вогнутой функции на выпуклом множестве,
    поэтому любая сошедшаяся точка SLSQP даёт глобальный оптимум: повторы не
    меняют постановку и не искажают результат, а только помогают численному
    методу дойти до решения. Если не сошлась ни одна попытка, возвращается
    результат последней (со success = False).

    Входы:
        capacities, prices, incidence, demand, deviations: данные задачи
            (те же, что у _run_pnlp_slsqp).
        initial_plan: стартовая точка первой попытки (план DLP).
    Выходы:
        scipy OptimizeResult первой успешной попытки или последней, если
        успешных не было.
    """
    zero_plan = np.zeros(len(demand), dtype=float)
    scaled_plan = config.PNLP_RETRY_START_SCALE * np.asarray(
        initial_plan, dtype=float
    )
    start_plans = [np.asarray(initial_plan, dtype=float), zero_plan, scaled_plan]
    result = _run_pnlp_slsqp(
        capacities, prices, incidence, demand, deviations, start_plans[0]
    )
    for start_plan in start_plans[1:]:
        if result.success:
            break
        result = _run_pnlp_slsqp(
            capacities, prices, incidence, demand, deviations, start_plan
        )
    return result


def _pnlp_initial_plan(
    capacities: np.ndarray,
    prices: np.ndarray,
    incidence: np.ndarray,
    demand: np.ndarray,
    deviations: np.ndarray,
) -> np.ndarray:
    """Стартовая точка PNLP: план DLP, обрезанный по верхним границам PNLP.

    DLP-план допустим для PNLP: 0 <= x <= nu <= nu + 5*sigma и A x <= C.
    При sigma = 0 он совпадает с оптимумом PNLP, поэтому SLSQP стартует
    сразу в оптимальной точке.

    Входы:
        capacities, prices, incidence, demand: данные задачи (проверены).
        deviations: sigma, вектор длины n (проверен).
    Выходы:
        Вектор стартового плана длины n.
    """
    upper_bounds = _pnlp_upper_bounds(demand, deviations)
    dlp_result = solve_dlp(capacities, prices, incidence, demand)
    if dlp_result.status == config.OPTIMIZER_STATUS_OPTIMAL:
        return np.clip(dlp_result.x, 0.0, upper_bounds)
    # Если DLP почему-то не решилась, начать можно и с нулевого плана:
    # он допустим, а SLSQP сам уйдёт из него по градиенту.
    return np.zeros(len(demand), dtype=float)


def estimate_pnlp_duals_by_finite_difference(
    C: np.ndarray,
    r: np.ndarray,
    A: np.ndarray,
    nu: np.ndarray,
    sigma: np.ndarray,
    initial_plan: np.ndarray | None = None,
    base_optimum: float | None = None,
) -> np.ndarray:
    """Запасная оценка duals PNLP конечной разностью по ёмкости.

    Идея: двойственная оценка pi[i] — это производная оптимальной выручки
    по ёмкости C[i], dV/dC[i]. Приближаем её конечной разностью:
        pi[i] ~ V(C + step * e_i) - V(C),
    где step = config.PNLP_FINITE_DIFFERENCE_STEP (по умолчанию 1 место),
    e_i — единичный вектор ресурса i, V — оптимальное значение выручки PNLP.
    Для каждого ресурса решается возмущённая задача PNLP с той же стартовой
    точкой. Отрицательные разности (численный шум) обнуляются.

    Это запасной способ на случай, если res.multipliers недоступен или
    пришёл не той формы. Он менее точен, чем множители SLSQP: разность
    «на шаг вперёд» немного отличается от производной при заметной
    кривизне V(C). В тестах оба способа сверяются между собой.

    Входы:
        C, r, A, nu, sigma: данные задачи PNLP (проверяются).
        initial_plan: стартовая точка; None — взять план DLP.
        base_optimum: оптимальная выручка V(C); None — посчитать решением.
    Выходы:
        Вектор оценок pi длины m, неотрицательный.
    """
    capacities, prices, incidence, demand = _check_lp_inputs(C, r, A, nu)
    deviations = _check_sigma(sigma, prices.shape[0])
    num_resources = capacities.shape[0]
    num_products = prices.shape[0]

    if num_products == 0 or np.any(capacities < 0):
        return np.zeros(num_resources, dtype=float)

    if initial_plan is None:
        initial_plan = _pnlp_initial_plan(
            capacities, prices, incidence, demand, deviations
        )
    if base_optimum is None:
        base_result = _run_pnlp_slsqp(
            capacities, prices, incidence, demand, deviations, initial_plan
        )
        if not base_result.success:
            return np.zeros(num_resources, dtype=float)
        base_optimum = -float(base_result.fun)

    duals = np.zeros(num_resources, dtype=float)
    for resource_index in range(num_resources):
        increased_capacities = capacities.copy()
        increased_capacities[resource_index] += config.PNLP_FINITE_DIFFERENCE_STEP
        perturbed_result = _run_pnlp_slsqp(
            increased_capacities,
            prices,
            incidence,
            demand,
            deviations,
            initial_plan,
        )
        if not perturbed_result.success:
            # Возмущённая задача не решилась — оставляем оценку 0 для ресурса.
            continue
        perturbed_optimum = -float(perturbed_result.fun)
        duals[resource_index] = max(perturbed_optimum - base_optimum, 0.0)
    return duals


def solve_pnlp(
    C: np.ndarray,
    r: np.ndarray,
    A: np.ndarray,
    nu: np.ndarray,
    sigma: np.ndarray,
) -> OptimizerResult:
    """Решает вероятностную нелинейную задачу PNLP (Probabilistic NLP).

    Постановка:
        max  sum_j r[j] * E[min(D[j], x[j])]
        при  A x <= C,
             x[j] >= 0,
             x[j] <= nu[j] + 5 * sigma[j],
        где D[j] ~ Normal(nu[j], sigma[j]) — спрос продукта j.

    Чем PNLP отличается от DLP и RLP:
        DLP заменяет случайный спрос средним nu и решает линейную задачу.
        RLP разыгрывает N сценариев спроса и решает LP в каждом сценарии.
        PNLP учитывает распределение спроса аналитически: ожидаемая выручка
        E[min(D[j], x[j])] считается точно через Phi и phi (см.
        expected_min_demand), а по x решается нелинейная вогнутая задача.
        Как и в RLP, спрос входит без усечения снизу нулём: для x >= 0
        разница с усечённым распределением — константа E[max(-D, 0)],
        которая не влияет на оптимальный план и duals (см. объяснение
        в expected_min_demand).

    Метод решения:
        scipy.optimize.minimize с методом SLSQP (config.PNLP_METHOD).
        Градиент целевой функции передан явно через jac: d/dx[j] E[min(D, x)]
        равно P(D > x) = 1 - Phi((x - nu)/sigma), а производная всей цели
        равна r[j] * P(D[j] > x[j]). Целевая функция вогнута (производная
        не возрастает по x), ограничения линейны, поэтому найденная
        стационарная точка — глобальный максимум (подробнее в
        _run_pnlp_slsqp). Стартовая точка — план DLP, он допустим для PNLP.
        При sigma = 0 используется детерминированный случай: E[min(D, x)] =
        min(nu, x), а в градиенте — субградиент 1 при x < nu и 0 при x >= nu.

    Откуда берутся duals (pi):
        Ограничения A x <= C переданы в SLSQP как LinearConstraint. После
        решения множители этих ограничений лежат в res.multipliers. SLSQP
        минимизирует -выручку, и знак множителей для записи A x <= C таков,
        что в оптимуме -grad(выручка) + A^T * multipliers = 0 на активных
        ограничениях, то есть multipliers = pi >= 0 — те же «деньги за одно
        место», что в DLP и RLP. Смысл: pi[i] = dV/dC[i], на столько вырастет
        оптимальная ожидаемая выручка при +1 месте ёмкости ресурса i.
        Отрицательные значения (численный шум) обнуляются. Если множители
        недоступны или пришли не той формы, используется запасная оценка
        конечной разностью по ёмкости (estimate_pnlp_duals_by_finite_difference).

    Поведение при неудаче:
        SLSQP численно хрупок, поэтому при неудаче первой попытки он
        перезапускается из других допустимых стартовых точек (см.
        _run_pnlp_with_retries); это не меняет постановку задачи. Если не
        сошлась ни одна попытка, как в DLP и RLP, исключение не выбрасывается:
        возвращается OptimizerResult со статусом failed (или infeasible при
        отрицательной ёмкости), нулевыми x и duals и понятным сообщением.
        Ошибки в размерностях и sigma ловит _check_lp_inputs / _check_sigma
        и выбрасывает ValidationError.

    Входы:
        C: ёмкости ресурсов, вектор длины m.
        r: цены продуктов, вектор длины n (больше 0).
        A: матрица инцидентности размера m на n (0 и 1).
        nu: средний спрос по продуктам, вектор длины n.
        sigma: стандартные отклонения спроса, вектор длины n (неотрицательные).
    Выходы:
        OptimizerResult: план x, двойственные оценки ресурсов duals,
        статус и сообщение.
    Исключения:
        ValidationError: несогласованные размерности, nan/inf, отрицательная sigma.
    """
    capacities, prices, incidence, demand = _check_lp_inputs(C, r, A, nu)
    num_resources = capacities.shape[0]
    num_products = prices.shape[0]
    deviations = _check_sigma(sigma, num_products)

    # Пустой список продуктов: продавать нечего, пустое решение оптимально.
    if num_products == 0:
        return OptimizerResult(
            x=np.zeros(0, dtype=float),
            duals=np.zeros(num_resources, dtype=float),
            status=config.OPTIMIZER_STATUS_OPTIMAL,
            message="PNLP: продуктов нет, продавать нечего, план x пустой.",
        )

    # Отрицательная ёмкость делает задачу недопустимой: при x >= 0 левая часть
    # A x <= C неотрицательна и не может быть <= отрицательного C[i].
    if np.any(capacities < 0):
        return _fallback_result(
            num_resources,
            num_products,
            config.OPTIMIZER_STATUS_INFEASIBLE,
            "PNLP: задача не имеет допустимого решения (отрицательная ёмкость). "
            "Запасной план: x = 0, двойственные оценки = 0.",
        )

    upper_bounds = _pnlp_upper_bounds(demand, deviations)
    initial_plan = _pnlp_initial_plan(
        capacities, prices, incidence, demand, deviations
    )

    try:
        optimization_result = _run_pnlp_with_retries(
            capacities,
            prices,
            incidence,
            demand,
            deviations,
            initial_plan,
        )
    except Exception as error:  # noqa: BLE001
        # Любая внутренняя ошибка решателя (например, некорректная задача)
        # не должна ронять конвейер: возвращаем запасной результат.
        return _fallback_result(
            num_resources,
            num_products,
            config.OPTIMIZER_STATUS_FAILED,
            f"PNLP: решатель {config.PNLP_METHOD} завершился ошибкой ({error}). "
            "Запасной план: x = 0, двойственные оценки = 0.",
        )

    if not optimization_result.success:
        return _fallback_result(
            num_resources,
            num_products,
            config.OPTIMIZER_STATUS_FAILED,
            f"PNLP: решатель {config.PNLP_METHOD} не нашёл решения "
            f"({optimization_result.message}). "
            "Запасной план: x = 0, двойственные оценки = 0.",
        )

    # Численный шум на границах: план лежит в [0, nu + 5*sigma].
    plan = np.clip(
        np.asarray(optimization_result.x, dtype=float),
        0.0,
        upper_bounds,
    )

    raw_multipliers = getattr(optimization_result, "multipliers", None)
    multipliers_are_usable = False
    if raw_multipliers is not None:
        multipliers_array = np.asarray(raw_multipliers, dtype=float)
        if multipliers_array.shape == (num_resources,) and np.all(
            np.isfinite(multipliers_array)
        ):
            multipliers_are_usable = True

    # SLSQP в некоторых успешных ветках (например, при sigma = 0) не кладёт
    # поле nit в результат, поэтому читаем его безопасно.
    num_iterations = getattr(optimization_result, "nit", 0)

    if multipliers_are_usable:
        # Проверка знака: SLSQP минимизирует -выручку при ограничении A x <= C
        # и возвращает множители такими, что в оптимуме
        # -grad(выручка) + A^T * multipliers = 0 на активных ограничениях.
        # Значит multipliers = pi >= 0 — «деньги за одно место», как в DLP/RLP.
        # Отрицательные значения (численный шум) обнуляем.
        duals = np.maximum(multipliers_array, 0.0)
        message = (
            f"PNLP решена оптимально: метод {config.PNLP_METHOD}, итераций "
            f"{num_iterations}, градиент передан явно (jac)."
        )
    else:
        # Запасной вариант: множителей нет или они не той формы — оцениваем
        # duals конечной разностью по ёмкости (прирост выручки при C[i] + 1).
        base_optimum = -float(optimization_result.fun)
        duals = estimate_pnlp_duals_by_finite_difference(
            capacities,
            prices,
            incidence,
            demand,
            deviations,
            initial_plan=plan,
            base_optimum=base_optimum,
        )
        message = (
            f"PNLP решена оптимально: метод {config.PNLP_METHOD}, итераций "
            f"{num_iterations}; множители ограничений недоступны, "
            "двойственные оценки оценены конечной разностью по ёмкости."
        )

    return OptimizerResult(
        x=plan,
        duals=duals,
        status=config.OPTIMIZER_STATUS_OPTIMAL,
        message=message,
    )


def _solve_optimizer_uncached(
    optimizer_name: str,
    C: np.ndarray,
    r: np.ndarray,
    A: np.ndarray,
    nu: np.ndarray,
    sigma: np.ndarray | None = None,
    seed: int | None = None,
) -> OptimizerResult:
    """Решает задачу выбранным оптимизатором, минуя кэш.

    Входы и выходы — как у solve_optimizer; имя оптимизатора уже проверено.
    """
    if optimizer_name == config.OPTIMIZER_DLP:
        return solve_dlp(C, r, A, nu)

    if optimizer_name == config.OPTIMIZER_RLP:
        if sigma is None:
            raise ValidationError(
                "Для оптимизатора RLP нужен вектор sigma (стандартные "
                "отклонения спроса): по нему строятся сценарии спроса. "
                "Передайте sigma в solve_optimizer."
            )
        # seed относится только к RLP: у DLP и PNLP случайных сценариев нет.
        return solve_rlp(C, r, A, nu, sigma, seed=seed)

    if optimizer_name == config.OPTIMIZER_PNLP:
        if sigma is None:
            raise ValidationError(
                "Для оптимизатора PNLP нужен вектор sigma (стандартные "
                "отклонения спроса): по нему считается E[min(D, x)] и "
                "вероятность P(D > x). Передайте sigma в solve_optimizer."
            )
        return solve_pnlp(C, r, A, nu, sigma)

    # Сюда попасть можно только если в config.ALL_OPTIMIZERS появится имя,
    # для которого в диспетчере ещё нет ветки. Это защита от рассинхронизации.
    raise OptimizerNotAvailableError(
        f"Оптимизатор «{optimizer_name}» не обработан в диспетчере solve_optimizer."
    )


def solve_optimizer(
    optimizer_name: str,
    C: np.ndarray,
    r: np.ndarray,
    A: np.ndarray,
    nu: np.ndarray,
    sigma: np.ndarray | None = None,
    seed: int | None = None,
) -> OptimizerResult:
    """Диспетчер оптимизаторов: выбирает оптимизатор по имени из config.

    Результат запоминается в кэше (см. блок «Кэш результатов оптимизаторов»
    выше): повторный вызов с теми же числами возвращает ту же самую задачу
    без повторного решения. Числа результата при этом совпадают бит в бит,
    потому что сохранённый результат просто копируется.

    Входы:
        optimizer_name: имя оптимизатора из config.ALL_OPTIMIZERS
            (DLP, RLP, PNLP).
        C, r, A, nu: данные задачи (см. solve_dlp).
        sigma: стандартные отклонения спроса. Нужны RLP (для генерации
            сценариев спроса) и PNLP; DLP sigma не использует.
        seed: необязательный seed генератора сценариев RLP. Используется
            ТОЛЬКО оптимизатором RLP (воспроизводимость случайных сценариев
            спроса); DLP и PNLP его игнорируют, их результат от seed не
            зависит. Если seed = None, RLP берёт значение по умолчанию
            config.DEFAULT_RLP_SEED.
    Выходы:
        OptimizerResult от выбранного оптимизатора (копия из кэша или
        свежий результат, который сразу же попадает в кэш).
    Исключения:
        OptimizerNotAvailableError: неизвестное имя оптимизатора.
        ValidationError: для RLP или PNLP не передан вектор sigma.
    """
    if optimizer_name not in config.ALL_OPTIMIZERS:
        raise OptimizerNotAvailableError(
            f"Неизвестный оптимизатор «{optimizer_name}». "
            f"Допустимые имена: {', '.join(config.ALL_OPTIMIZERS)}."
        )

    key = _cache_key(optimizer_name, C, r, A, nu, sigma, seed)
    if key is None:
        # Входы не годятся для кэша (или не хватает sigma): решаем как есть.
        return _solve_optimizer_uncached(
            optimizer_name, C, r, A, nu, sigma=sigma, seed=seed
        )

    cached = _OPTIMIZER_CACHE.get(key)
    if cached is not None:
        return _copy_result(cached)

    result = _solve_optimizer_uncached(
        optimizer_name, C, r, A, nu, sigma=sigma, seed=seed
    )
    _remember_result(key, result)
    return result
