"""Лимиты бронирования и вложенные защиты (блок 2).

Модуль строит по результатам оптимизатора, иерархии вложенности (nesting.py)
и правил EMSR (emsr.py) лимиты бронирования b[i][j] для каждого ресурса i
и продукта j.

Семантика лимита (важно для модели продаж):
    Запрос на продукт j принимается тогда и только тогда, когда НА КАЖДОМ
    ресурсе i, который использует продукт j (A[i][j] = 1), число уже
    проданных мест (по всем продуктам, текущее окно бронирования) СТРОГО
    МЕНЬШЕ лимита b[i][j]. То есть b[i][j] — максимальное число мест ресурса
    i, которое можно занять продажами (включая сам продукт j) при действующем
    продукте j. Само ограничение применяется в модели продаж (cashdesk.py); здесь
    оно только рассчитывается и проверяется на вложенность.
"""

from dataclasses import dataclass

import numpy as np

import config
from emsr import compute_emsr_protection
from nesting import build_nesting_from_network
from optimizers import solve_optimizer
from structures import Network
from validation import ValidationError, validate_network


@dataclass
class BookingLimits:
    """Лимиты бронирования для всех ресурсов и продуктов на одном срезе DCP.

    Поля:
        b: матрица лимитов формы (m, n), где m — число ресурсов, n — число
            продуктов. b[i][j] — целое число мест ресурса i (0 <= b <= C_i)
            либо NaN, если продукт j не использует ресурс i (A[i][j] = 0):
            ограничения на неиспользуемом ресурсе нет. Семантика: запрос
            продукта j принимается, если на каждом используемом ресурсе i
            уже продано строго меньше b[i][j] мест (см. модуль выше).
        r_adj: матрица скорректированной выручки (m, n) из NestingResult;
            r_adj[i][j] — оценка продукта j на ресурсе i, NaN для
            неиспользуемых пар. Хранится для интерфейса и проверок.
        is_profitable: булева матрица (m, n) из NestingResult: True, если
            продукт j выгоден на ресурсе i. Для невыгодной пары b[i][j] = 0.
        order_by_resource: список длины m; элемент i — номера продуктов,
            использующих ресурс i, от самого высокого к самому низкому по
            иерархии этого ресурса (из NestingResult.order_by_resource).
        duals: двойственные оценки ресурсов, по которым построена иерархия
            (копия; деньги за одно место).
        optimizer_name: имя оптимизатора из config.ALL_OPTIMIZERS.
        emsr_name: имя правила EMSR из config.ALL_EMSR_RULES.
        optimizer_status: статус, который вернул оптимизатор (например,
            config.OPTIMIZER_STATUS_OPTIMAL или статус ошибки). Нужен, чтобы
            симуляция могла посчитать неоптимальные расчёты лимитов.
        optimizer_message: текстовое сообщение оптимизатора о статусе.
    """

    b: np.ndarray
    r_adj: np.ndarray
    is_profitable: np.ndarray
    order_by_resource: list[np.ndarray]
    duals: np.ndarray
    optimizer_name: str
    emsr_name: str
    optimizer_status: str = config.OPTIMIZER_STATUS_OPTIMAL
    optimizer_message: str = ""

    def limit(self, resource_index: int, product_index: int) -> float:
        """Лимит бронирования продукта product_index на ресурсе resource_index.

        Возвращает b[i][j] — целое число мест (как float, чтобы NaN для
        неиспользуемого ресурса возвращался без приведения типа) либо NaN,
        если A[i][j] = 0.

        Входы:
            resource_index: номер ресурса i в диапазоне 0..m-1.
            product_index: номер продукта j в диапазоне 0..n-1.
        Выходы:
            float — b[i][j] (целое значение или NaN).
        Исключения:
            ValidationError: индекс вне допустимого диапазона.
        """
        number_of_resources, number_of_products = self.b.shape
        if not 0 <= resource_index < number_of_resources:
            raise ValidationError(
                f"Номер ресурса {resource_index} вне диапазона 0..{number_of_resources - 1}."
            )
        if not 0 <= product_index < number_of_products:
            raise ValidationError(
                f"Номер продукта {product_index} вне диапазона 0..{number_of_products - 1}."
            )
        return float(self.b[resource_index, product_index])


def _check_booking_limits_inputs(
    network: Network,
    nu: np.ndarray,
    sigma: np.ndarray,
    remaining_capacity: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Проверяет входы расчёта лимитов и приводит их к нужным формам.

    Входы:
        network: модель сети (уже провалидирована validate_network).
        nu, sigma: средний спрос и стандартное отклонение на остаток периода
            от выбранного среза DCP; векторы длины n, неотрицательные,
            конечные.
        remaining_capacity: остаточная ёмкость ресурсов на момент среза DCP;
            вектор длины m из целых неотрицательных чисел (мест).
    Выходы:
        (nu_vector, sigma_vector, capacity_int) — массивы float и int.
    Исключения:
        ValidationError: неверная длина, отрицательные или нечисловые
        значения, нецелая или отрицательная остаточная ёмкость.
    """
    number_of_resources = network.num_resources
    number_of_products = network.num_products

    nu_vector = np.asarray(nu, dtype=float)
    sigma_vector = np.asarray(sigma, dtype=float)
    capacity_vector = np.asarray(remaining_capacity, dtype=float)

    if nu_vector.shape != (number_of_products,):
        raise ValidationError(
            f"Вектор nu (средний спрос на срезе DCP) должен иметь длину "
            f"n = {number_of_products}, получена форма {nu_vector.shape}."
        )
    if sigma_vector.shape != (number_of_products,):
        raise ValidationError(
            f"Вектор sigma (стандартное отклонение спроса на срезе DCP) "
            f"должен иметь длину n = {number_of_products}, "
            f"получена форма {sigma_vector.shape}."
        )
    if capacity_vector.shape != (number_of_resources,):
        raise ValidationError(
            f"Вектор остаточной ёмкости должен иметь длину "
            f"m = {number_of_resources}, получена форма {capacity_vector.shape}."
        )

    for j in range(number_of_products):
        if not np.isfinite(nu_vector[j]) or nu_vector[j] < 0.0:
            raise ValidationError(
                f"Средний спрос nu[{j}] должен быть неотрицательным "
                f"конечным числом, получено {nu[j]}."
            )
        if not np.isfinite(sigma_vector[j]) or sigma_vector[j] < 0.0:
            raise ValidationError(
                f"Стандартное отклонение sigma[{j}] должно быть "
                f"неотрицательным конечным числом, получено {sigma[j]}."
            )

    capacity_int = np.zeros(number_of_resources, dtype=int)
    for i in range(number_of_resources):
        value = capacity_vector[i]
        # Ёмкость — число мест, поэтому допускаем только целые неотрицательные
        # значения (4.0 допустимо, 4.5 — ошибка данных).
        if not np.isfinite(value) or value < 0.0 or float(value) != int(value):
            raise ValidationError(
                f"Остаточная ёмкость ресурса {i} должна быть целым "
                f"неотрицательным числом, получено {remaining_capacity[i]}."
            )
        capacity_int[i] = int(value)

    return nu_vector, sigma_vector, capacity_int


def _round_protection_level(protection: float) -> int:
    """Округляет защитный уровень EMSR до целого числа мест по config.

    Входы:
        protection: защитный уровень >= 0 (может быть float("inf")).
    Выходы:
        int — округлённое значение (для бесконечности возвращается очень
        большое целое, чтобы вычитание из ёмкости дало 0; nan невозможен).
    Исключения:
        ValidationError: в config.PROTECTION_ROUNDING неизвестный режим.
    """
    if protection == np.inf:
        # Бесконечная защита (нижний продукт с нулевой ценностью) означает
        # «не продавать его на этом ресурсе»; любое конечное число мест
        # меньше бесконечности, поэтому берём заведомо большое целое.
        return int(config.INFINITE_PROTECTION_REPLACEMENT)

    rounding = config.PROTECTION_ROUNDING
    if rounding == config.PROTECTION_ROUNDING_ROUND:
        # round(x) без второго аргумента возвращает int.
        return round(protection)
    if rounding == config.PROTECTION_ROUNDING_FLOOR:
        return int(np.floor(protection))
    if rounding == config.PROTECTION_ROUNDING_CEIL:
        return int(np.ceil(protection))
    raise ValidationError(
        f"Неизвестный режим округления защиты «{rounding}». "
        f"Допустимые значения: {', '.join(config.ALLOWED_PROTECTION_ROUNDING)}."
    )


def _limits_for_one_resource(
    resource_index: int,
    capacity: int,
    emsr_name: str,
    order: np.ndarray,
    is_profitable_row: np.ndarray,
    nu: np.ndarray,
    sigma: np.ndarray,
    r_adj_row: np.ndarray,
    network: Network,
) -> np.ndarray:
    """Считает лимиты b[i][j] для одного ресурса i по всем продуктам.

    Идём по продуктам в порядке иерархии ЭТОГО ресурса (order: от высокого
    к низкому). Для продукта, использующего ресурс i:
        - невыгодный на этом ресурсе продукт (is_profitable_row[j] = False)
          закрывается: лимит 0;
        - самый высокий выгодный продукт получает всю остаточную ёмкость C_i;
        - каждый следующий выгодный продукт получает
              b[i][j] = max(0, C_i - round(защита EMSR)),
          где защита считается по всем вышестоящим выгодным продуктам
          этого ресурса, а округление берётся из config.PROTECTION_ROUNDING;
        - затем лимит вкладывается: b[i][j] = min(b[i][j], предыдущий лимит
          на этом ресурсе). Принудительное min нужно потому, что из-за
          округления защиты или разной доли использования ресурса расчётный
          лимит нижестоящего продукта может оказаться больше лимита
          вышестоящего; тогда продажа нижестоящего продукта могла бы занять
          места, защищённые для вышестоящего, и вложенность лимитов
          нарушилась бы.

    Входы:
        resource_index: номер ресурса i.
        capacity: остаточная ёмкость C_i (целое >= 0).
        emsr_name: правило EMSR (config.EMSR_A или config.EMSR_B).
        order: порядок продуктов ЭТОГО ресурса от высокого к низкому
            (NestingResult.order_by_resource[i]).
        is_profitable_row: строка is_profitable[i] матрицы выгодности из
            NestingResult (вектор длины n, False для неиспользуемых пар).
        nu, sigma: векторы длины n для выбранного среза DCP (полный спрос
            продукта, одинаковый на всех его ресурсах).
        r_adj_row: строка r_adj[i] скорректированной выручки на этом
            ресурсе (вектор длины n, конечные значения для продуктов из
            order, NaN для неиспользуемых продуктов).
        network: модель сети (нужна матрица использования A).
    Выходы:
        np.ndarray формы (n,): для используемых продуктов — целые лимиты
        как float, для неиспользуемых — NaN.
    """
    number_of_products = network.num_products
    limits = np.full(number_of_products, np.nan, dtype=float)
    # Вышестоящие выгодные продукты, уже обработанные на этом ресурсе.
    higher_products: list[int] = []
    # Лимит предыдущего (более высокого) продукта, использовавшего ресурс.
    previous_limit: int | None = None

    for product in order:
        product_index = int(product)
        if int(network.A[resource_index, product_index]) == 0:
            # Продукт не использует этот ресурс: лимита на нём нет (NaN).
            continue

        if not bool(is_profitable_row[product_index]):
            # Невыгодный НА ЭТОМ ресурсе продукт закрыт на этом ресурсе.
            # В иерархии ресурса он стоит ниже выгодных, поэтому в
            # higher_products не попадает.
            limits[product_index] = 0.0
            continue

        if not higher_products:
            # Самый высокий выгодный продукт на ресурсе: защищать нечего,
            # он может занять всю остаточную ёмкость ресурса.
            limit = capacity
        else:
            protection = compute_emsr_protection(
                emsr_name,
                higher_products,
                product_index,
                nu,
                sigma,
                r_adj_row,
            )
            rounded_protection = _round_protection_level(protection)
            limit = max(0, capacity - rounded_protection)

        if previous_limit is not None and limit > previous_limit:
            # Вложенность лимитов: нижестоящий продукт не может получить
            # больше мест, чем вышестоящий на том же ресурсе.
            limit = previous_limit

        limits[product_index] = float(limit)
        previous_limit = limit
        higher_products.append(product_index)

    return limits


def build_booking_limits(
    network: Network,
    nu: np.ndarray,
    sigma: np.ndarray,
    remaining_capacity: np.ndarray,
    optimizer_name: str,
    emsr_name: str,
    seed: int | None = None,
) -> BookingLimits:
    """Полный конвейер: оптимизатор -> duals -> иерархия -> EMSR -> b.

    Входы:
        network: модель сети (ресурсы, продукты, цены, матрица использования).
        nu: средний спрос продуктов на остаток периода от выбранного среза DCP
            (вектор длины n). Важно: это полный спрос продукта на остаток
            периода; для продукта, использующего несколько ресурсов, он
            одинаково учитывается на каждом из них (принятое допущение).
        sigma: стандартные отклонения этого спроса (вектор длины n).
        remaining_capacity: остаточная ёмкость ресурсов на момент среза DCP
            (вектор длины m из целых неотрицательных чисел).
        optimizer_name: имя оптимизатора из config.ALL_OPTIMIZERS (DLP, RLP
            или PNLP); по его duals строится скорректированная выручка r_adj.
        emsr_name: правило EMSR из config.ALL_EMSR_RULES (EMSRa или EMSRb).
        seed: необязательный seed для RLP (передаётся только в RLP; DLP и
            PNLP его игнорируют).
    Выходы:
        BookingLimits с матрицей лимитов b (m, n), матрицами r_adj и
        is_profitable (m, n), порядками продуктов по каждому ресурсу, duals,
        именами использованных оптимизатора и правила EMSR, а также статусом
        и сообщением оптимизатора.
    Исключения:
        ValidationError: ошибки данных во входе, неизвестное правило EMSR.
        OptimizerNotAvailableError: неизвестное имя оптимизатора.

    Если оптимизатор вернул статус, отличный от optimal, исключение НЕ
    выбрасывается: лимиты строятся по его запасным duals (обычно нулевым),
    а статус сохраняется в BookingLimits.optimizer_status. Это позволяет
    симуляции посчитать неоптимальные расчёты по оптимизаторам.
    """
    validate_network(network)
    if emsr_name not in config.ALL_EMSR_RULES:
        raise ValidationError(
            f"Неизвестное правило EMSR «{emsr_name}». "
            f"Допустимые имена: {', '.join(config.ALL_EMSR_RULES)}."
        )

    nu_vector, sigma_vector, capacity_int = _check_booking_limits_inputs(
        network, nu, sigma, remaining_capacity
    )

    optimizer_result = solve_optimizer(
        optimizer_name,
        network.C,
        network.r,
        network.A,
        nu_vector,
        sigma=sigma_vector,
        seed=seed,
    )
    # Неоптимальный статус не прерывает расчёт: оптимизаторы возвращают
    # запасной план и duals, лимиты по ним остаются корректными по форме,
    # а симуляция отдельно считает такие расчёты по имени оптимизатора.

    nesting = build_nesting_from_network(network, optimizer_result.duals)

    number_of_resources = network.num_resources
    number_of_products = network.num_products
    limits_matrix = np.full((number_of_resources, number_of_products), np.nan, dtype=float)
    for resource_index in range(number_of_resources):
        limits_matrix[resource_index] = _limits_for_one_resource(
            resource_index,
            int(capacity_int[resource_index]),
            emsr_name,
            nesting.order_by_resource[resource_index],
            nesting.is_profitable[resource_index],
            nu_vector,
            sigma_vector,
            nesting.r_adj[resource_index],
            network,
        )

    return BookingLimits(
        b=limits_matrix,
        r_adj=nesting.r_adj.copy(),
        is_profitable=nesting.is_profitable.copy(),
        order_by_resource=[
            order.copy() for order in nesting.order_by_resource
        ],
        duals=nesting.duals.copy(),
        optimizer_name=optimizer_name,
        emsr_name=emsr_name,
        optimizer_status=str(optimizer_result.status),
        optimizer_message=str(optimizer_result.message),
    )
