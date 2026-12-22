"""Скорректированная выручка на рейс и иерархия вложенности (блок 1).

Экономический смысл
-------------------
Оптимизатор (DLP, RLP или PNLP) возвращает двойственные оценки ресурсов pi[i]
(bid price) — «теневую цену» одного места ресурса i: на столько вырастет
оптимальная выручка сети, если добавить ресурсу i одно место.

Продукт j занимает места на своих ресурсах (A[i][j] = 1). Скорректированная
выручка считается ОТДЕЛЬНО ДЛЯ КАЖДОГО РЕСУРСА i, который использует продукт:

    r_adj[i][j] = r[j] - sum_{k != i} A[k][j] * pi[k].

Смысл: на ресурсе i продукт j сравнивается с другими продуктами того же
ресурса. Место самого ресурса i ещё не оплачено — мы решаем, продавать ли его
продукту j, — а места остальных ресурсов k != i уже имеют теневую цену pi[k].
Для продукта, использующего только ресурс i, сумма пустая, поэтому
r_adj[i][j] = r[j]: в одноресурсной сети правило совпадает с классическим
EMSR по реальным тарифам. Многоресурсный продукт на каждом своём ресурсе
получает свою оценку и может быть выгоден на одном рейсе и невыгоден на
другом.

Иерархия вложенности строится отдельно на каждом ресурсе i: продукты,
использующие i, сортируются по убыванию r_adj[i][j]. Невыгодность тоже
определяется по паре (i, j): продукт закрывается на ресурсе i, если
r_adj[i][j] < -config.NUMERIC_TOLERANCE. Продукт с r_adj[i][j] = 0 —
маржинальный на этом ресурсе — выгоден, закрывать его нельзя.

Тип результата NestingResult содержит:
    r_adj — матрицу (m, n) скорректированной выручки; NaN там, где A[i][j] = 0;
    order_by_resource — список длины m: для каждого ресурса i массив номеров
        продуктов, использующих i, в порядке иерархии (элемент [0] — самый
        высокий продукт на этом ресурсе);
    is_profitable — булеву матрицу (m, n) выгодности пары (i, j);
    duals — использованные двойственные оценки ресурсов.
"""

from dataclasses import dataclass
from functools import cmp_to_key

import numpy as np

import config
from structures import Network
from validation import ValidationError


@dataclass
class NestingResult:
    """Результат построения иерархии вложенности по ресурсам.

    Атрибуты:
        r_adj: матрица скорректированной выручки формы (m, n):
            r_adj[i][j] = r[j] - sum_{k != i} A[k][j] * pi[k] для пары
            (ресурс i, продукт j). Если продукт j не использует ресурс i
            (A[i][j] = 0), в ячейке стоит NaN: пары (i, j) не существует.
        order_by_resource: список длины m. Элемент i — массив номеров
            продуктов, использующих ресурс i, в порядке иерархии (по
            убыванию r_adj[i][j]). Элемент [0] — самый высокий продукт на
            ресурсе i.
        is_profitable: булева матрица формы (m, n). True, если продукт j
            выгоден на ресурсе i: r_adj[i][j] >= -config.NUMERIC_TOLERANCE.
            Продукт с r_adj[i][j] = 0 (маржинальный на этом ресурсе)
            выгоден. Невыгодны только пары со строго отрицательным
            r_adj[i][j] < -config.NUMERIC_TOLERANCE; на таком ресурсе лимит
            бронирования продукта будет равен 0. Для
            неиспользуемых пар (A[i][j] = 0) флаг равен False.
        duals: двойственные оценки ресурсов pi, использованные в расчёте,
            вектор длины m (неотрицательные, «деньги за одно место»).
    """

    r_adj: np.ndarray
    order_by_resource: list[np.ndarray]
    is_profitable: np.ndarray
    duals: np.ndarray

    def rank_of_product(self, resource_index: int, product_index: int) -> int:
        """Позиция (ранг) продукта в иерархии ресурса resource_index.

        Ранг 0 — самый высокий продукт на этом ресурсе (первый в
        order_by_resource[i]), последний ранг — самый низкий. По рангу
        удобно сравнивать продукты одного ресурса: меньше ранг —
        выше продукт в иерархии.

        Входы:
            resource_index: номер ресурса i, 0 <= i < m.
            product_index: номер продукта j, 0 <= j < n; продукт должен
                использовать ресурс i (A[i][j] = 1).
        Выходы:
            int — ранг продукта j на ресурсе i (позиция в
            order_by_resource[i]).
        Исключения:
            ValidationError: номер ресурса или продукта вне диапазона, либо
            продукт не использует этот ресурс (r_adj[i][j] = NaN).
        """
        number_of_resources, number_of_products = self.r_adj.shape
        if not 0 <= resource_index < number_of_resources:
            raise ValidationError(
                f"Ресурса с индексом {resource_index} нет в иерархии: "
                f"допустимы индексы от 0 до {number_of_resources - 1}."
            )
        if not 0 <= product_index < number_of_products:
            raise ValidationError(
                f"Продукта с индексом {product_index} нет в иерархии: "
                f"допустимы индексы от 0 до {number_of_products - 1}."
            )
        if np.isnan(self.r_adj[resource_index, product_index]):
            raise ValidationError(
                f"Продукт с индексом {product_index} не использует ресурс "
                f"{resource_index}: у него нет ранга на этом ресурсе."
            )
        order = self.order_by_resource[resource_index]
        for rank in range(order.shape[0]):
            if int(order[rank]) == product_index:
                return rank
        # Сюда попасть нельзя: order_by_resource[i] содержит все продукты,
        # использующие ресурс i, но оставляем явную ошибку на случай
        # повреждённого результата.
        raise ValidationError(
            f"Продукт с индексом {product_index} отсутствует в порядке "
            f"иерархии ресурса {resource_index}."
        )


def _check_nesting_inputs(
    r: np.ndarray,
    A: np.ndarray,
    duals: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Приводит входы к float-массивам и проверяет размерности и значения.

    Входы:
        r: цены продуктов, вектор длины n.
        A: матрица инцидентности размера m на n (A[i][j] = 1, если продукт j
            использует ресурс i, иначе 0).
        duals: двойственные оценки ресурсов pi, вектор длины m.
    Выходы:
        (r, A, duals) — те же данные в виде float-массивов numpy.
    Исключения:
        ValidationError: неверные размерности, нечисловые значения (nan, inf)
            или отрицательная двойственная оценка.
    """
    prices = np.asarray(r, dtype=float)
    incidence = np.asarray(A, dtype=float)
    duals_vector = np.asarray(duals, dtype=float)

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
    if duals_vector.ndim != 1:
        raise ValidationError(
            f"Вход duals (двойственные оценки ресурсов pi) должен быть "
            f"вектором длины m, получена форма {duals_vector.shape}."
        )

    n = prices.shape[0]
    m = duals_vector.shape[0]
    if incidence.shape != (m, n):
        raise ValidationError(
            f"Размеры не согласованы: A имеет форму {incidence.shape}, "
            f"ожидалось ({m}, {n}) (m = {m} ресурсов, n = {n} продуктов; "
            f"число ресурсов берётся по длине duals, число продуктов — по длине r)."
        )

    named_arrays = (("r", prices), ("A", incidence), ("duals", duals_vector))
    for name, array in named_arrays:
        if not np.all(np.isfinite(array)):
            raise ValidationError(
                f"Вход {name} содержит нечисловое значение (nan или бесконечность)."
            )

    for i in range(m):
        # Теневая цена места не может быть отрицательной: добавление места
        # не уменьшает оптимальную выручку. Отрицательное значение — ошибка
        # входных данных (оптимизаторы сами обнуляют численный шум).
        if duals_vector[i] < 0:
            raise ValidationError(
                f"Двойственная оценка ресурса с индексом {i} должна быть "
                f"неотрицательной, получено duals[{i}] = {duals_vector[i]}."
            )

    return prices, incidence, duals_vector


def _compare_products_for_order(
    first_index: int,
    second_index: int,
    r_adj_row: np.ndarray,
    r: np.ndarray,
    tolerance: float,
) -> int:
    """Сравнивает два продукта одного ресурса для сортировки по иерархии.

    Правило детерминированное:
        1. Выше (раньше в порядке) продукт с большей скорректированной
           выручкой r_adj[i][j] на этом ресурсе. Значения сравниваются с
           допуском tolerance: шум решателя порядка 1e-12 не должен менять
           порядок продуктов, у которых r_adj[i][j] на самом деле равны.
        2. Если r_adj[i][j] равны в пределах допуска — выше продукт с большей
           ценой r (он больше зарабатывает на билете).
        3. Если и цены равны в пределах допуска — выше продукт с меньшим
           номером; это гарантирует однозначный порядок (ничьих не остаётся).

    Входы:
        first_index, second_index: номера сравниваемых продуктов; оба
            продукта должны использовать данный ресурс (конечные r_adj).
        r_adj_row: строка r_adj[i] матрицы скорректированной выручки,
            вектор длины n (для неиспользуемых продуктов там NaN, но они в
            сортировке не участвуют).
        r: цены продуктов, вектор длины n.
        tolerance: допуск сравнения вещественных чисел.
    Выходы:
        -1, если первый продукт должен стоять выше (раньше в порядке);
        +1, если ниже; 0, если сравнивается один и тот же продукт.
    """
    adjusted_difference = r_adj_row[first_index] - r_adj_row[second_index]
    if adjusted_difference > tolerance:
        return -1
    if adjusted_difference < -tolerance:
        return 1

    price_difference = r[first_index] - r[second_index]
    if price_difference > tolerance:
        return -1
    if price_difference < -tolerance:
        return 1

    if first_index < second_index:
        return -1
    if first_index > second_index:
        return 1
    return 0


def _sort_products_by_hierarchy(
    r_adj_row: np.ndarray,
    r: np.ndarray,
    product_indices: list[int],
    tolerance: float,
) -> np.ndarray:
    """Строит порядок продуктов одного ресурса по убыванию r_adj[i][j].

    Входы:
        r_adj_row: строка r_adj[i] (скорректированная выручка на ресурсе i),
            вектор длины n; для продуктов из product_indices значения конечны.
        r: цены продуктов, вектор длины n.
        product_indices: номера продуктов, использующих ресурс i.
        tolerance: допуск сравнения вещественных чисел.
    Выходы:
        np.ndarray (int): номера продуктов в порядке иерархии ресурса i;
        элемент [0] — самый высокий продукт. Для пустого списка — пустой
        массив целых чисел.
    """
    if not product_indices:
        return np.array([], dtype=int)

    def compare(first: int, second: int) -> int:
        """Сравнивает два продукта ресурса для сортировки по иерархии.

        Входы:
            first: номер первого продукта.
            second: номер второго продукта.
        Выходы:
            -1, если first должен идти раньше second, +1, если позже, 0 при
            равенстве по правилам _compare_products_for_order.
        """
        return _compare_products_for_order(
            first, second, r_adj_row, r, tolerance
        )

    # cmp_to_key превращает функцию сравнения в ключ сортировки sorted.
    order_list = sorted(product_indices, key=cmp_to_key(compare))
    return np.array(order_list, dtype=int)


def build_nesting(
    r: np.ndarray,
    A: np.ndarray,
    duals: np.ndarray,
) -> NestingResult:
    """Строит скорректированную выручку по рейсам и иерархии вложенности.

    Скорректированная выручка пары (ресурс i, продукт j):
        r_adj[i][j] = r[j] - sum_{k != i} A[k][j] * pi[k],
    где pi = duals — двойственные оценки ресурсов из OptimizerResult.duals
    любого из трёх оптимизаторов (DLP, RLP, PNLP). Место самого ресурса i не
    вычитается: на ресурсе i продукт j сравнивается с другими продуктами
    этого ресурса, а стоимость остальных занимаемых им ресурсов уже известна.
    Для одноресурсного продукта сумма пустая, и r_adj[i][j] = r[j].

    На каждом ресурсе i иерархия — порядок использующих его продуктов по
    убыванию r_adj[i][j]. Ничьи разрешаются детерминированно: при равных
    r_adj[i][j] (в пределах config.NUMERIC_TOLERANCE) выше продукт с большей
    ценой r, при равных ценах — продукт с меньшим номером.

    Невыгодность пары (i, j): is_profitable[i][j] = False только при строго
    отрицательном r_adj[i][j] < -config.NUMERIC_TOLERANCE. Такой продукт
    остаётся в результате и в порядке иерархии ресурса, но его
    лимит на этом ресурсе будет равен 0. Продукт с r_adj[i][j] = 0
    (маржинальный на этом ресурсе) выгоден: is_profitable[i][j] = True.

    Входы:
        r: цены продуктов, вектор длины n.
        A: матрица инцидентности размера m на n.
        duals: двойственные оценки ресурсов pi, вектор длины m
            (неотрицательные, конечные).
    Выходы:
        NestingResult (r_adj (m, n), order_by_resource, is_profitable (m, n),
        duals).
    Исключения:
        ValidationError: неверные размерности, nan/inf или отрицательные duals.
    """
    prices, incidence, duals_vector = _check_nesting_inputs(r, A, duals)
    tolerance = config.NUMERIC_TOLERANCE
    number_of_resources = duals_vector.shape[0]
    number_of_products = prices.shape[0]

    # NaN в r_adj означает «пары (ресурс i, продукт j) нет»: продукт не
    # использует ресурс. Это отличает неиспользуемую пару от выгодной пары
    # с r_adj = 0.
    r_adj = np.full(
        (number_of_resources, number_of_products), np.nan, dtype=float
    )
    is_profitable = np.zeros(
        (number_of_resources, number_of_products), dtype=bool
    )
    order_by_resource: list[np.ndarray] = []

    for resource_index in range(number_of_resources):
        products_on_resource: list[int] = []
        for product_index in range(number_of_products):
            if incidence[resource_index, product_index] == 0.0:
                continue

            # Стоимость мест на ВСЕХ остальных ресурсах продукта. Место
            # текущего ресурса resource_index не оплачиваем: именно его
            # ценность мы и оцениваем для продукта на этом ресурсе.
            other_resources_cost = 0.0
            for other_resource in range(number_of_resources):
                if other_resource == resource_index:
                    continue
                other_resources_cost += (
                    incidence[other_resource, product_index]
                    * duals_vector[other_resource]
                )

            adjusted_revenue = prices[product_index] - other_resources_cost
            r_adj[resource_index, product_index] = adjusted_revenue

            # Невыгодна только строго отрицательная величина. Ноль —
            # маржинальный продукт на этом ресурсе, он выгоден. Допуск
            # отсекает численный шум вокруг нуля: r_adj = -1e-12 считается
            # выгодным (ноль в пределах допуска), а не «слегка невыгодным».
            is_profitable[resource_index, product_index] = (
                adjusted_revenue >= -tolerance
            )
            products_on_resource.append(product_index)

        order_by_resource.append(
            _sort_products_by_hierarchy(
                r_adj[resource_index],
                prices,
                products_on_resource,
                tolerance,
            )
        )

    # duals копируем, чтобы результат не менялся, если вызывающий код
    # потом изменит свой массив.
    return NestingResult(
        r_adj=r_adj,
        order_by_resource=order_by_resource,
        is_profitable=is_profitable,
        duals=duals_vector.copy(),
    )


def build_nesting_from_network(
    network: Network,
    duals: np.ndarray,
) -> NestingResult:
    """Строит иерархию вложенности по сети: берёт цены r и матрицу A из Network.

    Удобная обёртка над build_nesting для случая, когда данные уже лежат
    в Network, а двойственные оценки взяты из OptimizerResult.duals:
        result = solve_optimizer(..., C=network.C, r=network.r, A=network.A, ...)
        nesting = build_nesting_from_network(network, result.duals)

    Входы:
        network: сеть (используются поля r и A).
        duals: двойственные оценки ресурсов pi, вектор длины m.
    Выходы:
        NestingResult (см. build_nesting).
    Исключения:
        ValidationError: неверные размерности или значения duals.
    """
    return build_nesting(network.r, network.A, duals)
