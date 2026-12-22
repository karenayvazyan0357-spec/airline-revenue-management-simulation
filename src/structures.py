"""Структуры данных модели: сеть авиакомпании и прогноз спроса.

Используем математические обозначения модели:
C — ёмкости ресурсов, r — цены продуктов, A — матрица инцидентности,
nu — средний спрос на остаток периода от среза DCP, sigma — его стандартное
отклонение. Прогноз хранится по строкам: сначала срез dcp3, затем dcp2,
dcp1, dcp0 (порядок из config.DCP_NAMES).
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from booking_limits import BookingLimits


@dataclass
class Network:
    """Сеть рейсов: ресурсы, продукты, цены, ёмкости и матрица инцидентности.

    Атрибуты:
        resource_names: имена ресурсов, длина m.
        product_names: имена продуктов, длина n.
        C: ёмкости ресурсов, вектор длины m (целые неотрицательные числа).
        r: цены продуктов, вектор длины n (числа больше 0).
        A: матрица инцидентности размера m на n;
            A[i][j] = 1, если продукт j использует ресурс i, иначе 0.
    """

    resource_names: list[str]
    product_names: list[str]
    C: np.ndarray
    r: np.ndarray
    A: np.ndarray

    @property
    def num_resources(self) -> int:
        """Число ресурсов m."""
        return len(self.resource_names)

    @property
    def num_products(self) -> int:
        """Число продуктов n."""
        return len(self.product_names)


@dataclass
class DemandForecast:
    """Прогноз нормального спроса (nu, sigma) по срезам DCP и продуктам.

    Атрибуты:
        nu: матрица размера K на n (K — число срезов DCP), средний спрос
            на весь оставшийся от среза период до конца продаж.
        sigma: матрица размера K на n, стандартное отклонение этого спроса.
    """

    nu: np.ndarray
    sigma: np.ndarray


@dataclass
class Request:
    """Запрос покупателя: какой продукт и в какую минуту горизонта продаж.

    Атрибуты:
        product_id: номер продукта j (0..n-1), на который пришёл запрос.
        minute: минута горизонта продаж (0..129599).
    """

    product_id: int
    minute: int


@dataclass
class MethodResult:
    """Результат работы одного метода управления лимитами (блок 3).

    Атрибуты:
        method_name: рабочее имя метода из config.ALL_METHODS
            (REOPT_EACH_DCP, ONE_SHOT или FCFS); псевдонимы 4DCP/1DCP
            приводятся к рабочему имени в cashdesk.normalize_method_name.
        revenue: суммарная выручка по принятым запросам: сумма r[j] по всем
            принятым запросам (исходные цены, деньги).
        accepted_by_product: число принятых запросов по продуктам, вектор
            длины n (целые неотрицательные числа).
        requests_by_product: число пришедших запросов по продуктам, вектор
            длины n (целые неотрицательные числа).
        sold_by_resource: продано мест по ресурсам за весь горизонт, вектор
            длины m (целые неотрицательные числа, не больше C).
        load_factor_by_resource: загрузка ресурсов sold[i] / C[i], вектор
            длины m; для ресурса с C[i] = 0 загрузка равна 0.
        limits_history: история рассчитанных лимитов: для FCFS пустой
            список, для ONE_SHOT один BookingLimits (расчёт на весь
            горизонт), для REOPT_EACH_DCP по одному BookingLimits на каждое
            окно DCP в хронологическом порядке.
        rejected_by_limit_by_product: число отклонённых запросов по продуктам,
            которым помешали лимиты бронирования: место на рейсах было, но
            счётчик продаж уже дошёл до лимита b[i][j]. Для FCFS вектор
            нулевой: лимитов у FCFS нет.
        rejected_no_seats_by_product: число отклонённых запросов по продуктам,
            которым не хватило физических мест: хотя бы на одном рейсе
            продукта sold[i] = C[i].
        request_log: журнал обработки запросов; пустой список, если
            run_method вызван с record_log = False. Каждая запись — словарь
            с ключами «minute» (минута горизонта), «window_index» (номер окна
            DCP), «product_id» (номер продукта), «available_limit» (свободный
            остаток самого тесного лимита перед проверкой; None у FCFS) и
            «decision» (текст решения кассы, см. cashdesk.DECISION_*).
    """

    method_name: str
    revenue: float
    accepted_by_product: np.ndarray
    requests_by_product: np.ndarray
    sold_by_resource: np.ndarray
    load_factor_by_resource: np.ndarray
    limits_history: list["BookingLimits"]
    rejected_by_limit_by_product: np.ndarray
    rejected_no_seats_by_product: np.ndarray
    request_log: list[dict[str, object]] = field(default_factory=list)
