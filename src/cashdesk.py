"""Касса: обработка потока запросов методами FCFS, ONE_SHOT и REOPT_EACH_DCP.

Касса получает:
    - сеть (цены r, ёмкости C, матрицу использования ресурсов A);
    - прогноз спроса (nu, sigma) по срезам DCP (исходный, без ошибки);
    - список запросов из блока 2 в порядке прихода;
    - имена оптимизатора и правила EMSR (для методов с лимитами).
И возвращает MethodResult: выручку, принятые запросы, проданные места,
загрузку ресурсов и историю рассчитанных лимитов.

Лимиты всегда считаются по прогнозу (nu, sigma), а не по фактическому спросу:
касса не знает будущего, она видит только уже пришедшие запросы.
"""

from collections.abc import Sequence

import numpy as np

import config
from booking_limits import BookingLimits, build_booking_limits
from structures import DemandForecast, MethodResult, Network, Request
from validation import ValidationError, validate_model

# Ключи записи журнала запросов (MethodResult.request_log). Журнал ведётся
# только по запросу (record_log = True): он нужен вкладке «Один повтор»,
# а в многократных повторах лишние словари только замедляют расчёт.
LOG_MINUTE_KEY: str = "minute"
LOG_WINDOW_KEY: str = "window_index"
LOG_PRODUCT_KEY: str = "product_id"
LOG_LIMIT_KEY: str = "available_limit"
LOG_DECISION_KEY: str = "decision"

# Три возможных решения кассы по запросу. «Нет мест» — отказ из-за нехватки
# физических мест, «Отклонён по лимиту» — отказ из-за лимита бронирования.
DECISION_ACCEPTED: str = "Принят"
DECISION_REJECTED_BY_LIMIT: str = "Отклонён по лимиту"
DECISION_REJECTED_NO_SEATS: str = "Нет мест"

# Отсутствие лимита в журнале (FCFS лимиты не считает) — None, а не число:
# так видно, что ограничения не проверялись.
NO_LIMIT_VALUE: None = None


def normalize_method_name(method_name: str) -> str:
    """Приводит имя метода к рабочему имени из config.ALL_METHODS.

    Названия 4DCP и 1DCP пока не привязаны к рабочим именам, поэтому
    псевдонимы берутся из config.METHOD_NAMES (одно место для правки).

    Входы:
        method_name: имя метода: рабочее (FCFS, ONE_SHOT, REOPT_EACH_DCP) или
            псевдоним (например, 4DCP, 1DCP).
    Выходы:
        Рабочее имя метода из config.ALL_METHODS.
    Исключения:
        ValidationError: имя не строка или неизвестный метод.
    """
    if not isinstance(method_name, str):
        raise ValidationError(
            f"Имя метода должно быть строкой, получено {method_name!r}."
        )
    resolved_name = config.METHOD_NAMES.get(method_name, method_name)
    if resolved_name not in config.ALL_METHODS:
        allowed_names = [
            config.method_short_name(name) for name in config.ALL_METHODS
        ]
        raise ValidationError(
            f"Неизвестный метод «{method_name}». Допустимые имена: "
            f"{', '.join(allowed_names)}."
        )
    return resolved_name


def _dcp_window_index(minute: int) -> int:
    """Номер окна DCP, в которое попадает минута горизонта.

    Окна config.DCP_WINDOWS — полуоткрытые интервалы
    [start_minute; end_minute_exclusive), идут в хронологическом порядке.

    Входы:
        minute: минута горизонта (целое число 0..129599).
    Выходы:
        int — номер окна 0..K-1 (0 = dcp3, 1 = dcp2, 2 = dcp1, 3 = dcp0).
    Исключения:
        ValidationError: минута не попала ни в одно окно DCP.
    """
    for window_index, window in enumerate(config.DCP_WINDOWS):
        if window.start_minute <= minute < window.end_minute_exclusive:
            return window_index
    raise ValidationError(
        f"Минута {minute} не попадает ни в одно окно DCP "
        f"(горизонт 0..{config.HORIZON_MINUTES - 1})."
    )


def _check_seed(seed: int | None) -> None:
    """Проверяет seed сценариев RLP: None или целое неотрицательное число.

    Входы:
        seed: seed, переданный в run_method.
    Выходы:
        None.
    Исключения:
        ValidationError: seed не целый или отрицательный.
    """
    if seed is None:
        return
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValidationError(
            f"Seed методов должен быть целым числом или None, получено {seed!r}."
        )
    if int(seed) < 0:
        raise ValidationError(
            f"Seed методов должен быть неотрицательным, получено {seed}."
        )


def _seed_for_window(seed: int | None, window_index: int) -> int:
    """Seed сценариев RLP для окна DCP с номером window_index.

    Одинаковый seed и одинаковые входы дают одинаковый результат. Разные окна
    получают разные сценарии: seed_окна = base_seed + window_index, где
    base_seed = seed, если seed задан, иначе config.DEFAULT_RLP_SEED.
    Генератор потока запросов блока 2 этим seed не затрагивается: поток уже
    готов и лежит в списке requests.

    Входы:
        seed: seed из run_method (None означает seed по умолчанию).
        window_index: номер окна DCP 0..K-1.
    Выходы:
        int — неотрицательный seed для solve_rlp в этом окне.
    """
    if seed is None:
        base_seed = config.DEFAULT_RLP_SEED
    else:
        base_seed = int(seed)
    return base_seed + window_index


def _group_requests_by_window(
    network: Network,
    requests: Sequence[Request],
) -> list[list[tuple[int, int]]]:
    """Проверяет запросы и раскладывает их по окнам DCP.

    Запросы не сортируются: внутри каждого окна сохраняется исходный порядок
    прихода из списка requests (блок 2 уже отдаёт поток по возрастанию минут).
    Окна обходятся в хронологическом порядке config.DCP_WINDOWS.

    Входы:
        network: сеть (нужна, чтобы проверить номера продуктов).
        requests: поток запросов.
    Выходы:
        Список длины K (число окон DCP); в k-й ячейке — пары
        (минута, номер продукта) запросов, пришедших в окно k, в порядке
        исходного списка. Минута хранится рядом с продуктом, потому что она
        нужна журналу запросов (record_log = True).
    Исключения:
        ValidationError: нецелая минута, минута вне горизонта или нецелый /
        вышедший за диапазон номер продукта.
    """
    number_of_windows = len(config.DCP_WINDOWS)
    number_of_products = network.num_products
    groups: list[list[tuple[int, int]]] = [[] for _ in range(number_of_windows)]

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

        minute = request.minute
        if isinstance(minute, bool) or not isinstance(minute, (int, np.integer)):
            raise ValidationError(
                f"Запрос {request_index}: минута должна быть целым числом, "
                f"получено {minute!r}."
            )
        window_index = _dcp_window_index(int(minute))
        groups[window_index].append((int(minute), product_index))

    return groups


def _build_limits_for_window(
    network: Network,
    forecast: DemandForecast,
    capacity: np.ndarray,
    window_index: int,
    optimizer_name: str,
    emsr_name: str,
    seed: int | None,
) -> BookingLimits:
    """Считает лимиты бронирования для одного окна DCP.

    build_booking_limits решает задачу оптимизатора с ёмкостью из переданной
    сети, поэтому делаем копию сети с нужной ёмкостью: для ONE_SHOT это полная
    C, для REOPT_EACH_DCP — остаточная C - продано. Ту же ёмкость передаём и
    параметром remaining_capacity (для расчёта самих лимитов). Прогноз
    передаётся как есть (строка window_index соответствует срезу этого окна);
    проданный спрос из прогноза не вычитается — так принято в модели.

    Входы:
        network: исходная сеть (цены и матрица A не меняются).
        forecast: прогноз спроса по всем срезам DCP.
        capacity: ёмкость для расчёта, вектор длины m (не меньше 0).
        window_index: номер окна DCP 0..K-1 (номер строки прогноза).
        optimizer_name: имя оптимизатора (DLP, RLP, PNLP).
        emsr_name: имя правила EMSR (EMSRa, EMSRb).
        seed: базовый seed RLP из run_method (None — по умолчанию).
    Выходы:
        BookingLimits для этого окна.
    """
    window_network = Network(
        resource_names=list(network.resource_names),
        product_names=list(network.product_names),
        C=np.array(capacity, dtype=int, copy=True),
        r=np.array(network.r, dtype=float, copy=True),
        A=np.array(network.A, dtype=int, copy=True),
    )
    window_nu = np.asarray(forecast.nu[window_index], dtype=float)
    window_sigma = np.asarray(forecast.sigma[window_index], dtype=float)
    window_seed = _seed_for_window(seed, window_index)
    return build_booking_limits(
        window_network,
        window_nu,
        window_sigma,
        capacity,
        optimizer_name,
        emsr_name,
        seed=window_seed,
    )


def _has_free_capacity(
    incidence: np.ndarray,
    capacities: np.ndarray,
    sold_by_resource: np.ndarray,
    product_index: int,
) -> bool:
    """Есть ли физическое свободное место на всех ресурсах продукта.

    Входы:
        incidence: матрица A формы (m, n).
        capacities: исходные ёмкости C, вектор длины m.
        sold_by_resource: сколько мест уже продано по ресурсам за горизонт.
        product_index: номер продукта j.
    Выходы:
        True, если на каждом ресурсе i с A[i][j] = 1 выполнено
        sold_by_resource[i] < capacities[i], иначе False.
    """
    number_of_resources = capacities.shape[0]
    for resource_index in range(number_of_resources):
        uses_resource = int(incidence[resource_index, product_index]) == 1
        no_free_seat = sold_by_resource[resource_index] >= capacities[resource_index]
        if uses_resource and no_free_seat:
            return False
    return True


def _respects_limits(
    incidence: np.ndarray,
    limits_matrix: np.ndarray,
    sold_for_limits: np.ndarray,
    product_index: int,
) -> bool:
    """Выполнены ли лимиты бронирования на всех ресурсах продукта.

    Лимит b[i][j] — максимальное число мест ресурса i, которое можно занять
    продажами при действующем продукте j. Запрос принимается, если на каждом
    используемом ресурсе продукта счётчик проданного строго меньше b[i][j].
    Ячейки b[i][j] для неиспользуемых ресурсов равны NaN, но они не
    проверяются, потому что перебираем только ресурсы с A[i][j] = 1.

    Входы:
        incidence: матрица A формы (m, n).
        limits_matrix: матрица лимитов b формы (m, n).
        sold_for_limits: счётчик продаж для проверки лимитов, вектор длины m.
        product_index: номер продукта j.
    Выходы:
        True, если на каждом ресурсе i с A[i][j] = 1 выполнено
        sold_for_limits[i] < b[i][j], иначе False.
    """
    number_of_resources = limits_matrix.shape[0]
    for resource_index in range(number_of_resources):
        uses_resource = int(incidence[resource_index, product_index]) == 1
        limit_value = limits_matrix[resource_index, product_index]
        limit_exhausted = sold_for_limits[resource_index] >= limit_value
        if uses_resource and limit_exhausted:
            return False
    return True


def _available_nested_limit(
    incidence: np.ndarray,
    limits_matrix: np.ndarray,
    sold_for_limits: np.ndarray,
    product_index: int,
) -> float:
    """Сколько ещё мест по самому тесному лимиту продукта можно продать.

    Вложенный лимит b[i][j] — максимальное число мест ресурса i, которое
    можно занять продажами при действующем продукте j. Для продукта,
    использующего несколько ресурсов, действует самый тесный из лимитов:
        свободно(j) = min по i с A[i][j] = 1 от (b[i][j] - sold_для_лимитов[i]).
    Отрицательные значения обрезаются до нуля: лимит уже исчерпан.

    Входы:
        incidence: матрица A формы (m, n).
        limits_matrix: матрица лимитов b формы (m, n).
        sold_for_limits: счётчик продаж для проверки лимитов, вектор длины m.
        product_index: номер продукта j.
    Выходы:
        float — свободный остаток самого тесного лимита (не меньше 0).
        Если продукт не использует ни один ресурс, возвращается бесконечность
        (такой продукт лимитами не ограничен).
    """
    number_of_resources = limits_matrix.shape[0]
    available = float("inf")
    for resource_index in range(number_of_resources):
        if int(incidence[resource_index, product_index]) != 1:
            continue
        free_by_resource = float(limits_matrix[resource_index, product_index])
        free_by_resource -= float(sold_for_limits[resource_index])
        # Остаток ограничен самым тесным из используемых ресурсов.
        available = min(available, free_by_resource)
    if available == float("inf"):
        return available
    return max(available, 0.0)


def _make_log_record(
    minute: int,
    window_index: int,
    product_index: int,
    available_limit: float | None,
    decision: str,
) -> dict[str, object]:
    """Собирает одну запись журнала запросов.

    Журнал пишется в одном месте: так ключи записи не разъедутся между
    ветвями «принят», «отклонён по лимиту» и «нет мест».

    Входы:
        minute: минута горизонта, когда пришёл запрос.
        window_index: номер окна DCP 0..K-1 (0 = dcp3).
        product_index: номер продукта j.
        available_limit: свободный остаток самого тесного лимита до проверки;
            None, если лимитов нет (FCFS).
        decision: одно из DECISION_ACCEPTED, DECISION_REJECTED_BY_LIMIT,
            DECISION_REJECTED_NO_SEATS.
    Выходы:
        Словарь записи журнала с ключами LOG_*.
    """
    return {
        LOG_MINUTE_KEY: int(minute),
        LOG_WINDOW_KEY: int(window_index),
        LOG_PRODUCT_KEY: int(product_index),
        LOG_LIMIT_KEY: available_limit,
        LOG_DECISION_KEY: decision,
    }


def run_method(
    method_name: str,
    network: Network,
    forecast: DemandForecast,
    requests: Sequence[Request],
    optimizer_name: str = config.DEFAULT_OPTIMIZER,
    emsr_name: str = config.DEFAULT_EMSR_RULE,
    seed: int | None = None,
    record_log: bool = False,
) -> MethodResult:
    """Прогоняет поток запросов через кассу выбранным методом.

    Правила приёма (одинаковые для всех методов):
        - запрос на продукт j принимается, только если на всех ресурсах
          продукта есть физическое свободное место (sold[i] < C[i]);
        - для методов с лимитами дополнительно требуется
          sold_для_лимитов[i] < b[i][j] на каждом используемом ресурсе;
        - принятый запрос увеличивает выручку на r[j] (исходная цена, без
          скорректированной выручки) и счётчики продаж по всем ресурсам
          продукта; отклонённый запрос ничего не меняет.

    Причина отказа (считается всегда, даже без журнала):
        - «Нет мест» — хотя бы на одном рейсе продукта sold[i] = C[i];
        - «Отклонён по лимиту» — места есть, но счётчик продаж дошёл до
          лимита b[i][j]. У FCFS лимитов нет, поэтому таких отказов у него
          не бывает.
        Для каждого продукта: поступило = принято + по лимиту + нет мест.

    Методы:
        FCFS: лимиты не считаются и не проверяются, продаём пока есть места.
        ONE_SHOT: один расчёт build_booking_limits в начале горизонта с полной
            ёмкостью C, прогнозом первого среза (строка 0 = dcp3) и seed окна 0;
            лимиты не пересчитываются, счётчик проданного идёт с начала
            горизонта.
        REOPT_EACH_DCP: в начале каждого окна DCP (включая пустые окна)
            считается остаточная ёмкость C - продано, вызывается
            build_booking_limits с этой ёмкостью, прогнозом этого среза как
            есть (проданный спрос из прогноза не вычитается) и seed =
            base_seed + номер окна; счётчик проданного в окне обнуляется.
            Внутри окна лимиты фиксированы.

    Запросы обрабатываются по окнам DCP в хронологическом порядке; внутри окна
    сохраняется порядок исходного списка requests. Список requests не
    изменяется. optimizer_name, emsr_name и seed используются только методами
    ONE_SHOT и REOPT_EACH_DCP (FCFS их не применяет, но seed проверяется).

    Входы:
        method_name: рабочее имя метода или псевдоним (4DCP, 1DCP; см.
            config.METHOD_NAMES).
        network: сеть (ёмкости C, цены r, матрица A).
        forecast: прогноз спроса по срезам DCP (nu, sigma).
        requests: поток запросов в порядке прихода.
        optimizer_name: имя оптимизатора для расчёта лимитов (DLP, RLP, PNLP).
        emsr_name: имя правила EMSR (EMSRa, EMSRb).
        seed: базовый seed RLP (None — config.DEFAULT_RLP_SEED).
        record_log: вести ли журнал запросов (по умолчанию False). Журнал не
            влияет на выручку и счётчики: он только записывает, что произошло
            с каждым запросом. Включают его для вкладки «Один повтор»,
            в многократных повторах он не нужен.
    Выходы:
        MethodResult с выручкой, принятыми запросами, продажами по ресурсам,
        загрузкой, историей лимитов, счётчиками причин отказа и (если
        record_log = True) журналом запросов.
    Исключения:
        ValidationError: неизвестный метод, некорректная сеть/прогноз,
            некорректный запрос или seed.
    """
    resolved_method = normalize_method_name(method_name)
    validate_model(network, forecast)
    _check_seed(seed)

    number_of_resources = network.num_resources
    number_of_products = network.num_products
    capacities = np.asarray(network.C, dtype=int)
    prices = np.asarray(network.r, dtype=float)
    incidence = np.asarray(network.A, dtype=int)

    groups = _group_requests_by_window(network, requests)

    requests_by_product = np.zeros(number_of_products, dtype=int)
    for group in groups:
        for _minute, product_index in group:
            requests_by_product[product_index] += 1

    accepted_by_product = np.zeros(number_of_products, dtype=int)
    rejected_by_limit_by_product = np.zeros(number_of_products, dtype=int)
    rejected_no_seats_by_product = np.zeros(number_of_products, dtype=int)
    sold_by_resource = np.zeros(number_of_resources, dtype=int)
    # Счётчик продаж для проверки лимитов: в REOPT_EACH_DCP обнуляется в
    # начале каждого окна, в ONE_SHOT идёт с начала горизонта.
    sold_for_limits = np.zeros(number_of_resources, dtype=int)
    revenue = 0.0
    current_limits: np.ndarray | None = None
    limits_history: list[BookingLimits] = []
    # Журнал заполняется только по запросу: словари на каждый запрос заметно
    # замедляют многократные повторы, а нужны только на вкладке «Один повтор».
    request_log: list[dict[str, object]] = []

    if resolved_method == config.METHOD_ONE_SHOT:
        # Единый расчёт на весь горизонт: полная ёмкость, прогноз первого
        # среза (строка 0 = dcp3), seed = base_seed + 0.
        one_shot_limits = _build_limits_for_window(
            network,
            forecast,
            capacities,
            0,
            optimizer_name,
            emsr_name,
            seed,
        )
        limits_history.append(one_shot_limits)
        current_limits = one_shot_limits.b

    for window_index in range(len(config.DCP_WINDOWS)):
        if resolved_method == config.METHOD_REOPT_EACH_DCP:
            remaining_capacity = capacities - sold_by_resource
            window_limits = _build_limits_for_window(
                network,
                forecast,
                remaining_capacity,
                window_index,
                optimizer_name,
                emsr_name,
                seed,
            )
            limits_history.append(window_limits)
            current_limits = window_limits.b
            # В новом окне лимиты действуют заново: счётчик проданного в окне
            # начинается с нуля, а остаточная ёмкость уже учтена в расчёте b.
            sold_for_limits = np.zeros(number_of_resources, dtype=int)

        for minute, product_index in groups[window_index]:
            # Свободный остаток самого тесного лимита до проверки: он идёт в
            # журнал, чтобы было видно, почему запрос отклонён. Без журнала не
            # считаем — это лишняя работа в каждом повторе.
            available_limit: float | None = NO_LIMIT_VALUE
            if record_log and current_limits is not None:
                available_limit = _available_nested_limit(
                    incidence, current_limits, sold_for_limits, product_index
                )

            if not _has_free_capacity(
                incidence, capacities, sold_by_resource, product_index
            ):
                # Сначала причина «нет мест»: если рейс распродан физически,
                # отказ объясняется не лимитами.
                rejected_no_seats_by_product[product_index] += 1
                if record_log:
                    request_log.append(
                        _make_log_record(
                            minute,
                            window_index,
                            product_index,
                            available_limit,
                            DECISION_REJECTED_NO_SEATS,
                        )
                    )
                continue
            if resolved_method != config.METHOD_FCFS:
                # Для ONE_SHOT и REOPT_EACH_DCP лимиты уже посчитаны выше.
                assert current_limits is not None
                if not _respects_limits(
                    incidence, current_limits, sold_for_limits, product_index
                ):
                    rejected_by_limit_by_product[product_index] += 1
                    if record_log:
                        request_log.append(
                            _make_log_record(
                                minute,
                                window_index,
                                product_index,
                                available_limit,
                                DECISION_REJECTED_BY_LIMIT,
                            )
                        )
                    continue

            accepted_by_product[product_index] += 1
            revenue += float(prices[product_index])
            for resource_index in range(number_of_resources):
                if int(incidence[resource_index, product_index]) == 1:
                    sold_by_resource[resource_index] += 1
                    sold_for_limits[resource_index] += 1
            if record_log:
                request_log.append(
                    _make_log_record(
                        minute,
                        window_index,
                        product_index,
                        available_limit,
                        DECISION_ACCEPTED,
                    )
                )

    load_factor_by_resource = np.zeros(number_of_resources, dtype=float)
    for resource_index in range(number_of_resources):
        if capacities[resource_index] > 0:
            load_factor_by_resource[resource_index] = (
                sold_by_resource[resource_index] / capacities[resource_index]
            )

    return MethodResult(
        method_name=resolved_method,
        revenue=revenue,
        accepted_by_product=accepted_by_product,
        requests_by_product=requests_by_product,
        sold_by_resource=sold_by_resource,
        load_factor_by_resource=load_factor_by_resource,
        limits_history=limits_history,
        rejected_by_limit_by_product=rejected_by_limit_by_product,
        rejected_no_seats_by_product=rejected_no_seats_by_product,
        request_log=request_log,
    )
