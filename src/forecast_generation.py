"""Автозаполнение прогноза спроса (nu, sigma) по текущей сети.

Модуль не зависит от Streamlit и содержит чистые функции. Используются
обозначения модели:

    nu[k]    — средний спрос на весь оставшийся от среза k период;
    sigma[k] — стандартное отклонение этого спроса;
    r        — цены продуктов;
    C        — ёмкости ресурсов;
    A        — матрица инцидентности (какие ресурсы использует продукт).

Правило автозаполнения:
    1) общий спрос продукта на горизонт равен доле
       AUTO_FORECAST_CAPACITY_SHARE от минимальной ёмкости используемых им
       ресурсов;
    2) относительная цена продукта t = (r - r_min) / (r_max - r_min)
       показывает, насколько продукт дорогой по сравнению с остальными
       продуктами сети (t = 0, если продукт один или все цены равны);
    3) веса окон dcp3..dcp0 равны
       (1 - t) * W_cheap + t * W_expensive;
    4) nu[k] — накопленная сумма оконных спросов от dcp0 назад;
    5) sigma[k] = SIGMA_LAW_COEFFICIENT * sqrt(nu[k]), при этом sigma[k] <= nu[k];
    6) значения округляются до AUTO_FORECAST_ROUND_DECIMALS знаков
       с сохранением монотонности и неотрицательности разностей дисперсий.

Закон sigma = sqrt(nu) при коэффициенте 1.0 согласован с моделью реального
спроса std_real = k2 * sqrt(mu): при k1 = 1, k2 = 1, e = 0 накопленная
дисперсия прогноза совпадает с дисперсией реальности.

Свойство sigma[k] <= nu[k] обеспечивается именно этим генератором, а не
общей валидацией прогноза: пользователь по-прежнему может ввести свой
прогноз вручную, и общая валидация не должна вводить новых ограничений.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

import config
from structures import DemandForecast, Network
from validation import ValidationError, validate_model, validate_network

# Порядок окон в config.DCP_NAMES хронологический: dcp3, dcp2, dcp1, dcp0.
# Веса из config заданы в этом же порядке.


def _window_count() -> int:
    """Возвращает число окон DCP (строк прогноза).

    Входов нет.
    Возвращает:
        int — число срезов DCP из config.DCP_NAMES.
    """
    return len(config.DCP_NAMES)


def _base_window_weights(relative_price: float) -> np.ndarray:
    """Строит веса окон dcp3..dcp0 по относительной цене продукта t.

    Формула:
        W(t) = (1 - t) * W_дешёвый + t * W_дорогой,
        t = (r - r_min) / (r_max - r_min), 0 <= t <= 1.

    Входы:
        relative_price: относительная цена t из отрезка [0; 1].
    Выходы:
        np.ndarray формы (K,), сумма весов равна 1.
    Исключения:
        ValidationError: длины весов из config не совпадают с числом окон.
    """
    cheap = np.asarray(config.AUTO_FORECAST_CHEAP_WINDOW_WEIGHTS, dtype=float)
    expensive = np.asarray(config.AUTO_FORECAST_EXPENSIVE_WINDOW_WEIGHTS, dtype=float)
    number_of_windows = _window_count()
    if cheap.shape != (number_of_windows,):
        raise ValidationError(
            "Веса AUTO_FORECAST_CHEAP_WINDOW_WEIGHTS должны содержать "
            f"{number_of_windows} значений (по окнам DCP), получена форма {cheap.shape}."
        )
    if expensive.shape != (number_of_windows,):
        raise ValidationError(
            "Веса AUTO_FORECAST_EXPENSIVE_WINDOW_WEIGHTS должны содержать "
            f"{number_of_windows} значений (по окнам DCP), получена форма {expensive.shape}."
        )
    weights = (1.0 - relative_price) * cheap + relative_price * expensive
    weight_sum = float(np.sum(weights))
    if not np.isfinite(weight_sum) or weight_sum <= 0.0:
        raise ValidationError(
            "Сумма весов окон DCP должна быть положительным конечным числом, "
            f"получено {weight_sum}."
        )
    # Нормировка сохраняет сумму 1 и после смешивания, и после случайного разброса.
    return weights / weight_sum


def relative_price_position(prices: Sequence[float], price: float) -> float:
    """Возвращает относительную цену продукта t по всем ценам сети.

    Формула:
        t = (r - r_min) / (r_max - r_min).
    Если продукт один или все цены равны, t = 0 (дешёвый профиль спроса).

    Входы:
        prices: все цены сети, включая цену рассматриваемого продукта.
        price: цена рассматриваемого продукта r.
    Выходы:
        float — t из отрезка [0; 1].
    """
    price_array = np.asarray(prices, dtype=float)
    if price_array.size <= 1:
        return 0.0
    minimum = float(np.min(price_array))
    maximum = float(np.max(price_array))
    if maximum - minimum <= config.NUMERIC_TOLERANCE:
        return 0.0
    position = (float(price) - minimum) / (maximum - minimum)
    return float(np.clip(position, 0.0, 1.0))


def sigma_from_nu(nu: np.ndarray) -> np.ndarray:
    """Считает стандартное отклонение прогноза по закону sigma = sqrt(nu).

    Формула:
        sigma[k][j] = SIGMA_LAW_COEFFICIENT * sqrt(nu[k][j]),
        sigma[k][j] <= nu[k][j] (ограничение сверху для малых nu).
    Округление здесь не выполняется: его делает round_and_enforce_forecast.

    Входы:
        nu: матрица среднего спроса (срезы DCP на продукты).
    Выходы:
        np.ndarray той же формы — стандартное отклонение прогноза.
    """
    mean = np.asarray(nu, dtype=float)
    deviations = float(config.SIGMA_LAW_COEFFICIENT) * np.sqrt(
        np.maximum(mean, 0.0)
    )
    return np.minimum(deviations, mean)


def round_and_enforce_forecast(
    nu: np.ndarray,
    sigma: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Округляет nu и sigma и сохраняет инварианты прогноза.

    Гарантии результата:
        nu[k] >= nu[k + 1] >= 0;
        sigma[k] >= sigma[k + 1] >= 0;
        sigma[k] <= nu[k];
        sigma[k]^2 - sigma[k + 1]^2 >= 0 (следует из невозрастания sigma).

    Входы:
        nu, sigma: массивы длины K (по окнам dcp3..dcp0) или матрицы (K, n),
            где строки — срезы DCP, столбцы — продукты.
    Выходы:
        (nu_rounded, sigma_rounded) — новые массивы float той же формы.
    """
    decimals = int(config.AUTO_FORECAST_ROUND_DECIMALS)
    nu_rounded = np.maximum(
        np.round(np.asarray(nu, dtype=float), decimals=decimals), 0.0
    )
    sigma_rounded = np.maximum(
        np.round(np.asarray(sigma, dtype=float), decimals=decimals), 0.0
    )
    number_of_windows = _window_count()
    # Выравниваем монотонность nu к вылету: nu[k] >= nu[k + 1].
    for k in range(number_of_windows - 2, -1, -1):
        nu_rounded[k] = np.maximum(nu_rounded[k], nu_rounded[k + 1])
    # Сначала ограничиваем sigma сверху значением nu, затем ещё раз
    # выравниваем монотонность к вылету: sigma[k+1] <= nu[k+1] <= nu[k],
    # поэтому подъём до sigma[k+1] не нарушит sigma[k] <= nu[k].
    sigma_rounded = np.minimum(sigma_rounded, nu_rounded)
    for k in range(number_of_windows - 2, -1, -1):
        sigma_rounded[k] = np.maximum(
            sigma_rounded[k], sigma_rounded[k + 1]
        )
    return nu_rounded, sigma_rounded


def _forecast_for_product(
    prices_in_network: Sequence[float],
    price: float,
    minimum_capacity: float,
    rng: np.random.Generator | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Генерирует nu и sigma одного продукта по ценам и минимальной ёмкости.

    Входы:
        prices_in_network: все цены сети, включая цену продукта.
        price: цена продукта r.
        minimum_capacity: минимальная ёмкость ресурсов продукта.
        rng: отдельный numpy.random.Generator для случайного разброса;
            None — детерминированное автозаполнение без разброса.
    Выходы:
        (nu, sigma) — массивы длины K по окнам dcp3..dcp0.
    Исключения:
        ValidationError: нечисловая или отрицательная минимальная ёмкость.
    """
    if not np.isfinite(minimum_capacity) or minimum_capacity < 0.0:
        raise ValidationError(
            "Минимальная ёмкость ресурсов продукта должна быть конечным "
            f"неотрицательным числом, получено {minimum_capacity}."
        )
    if rng is not None and not isinstance(rng, np.random.Generator):
        raise ValidationError(
            "Ожидается генератор случайных чисел numpy.random.Generator, "
            f"получен объект типа {type(rng).__name__}."
        )
    relative_price = relative_price_position(prices_in_network, price)
    weights = _base_window_weights(relative_price)
    total_demand = float(config.AUTO_FORECAST_CAPACITY_SHARE) * float(
        minimum_capacity
    )

    if rng is not None:
        total_demand *= float(
            rng.uniform(
                config.AUTO_FORECAST_TOTAL_JITTER_MIN,
                config.AUTO_FORECAST_TOTAL_JITTER_MAX,
            )
        )
        window_factors = rng.uniform(
            config.AUTO_FORECAST_WINDOW_JITTER_MIN,
            config.AUTO_FORECAST_WINDOW_JITTER_MAX,
            size=_window_count(),
        )
        weights = weights * window_factors
        weights = weights / float(np.sum(weights))

    window_means = total_demand * weights
    # Накапливаем от dcp0 (последнее окно) к dcp3, чтобы nu не возрастал к вылету.
    nu = np.zeros(_window_count(), dtype=float)
    cumulative_mean = 0.0
    for k in range(_window_count() - 1, -1, -1):
        cumulative_mean += float(window_means[k])
        nu[k] = cumulative_mean
    sigma = sigma_from_nu(nu)
    return round_and_enforce_forecast(nu, sigma)


def generate_product_forecast(
    network: Network,
    price: float,
    resource_indices: Sequence[int],
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Генерирует автозаполненный прогноз для нового продукта сети.

    Цена нового продукта включается в диапазон цен сети при расчёте t.
    Ёмкость берётся минимальная среди ресурсов, которые использует продукт.

    Входы:
        network: существующая сеть (без нового продукта).
        price: цена нового продукта r.
        resource_indices: индексы ресурсов нового продукта.
        rng: отдельный Generator для случайного разброса; None — без разброса.
    Выходы:
        (nu, sigma) — массивы длины K для нового продукта.
    Исключения:
        ValidationError: пустой или неверный список ресурсов.
    """
    if len(resource_indices) == 0:
        raise ValidationError(
            "Продукт должен использовать хотя бы один ресурс: список ресурсов пуст."
        )
    capacities = np.asarray(network.C, dtype=float)
    used_capacities: list[float] = []
    for resource_index in resource_indices:
        if not 0 <= resource_index < network.num_resources:
            raise ValidationError(
                f"Ресурс с индексом {resource_index} не найден: "
                f"в сети {network.num_resources} ресурсов."
            )
        used_capacities.append(float(capacities[resource_index]))
    minimum_capacity = min(used_capacities)
    prices_in_network = list(np.asarray(network.r, dtype=float)) + [float(price)]
    return _forecast_for_product(
        prices_in_network,
        float(price),
        minimum_capacity,
        rng,
    )


def generate_forecast_for_network(
    network: Network,
    rng: np.random.Generator | None = None,
) -> DemandForecast:
    """Генерирует прогноз (nu, sigma) для всех продуктов текущей сети.

    Каждый продукт получает прогноз по тому же правилу, что и новый продукт:
    доля от минимальной ёмкости его ресурсов, веса окон по относительной цене
    и sigma = sqrt(nu) (см. sigma_from_nu). Если передан rng, для каждого
    продукта дополнительно разыгрываются множитель общего спроса и множители
    весов окон.

    Входы:
        network: проверенная сеть (ресурсы, продукты, C, r, A).
        rng: отдельный Generator для воспроизводимого разброса; None — без него.
    Выходы:
        DemandForecast с матрицами nu и sigma формы (K, n).
    Исключения:
        ValidationError: сеть некорректна или у продукта нет ресурсов.
    """
    validate_network(network)
    number_of_products = network.num_products
    number_of_windows = _window_count()
    if number_of_products == 0:
        return DemandForecast(
            nu=np.zeros((number_of_windows, 0), dtype=float),
            sigma=np.zeros((number_of_windows, 0), dtype=float),
        )

    A = np.asarray(network.A)
    prices = np.asarray(network.r, dtype=float)
    nu = np.zeros((number_of_windows, number_of_products), dtype=float)
    sigma = np.zeros((number_of_windows, number_of_products), dtype=float)
    for product_index in range(number_of_products):
        used_resources = [
            resource_index
            for resource_index in range(network.num_resources)
            if int(A[resource_index, product_index]) == 1
        ]
        product_nu, product_sigma = generate_product_forecast(
            network,
            float(prices[product_index]),
            used_resources,
            rng=rng,
        )
        nu[:, product_index] = product_nu
        sigma[:, product_index] = product_sigma
    return DemandForecast(nu=nu, sigma=sigma)


# ---------------------------------------------------------------------------
# Генерация прогноза по сценарию спроса (низкий / средний / высокий)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ScenarioForecastResult:
    """Результат генерации прогноза сети по сценарию спроса.

    Атрибуты:
        forecast: прогноз (nu, sigma) формы (K, n).
        scenario_key: ключ сценария, по которому считали (low, medium, high).
        flight_loads: загрузка каждого рейса по прогнозу (доля вместимости).
        out_of_range_flights: имена рейсов, загрузка которых с допуском
            DEMAND_SCENARIO_LOAD_TOLERANCE не попала в диапазон сценария.
        warning: текст предупреждения для интерфейса или None, если все
            рейсы попали в диапазон.
    """

    forecast: DemandForecast
    scenario_key: str
    flight_loads: tuple[float, ...]
    out_of_range_flights: tuple[str, ...]
    warning: str | None


def _resolve_scenario(scenario_key: str) -> config.DemandScenario:
    """Возвращает сценарий спроса, превращая ошибку ключа в ValidationError.

    Входы:
        scenario_key: ключ сценария (low, medium, high).
    Выходы:
        DemandScenario с границами загрузки.
    Исключения:
        ValidationError: ключ не относится ни к одному сценарию.
    """
    try:
        return config.demand_scenario(scenario_key)
    except ValueError as error:
        raise ValidationError(str(error)) from error


def _validate_scenario_seed(seed: int) -> int:
    """Проверяет, что seed — целое неотрицательное число (не bool).

    Входы:
        seed: зерно генератора numpy.
    Выходы:
        int — проверенное целое значение.
    Исключения:
        ValidationError: не целое, bool или отрицательное значение.
    """
    is_integer = isinstance(seed, (int, np.integer))
    if isinstance(seed, bool) or not is_integer or int(seed) < 0:
        raise ValidationError(
            "Seed генерации прогноза по сценарию должен быть целым "
            f"неотрицательным числом, получено {seed!r}."
        )
    return int(seed)


def _round_window_demands(window_weights: np.ndarray, total_demand: float) -> np.ndarray:
    """Раскладывает общий спрос продукта по окнам DCP целыми числами.

    Формула: window[k] = floor(total_demand * weights[k] + 0.5), то есть
    округление к ближайшему целому с половиной вверх. Если после округления
    сумма по окнам меньше 1, единица кладётся в окно с наибольшим весом:
    продукт не может остаться с нулевым прогнозом целиком.

    Входы:
        window_weights: веса окон dcp3..dcp0 (длина K, сумма 1).
        total_demand: общий спрос продукта на весь горизонт (число запросов).
    Выходы:
        np.ndarray формы (K,) — целые значения по окнам (тип float).
    """
    weights = np.asarray(window_weights, dtype=float)
    window_demands = np.floor(float(total_demand) * weights + 0.5)
    if float(np.sum(window_demands)) < 1.0:
        largest_window = int(np.argmax(weights))
        window_demands[largest_window] = 1.0
    return window_demands


def _forecast_from_window_demands(window_demands: np.ndarray) -> DemandForecast:
    """Собирает прогноз (nu, sigma) из целых оконных спросов продуктов.

    Формулы:
        nu[k][j] = сумма window_demands[m][j] по всем m >= k (накопление
            идёт с конца, от окна dcp0 к окну dcp3);
        sigma[k][j] = sqrt(nu[k][j]) без округления (см. sigma_from_nu
            при коэффициенте SIGMA_LAW_COEFFICIENT = 1.0).

    Входы:
        window_demands: матрица (K, n) оконных спросов продуктов.
    Выходы:
        DemandForecast с матрицами nu и sigma формы (K, n).
    """
    demands = np.asarray(window_demands, dtype=float)
    number_of_windows, number_of_products = demands.shape
    nu = np.zeros((number_of_windows, number_of_products), dtype=float)
    cumulative = np.zeros(number_of_products, dtype=float)
    for k in range(number_of_windows - 1, -1, -1):
        cumulative = cumulative + demands[k]
        nu[k] = cumulative
    sigma = sigma_from_nu(nu)
    return DemandForecast(nu=nu, sigma=sigma)


def flight_forecast_demand(network: Network, forecast: DemandForecast) -> np.ndarray:
    """Считает прогнозный спрос на каждый рейс в местах.

    Формула:
        demand[i] = сумма A[i][j] * nu[0][j] по всем продуктам j,
    то есть каждый запрос продукта занимает одно место на каждом рейсе,
    который этот продукт использует. nu[0][j] — спрос продукта на весь
    горизонт (самый ранний срез dcp3).

    Входы:
        network: сеть (нужна матрица A).
        forecast: прогноз спроса (нужна первая строка nu).
    Выходы:
        np.ndarray длины m — прогнозный спрос на каждый рейс.
    Исключения:
        ValidationError: сеть или прогноз не согласованы по размерам.
    """
    A = np.asarray(network.A, dtype=float)
    nu = np.asarray(forecast.nu, dtype=float)
    number_of_windows = _window_count()
    if A.shape != (network.num_resources, network.num_products):
        raise ValidationError(
            "Матрица A должна иметь форму "
            f"({network.num_resources}, {network.num_products}), получена {A.shape}."
        )
    if nu.shape != (number_of_windows, network.num_products):
        raise ValidationError(
            f"Матрица nu должна иметь форму ({number_of_windows}, "
            f"{network.num_products}), получена {nu.shape}."
        )
    total_demand = nu[0]
    return A @ total_demand


def flight_loads(network: Network, forecast: DemandForecast) -> np.ndarray:
    """Считает загрузку рейсов по прогнозу как долю вместимости.

    Формула:
        load[i] = demand[i] / C[i], где demand — flight_forecast_demand.
    Для рейса с нулевой вместимостью (C[i] = 0) загрузка равна 0.

    Входы:
        network: сеть (нужны A и C).
        forecast: прогноз спроса.
    Выходы:
        np.ndarray длины m — загрузка каждого рейса (1.0 = полная вместимость).
    Исключения:
        ValidationError: сеть или прогноз не согласованы по размерам.
    """
    demand = flight_forecast_demand(network, forecast)
    capacities = np.asarray(network.C, dtype=float)
    loads = np.zeros(len(demand), dtype=float)
    for resource_index in range(len(demand)):
        if capacities[resource_index] > 0.0:
            loads[resource_index] = demand[resource_index] / capacities[resource_index]
    return loads


def _max_load_deviation(
    loads: np.ndarray,
    target_load: float,
    capacities: np.ndarray,
) -> float:
    """Считает максимальное отклонение загрузки рейсов от целевой.

    Формула: max по рейсам с C[i] > 0 от |load[i] - target_load|.
    Рейсы с нулевой вместимостью не учитываются: их загрузка всегда 0.

    Входы:
        loads: загрузка рейсов (доля вместимости).
        target_load: целевая загрузка (середина диапазона сценария).
        capacities: вместимости рейсов C.
    Выходы:
        float — максимальное отклонение (0, если учитывать нечего).
    """
    deviation = 0.0
    for resource_index in range(len(loads)):
        if capacities[resource_index] <= 0.0:
            continue
        deviation = max(deviation, abs(float(loads[resource_index]) - target_load))
    return deviation


def _scenario_result(
    network: Network,
    forecast: DemandForecast,
    scenario: config.DemandScenario,
) -> ScenarioForecastResult:
    """Собирает результат по сценарию: загрузка рейсов, список и текст предупреждения.

    Рейс считается попавшим в сценарий, если его загрузка лежит в
    [min_load - допуск; max_load + допуск], где допуск —
    config.DEMAND_SCENARIO_LOAD_TOLERANCE.

    Входы:
        network: сеть.
        forecast: прогноз спроса.
        scenario: сценарий с границами загрузки.
    Выходы:
        ScenarioForecastResult; warning = None, если все рейсы в диапазоне.
    """
    loads = flight_loads(network, forecast)
    tolerance = float(config.DEMAND_SCENARIO_LOAD_TOLERANCE)
    out_of_range_flights: list[str] = []
    out_of_range_parts: list[str] = []
    for resource_index, resource_name in enumerate(network.resource_names):
        load = float(loads[resource_index])
        outside = (
            load < scenario.min_load - tolerance
            or load > scenario.max_load + tolerance
        )
        if outside:
            out_of_range_flights.append(resource_name)
            out_of_range_parts.append(f"«{resource_name}» ({load * 100:.1f}%)")
    warning: str | None = None
    if out_of_range_flights:
        warning = (
            "Загрузка рейсов не попала в диапазон сценария "
            f"«{config.demand_scenario_label(scenario.key)}»: "
            + ", ".join(out_of_range_parts)
            + ". Прогноз всё равно выдан: проверьте сеть или выберите другой сценарий."
        )
    return ScenarioForecastResult(
        forecast=forecast,
        scenario_key=scenario.key,
        flight_loads=tuple(float(load) for load in loads),
        out_of_range_flights=tuple(out_of_range_flights),
        warning=warning,
    )


def flights_out_of_scenario_range(
    network: Network,
    forecast: DemandForecast,
    scenario_key: str,
) -> list[str]:
    """Возвращает имена рейсов, загрузка которых вышла за диапазон сценария.

    Входы:
        network: сеть.
        forecast: прогноз спроса.
        scenario_key: ключ сценария (low, medium, high).
    Выходы:
        list[str] — имена рейсов вне диапазона (с допуском
        DEMAND_SCENARIO_LOAD_TOLERANCE); пустой список, если всё в диапазоне.
    Исключения:
        ValidationError: сеть или прогноз не согласованы, либо ключ сценария
            неизвестен.
    """
    validate_network(network)
    validate_model(network, forecast)
    scenario = _resolve_scenario(scenario_key)
    result = _scenario_result(network, forecast, scenario)
    return list(result.out_of_range_flights)


def scenario_load_warning(
    network: Network,
    forecast: DemandForecast,
    scenario_key: str,
) -> str | None:
    """Строит текст предупреждения о рейсах вне диапазона сценария.

    Нужен интерфейсу: предупреждение показывается не только после кнопки
    генерации, но и для текущего (например, демо-) прогноза.

    Входы:
        network: сеть.
        forecast: прогноз спроса.
        scenario_key: ключ сценария (low, medium, high).
    Выходы:
        str — текст предупреждения или None, если все рейсы попали в диапазон.
    Исключения:
        ValidationError: сеть или прогноз не согласованы, либо ключ сценария
            неизвестен.
    """
    validate_network(network)
    validate_model(network, forecast)
    scenario = _resolve_scenario(scenario_key)
    return _scenario_result(network, forecast, scenario).warning


def _forecast_from_totals(
    window_weights: np.ndarray,
    totals: np.ndarray,
) -> DemandForecast:
    """Собирает прогноз сети, раскладывая общий спрос продуктов по окнам.

    Входы:
        window_weights: матрица (K, n) весов окон продуктов.
        totals: массив длины n — общий спрос продуктов на горизонт.
    Выходы:
        DemandForecast с целыми окнами, nu и sigma
        (см. _forecast_from_window_demands).
    """
    number_of_windows, number_of_products = window_weights.shape
    window_demands = np.zeros((number_of_windows, number_of_products), dtype=float)
    for product_index in range(number_of_products):
        window_demands[:, product_index] = _round_window_demands(
            window_weights[:, product_index],
            float(totals[product_index]),
        )
    return _forecast_from_window_demands(window_demands)


def _mean_log_ratio_to_target(
    capacities: np.ndarray,
    demand: np.ndarray,
    resource_indices: Sequence[int],
    target_load: float,
) -> float:
    """Считает среднее по рейсам продукта ln(цель / текущий спрос рейса).

    Формула:
        среднее ln(mid_load * C[i] / demand[i]) по рейсам продукта, у которых
        цель и текущий спрос положительны.
    Ноль означает, что продукт уже даёт нужный спрос на свои рейсы;
    положительное число — спрос надо увеличить, отрицательное — уменьшить.

    Входы:
        capacities: вместимости рейсов C.
        demand: прогнозный спрос на каждый рейс (в местах).
        resource_indices: рейсы, которые занимает продукт.
        target_load: целевая загрузка (середина диапазона сценария).
    Выходы:
        float — среднее логарифмов; 0.0, если учитывать нечего.
    """
    log_ratio_sum = 0.0
    counted = 0
    for resource_index in resource_indices:
        target_demand = target_load * float(capacities[resource_index])
        current_demand = float(demand[resource_index])
        if target_demand <= 0.0 or current_demand <= 0.0:
            continue
        log_ratio_sum += float(np.log(target_demand / current_demand))
        counted += 1
    if counted == 0:
        return 0.0
    return log_ratio_sum / counted


def _polish_totals(
    network: Network,
    window_weights: np.ndarray,
    total_demands: np.ndarray,
    scenario: config.DemandScenario,
) -> DemandForecast:
    """Округляет общие спросы продуктов до целых мест и жадно их поправляет.

    Сначала общий спрос продукта округляется к ближайшему целому (половина
    вверх), но не меньше 1 места: окна DCP целые, поэтому и сумма по продукту
    целая. Затем, пока максимальное отклонение загрузки рейсов от середины
    диапазона больше DEMAND_SCENARIO_FIT_TOLERANCE, перебираются поправки
    «общий спрос одного продукта +1 или -1 место» и применяется та, что
    сильнее всего уменьшает максимальное отклонение. Если ни одна поправка
    отклонение не уменьшает, перебор останавливается: меньшее отклонение на
    целых местах недостижимо.

    Входы:
        network: сеть.
        window_weights: матрица (K, n) весов окон продуктов.
        total_demands: общие спросы продуктов до округления.
        scenario: сценарий с серединой и границами загрузки.
    Выходы:
        DemandForecast с целыми окнами и sigma = sqrt(nu).
    """
    capacities = np.asarray(network.C, dtype=float)
    target_load = scenario.mid_load
    totals = np.maximum(
        np.floor(np.asarray(total_demands, dtype=float) + 0.5),
        1.0,
    )
    forecast = _forecast_from_totals(window_weights, totals)
    deviation = _max_load_deviation(
        flight_loads(network, forecast),
        target_load,
        capacities,
    )
    for _ in range(int(config.DEMAND_SCENARIO_FIT_MAX_ITERATIONS)):
        if deviation <= float(config.DEMAND_SCENARIO_FIT_TOLERANCE):
            break
        best_deviation = deviation
        best_totals: np.ndarray | None = None
        best_forecast: DemandForecast | None = None
        for product_index in range(network.num_products):
            for delta in (1.0, -1.0):
                if totals[product_index] + delta < 1.0:
                    continue
                candidate = totals.copy()
                candidate[product_index] += delta
                candidate_forecast = _forecast_from_totals(window_weights, candidate)
                candidate_deviation = _max_load_deviation(
                    flight_loads(network, candidate_forecast),
                    target_load,
                    capacities,
                )
                if candidate_deviation < best_deviation:
                    best_deviation = candidate_deviation
                    best_totals = candidate
                    best_forecast = candidate_forecast
        if best_totals is None or best_forecast is None:
            break
        deviation = best_deviation
        totals = best_totals
        forecast = best_forecast
    return forecast


def generate_scenario_forecast(
    network: Network,
    scenario_key: str,
    seed: int,
) -> ScenarioForecastResult:
    """Генерирует прогноз спроса под выбранный сценарий загрузки рейсов.

    Алгоритм:
        1) начальные веса продуктов: w[j] = (1 / sqrt(r[j])) * U(0.8; 1.2),
           то есть дешёвые продукты получают больше спроса;
        2) веса окон продукта: ценовое правило (см. _base_window_weights),
           умноженное на U(0.8; 1.2) по каждому окну и нормированное;
        3) начальный общий спрос продукта j:
               total[j] = mid_load * min(C по рейсам j) * w[j] / W(i*),
           где i* — самый нагруженный рейс продукта j (на нём больше всего
           продуктов; при равенстве — меньшая вместимость), а W(i*) — сумма
           весов продуктов этого рейса. Так на каждом рейсе спрос сразу
           получается около середины диапазона;
        4) итерации подгонки (не больше DEMAND_SCENARIO_FIT_MAX_ITERATIONS):
           для каждого продукта j спрос умножается на
               exp( DEMAND_SCENARIO_FIT_DAMPING * среднее по рейсам j
                    ln(mid_load * C[i] / demand[i]) ),
           то есть растёт, если рейсы продукта недогружены, и уменьшается,
           если перегружены; окна снова раскладываются целыми числами
           (половина вверх), nu накапливается с конца, sigma = sqrt(nu);
        5) остановка итераций: максимальное отклонение загрузки рейсов от
           mid_load не больше DEMAND_SCENARIO_FIT_TOLERANCE; иначе после
           лимита итераций берётся лучшая найденная итерация (наименьшее
           максимальное отклонение);
        6) целые места: общие спросы продуктов округляются до целых (не меньше
           1) и жадная поправка ±1 место уменьшает максимальное отклонение
           (см. _polish_totals).

    seed задаёт воспроизводимый разброс весов (Generator создаётся здесь же,
    глобальный RNG не затрагивается). Если загрузка какого-то рейса всё же
    вышла за диапазон сценария с допуском DEMAND_SCENARIO_LOAD_TOLERANCE,
    заполняются out_of_range_flights и warning, а прогноз возвращается как есть.

    Входы:
        network: проверяемая сеть (ресурсы, продукты, C, r, A).
        scenario_key: ключ сценария (low, medium, high).
        seed: зерно генератора (целое неотрицательное число).
    Выходы:
        ScenarioForecastResult — прогноз, загрузка рейсов и предупреждение.
    Исключения:
        ValidationError: сеть некорректна, ключ сценария неизвестен или
            seed не целое неотрицательное число.
    """
    validate_network(network)
    scenario = _resolve_scenario(scenario_key)
    resolved_seed = _validate_scenario_seed(seed)

    number_of_windows = _window_count()
    number_of_products = network.num_products
    number_of_flights = network.num_resources
    if number_of_products == 0:
        empty_forecast = DemandForecast(
            nu=np.zeros((number_of_windows, 0), dtype=float),
            sigma=np.zeros((number_of_windows, 0), dtype=float),
        )
        return _scenario_result(network, empty_forecast, scenario)

    A = np.asarray(network.A, dtype=int)
    capacities = np.asarray(network.C, dtype=float)
    prices = np.asarray(network.r, dtype=float)
    rng = np.random.default_rng(resolved_seed)

    # Шаги 1-2: случайные веса продуктов и веса окон по ценовому правилу.
    product_weights = np.zeros(number_of_products, dtype=float)
    window_weights = np.zeros((number_of_windows, number_of_products), dtype=float)
    for product_index in range(number_of_products):
        relative_price = relative_price_position(prices, prices[product_index])
        base_weights = _base_window_weights(relative_price)
        window_factors = rng.uniform(
            config.DEMAND_SCENARIO_WINDOW_JITTER_MIN,
            config.DEMAND_SCENARIO_WINDOW_JITTER_MAX,
            size=number_of_windows,
        )
        weights = base_weights * window_factors
        window_weights[:, product_index] = weights / float(np.sum(weights))
        product_jitter = float(
            rng.uniform(
                config.DEMAND_SCENARIO_PRODUCT_JITTER_MIN,
                config.DEMAND_SCENARIO_PRODUCT_JITTER_MAX,
            )
        )
        product_weights[product_index] = (
            1.0 / float(np.sqrt(prices[product_index]))
        ) * product_jitter

    # Какие рейсы использует каждый продукт и сколько продуктов на каждом рейсе.
    product_resources: list[list[int]] = []
    products_on_flight = np.zeros(number_of_flights, dtype=float)
    for resource_index in range(number_of_flights):
        products_on_flight[resource_index] = float(np.sum(A[resource_index]))
    for product_index in range(number_of_products):
        product_resources.append(
            [
                resource_index
                for resource_index in range(number_of_flights)
                if int(A[resource_index, product_index]) == 1
            ]
        )

    # Шаг 3: начальный общий спрос продуктов под середину диапазона.
    totals = np.zeros(number_of_products, dtype=float)
    for product_index in range(number_of_products):
        resources_of_product = product_resources[product_index]
        busiest_flight = resources_of_product[0]
        for resource_index in resources_of_product[1:]:
            busier = (
                products_on_flight[resource_index]
                > products_on_flight[busiest_flight]
            )
            same_but_smaller = (
                products_on_flight[resource_index]
                == products_on_flight[busiest_flight]
                and capacities[resource_index] < capacities[busiest_flight]
            )
            if busier or same_but_smaller:
                busiest_flight = resource_index
        weight_sum_on_busiest = 0.0
        for other_product in range(number_of_products):
            if int(A[busiest_flight, other_product]) == 1:
                weight_sum_on_busiest += float(product_weights[other_product])
        minimum_capacity = min(
            capacities[resource_index] for resource_index in resources_of_product
        )
        totals[product_index] = (
            scenario.mid_load
            * float(minimum_capacity)
            * float(product_weights[product_index])
            / weight_sum_on_busiest
        )

    # Шаги 4-5: итеративная подгонка загрузки рейсов под середину диапазона.
    forecast = _forecast_from_totals(window_weights, totals)
    loads = flight_loads(network, forecast)
    best_forecast = forecast
    best_deviation = _max_load_deviation(loads, scenario.mid_load, capacities)
    for _ in range(int(config.DEMAND_SCENARIO_FIT_MAX_ITERATIONS)):
        if best_deviation <= float(config.DEMAND_SCENARIO_FIT_TOLERANCE):
            break
        current_demand = flight_forecast_demand(network, forecast)
        for product_index in range(number_of_products):
            # Шаг в логарифмической шкале: недогруженные рейсы продукта тянут
            # его спрос вверх, перегруженные — вниз. Шаг затухает множителем
            # DEMAND_SCENARIO_FIT_DAMPING, иначе продукты одного рейса
            # раскачивают друг друга и итерации не сходятся.
            log_ratio = _mean_log_ratio_to_target(
                capacities,
                current_demand,
                product_resources[product_index],
                scenario.mid_load,
            )
            totals[product_index] *= float(
                np.exp(float(config.DEMAND_SCENARIO_FIT_DAMPING) * log_ratio)
            )
        forecast = _forecast_from_totals(window_weights, totals)
        loads = flight_loads(network, forecast)
        deviation = _max_load_deviation(loads, scenario.mid_load, capacities)
        if deviation < best_deviation:
            best_deviation = deviation
            best_forecast = forecast

    # Шаг 6: целые общие спросы и жадная поправка на 1 место.
    best_forecast = _polish_totals(
        network,
        window_weights,
        best_forecast.nu[0],
        scenario,
    )

    return _scenario_result(network, best_forecast, scenario)


def generate_scenario_product_forecast(
    network: Network,
    price: float,
    resource_indices: Sequence[int],
    scenario_key: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Подбирает прогноз нового продукта под выбранный сценарий спроса.

    Формула общего спроса нового продукта:
        total = mid_load * min(C по рейсам продукта) / k,
    где mid_load — середина диапазона сценария, k — число продуктов на самом
    нагруженном рейсе продукта с учётом нового продукта (самый нагруженный —
    рейс с наибольшим числом продуктов; при равенстве — с меньшей
    вместимостью). Так новый продукт делит спрос рейса на середину диапазона
    поровну с уже стоящими на нём продуктами.

    Веса окон берутся по ценовому правилу без случайного разброса (дешёвые
    продукты чаще покупают раньше, дорогие — позже), окна округляются до
    целых с половиной вверх, сумма по продукту не меньше 1, nu накапливается
    с конца, sigma = sqrt(nu). Остальные продукты сети не пересчитываются.

    Входы:
        network: существующая сеть (без нового продукта).
        price: цена нового продукта r.
        resource_indices: индексы ресурсов нового продукта.
        scenario_key: ключ сценария (low, medium, high).
    Выходы:
        (nu, sigma) — массивы длины K (по срезам dcp3..dcp0) нового продукта.
    Исключения:
        ValidationError: пустой или неверный список ресурсов, неизвестный
            ключ сценария.
    """
    validate_network(network)
    scenario = _resolve_scenario(scenario_key)
    if len(resource_indices) == 0:
        raise ValidationError(
            "Продукт должен использовать хотя бы один ресурс: список ресурсов пуст."
        )
    capacities = np.asarray(network.C, dtype=float)
    used_capacities: list[float] = []
    for resource_index in resource_indices:
        if not 0 <= resource_index < network.num_resources:
            raise ValidationError(
                f"Ресурс с индексом {resource_index} не найден: "
                f"в сети {network.num_resources} ресурсов."
            )
        used_capacities.append(float(capacities[resource_index]))

    products_on_flight = np.asarray(network.A, dtype=int).sum(axis=1)
    busiest_flight = int(resource_indices[0])
    for resource_index in resource_indices[1:]:
        busier = (
            products_on_flight[resource_index]
            > products_on_flight[busiest_flight]
        )
        same_but_smaller = (
            products_on_flight[resource_index]
            == products_on_flight[busiest_flight]
            and capacities[resource_index] < capacities[busiest_flight]
        )
        if busier or same_but_smaller:
            busiest_flight = int(resource_index)
    # Новый продукт добавляет к числу продуктов самого нагруженного рейса единицу.
    products_after_adding = int(products_on_flight[busiest_flight]) + 1
    total_demand = (
        scenario.mid_load * float(min(used_capacities)) / products_after_adding
    )

    prices_in_network = list(np.asarray(network.r, dtype=float)) + [float(price)]
    relative_price = relative_price_position(prices_in_network, float(price))
    window_weights = _base_window_weights(relative_price)
    window_demands = _round_window_demands(window_weights, total_demand)
    forecast = _forecast_from_window_demands(window_demands.reshape(-1, 1))
    return forecast.nu[:, 0], forecast.sigma[:, 0]
