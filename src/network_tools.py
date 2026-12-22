"""Вспомогательные функции для изменения сети и генерации случайной сети.

Все функции изменения сети работают по одному принципу: собирают новые
массивы A, C, r, nu, sigma, проверяют получившуюся модель целиком и только
потом записывают изменения в исходные объекты. Если проверка не прошла,
модель остаётся прежней.
"""

from collections.abc import Sequence

import numpy as np

import config
from forecast_generation import generate_product_forecast
from structures import DemandForecast, Network
from validation import ValidationError, validate_model


def add_resource(
    network: Network,
    forecast: DemandForecast,
    capacity: int,
    name: str | None = None,
) -> None:
    """Добавляет новый ресурс в конец списка ресурсов.

    Пересобирает C (добавляет ёмкость) и A (добавляет строку из нулей:
    ни один существующий продукт новый ресурс не использует). Прогноз спроса
    не меняется, потому что число продуктов то же.

    Входы:
        network: сеть, изменяется на месте.
        forecast: прогноз спроса (проверяется на согласованность с сетью).
        capacity: ёмкость нового ресурса (целое неотрицательное число).
        name: имя ресурса; если None, берётся «Ресурс k».
    Выходы:
        None.
    """
    if name is None:
        name = f"Ресурс {network.num_resources + 1}"

    new_C = np.append(np.asarray(network.C), capacity)
    zero_row = np.zeros((1, network.num_products), dtype=int)
    new_A = np.vstack([np.asarray(network.A), zero_row])
    new_names = list(network.resource_names) + [name]

    candidate = Network(
        resource_names=new_names,
        product_names=list(network.product_names),
        C=new_C,
        r=network.r,
        A=new_A,
    )
    validate_model(candidate, forecast)

    network.resource_names = new_names
    network.C = new_C
    network.A = new_A


def remove_resource(
    network: Network,
    forecast: DemandForecast,
    resource_index: int,
) -> None:
    """Удаляет ресурс по индексу и согласованно пересобирает C и A.

    Если какой-то продукт использует только этот ресурс, удаление запрещено:
    иначе у продукта не останется ни одного ресурса. В этом случае
    выбрасывается ValidationError, а модель не меняется.

    Входы:
        network: сеть, изменяется на месте.
        forecast: прогноз спроса (проверяется на согласованность с сетью).
        resource_index: индекс удаляемого ресурса (0..m-1).
    Выходы:
        None.
    """
    m = network.num_resources
    if not 0 <= resource_index < m:
        raise ValidationError(
            f"Ресурс с индексом {resource_index} не найден: в сети {m} ресурсов."
        )

    A = np.asarray(network.A)
    for j in range(network.num_products):
        if A[resource_index, j] == 1 and int(np.sum(A[:, j])) == 1:
            raise ValidationError(
                f"Нельзя удалить ресурс «{network.resource_names[resource_index]}»: "
                f"продукт «{network.product_names[j]}» использует только его. "
                f"Сначала удалите этот продукт или добавьте ему другой ресурс."
            )

    new_A = np.delete(A, resource_index, axis=0)
    new_C = np.delete(np.asarray(network.C), resource_index)
    new_names = list(network.resource_names)
    new_names.pop(resource_index)

    candidate = Network(
        resource_names=new_names,
        product_names=list(network.product_names),
        C=new_C,
        r=network.r,
        A=new_A,
    )
    validate_model(candidate, forecast)

    network.resource_names = new_names
    network.C = new_C
    network.A = new_A


def add_product(
    network: Network,
    forecast: DemandForecast,
    price: float,
    resource_indices: Sequence[int],
    name: str | None = None,
    nu: Sequence[float] | None = None,
    sigma: Sequence[float] | None = None,
) -> None:
    """Добавляет новый продукт с ценой, набором ресурсов и прогнозом спроса.

    Пересобирает r (добавляет цену), A (добавляет столбец с единицами на
    выбранных ресурсах), nu и sigma (добавляют по столбцу прогноза).

    Входы:
        network: сеть, изменяется на месте.
        forecast: прогноз спроса, изменяется на месте.
        price: цена нового продукта r[j] (число больше 0).
        resource_indices: индексы ресурсов, которые использует продукт
            (хотя бы один, индексы от 0 до m-1).
        name: имя продукта; если None, берётся «Продукт k».
        nu: средний спрос продукта по срезам DCP (длина K); если None
            вместе с sigma, прогноз генерируется автоматически по правилу
            автозаполнения (см. forecast_generation).
        sigma: стандартное отклонение по срезам DCP (длина K); если None
            вместе с nu, генерируется автоматически вместе с nu.
    Выходы:
        None.
    """
    if name is None:
        name = f"Продукт {network.num_products + 1}"
    if len(resource_indices) == 0:
        raise ValidationError(
            "Продукт должен использовать хотя бы один ресурс: список ресурсов пуст."
        )

    m = network.num_resources
    resource_column = np.zeros(m, dtype=int)
    for resource_index in resource_indices:
        if not 0 <= resource_index < m:
            raise ValidationError(
                f"Ресурс с индексом {resource_index} не найден: в сети {m} ресурсов."
            )
        resource_column[resource_index] = 1

    number_of_dcp = len(config.DCP_NAMES)
    if nu is None and sigma is None:
        # Новый продукт получает осмысленный прогноз, а уже существующие
        # продукты не пересчитываются: их столбцы остаются прежними.
        generated_nu, generated_sigma = generate_product_forecast(
            network, price, resource_indices
        )
        nu_column = generated_nu
        sigma_column = generated_sigma
    else:
        if nu is None:
            nu_column = np.zeros(number_of_dcp)
        else:
            nu_column = np.asarray(nu, dtype=float)
            if nu_column.shape != (number_of_dcp,):
                raise ValidationError(
                    f"Прогноз nu нового продукта должен содержать {number_of_dcp} "
                    f"значения (по срезам DCP), получена форма {nu_column.shape}."
                )
        if sigma is None:
            sigma_column = np.zeros(number_of_dcp)
        else:
            sigma_column = np.asarray(sigma, dtype=float)
            if sigma_column.shape != (number_of_dcp,):
                raise ValidationError(
                    f"Прогноз sigma нового продукта должен содержать {number_of_dcp} "
                    f"значения (по срезам DCP), получена форма {sigma_column.shape}."
                )

    new_r = np.append(np.asarray(network.r), price)
    new_A = np.column_stack([np.asarray(network.A), resource_column])
    new_nu = np.column_stack([np.asarray(forecast.nu), nu_column])
    new_sigma = np.column_stack([np.asarray(forecast.sigma), sigma_column])
    new_product_names = list(network.product_names) + [name]

    candidate_network = Network(
        resource_names=list(network.resource_names),
        product_names=new_product_names,
        C=network.C,
        r=new_r,
        A=new_A,
    )
    candidate_forecast = DemandForecast(nu=new_nu, sigma=new_sigma)
    validate_model(candidate_network, candidate_forecast)

    network.product_names = new_product_names
    network.r = new_r
    network.A = new_A
    forecast.nu = new_nu
    forecast.sigma = new_sigma


def remove_product(
    network: Network,
    forecast: DemandForecast,
    product_index: int,
) -> None:
    """Удаляет продукт по индексу и согласованно пересобирает r, A, nu, sigma.

    Входы:
        network: сеть, изменяется на месте.
        forecast: прогноз спроса, изменяется на месте.
        product_index: индекс удаляемого продукта (0..n-1).
    Выходы:
        None.
    """
    n = network.num_products
    if not 0 <= product_index < n:
        raise ValidationError(
            f"Продукт с индексом {product_index} не найден: в сети {n} продуктов."
        )

    new_A = np.delete(np.asarray(network.A), product_index, axis=1)
    new_r = np.delete(np.asarray(network.r), product_index)
    new_nu = np.delete(np.asarray(forecast.nu), product_index, axis=1)
    new_sigma = np.delete(np.asarray(forecast.sigma), product_index, axis=1)
    new_product_names = list(network.product_names)
    new_product_names.pop(product_index)

    candidate_network = Network(
        resource_names=list(network.resource_names),
        product_names=new_product_names,
        C=network.C,
        r=new_r,
        A=new_A,
    )
    candidate_forecast = DemandForecast(nu=new_nu, sigma=new_sigma)
    validate_model(candidate_network, candidate_forecast)

    network.product_names = new_product_names
    network.r = new_r
    network.A = new_A
    forecast.nu = new_nu
    forecast.sigma = new_sigma



def generate_random_network(
    seed: int | None = None,
    num_resources: int | None = None,
    num_products: int | None = None,
) -> tuple[Network, DemandForecast]:
    """Генерирует случайную корректную сеть с согласованным прогнозом спроса.

    Размеры сети и параметры берутся из констант config.RANDOM_NETWORK_*.
    У каждого продукта гарантированно есть хотя бы один ресурс. Спрос по окнам
    DCP генерируется положительным, а затем накапливается от последнего среза
    к первому, поэтому nu и sigma не возрастают при движении к вылету.

    Входы:
        seed: зерно генератора numpy для воспроизводимости (может быть None).
        num_resources: число ресурсов m; если None — случайное из диапазона.
        num_products: число продуктов n; если None — случайное из диапазона.
    Выходы:
        (network, forecast): сеть и прогноз спроса.
    """
    rng = np.random.default_rng(seed)

    if num_resources is None:
        low = config.RANDOM_NETWORK_MIN_RESOURCES
        high = config.RANDOM_NETWORK_MAX_RESOURCES
        num_resources = int(rng.integers(low, high + 1))
    elif num_resources < 1:
        raise ValidationError(
            f"Число ресурсов должно быть не меньше 1, получено {num_resources}."
        )

    if num_products is None:
        low = config.RANDOM_NETWORK_MIN_PRODUCTS
        high = config.RANDOM_NETWORK_MAX_PRODUCTS
        num_products = int(rng.integers(low, high + 1))
    elif num_products < 1:
        raise ValidationError(
            f"Число продуктов должно быть не меньше 1, получено {num_products}."
        )

    resource_names = [f"Ресурс {i + 1}" for i in range(num_resources)]
    product_names = [f"Продукт {j + 1}" for j in range(num_products)]

    C = rng.integers(
        config.RANDOM_NETWORK_MIN_CAPACITY,
        config.RANDOM_NETWORK_MAX_CAPACITY + 1,
        size=num_resources,
    ).astype(int)
    r = rng.integers(
        config.RANDOM_NETWORK_MIN_PRICE,
        config.RANDOM_NETWORK_MAX_PRICE + 1,
        size=num_products,
    ).astype(float)

    A = np.zeros((num_resources, num_products), dtype=int)
    for j in range(num_products):
        used = rng.random(num_resources) < config.RANDOM_NETWORK_RESOURCE_PROBABILITY
        if not np.any(used):
            # Продукт без ресурсов недопустим, поэтому включаем случайный ресурс.
            used[int(rng.integers(0, num_resources))] = True
        A[:, j] = used.astype(int)

    number_of_dcp = len(config.DCP_NAMES)
    window_mu = rng.uniform(
        config.RANDOM_NETWORK_MIN_WINDOW_MEAN,
        config.RANDOM_NETWORK_MAX_WINDOW_MEAN,
        size=(number_of_dcp, num_products),
    )
    sigma_ratio = rng.uniform(
        config.RANDOM_NETWORK_MIN_SIGMA_RATIO,
        config.RANDOM_NETWORK_MAX_SIGMA_RATIO,
        size=(number_of_dcp, num_products),
    )
    window_sigma = window_mu * sigma_ratio

    # Накапливаем от dcp0 (последний срез) к dcp3, чтобы nu[k] >= nu[k+1]
    # и sigma[k]^2 - sigma[k+1]^2 = window_sigma[k]^2 >= 0.
    nu = np.zeros((number_of_dcp, num_products))
    sigma = np.zeros((number_of_dcp, num_products))
    cumulative_nu = np.zeros(num_products)
    cumulative_variance = np.zeros(num_products)
    for k in range(number_of_dcp - 1, -1, -1):
        cumulative_nu = cumulative_nu + window_mu[k]
        cumulative_variance = cumulative_variance + window_sigma[k] ** 2
        nu[k] = cumulative_nu
        sigma[k] = np.sqrt(cumulative_variance)

    network = Network(
        resource_names=resource_names,
        product_names=product_names,
        C=C,
        r=r,
        A=A,
    )
    forecast = DemandForecast(nu=nu, sigma=sigma)
    validate_model(network, forecast)
    return network, forecast

