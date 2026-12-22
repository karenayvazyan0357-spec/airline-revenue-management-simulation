"""Демонстрационные сети авиакомпании.

В модуле две сети.

1. build_demo_model — демо-сеть. Интерфейс загружает её при
   старте и по кнопке «Загрузить демо-сеть»:
   - рейсы TLL — LED (50 мест) и LED — SVO (70 мест);
   - шесть продуктов: Full и Sale на каждом участке и на стыковке;
   - матрица принадлежности A: продукты участков занимают один рейс,
     стыковочные продукты — оба рейса;
   - оконный средний спрос mu задан таблицей ниже.
2. build_synthetic_demo_model — прежняя синтетическая сеть
   (3 ресурса, 6 продуктов, ёмкости 140/120/110, суммарный спрос примерно
   1,2 от суммарной ёмкости). Оставлена для тестов ядра.

Обозначения модели: C — ёмкости рейсов, r — цены продуктов, A — матрица
принадлежности (строки — рейсы, столбцы — продукты), nu и sigma —
накопленный спрос по срезам DCP.
"""

import numpy as np

from forecast_generation import round_and_enforce_forecast, sigma_from_nu
from structures import DemandForecast, Network
from validation import validate_model

# ---------------------------------------------------------------------------
# Демо-сеть (загружается в интерфейсе по умолчанию)
# ---------------------------------------------------------------------------
DEMO_RESOURCE_NAMES: tuple[str, ...] = ("TLL — LED", "LED — SVO")
DEMO_CAPACITIES: tuple[int, ...] = (50, 70)

# Продукты в порядке столбцов матрицы A: Full и Sale на первом участке,
# Full и Sale на втором участке, затем Full и Sale на стыковке.
DEMO_PRODUCT_NAMES: tuple[str, ...] = (
    "TLL-LED Full",
    "TLL-LED Sale",
    "LED-SVO Full",
    "LED-SVO Sale",
    "TLL-LED-SVO Full",
    "TLL-LED-SVO Sale",
)
DEMO_PRICES: tuple[float, ...] = (40.0, 24.0, 70.0, 42.0, 100.0, 60.0)

# Матрица принадлежности A формы (m, n): строки — рейсы, столбцы — продукты.
# Столбцы 4 и 5 — стыковочные продукты, они занимают оба рейса.
DEMO_INCIDENCE: tuple[tuple[int, ...], ...] = (
    (1, 1, 0, 0, 1, 1),
    (0, 0, 1, 1, 1, 1),
)

# Оконный средний спрос mu демо-сети: строки — окна DCP в
# хронологическом порядке (dcp3 -> dcp0), столбцы — продукты в порядке
# DEMO_PRODUCT_NAMES. По продуктам таблица читается так:
#   «TLL-LED Full»: 1, 3, 5, 6;      «TLL-LED Sale»: 10, 8, 4, 3;
#   «LED-SVO Full»: 4, 6, 9, 11;     «LED-SVO Sale»: 18, 12, 6, 4;
#   «TLL-LED-SVO Full»: 0, 1, 4, 5;  «TLL-LED-SVO Sale»: 8, 6, 4, 4.
DEMO_WINDOW_MEAN: tuple[tuple[float, ...], ...] = (
    (1.0, 10.0, 4.0, 18.0, 0.0, 8.0),   # dcp3: 90–21 сутки до вылета
    (3.0, 8.0, 6.0, 12.0, 1.0, 6.0),    # dcp2: 20–7 суток до вылета
    (5.0, 4.0, 9.0, 6.0, 4.0, 4.0),     # dcp1: 6–1 сутки до вылета
    (6.0, 3.0, 11.0, 4.0, 5.0, 4.0),    # dcp0: последние 24 часа
)


def _cumulative_mean_from_windows(window_mean: np.ndarray) -> np.ndarray:
    """Переводит оконный средний спрос в накопленный по срезам nu.

    Формула: nu[k] = сумма window_mean[m] по всем m >= k. Суммирование идёт
    с конца (от последнего окна dcp0 к первому dcp3), поэтому nu не
    возрастает при движении к вылету.

    Входы:
        window_mean: матрица (K, n) оконного среднего спроса.
    Выходы:
        np.ndarray формы (K, n): накопленный средний спрос по срезам.
    """
    number_of_dcp, number_of_products = window_mean.shape
    nu = np.zeros((number_of_dcp, number_of_products), dtype=float)
    cumulative_mean = np.zeros(number_of_products, dtype=float)
    for k in range(number_of_dcp - 1, -1, -1):
        cumulative_mean = cumulative_mean + window_mean[k]
        nu[k] = cumulative_mean
    return nu


def build_demo_model() -> tuple[Network, DemandForecast]:
    """Собирает демо-сеть и прогноз спроса по ней.

    Накопленный средний спрос nu получается из DEMO_WINDOW_MEAN
    накоплением с конца. Стандартное отклонение берётся по закону
    sigma = sqrt(nu) без округления: накопленная дисперсия прогноза тогда
    в точности равна nu. Например, у продукта «TLL-LED-SVO Sale» окна
    8, 6, 4, 4 дают nu = 22, 14, 8, 4.

    Входов нет.
    Возвращает:
        (network, forecast): демо-сеть и прогноз спроса.
    """
    window_mean = np.asarray(DEMO_WINDOW_MEAN, dtype=float)
    nu = _cumulative_mean_from_windows(window_mean)
    sigma = np.sqrt(nu)

    network = Network(
        resource_names=list(DEMO_RESOURCE_NAMES),
        product_names=list(DEMO_PRODUCT_NAMES),
        C=np.asarray(DEMO_CAPACITIES, dtype=int),
        r=np.asarray(DEMO_PRICES, dtype=float),
        A=np.asarray(DEMO_INCIDENCE, dtype=int),
    )
    forecast = DemandForecast(nu=nu, sigma=sigma)
    validate_model(network, forecast)
    return network, forecast


# ---------------------------------------------------------------------------
# Синтетическая сеть (оставлена для тестов ядра)
# ---------------------------------------------------------------------------
# Числа подобраны вручную, чтобы:
#     - было 6 продуктов и 3 ресурса: два рейса и отдельный рейс C;
#     - продукт «A+B: стыковка» использует сразу два ресурса;
#     - ёмкости ресурсов около 100-150 мест;
#     - цены лежат в диапазоне от 80 до 500;
#     - суммарный прогнозный спрос составлял примерно 1,1-1,3 от суммарной
#       ёмкости (загрузка напряжённая, но не абсурдная);
#     - дешёвые продукты приходят в основном в начале продаж (dcp3), а дорогие —
#       ближе к вылету (dcp1, dcp0), что типично для авиации: тогда FCFS
#       распродаёт места дёшево и заметно проигрывает методам с лимитами.
SYNTHETIC_DEMO_RESOURCE_NAMES: tuple[str, ...] = (
    "Рейс A: Москва — Казань",
    "Рейс B: Казань — Екатеринбург",
    "Рейс C: Москва — Сочи",
)
SYNTHETIC_DEMO_CAPACITIES: tuple[int, ...] = (140, 120, 110)

# Продукты в порядке столбцов матрицы A:
# 0 — A бизнес, 1 — A эконом, 2 — B бизнес, 3 — B эконом,
# 4 — стыковка A+B, 5 — C эконом.
SYNTHETIC_DEMO_PRODUCT_NAMES: tuple[str, ...] = (
    "A: Москва — Казань, бизнес",
    "A: Москва — Казань, эконом",
    "B: Казань — Екатеринбург, бизнес",
    "B: Казань — Екатеринбург, эконом",
    "A+B: Москва — Екатеринбург, стыковка",
    "C: Москва — Сочи, эконом",
)
SYNTHETIC_DEMO_PRICES: tuple[float, ...] = (
    480.0,
    210.0,
    440.0,
    170.0,
    500.0,
    80.0,
)

# Матрица инцидентности A формы (m, n): строки — ресурсы, столбцы — продукты.
SYNTHETIC_DEMO_INCIDENCE: tuple[tuple[int, ...], ...] = (
    (1, 1, 0, 0, 1, 0),
    (0, 0, 1, 1, 1, 0),
    (0, 0, 0, 0, 0, 1),
)

# Средний спрос по окнам DCP в хронологическом порядке (dcp3 -> dcp0),
# строки — окна, столбцы — продукты. Дорогие продукты (бизнес, стыковка)
# смещены к концу продаж, дешёвые экономы — к началу.
# Суммарный спрос: 40 + 110 + 32 + 100 + 24 + 135 = 441 запрос,
# суммарная ёмкость 140 + 120 + 110 = 370 мест, отношение около 1,19.
SYNTHETIC_DEMO_WINDOW_MEAN: tuple[tuple[float, ...], ...] = (
    (1.0, 78.0, 1.0, 70.0, 1.0, 95.0),    # dcp3: 90-21 суток до вылета
    (4.0, 18.0, 3.0, 16.0, 3.0, 22.0),    # dcp2: 20-7 суток до вылета
    (15.0, 10.0, 12.0, 10.0, 8.0, 12.0),  # dcp1: 6-1 сутки до вылета
    (20.0, 4.0, 16.0, 4.0, 12.0, 6.0),    # dcp0: последние 24 часа
)


def build_synthetic_demo_model() -> tuple[Network, DemandForecast]:
    """Собирает синтетическую демо-сеть и согласованный прогноз.

    Оконный средний спрос SYNTHETIC_DEMO_WINDOW_MEAN накапливается от
    последнего окна (dcp0) к первому (dcp3), поэтому nu не возрастает при
    движении к вылету. Стандартное отклонение sigma считается по закону
    sigma = sqrt(nu) (см. sigma_from_nu) и округляется до двух знаков
    вместе с nu (round_and_enforce_forecast).

    Входов нет.
    Возвращает:
        (network, forecast): синтетическая сеть и прогноз спроса.
    """
    window_mean = np.asarray(SYNTHETIC_DEMO_WINDOW_MEAN, dtype=float)
    nu = _cumulative_mean_from_windows(window_mean)
    nu, sigma = round_and_enforce_forecast(nu, sigma_from_nu(nu))

    network = Network(
        resource_names=list(SYNTHETIC_DEMO_RESOURCE_NAMES),
        product_names=list(SYNTHETIC_DEMO_PRODUCT_NAMES),
        C=np.asarray(SYNTHETIC_DEMO_CAPACITIES, dtype=int),
        r=np.asarray(SYNTHETIC_DEMO_PRICES, dtype=float),
        A=np.asarray(SYNTHETIC_DEMO_INCIDENCE, dtype=int),
    )
    forecast = DemandForecast(nu=nu, sigma=sigma)
    validate_model(network, forecast)
    return network, forecast

