"""Генератор потока запросов по модели реального спроса.

Модель реального спроса в окне (k, j):
    mean_real[k][j] = k1 * mu[k][j],
    std_real[k][j]  = k2 * sqrt(mu[k][j]),
где mu — исходный оконный средний прогноз.

Для каждой ячейки (k, j) один раз разыгрывается стандартная нормальная
величина z[k][j]. Число запросов:
    N[k][j] = округление(max(0, mean_real[k][j] + std_real[k][j] * z[k][j])),
округление nearest (к ближайшему, floor(x + 0.5)), floor или round из
config. Общие z-значения делают зависимость результатов от k1 и k2
плавной при одном и том же seed.

Для каждого из N запросов равномерно выбирается целая минута внутри окна DCP.
Минуты и случайные ключи порядка берутся из дочернего Generator, полученного
через rng.spawn(1), чтобы изменение числа запросов (из-за k1 и k2) не
сдвигало поток z-значений.

Источник случайности — переданный numpy.random.Generator, а не seed: так
вызывающий код (повторы симуляции) сам управляет потоками случайных чисел
и воспроизводимостью.
"""

import math
from dataclasses import dataclass

import numpy as np

import config
from structures import DemandForecast, Request
from validation import ValidationError
from window_demand import (
    forecast_to_window_demand,
    validate_forecast_arrays,
    validate_window_demand_arrays,
    window_to_cumulative_demand,
)


@dataclass(frozen=True)
class RealDemandParams:
    """Параметры модели реального спроса.

    Атрибуты:
        k1: множитель среднего спроса (0.1..3.0).
        k2: множитель стандартного отклонения (0..10).
    """

    k1: float = config.DEFAULT_REAL_DEMAND_K1
    k2: float = config.DEFAULT_REAL_DEMAND_K2

    def validate(self) -> None:
        """Проверяет k1 и k2 через config.validate_real_demand_params.

        Входы: нет (использует поля k1 и k2).
        Выходы: None. При нарушении выбрасывает ValidationError.
        """
        try:
            config.validate_real_demand_params(self.k1, self.k2)
        except ValueError as error:
            raise ValidationError(str(error)) from error


@dataclass
class RequestStream:
    """Поток запросов одного повтора.

    Атрибуты:
        requests: список Request(product_id, minute), отсортированный по минуте.
        counts: матрица N[k][j] формы (K, n) — число запросов по окнам DCP
            и продуктам (для диагностики).
    """

    requests: list[Request]
    counts: np.ndarray


@dataclass
class DemandReplication:
    """Реализация спроса одного повтора симуляции.

    Атрибуты:
        real_forecast: реальный прогноз (nu, sigma), собранный из mean_real
            и std_real накопительно.
        requests: список запросов, отсортированный по минуте.
        request_counts: матрица N[k][j] формы (K, n) для диагностики.
    """

    real_forecast: DemandForecast
    requests: list[Request]
    request_counts: np.ndarray


def _check_rng(rng: np.random.Generator) -> None:
    """Проверяет, что передан именно объект numpy.random.Generator.

    Входы:
        rng: генератор случайных чисел.
    Выходы:
        None. При другом типе выбрасывает ValidationError.
    """
    if not isinstance(rng, np.random.Generator):
        raise ValidationError(
            "Ожидается генератор случайных чисел numpy.random.Generator, "
            f"получен объект типа {type(rng).__name__}."
        )


def _resolve_rounding_mode(rounding_mode: str | None) -> str:
    """Возвращает действующий режим округления числа запросов.

    Входы:
        rounding_mode: "nearest", "floor", "round" или None (тогда берётся
            config.REQUEST_COUNT_ROUNDING).
    Выходы:
        str — допустимое имя режима. При неизвестном режиме — ValidationError.
    """
    if rounding_mode is None:
        rounding_mode = config.REQUEST_COUNT_ROUNDING
    if rounding_mode not in config.ALLOWED_ROUNDING_MODES:
        raise ValidationError(
            f"Неизвестный режим округления числа запросов «{rounding_mode}». "
            f"Допустимые значения: {', '.join(config.ALLOWED_ROUNDING_MODES)}."
        )
    return rounding_mode


def _check_mean_and_std(mu: float, s: float) -> None:
    """Проверяет параметры окна mu и s для розыгрыша числа запросов.

    Входы:
        mu: оконный средний спрос (конечное неотрицательное число).
        s: оконное стандартное отклонение (конечное неотрицательное число).
    Выходы:
        None. При нарушении выбрасывает ValidationError.
    """
    if not np.isfinite(mu) or mu < 0.0:
        raise ValidationError(
            f"Оконный средний спрос mu должен быть конечным неотрицательным числом, "
            f"получено {mu}."
        )
    if not np.isfinite(s) or s < 0.0:
        raise ValidationError(
            f"Оконное стандартное отклонение s должно быть конечным неотрицательным "
            f"числом, получено {s}."
        )


def _round_count(value: float, rounding_mode: str) -> int:
    """Округляет неотрицательный розыгрыш спроса до целого числа запросов.

    Режимы:
        nearest — к ближайшему целому, половина вверх: floor(x + 0.5).
            Именно этот режим стоит по умолчанию, поэтому 2.5 даёт 3,
            а 0.5 даёт 1 (встроенный round() дал бы 2 и 0).
        floor — вниз: floor(x).
        round — встроенный round() Python (половина к чётному).

    Входы:
        value: розыгрыш спроса (уже усечён до неотрицательного).
        rounding_mode: "nearest", "floor" или "round".
    Выходы:
        int — число запросов N >= 0.
    """
    if rounding_mode == config.ROUNDING_FLOOR:
        return math.floor(value)
    if rounding_mode == config.ROUNDING_NEAREST:
        # Половина всегда вверх, в отличие от встроенного round().
        return math.floor(value + 0.5)
    # round — стандартное округление Python (половина к чётному).
    return round(value)


def draw_request_count(
    mu: float,
    s: float,
    rng: np.random.Generator,
    rounding_mode: str | None = None,
) -> int:
    """Разыгрывает число запросов N в одном окне для одного продукта.

    Формула: N = округление(max(0, mu + s * z)), где z ~ Normal(0, 1),
    округление floor или round (режим из аргумента или config).

    Входы:
        mu: оконный средний спрос.
        s: оконное стандартное отклонение.
        rng: генератор numpy.random.Generator.
        rounding_mode: "nearest", "floor", "round" или None (взять из config).
    Выходы:
        int — число запросов N >= 0.
    """
    _check_rng(rng)
    resolved_mode = _resolve_rounding_mode(rounding_mode)
    _check_mean_and_std(mu, s)
    if s <= 0.0:
        value = float(mu)
    else:
        value = float(mu) + float(s) * float(rng.standard_normal())
    return _round_count(max(value, 0.0), resolved_mode)


def _requests_from_real_window_demand(
    mean_real: np.ndarray,
    std_real: np.ndarray,
    z_values: np.ndarray,
    arrival_rng: np.random.Generator,
    rounding_mode: str,
) -> RequestStream:
    """Строит поток запросов по mean_real, std_real и общим z-значениям.

    Формула: N[k][j] = округление(max(0, mean_real[k][j] +
    std_real[k][j] * z_values[k][j])). Для каждого запроса из arrival_rng
    выбирается минута окна и случайный ключ порядка.

    Входы:
        mean_real, std_real: матрицы (K, n), уже проверенные.
        z_values: матрица стандартных нормальных величин (K, n).
        arrival_rng: генератор минут и ключей порядка.
        rounding_mode: "nearest", "floor" или "round".
    Выходы:
        RequestStream(requests, counts).
    """
    number_of_dcp, number_of_products = mean_real.shape
    counts = np.zeros((number_of_dcp, number_of_products), dtype=int)
    entries: list[tuple[int, float, int]] = []

    for k in range(number_of_dcp):
        window = config.DCP_WINDOWS[k]
        for j in range(number_of_products):
            raw_count = float(mean_real[k, j]) + float(std_real[k, j]) * float(
                z_values[k, j]
            )
            count = _round_count(max(raw_count, 0.0), rounding_mode)
            counts[k, j] = count
            for _ in range(count):
                minute = int(
                    arrival_rng.integers(
                        window.start_minute, window.end_minute_exclusive
                    )
                )
                tie_key = float(arrival_rng.random())
                entries.append((minute, tie_key, j))

    entries.sort(key=lambda entry: (entry[0], entry[1]))
    requests = [
        Request(product_id=product_id, minute=minute)
        for minute, _, product_id in entries
    ]
    return RequestStream(requests=requests, counts=counts)


def generate_requests_from_shared_z(
    mean_real: np.ndarray,
    std_real: np.ndarray,
    z_values: np.ndarray,
    arrival_rng: np.random.Generator,
    rounding_mode: str | None = None,
) -> RequestStream:
    """Строит поток запросов по готовым параметрам и общим z-значениям.

    Входы:
        mean_real, std_real: матрицы оконного спроса (K, n).
        z_values: матрица стандартных нормальных величин (K, n).
        arrival_rng: генератор минут и ключей порядка.
        rounding_mode: "nearest", "floor", "round" или None (взять из config).
    Выходы:
        RequestStream(requests, counts).
    Исключения:
        ValidationError: неверные формы/значения или генератор.
    """
    _check_rng(arrival_rng)
    resolved_mode = _resolve_rounding_mode(rounding_mode)
    mean_array, std_array = validate_window_demand_arrays(mean_real, std_real)
    z_array = np.asarray(z_values, dtype=float)
    if z_array.shape != mean_array.shape:
        raise ValidationError(
            f"Матрица z-значений должна иметь форму {mean_array.shape}, "
            f"получена {z_array.shape}."
        )
    if not np.all(np.isfinite(z_array)):
        raise ValidationError("Матрица z-значений содержит nan или бесконечность.")
    return _requests_from_real_window_demand(
        mean_array, std_array, z_array, arrival_rng, resolved_mode
    )


def generate_requests_from_window_demand(
    mu: np.ndarray,
    s: np.ndarray,
    rng: np.random.Generator,
    rounding_mode: str | None = None,
) -> RequestStream:
    """Строит поток запросов по оконным среднему mu и отклонению s.

    Общие z-значения разыгрываются один раз из rng, а минуты и ключи порядка —
    из дочернего генератора rng.spawn(1)[0].

    Входы:
        mu, s: матрицы оконного спроса формы (K, n).
        rng: генератор numpy.random.Generator.
        rounding_mode: "nearest", "floor", "round" или None (взять из config).
    Выходы:
        RequestStream(requests, counts).
    """
    _check_rng(rng)
    resolved_mode = _resolve_rounding_mode(rounding_mode)
    mu_array, s_array = validate_window_demand_arrays(mu, s)
    z_values = rng.standard_normal(mu_array.shape)
    arrival_rng = rng.spawn(1)[0]
    return _requests_from_real_window_demand(
        mu_array, s_array, z_values, arrival_rng, resolved_mode
    )


def generate_request_stream(
    forecast: DemandForecast,
    rng: np.random.Generator,
    rounding_mode: str | None = None,
    k1: float = config.DEFAULT_REAL_DEMAND_K1,
    k2: float = config.DEFAULT_REAL_DEMAND_K2,
) -> RequestStream:
    """Строит поток запросов по исходному прогнозу без ошибки e.

    Из прогноза берётся только оконное среднее mu; реальный спрос строится
    по формулам mean_real = k1 * mu и std_real = k2 * sqrt(mu), затем
    разыгрываются общие z-значения и минуты запросов.

    Входы:
        forecast: прогноз спроса (nu, sigma).
        rng: генератор numpy.random.Generator.
        rounding_mode: "nearest", "floor", "round" или None (взять из config).
        k1: множитель среднего спроса.
        k2: множитель стандартного отклонения.
    Выходы:
        RequestStream(requests, counts).
    """
    _check_rng(rng)
    resolved_mode = _resolve_rounding_mode(rounding_mode)
    try:
        config.validate_real_demand_params(k1, k2)
    except ValueError as error:
        raise ValidationError(str(error)) from error
    nu, sigma = validate_forecast_arrays(forecast.nu, forecast.sigma)
    mu, _ = forecast_to_window_demand(nu, sigma)
    mean_real = float(k1) * mu
    std_real = float(k2) * np.sqrt(mu)
    z_values = rng.standard_normal(mu.shape)
    arrival_rng = rng.spawn(1)[0]
    return _requests_from_real_window_demand(
        mean_real, std_real, z_values, arrival_rng, resolved_mode
    )


def generate_replication_demand(
    forecast: DemandForecast,
    rng: np.random.Generator,
    demand_params: RealDemandParams | None = None,
) -> DemandReplication:
    """Генерирует спрос одного повтора по модели реального спроса.

    Шаги:
        1) из прогноза берётся оконное среднее mu = nu[k] − nu[k+1];
        2) считаются mean_real = k1 * mu и std_real = k2 * sqrt(mu);
        3) из rng разыгрываются общие z-значения формы (K, n);
        4) минуты и ключи порядка берутся из дочернего rng.spawn(1)[0];
        5) real_forecast собирается из mean_real и std_real накопительно.

    Важно: реальный спрос влияет только на поток запросов (блок 2). Блок 1
    (лимиты бронирования) везде использует исходный прогноз forecast.

    Входы:
        forecast: исходный прогноз спроса из таблицы.
        rng: генератор numpy.random.Generator для z-значений и минут.
        demand_params: k1 и k2; None — значения по умолчанию из config.
    Выходы:
        DemandReplication(real_forecast, requests, request_counts).
    """
    _check_rng(rng)
    params = RealDemandParams() if demand_params is None else demand_params
    if not isinstance(params, RealDemandParams):
        raise ValidationError(
            "Ожидается RealDemandParams или None, "
            f"получено {params!r}."
        )
    params.validate()
    nu, sigma = validate_forecast_arrays(forecast.nu, forecast.sigma)
    mu, _s = forecast_to_window_demand(nu, sigma)
    mean_real = float(params.k1) * mu
    std_real = float(params.k2) * np.sqrt(mu)
    # z-значения разыгрываются всегда, даже при k2 = 0: так поток
    # случайности не зависит от k2 и чувствительность плавная.
    z_values = rng.standard_normal(mu.shape)
    arrival_rng = rng.spawn(1)[0]
    resolved_mode = _resolve_rounding_mode(None)
    stream = _requests_from_real_window_demand(
        mean_real, std_real, z_values, arrival_rng, resolved_mode
    )
    real_nu, real_sigma = window_to_cumulative_demand(mean_real, std_real)
    real_forecast = DemandForecast(nu=real_nu, sigma=real_sigma)

    return DemandReplication(
        real_forecast=real_forecast,
        requests=stream.requests,
        request_counts=stream.counts,
    )