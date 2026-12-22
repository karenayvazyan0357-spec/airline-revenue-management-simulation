"""Оконный спрос из прогноза по срезам DCP (блок 2).

Срезы DCP идут в хронологическом порядке config.DCP_NAMES (dcp3 -> dcp0).
Прогноз (nu[k], sigma[k]) задан на весь оставшийся от среза k период,
поэтому спрос именно внутри окна k получается разностями:

    mu[k] = nu[k] - nu[k+1],
    s[k]^2 = sigma[k]^2 - sigma[k+1]^2,
    для последнего окна dcp0: mu = nu[dcp0], s = sigma[dcp0].

Обратная пересборка накапливает окна от последнего к первому:

    nu[k] = sum_{j >= k} mu[j],
    sigma[k]^2 = sum_{j >= k} s[j]^2.
"""

import math

import numpy as np

import config
from validation import ValidationError


def validate_forecast_arrays(
    nu: np.ndarray,
    sigma: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Проверяет массивы прогноза nu и sigma и приводит их к float.

    Входы:
        nu: матрица среднего спроса формы (K, n), где K = len(config.DCP_NAMES)
            — число срезов DCP, n — число продуктов.
        sigma: матрица стандартного отклонения той же формы.
    Выходы:
        (nu, sigma) как массивы float. При нарушении формы или значений
        выбрасывает ValidationError с сообщением на русском.
    """
    nu_array = np.asarray(nu, dtype=float)
    sigma_array = np.asarray(sigma, dtype=float)
    number_of_dcp = len(config.DCP_NAMES)

    if nu_array.ndim != 2:
        raise ValidationError(
            f"Прогноз nu должен быть двумерной матрицей (срезы DCP на продукты), "
            f"получена форма {nu_array.shape}."
        )
    if sigma_array.ndim != 2:
        raise ValidationError(
            f"Прогноз sigma должен быть двумерной матрицей (срезы DCP на продукты), "
            f"получена форма {sigma_array.shape}."
        )
    if nu_array.shape != sigma_array.shape:
        raise ValidationError(
            f"Размеры прогнозов не согласованы: у nu форма {nu_array.shape}, "
            f"у sigma форма {sigma_array.shape}."
        )
    if nu_array.shape[0] != number_of_dcp:
        raise ValidationError(
            f"В прогнозе должно быть {number_of_dcp} строк (по одному срезу DCP), "
            f"получено {nu_array.shape[0]}."
        )

    number_of_products = nu_array.shape[1]
    for k in range(number_of_dcp):
        dcp_name = config.DCP_NAMES[k]
        for j in range(number_of_products):
            nu_value = nu_array[k, j]
            if not np.isfinite(nu_value) or nu_value < 0.0:
                raise ValidationError(
                    f"Средний спрос nu должен быть конечным неотрицательным числом: "
                    f"у продукта с индексом {j} nu[{dcp_name}] = {nu_value}."
                )
            sigma_value = sigma_array[k, j]
            if not np.isfinite(sigma_value) or sigma_value < 0.0:
                raise ValidationError(
                    f"Стандартное отклонение sigma должно быть конечным неотрицательным "
                    f"числом: у продукта с индексом {j} sigma[{dcp_name}] = {sigma_value}."
                )

    return nu_array, sigma_array


def validate_window_demand_arrays(
    mu: np.ndarray,
    s: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Проверяет массивы оконного спроса mu и s и приводит их к float.

    Входы:
        mu: матрица оконного среднего спроса формы (K, n).
        s: матрица оконного стандартного отклонения той же формы.
    Выходы:
        (mu, s) как массивы float. При нарушении формы или значений
        выбрасывает ValidationError.
    """
    mu_array = np.asarray(mu, dtype=float)
    s_array = np.asarray(s, dtype=float)
    number_of_dcp = len(config.DCP_NAMES)

    if mu_array.ndim != 2 or s_array.ndim != 2:
        raise ValidationError(
            f"Оконный спрос mu и s должен быть двумерными матрицами (срезы DCP на продукты), "
            f"получены формы {mu_array.shape} и {s_array.shape}."
        )
    if mu_array.shape != s_array.shape:
        raise ValidationError(
            f"Размеры оконного спроса не согласованы: у mu форма {mu_array.shape}, "
            f"у s форма {s_array.shape}."
        )
    if mu_array.shape[0] != number_of_dcp:
        raise ValidationError(
            f"В оконном спросе должно быть {number_of_dcp} строк (по одному срезу DCP), "
            f"получено {mu_array.shape[0]}."
        )

    number_of_products = mu_array.shape[1]
    for k in range(number_of_dcp):
        dcp_name = config.DCP_NAMES[k]
        for j in range(number_of_products):
            mu_value = mu_array[k, j]
            if not np.isfinite(mu_value) or mu_value < 0.0:
                raise ValidationError(
                    f"Оконный средний спрос mu должен быть конечным неотрицательным числом: "
                    f"у продукта с индексом {j} mu[{dcp_name}] = {mu_value}."
                )
            s_value = s_array[k, j]
            if not np.isfinite(s_value) or s_value < 0.0:
                raise ValidationError(
                    f"Оконное стандартное отклонение s должно быть конечным неотрицательным "
                    f"числом: у продукта с индексом {j} s[{dcp_name}] = {s_value}."
                )

    return mu_array, s_array


def forecast_to_window_demand(
    nu: np.ndarray,
    sigma: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Переводит прогноз по срезам DCP в оконный спрос (mu, s).

    Формулы (индексы идут в хронологическом порядке config.DCP_NAMES,
    dcp3 -> dcp0; k = 0 — самый ранний срез):
        mu[k] = nu[k] - nu[k + 1],
        s[k]^2 = sigma[k]^2 - sigma[k + 1]^2,
        для последнего окна dcp0: mu = nu[dcp0], s = sigma[dcp0].

    Маленькие отрицательные разности (в пределах config.NUMERIC_TOLERANCE)
    считаются шумом округления и усекаются до нуля. Большие отрицательные
    разности — ошибка валидации: они означают, что прогноз немонотонен.

    Входы:
        nu: матрица среднего спроса формы (K, n).
        sigma: матрица стандартного отклонения формы (K, n).
    Выходы:
        (mu, s): матрицы оконного спроса и его стандартного отклонения
        формы (K, n), обе неотрицательны.
    """
    nu_array, sigma_array = validate_forecast_arrays(nu, sigma)
    number_of_dcp, number_of_products = nu_array.shape
    mu = np.zeros((number_of_dcp, number_of_products), dtype=float)
    s = np.zeros((number_of_dcp, number_of_products), dtype=float)
    tolerance = config.NUMERIC_TOLERANCE

    for k in range(number_of_dcp - 1):
        earlier_name = config.DCP_NAMES[k]
        later_name = config.DCP_NAMES[k + 1]
        for j in range(number_of_products):
            mean_difference = float(nu_array[k, j] - nu_array[k + 1, j])
            if mean_difference < -tolerance:
                raise ValidationError(
                    f"Средний спрос nu не должен возрастать к вылету: у продукта "
                    f"с индексом {j} nu[{earlier_name}] = {nu_array[k, j]:.6g} меньше "
                    f"nu[{later_name}] = {nu_array[k + 1, j]:.6g}."
                )
            # Разность отрицательна только из-за шума округления
            # (в пределах допуска) — оконный спрос не может быть отрицательным.
            mean_difference = max(mean_difference, 0.0)
            mu[k, j] = mean_difference

            variance_difference = float(sigma_array[k, j] ** 2 - sigma_array[k + 1, j] ** 2)
            if variance_difference < -tolerance:
                raise ValidationError(
                    f"Разность дисперсий sigma^2 не может быть отрицательной: у продукта "
                    f"с индексом {j} sigma[{earlier_name}]^2 - sigma[{later_name}]^2 = "
                    f"{variance_difference:.6g}."
                )
            # То же правило, что и для среднего: маленький минус — шум округления.
            variance_difference = max(variance_difference, 0.0)
            s[k, j] = math.sqrt(variance_difference)

    # Последнее окно dcp0: прогноз на оставшийся период (последние сутки)
    # и есть спрос этого окна.
    last_index = number_of_dcp - 1
    mu[last_index] = nu_array[last_index]
    s[last_index] = sigma_array[last_index]
    return mu, s


def window_to_cumulative_demand(
    mu: np.ndarray,
    s: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Пересобирает прогноз по срезам DCP из оконного спроса (mu, s).

    Обратная к forecast_to_window_demand функция (накопительная сборка
    от последнего окна к первому):
        nu[k] = sum_{j >= k} mu[j],
        sigma[k]^2 = sum_{j >= k} s[j]^2,
        sigma[k] = sqrt(sigma[k]^2).

    Входы:
        mu: матрица оконного среднего спроса формы (K, n).
        s: матрица оконного стандартного отклонения формы (K, n).
    Выходы:
        (nu, sigma): матрицы формы (K, n). По построению nu и sigma
        неотрицательны и не возрастают к вылету.
    """
    mu_array, s_array = validate_window_demand_arrays(mu, s)
    number_of_dcp, number_of_products = mu_array.shape
    nu = np.zeros((number_of_dcp, number_of_products), dtype=float)
    sigma = np.zeros((number_of_dcp, number_of_products), dtype=float)

    cumulative_mean = np.zeros(number_of_products, dtype=float)
    cumulative_variance = np.zeros(number_of_products, dtype=float)
    for k in range(number_of_dcp - 1, -1, -1):
        cumulative_mean = cumulative_mean + mu_array[k]
        cumulative_variance = cumulative_variance + s_array[k] ** 2
        nu[k] = cumulative_mean
        sigma[k] = np.sqrt(cumulative_variance)

    return nu, sigma