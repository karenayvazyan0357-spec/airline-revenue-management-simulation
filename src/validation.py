"""Валидация входных данных модели с понятными сообщениями на русском.

Проверяются требования к модели:
- размерности C, r, A, nu, sigma согласованы;
- C — целые неотрицательные числа;
- r больше 0;
- A состоит из 0 и 1, и у каждого продукта есть хотя бы один ресурс;
- nu и sigma неотрицательны;
- при движении к вылету nu и sigma не возрастают, а разность
  sigma[k]^2 - sigma[k+1]^2 неотрицательна.
"""

import numpy as np

import config
from structures import DemandForecast, Network


class ValidationError(ValueError):
    """Ошибка валидации входных данных модели (текст сообщения на русском)."""


def _resource_label(network: Network, index: int) -> str:
    """Возвращает имя ресурса с индексом для текста сообщения об ошибке."""
    if index < len(network.resource_names):
        return f"«{network.resource_names[index]}» (индекс {index})"
    return f"с индексом {index}"


def _product_label(network: Network, index: int) -> str:
    """Возвращает имя продукта с индексом для текста сообщения об ошибке."""
    if index < len(network.product_names):
        return f"«{network.product_names[index]}» (индекс {index})"
    return f"с индексом {index}"


def validate_network(network: Network) -> None:
    """Проверяет согласованность и корректность сети.

    Входы:
        network: сеть (ресурсы, продукты, C, r, A).
    Выходы:
        None. При нарушении выбрасывает ValidationError с понятным сообщением.
    """
    C = np.asarray(network.C)
    r = np.asarray(network.r)
    A = np.asarray(network.A)

    if C.ndim != 1:
        raise ValidationError(
            f"Ёмкости C должны быть одномерным массивом длины m, получена форма {C.shape}."
        )
    if r.ndim != 1:
        raise ValidationError(
            f"Цены r должны быть одномерным массивом длины n, получена форма {r.shape}."
        )
    if A.ndim != 2:
        raise ValidationError(
            f"Матрица инцидентности A должна быть двумерной (m на n), получена форма {A.shape}."
        )

    m = C.shape[0]
    n = r.shape[0]
    if A.shape != (m, n):
        raise ValidationError(
            f"Размеры не согласованы: у A форма {A.shape}, ожидалось ({m}, {n}) "
            f"(m = {m} ресурсов, n = {n} продуктов)."
        )
    if len(network.resource_names) != m:
        raise ValidationError(
            f"Число имён ресурсов ({len(network.resource_names)}) "
            f"не совпадает с числом ёмкостей C ({m})."
        )
    if len(network.product_names) != n:
        raise ValidationError(
            f"Число имён продуктов ({len(network.product_names)}) "
            f"не совпадает с числом цен r ({n})."
        )

    for i in range(m):
        capacity = C[i]
        # Нецелая или отрицательная ёмкость ломает модель, поэтому ловим сразу.
        if not np.isfinite(capacity) or capacity < 0 or float(capacity) != int(capacity):
            raise ValidationError(
                f"Ёмкость ресурса {_resource_label(network, i)} должна быть целым "
                f"неотрицательным числом, получено C[{i}] = {capacity}."
            )

    for j in range(n):
        price = r[j]
        if not np.isfinite(price) or not price > 0:
            raise ValidationError(
                f"Цена продукта {_product_label(network, j)} должна быть больше 0, "
                f"получено r[{j}] = {price}."
            )

    for i in range(m):
        for j in range(n):
            value = A[i, j]
            if not (value == 0 or value == 1):
                raise ValidationError(
                    f"Матрица инцидентности A должна состоять из 0 и 1: A[{i}][{j}] = {value} "
                    f"(ресурс {_resource_label(network, i)}, продукт {_product_label(network, j)})."
                )

    for j in range(n):
        if int(np.sum(A[:, j])) == 0:
            raise ValidationError(
                f"Продукт {_product_label(network, j)} не использует ни одного ресурса."
            )


def validate_forecast(network: Network, forecast: DemandForecast) -> None:
    """Проверяет прогноз спроса (nu, sigma) по срезам DCP.

    Входы:
        network: сеть (нужна, чтобы знать число продуктов n).
        forecast: прогноз спроса (nu и sigma формы K на n).
    Выходы:
        None. При нарушении выбрасывает ValidationError с понятным сообщением.
    """
    number_of_dcp = len(config.DCP_NAMES)
    number_of_products = network.num_products
    expected_shape = (number_of_dcp, number_of_products)

    nu = np.asarray(forecast.nu)
    sigma = np.asarray(forecast.sigma)
    if nu.shape != expected_shape:
        raise ValidationError(
            f"Прогноз nu должен иметь форму {expected_shape} "
            f"(срезы DCP на продукты), получена форма {nu.shape}."
        )
    if sigma.shape != expected_shape:
        raise ValidationError(
            f"Прогноз sigma должен иметь форму {expected_shape} "
            f"(срезы DCP на продукты), получена форма {sigma.shape}."
        )

    for k in range(number_of_dcp):
        for j in range(number_of_products):
            if not np.isfinite(nu[k, j]) or nu[k, j] < 0:
                raise ValidationError(
                    f"Средний спрос nu должен быть неотрицательным числом: "
                    f"у продукта {_product_label(network, j)} "
                    f"nu[{config.DCP_NAMES[k]}] = {nu[k, j]}."
                )
            if not np.isfinite(sigma[k, j]) or sigma[k, j] < 0:
                raise ValidationError(
                    f"Стандартное отклонение sigma должно быть неотрицательным числом: "
                    f"у продукта {_product_label(network, j)} "
                    f"sigma[{config.DCP_NAMES[k]}] = {sigma[k, j]}."
                )

    tolerance = config.NUMERIC_TOLERANCE
    for j in range(number_of_products):
        for k in range(number_of_dcp - 1):
            earlier = config.DCP_NAMES[k]
            later = config.DCP_NAMES[k + 1]
            if nu[k, j] + tolerance < nu[k + 1, j]:
                raise ValidationError(
                    f"Средний спрос nu не должен возрастать при движении к вылету: "
                    f"у продукта {_product_label(network, j)} "
                    f"nu[{earlier}] = {nu[k, j]:.6g} меньше nu[{later}] = {nu[k + 1, j]:.6g}."
                )
            if sigma[k, j] + tolerance < sigma[k + 1, j]:
                raise ValidationError(
                    f"Стандартное отклонение sigma не должно возрастать при движении "
                    f"к вылету: у продукта {_product_label(network, j)} "
                    f"sigma[{earlier}] = {sigma[k, j]:.6g} меньше "
                    f"sigma[{later}] = {sigma[k + 1, j]:.6g}."
                )
            # Оконная дисперсия s[k]^2 = sigma[k]^2 - sigma[k+1]^2 должна быть
            # неотрицательной, иначе нельзя взять корень при генерации спроса.
            variance_difference = sigma[k, j] ** 2 - sigma[k + 1, j] ** 2
            if variance_difference < -tolerance:
                raise ValidationError(
                    f"Разность дисперсий sigma^2 не должна быть отрицательной: "
                    f"у продукта {_product_label(network, j)} "
                    f"sigma[{earlier}]^2 - sigma[{later}]^2 = {variance_difference:.6g}."
                )


def validate_model(network: Network, forecast: DemandForecast) -> None:
    """Проверяет сеть и прогноз спроса вместе.

    Входы:
        network: сеть.
        forecast: прогноз спроса, согласованный с числом продуктов сети.
    Выходы:
        None. При нарушении выбрасывает ValidationError.
    """
    validate_network(network)
    validate_forecast(network, forecast)

