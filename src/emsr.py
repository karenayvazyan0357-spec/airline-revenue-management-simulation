"""Правило Литтлвуда и правила EMSRa / EMSRb (блок 1).

Обозначения:
    nu[j] — средний спрос продукта j на остаток периода от выбранного среза DCP;
    sigma[j] — стандартное отклонение этого спроса;
    r_adj[i][j] — скорректированная выручка продукта j на ресурсе i
        (из nesting.py). Правила EMSR применяются отдельно к каждому ресурсу i,
        поэтому в функции этого модуля передаётся строка r_adj[i] (для
        неиспользуемых продуктов там NaN, но они в расчёт не попадают);
    h — вышестоящий продукт в иерархии ресурса, l — нижестоящий.

Правило Литтлвуда для пары (h, l): защитный уровень y — это столько мест
ресурса, сколько нужно оставить (не продавать продукту l), чтобы вероятность
потерять продажу вышестоящего продукта h была не больше допустимой.
Условие: P(D_h > y) = r_l / r_h, где D_h ~ Normal(nu_h, sigma_h). Отсюда

    y = nu_h + sigma_h * Phi^{-1}(1 - r_l / r_h),

с обрезкой снизу нулём.

EMSRa: защита для нижестоящего продукта l равна сумме индивидуальных защитных
уровней Литтлвуда по каждому вышестоящему выгодному продукту h.

EMSRb: вышестоящие продукты агрегируются в один «составной» продукт:
    nu_agg = sum_h nu_h,
    sigma_agg = sqrt(sum_h sigma_h^2),
    r_bar = sum_h (r_h * nu_h) / sum_h nu_h,
после чего один раз применяется правило Литтлвуда с ценой r_bar.
"""

import math

import numpy as np
from scipy.stats import norm

import config
from validation import ValidationError


def littlewood_protection_level(
    nu_h: float,
    sigma_h: float,
    r_h: float,
    r_l: float,
) -> float:
    """Защитный уровень Литтлвуда для пары «вышестоящий h, нижестоящий l».

    Формула выводится из условия P(D_h > y) = r_l / r_h, где
    D_h ~ Normal(nu_h, sigma_h):
        y = nu_h + sigma_h * Phi^{-1}(1 - r_l / r_h),
    с обрезкой снизу нулём (отрицательная защита смысла не имеет).

    Входы:
        nu_h: средний спрос вышестоящего продукта h на остаток периода.
        sigma_h: стандартное отклонение спроса продукта h (неотрицательное).
        r_h: скорректированная выручка вышестоящего продукта h на этом
            ресурсе (элемент r_adj_row[h]).
        r_l: скорректированная выручка нижестоящего продукта l на этом
            ресурсе (элемент r_adj_row[l]).
    Выходы:
        float — защитный уровень y >= 0. Если защита бесконечна (см. ниже),
        возвращается float("inf"): это означает, что нижестоящему продукту
        с нулевой скорректированной выручкой места на ресурсе не остаются
        (лимит будет 0). Значение nan не возвращается никогда.

    Краевые случаи:
        - r_h <= config.NUMERIC_TOLERANCE: у вышестоящего продукта нет
          ценности, которую надо защищать, — защита 0;
        - r_l >= r_h - config.NUMERIC_TOLERANCE (ничья по ценам или нижний
          продукт не дешевле): защита 0 (деления и Phi^{-1}(0) = -inf нет);
        - sigma_h <= 0 (детерминированный спрос): y = nu_h при r_l < r_h
          (с обрезкой снизу нулём), иначе 0 (ничья уже обработана выше);
        - r_l <= 0 при r_h > 0: P(D_h > y) = 0 достигается только при
          бесконечной защите, возвращается +бесконечность;
        - r_l / r_h настолько мало, что 1 - r_l / r_h округлилось до 1.0:
          тот же случай бесконечной защиты, возвращается +бесконечность.
    """
    tolerance = config.NUMERIC_TOLERANCE

    if r_h <= tolerance:
        # Вышестоящему продукту нечего защищать: его скорректированная
        # выручка нулевая (или отрицательная), любая защита бессмысленна.
        return 0.0

    if r_l >= r_h - tolerance:
        # Ничья по ценам (или нижний продукт не дешевле вышестоящего):
        # защищать нечего. Проверка стоит до деления, чтобы не получить
        # деление на ноль или Phi^{-1} от 0 (=-бесконечность).
        return 0.0

    if sigma_h <= 0.0:
        # Спрос детерминированный: вышестоящий продукт продаст ровно nu_h,
        # поэтому защищаем ровно nu_h мест (не меньше нуля).
        return max(0.0, float(nu_h))

    if r_l <= 0.0:
        # Нижний продукт не приносит скорректированной выручки: вероятность
        # потери вышестоящей продажи равна нулю только при бесконечной защите.
        return math.inf

    ratio = r_l / r_h
    quantile_argument = 1.0 - ratio
    if quantile_argument <= 0.0:
        # Сюда можно попасть только из-за округления при ratio около 1;
        # смысл тот же, что у ничьей: защита 0.
        return 0.0
    if quantile_argument >= 1.0:
        # 1 - ratio округлилось до 1.0 (ratio порядка 1e-16 и меньше):
        # это тот же случай нулевой скорректированной выручки нижнего продукта.
        return math.inf

    z = norm.ppf(quantile_argument)
    protection = float(nu_h) + float(sigma_h) * z
    if protection < 0.0:
        return 0.0
    return protection


def emsr_a_protection(
    higher_products: list[int],
    lower_product: int,
    nu: np.ndarray,
    sigma: np.ndarray,
    r_adj: np.ndarray,
) -> float:
    """Защита EMSRa для нижестоящего продукта на одном ресурсе.

    EMSRa складывает индивидуальные защитные уровни Литтлвуда по всем
    вышестоящим выгодным продуктам этого ресурса:
        y_EMSRa(l) = sum_{h in higher_products} Littlewood(nu[h], sigma[h],
                                                         r_adj[h], r_adj[l]).
    Каждое слагаемое неотрицательно, поэтому сумма неотрицательна; если хотя
    бы одно слагаемое бесконечно, защита тоже бесконечна (nan не возникает).

    Входы:
        higher_products: номера вышестоящих выгодных продуктов этого ресурса
            (в порядке иерархии; порядок суммирования не важен).
        lower_product: номер нижестоящего продукта l.
        nu, sigma: векторы длины n (спрос для выбранного среза DCP).
        r_adj: строка r_adj[i] длины n — скорректированная выручка на этом
            ресурсе (для неиспользуемых продуктов NaN, они не участвуют).
    Выходы:
        float — суммарный защитный уровень >= 0 (возможно float("inf")).
    """
    protection = 0.0
    for h in higher_products:
        protection += littlewood_protection_level(nu[h], sigma[h], r_adj[h], r_adj[lower_product])
    return protection


def emsr_b_protection(
    higher_products: list[int],
    lower_product: int,
    nu: np.ndarray,
    sigma: np.ndarray,
    r_adj: np.ndarray,
) -> float:
    """Защита EMSRb для нижестоящего продукта на одном ресурсе.

    Вышестоящие выгодные продукты агрегируются в один составной продукт:
        nu_agg = sum_h nu[h],
        sigma_agg = sqrt(sum_h sigma[h]^2),
        r_bar = sum_h (r_adj[h] * nu[h]) / sum_h nu[h],
    после чего один раз применяется правило Литтлвуда:
        y_EMSRb(l) = Littlewood(nu_agg, sigma_agg, r_bar, r_adj[l]).
    Если вышестоящих продуктов нет или суммарный средний спрос nu_agg = 0,
    защита равна 0: делить на ноль нельзя, а защищать нулевой спрос не нужно.

    Входы:
        higher_products: номера вышестоящих выгодных продуктов этого ресурса.
        lower_product: номер нижестоящего продукта l.
        nu, sigma: векторы длины n (спрос для выбранного среза DCP).
        r_adj: строка r_adj[i] длины n — скорректированная выручка на этом
            ресурсе (для неиспользуемых продуктов NaN, они не участвуют).
    Выходы:
        float — защитный уровень >= 0 (возможно float("inf")).
    """
    if not higher_products:
        return 0.0

    nu_agg = 0.0
    variance_agg = 0.0
    weighted_price = 0.0
    for h in higher_products:
        nu_agg += float(nu[h])
        variance_agg += float(sigma[h]) ** 2
        weighted_price += float(r_adj[h]) * float(nu[h])

    if nu_agg <= 0.0:
        # Суммарный средний спрос вышестоящих нулевой: взвешенная цена
        # не определена (была бы 0/0), а защищать нечего.
        return 0.0

    sigma_agg = math.sqrt(variance_agg)
    r_bar = weighted_price / nu_agg
    return littlewood_protection_level(nu_agg, sigma_agg, r_bar, r_adj[lower_product])


def compute_emsr_protection(
    emsr_name: str,
    higher_products: list[int],
    lower_product: int,
    nu: np.ndarray,
    sigma: np.ndarray,
    r_adj: np.ndarray,
) -> float:
    """Диспетчер правил EMSR: выбирает EMSRa или EMSRb по имени из config.

    Входы:
        emsr_name: правило из config.ALL_EMSR_RULES (config.EMSR_A или
            config.EMSR_B).
        higher_products: номера вышестоящих выгодных продуктов ресурса.
        lower_product: номер нижестоящего продукта.
        nu, sigma: векторы длины n для выбранного среза DCP.
        r_adj: строка r_adj[i] длины n — скорректированная выручка на этом
            ресурсе (для неиспользуемых продуктов NaN, они не участвуют).
    Выходы:
        float — защитный уровень (см. emsr_a_protection, emsr_b_protection).
    Исключения:
        ValidationError: неизвестное правило EMSR.
    """
    if emsr_name == config.EMSR_A:
        return emsr_a_protection(higher_products, lower_product, nu, sigma, r_adj)
    if emsr_name == config.EMSR_B:
        return emsr_b_protection(higher_products, lower_product, nu, sigma, r_adj)
    raise ValidationError(
        f"Неизвестное правило EMSR «{emsr_name}». "
        f"Допустимые имена: {', '.join(config.ALL_EMSR_RULES)}."
    )
