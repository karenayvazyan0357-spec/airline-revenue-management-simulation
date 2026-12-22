"""Конфигурация проекта «Имитационная модель авиакомпании».

Здесь собраны константы и настройки по умолчанию, чтобы в коде модели
не было магических чисел. Границы времени и DCP-окон заданы здесь же.
"""

import math
from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Время продаж и DCP-окна
# ---------------------------------------------------------------------------

MINUTES_PER_DAY: int = 1440
HORIZON_DAYS: int = 90
# Горизонт продаж: 90 суток по 1440 минут, минуты 0..129599.
HORIZON_MINUTES: int = HORIZON_DAYS * MINUTES_PER_DAY


@dataclass(frozen=True)
class DCPWindow:
    """Окно DCP: полуоткрытый интервал минут [start_minute; end_minute_exclusive).

    Атрибуты:
        name: имя среза (dcp3, dcp2, dcp1, dcp0).
        start_minute: первая минута окна (включительно).
        end_minute_exclusive: минута после последней (не включительно).
    """

    name: str
    start_minute: int
    end_minute_exclusive: int


# Окна идут в хронологическом порядке: от начала продаж к вылету.
# dcp3: 90-21 суток до вылета (70 дней),
# dcp2: 20-7 суток до вылета (14 дней),
# dcp1: 6-1 сутки до вылета (5 дней),
# dcp0: последние 24 часа (1 день).
DCP_WINDOWS: tuple[DCPWindow, ...] = (
    DCPWindow(name="dcp3", start_minute=0, end_minute_exclusive=100800),
    DCPWindow(name="dcp2", start_minute=100800, end_minute_exclusive=120960),
    DCPWindow(name="dcp1", start_minute=120960, end_minute_exclusive=128160),
    DCPWindow(name="dcp0", start_minute=128160, end_minute_exclusive=129600),
)

# Имена срезов в том же хронологическом порядке.
DCP_NAMES: tuple[str, ...] = tuple(window.name for window in DCP_WINDOWS)


def check_dcp_windows_cover_horizon(
    windows: tuple[DCPWindow, ...],
    horizon_minutes: int,
) -> None:
    """Проверяет, что окна DCP покрывают горизонт без пропусков и перекрытий.

    Входы:
        windows: окна DCP в хронологическом порядке.
        horizon_minutes: длина горизонта продаж в минутах.
    Выходы:
        None. При нарушении покрытия выбрасывает AssertionError с пояснением.
    """
    assert windows, "Список окон DCP пуст"
    expected_start = 0
    for window in windows:
        assert window.start_minute == expected_start, (
            f"Окно {window.name} начинается с минуты {window.start_minute}, "
            f"а ожидалось {expected_start}: есть пропуск или перекрытие окон"
        )
        assert window.end_minute_exclusive > window.start_minute, (
            f"Окно {window.name} пустое или перевёрнутое: "
            f"[{window.start_minute}; {window.end_minute_exclusive})"
        )
        expected_start = window.end_minute_exclusive
    assert expected_start == horizon_minutes, (
        f"Окна покрывают {expected_start} минут, "
        f"а горизонт продаж равен {horizon_minutes}"
    )


# Проверяем окна сразу при импорте, чтобы ошибка в границах нашлась рано.
check_dcp_windows_cover_horizon(DCP_WINDOWS, HORIZON_MINUTES)

# ---------------------------------------------------------------------------
# Настройки симуляции по умолчанию
# ---------------------------------------------------------------------------

MIN_REPLICATIONS: int = 100
MAX_REPLICATIONS: int = 10000
# Число независимых повторов основного расчёта по умолчанию (вкладка
# «Запуск»). Считается, что 100 повторов уже дают устойчивые средние, а
# полный запуск с анализом чувствительности укладывается в минуту.
DEFAULT_REPLICATIONS: int = 100
DEFAULT_SEED: int = 42

# Доверительный уровень для интервалов среднего: 95%-ДИ по
# t-распределению Стьюдента с числом степеней свободы R - 1.
CONFIDENCE_LEVEL: float = 0.95

# Верхняя граница (не включительно) seed сценариев RLP, который получает
# каждый повтор симуляции из отдельного дочернего потока SeedSequence.
# Диапазон 0..2^31-2 безопасно помещается в 32-битное целое и не даёт
# отрицательных или слишком больших seed при сложении с номером окна DCP.
REPLICATION_OPTIMIZER_SEED_UPPER_BOUND: int = 2**31 - 1

# Округление числа запросов в окне: "nearest", "floor" или "round".
ROUNDING_NEAREST: str = "nearest"
ROUNDING_FLOOR: str = "floor"
ROUNDING_ROUND: str = "round"
ALLOWED_ROUNDING_MODES: tuple[str, ...] = (
    ROUNDING_NEAREST,
    ROUNDING_FLOOR,
    ROUNDING_ROUND,
)
DEFAULT_ROUNDING_MODE: str = ROUNDING_NEAREST
# Действующий режим округления числа запросов в окне (блок 2, шаг 2):
# nearest — к ближайшему целому с половиной вверх: floor(x + 0.5);
# floor — округление вниз; round — встроенный round()
# Python (половина к чётному, оставлен только для сравнения). Вынесено
# в настройку, чтобы можно было переключать режим без правки кода.
REQUEST_COUNT_ROUNDING: str = DEFAULT_ROUNDING_MODE

# Округление защитного уровня EMSR при расчёте лимитов бронирования:
# защита округляется до целого числа мест перед вычитанием из остаточной
# ёмкости. По умолчанию round (стандартное округление Python, половина к
# чётному); floor и ceil оставлены настройками для сравнения и экспериментов.
PROTECTION_ROUNDING_ROUND: str = "round"
PROTECTION_ROUNDING_FLOOR: str = "floor"
PROTECTION_ROUNDING_CEIL: str = "ceil"
ALLOWED_PROTECTION_ROUNDING: tuple[str, ...] = (
    PROTECTION_ROUNDING_ROUND,
    PROTECTION_ROUNDING_FLOOR,
    PROTECTION_ROUNDING_CEIL,
)
DEFAULT_PROTECTION_ROUNDING: str = PROTECTION_ROUNDING_ROUND
# Действующий режим округления защиты (меняется в тестах через monkeypatch).
PROTECTION_ROUNDING: str = DEFAULT_PROTECTION_ROUNDING
# Замена бесконечной защиты (когда нижестоящий продукт на этом ресурсе имеет
# r_adj[i][j] <= 0, а вышестоящий r_h > 0) на заведомо большое число мест:
# лимит получается max(0, C_i - это число) = 0, то есть продукт на этом
# ресурсе закрыт.
INFINITE_PROTECTION_REPLACEMENT: int = 1_000_000_000

# ---------------------------------------------------------------------------
# Генератор случайной сети (для тестов и демонстраций)
# ---------------------------------------------------------------------------

RANDOM_NETWORK_MIN_RESOURCES: int = 1
RANDOM_NETWORK_MAX_RESOURCES: int = 4
RANDOM_NETWORK_MIN_PRODUCTS: int = 1
RANDOM_NETWORK_MAX_PRODUCTS: int = 6
# Вероятность, что продукт использует данный ресурс.
RANDOM_NETWORK_RESOURCE_PROBABILITY: float = 0.5

RANDOM_NETWORK_MIN_CAPACITY: int = 20
RANDOM_NETWORK_MAX_CAPACITY: int = 100
RANDOM_NETWORK_MIN_PRICE: int = 100
RANDOM_NETWORK_MAX_PRICE: int = 500

# Оконный спрос генерируется равномерно в этих границах, а оконное
# стандартное отклонение s равно mu, умноженному на коэффициент из диапазона.
RANDOM_NETWORK_MIN_WINDOW_MEAN: float = 5.0
RANDOM_NETWORK_MAX_WINDOW_MEAN: float = 30.0
RANDOM_NETWORK_MIN_SIGMA_RATIO: float = 0.1
RANDOM_NETWORK_MAX_SIGMA_RATIO: float = 0.4

# ---------------------------------------------------------------------------
# Автозаполнение прогноза спроса для интерфейса
# ---------------------------------------------------------------------------

# Общий спрос нового продукта на весь горизонт равен этой доле от минимальной
# вместимости ресурсов (рейсов), которые использует продукт.
AUTO_FORECAST_CAPACITY_SHARE: float = 0.25

# Закон разброса прогноза: sigma[k] = SIGMA_LAW_COEFFICIENT * sqrt(nu[k]).
# При коэффициенте 1.0 накопленная дисперсия спроса равна nu, то есть
# sigma[k]^2 = nu[k]. Это совпадает с моделью реального спроса
# std_real = k2 * sqrt(mu) при k1 = 1, k2 = 1, поэтому прогноз
# становится точным по среднему и по разбросу.
SIGMA_LAW_COEFFICIENT: float = 1.0

# Округление значений nu и sigma при автозаполнении прогноза (до двух знаков).
AUTO_FORECAST_ROUND_DECIMALS: int = 2

# Веса окон dcp3, dcp2, dcp1, dcp0 для дешёвого продукта (t = 0) и для
# дорогого продукта (t = 1). Промежуточная цена даёт линейную смесь весов:
# (1 - t) * W_cheap + t * W_expensive.
AUTO_FORECAST_CHEAP_WINDOW_WEIGHTS: tuple[float, ...] = (0.55, 0.30, 0.12, 0.03)
AUTO_FORECAST_EXPENSIVE_WINDOW_WEIGHTS: tuple[float, ...] = (
    0.10,
    0.25,
    0.40,
    0.25,
)

# Случайный разброс при кнопке «Сгенерировать прогноз для текущей сети»:
# общий спрос умножается на U(min; max), веса окон — на U(min; max)
# с последующей нормировкой.
AUTO_FORECAST_TOTAL_JITTER_MIN: float = 0.7
AUTO_FORECAST_TOTAL_JITTER_MAX: float = 1.3
AUTO_FORECAST_WINDOW_JITTER_MIN: float = 0.8
AUTO_FORECAST_WINDOW_JITTER_MAX: float = 1.2

# ---------------------------------------------------------------------------
# Сценарии спроса при генерации прогноза сети
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DemandScenario:
    """Сценарий спроса: название и диапазон загрузки рейсов.

    Загрузка рейса — это прогнозный спрос на рейс, делённый на вместимость:
        load[i] = (сумма A[i][j] * nu[0][j] по продуктам j) / C[i].

    Атрибуты:
        key: внутренний ключ сценария (low, medium, high).
        title: пользовательское название («Низкий спрос»).
        min_load: нижняя граница загрузки рейса (доля от вместимости).
        max_load: верхняя граница загрузки рейса (доля от вместимости).
    """

    key: str
    title: str
    min_load: float
    max_load: float

    @property
    def mid_load(self) -> float:
        """Середина диапазона загрузки: (min_load + max_load) / 2."""
        return (self.min_load + self.max_load) / 2.0


DEMAND_SCENARIO_LOW: str = "low"
DEMAND_SCENARIO_MEDIUM: str = "medium"
DEMAND_SCENARIO_HIGH: str = "high"

# Диапазоны загрузки: низкий спрос 65–80 %,
# средний 105–120 %, высокий 140–175 % от вместимости каждого рейса.
DEMAND_SCENARIOS: tuple[DemandScenario, ...] = (
    DemandScenario(DEMAND_SCENARIO_LOW, "Низкий спрос", 0.65, 0.80),
    DemandScenario(DEMAND_SCENARIO_MEDIUM, "Средний спрос", 1.05, 1.20),
    DemandScenario(DEMAND_SCENARIO_HIGH, "Высокий спрос", 1.40, 1.75),
)
# По умолчанию выбран высокий спрос: на нём разница между методами
# управления лимитами видна сильнее всего.
DEFAULT_DEMAND_SCENARIO: str = DEMAND_SCENARIO_HIGH

# Подгонка прогноза под середину диапазона сценария: не больше
# DEMAND_SCENARIO_FIT_MAX_ITERATIONS итераций, остановка, когда загрузка
# каждого рейса отличается от середины не больше чем на этот допуск
# (доля вместимости). Окна округляются до целых мест, поэтому допуск
# 1 % достижим не на любой сети — тогда берётся лучшая найденная итерация.
DEMAND_SCENARIO_FIT_MAX_ITERATIONS: int = 100
DEMAND_SCENARIO_FIT_TOLERANCE: float = 0.01
# Доля шага подгонки: на каждой итерации спрос продукта умножается на
# exp(DEMAND_SCENARIO_FIT_DAMPING * среднее ln(цель / спрос по рейсам)).
# Полный шаг (1.0) заставляет продукты одного рейса раскачивать друг друга,
# поэтому шаг берётся вдвое меньше — так итерации сходятся к середине.
DEMAND_SCENARIO_FIT_DAMPING: float = 0.5

# Допуск, с которым загрузка рейса считается лежащей внутри диапазона
# сценария: 3 % вместимости (та же граница используется в предупреждении
# интерфейса и в тестах).
DEMAND_SCENARIO_LOAD_TOLERANCE: float = 0.03

# Случайный разброс начальных весов при генерации по сценарию:
# вес продукта = (1 / sqrt(цены)) * U(min; max),
# веса окон = веса по цене * U(min; max) с нормировкой.
DEMAND_SCENARIO_PRODUCT_JITTER_MIN: float = 0.8
DEMAND_SCENARIO_PRODUCT_JITTER_MAX: float = 1.2
DEMAND_SCENARIO_WINDOW_JITTER_MIN: float = 0.8
DEMAND_SCENARIO_WINDOW_JITTER_MAX: float = 1.2


def demand_scenario(scenario_key: str) -> DemandScenario:
    """Возвращает сценарий спроса по его ключу.

    Входы:
        scenario_key: ключ сценария (low, medium, high).
    Выходы:
        DemandScenario с названием и границами загрузки.
    Исключения:
        ValueError: ключ не относится ни к одному сценарию.
    """
    for scenario in DEMAND_SCENARIOS:
        if scenario.key == scenario_key:
            return scenario
    allowed_keys = ", ".join(scenario.key for scenario in DEMAND_SCENARIOS)
    raise ValueError(
        f"Неизвестный сценарий спроса «{scenario_key}». "
        f"Допустимые ключи: {allowed_keys}."
    )


def demand_scenario_label(scenario_key: str) -> str:
    """Возвращает подпись сценария с диапазоном загрузки для интерфейса.

    Входы:
        scenario_key: ключ сценария (low, medium, high).
    Выходы:
        str — например, «Низкий спрос (65–80% загрузки)».
    Исключения:
        ValueError: ключ не относится ни к одному сценарию.
    """
    scenario = demand_scenario(scenario_key)
    low_percent = round(scenario.min_load * 100)
    high_percent = round(scenario.max_load * 100)
    return f"{scenario.title} ({low_percent}–{high_percent}% загрузки)"

# ---------------------------------------------------------------------------
# Модель реального спроса (k1, k2 и общие z-значения)
# ---------------------------------------------------------------------------

# Реальный спрос в окне (k, j) задаётся формулами:
#   mean_real = k1 * mu,
#   std_real  = k2 * sqrt(mu),
# где mu — исходный оконный средний прогноз.
# При k1 = 1 среднее реальности совпадает с прогнозом; при k2 = 0 разброса
# нет и реальный спрос детерминирован — это значения по умолчанию.
# Общие z-значения (одна стандартная нормальная величина z[k][j] на ячейку)
# разыгрываются один раз на повтор и переиспользуются при переборе k1 и k2,
# поэтому зависимость результатов от k1 и k2 плавная при том же seed.
DEFAULT_REAL_DEMAND_K1: float = 1.0
DEFAULT_REAL_DEMAND_K2: float = 0.0
MIN_REAL_DEMAND_K1: float = 0.1
MAX_REAL_DEMAND_K1: float = 3.0
MIN_REAL_DEMAND_K2: float = 0.0
MAX_REAL_DEMAND_K2: float = 10.0


def validate_real_demand_params(k1: float, k2: float) -> None:
    """Проверяет коэффициенты модели реального спроса k1 и k2.

    Входы:
        k1: множитель среднего спроса (диапазон 0.1..3.0).
        k2: множитель стандартного отклонения (диапазон 0..10).
    Выходы:
        None. При нарушении выбрасывает ValueError с понятным сообщением.
    """
    if not isinstance(k1, (int, float)) or isinstance(k1, bool):
        raise ValueError(  # noqa: TRY004 - единый тип ошибки для валидации
            f"Коэффициент k1 должен быть числом, получено {k1!r}."
        )
    if not isinstance(k2, (int, float)) or isinstance(k2, bool):
        raise ValueError(  # noqa: TRY004 - единый тип ошибки для валидации
            f"Коэффициент k2 должен быть числом, получено {k2!r}."
        )
    k1_value = float(k1)
    k2_value = float(k2)
    if not math.isfinite(k1_value) or not (
        MIN_REAL_DEMAND_K1 <= k1_value <= MAX_REAL_DEMAND_K1
    ):
        raise ValueError(
            f"Коэффициент k1 должен быть в диапазоне "
            f"{MIN_REAL_DEMAND_K1}..{MAX_REAL_DEMAND_K1}, получено {k1!r}."
        )
    if not math.isfinite(k2_value) or not (
        MIN_REAL_DEMAND_K2 <= k2_value <= MAX_REAL_DEMAND_K2
    ):
        raise ValueError(
            f"Коэффициент k2 должен быть в диапазоне "
            f"{MIN_REAL_DEMAND_K2}..{MAX_REAL_DEMAND_K2}, получено {k2!r}."
        )

# ---------------------------------------------------------------------------
# Оптимизаторы, правило вложенности, методы управления
# ---------------------------------------------------------------------------

OPTIMIZER_DLP: str = "DLP"
OPTIMIZER_RLP: str = "RLP"
OPTIMIZER_PNLP: str = "PNLP"
ALL_OPTIMIZERS: tuple[str, ...] = (OPTIMIZER_DLP, OPTIMIZER_RLP, OPTIMIZER_PNLP)
DEFAULT_OPTIMIZER: str = OPTIMIZER_DLP

# Число сценариев спроса в рандомизированной LP (RLP).
DEFAULT_RLP_SCENARIOS: int = 200

# Seed генератора сценариев RLP по умолчанию. Один и тот же seed даёт
# одинаковые сценарии спроса и одинаковый результат (воспроизводимость).
DEFAULT_RLP_SEED: int = DEFAULT_SEED

# Предельное число записей в кэше результатов оптимизаторов.
# Кэш нужен, чтобы не решать заново одну и ту же задачу оптимизации: в
# основном расчёте по 100 повторов лимиты на одном срезе DCP пересчитываются
# 100 раз при тех же C, r, A, nu, sigma, а в анализе чувствительности одни и
# те же задачи повторяются на каждой точке сетки k1 и k2. Одна запись — это
# план x и двойственные оценки duals, то есть доли килобайта, поэтому 50 000
# записей занимают единицы мегабайт. При переполнении вытесняется самая
# старая запись.
OPTIMIZER_CACHE_MAX_ENTRIES: int = 50_000

# ---------------------------------------------------------------------------
# PNLP (вероятностная нелинейная задача, scipy.optimize.minimize)
# ---------------------------------------------------------------------------

# Метод scipy для PNLP: SLSQP — последовательное квадратичное программирование,
# он умеет и нелинейную целевую функцию с явным градиентом, и линейные
# ограничения, и двусторонние границы переменных.
PNLP_METHOD: str = "SLSQP"

# Верхняя граница плана PNLP: x[j] <= nu[j] + PNLP_UPPER_BOUND_SIGMAS * sigma[j].
# Она нужна, чтобы задача была ограничена: E[min(D, x)] растёт с x и лишь
# стремится к nu при x -> бесконечность, поэтому без оценки сверху у плана
# нет разумного конечного максимума. При 5 сигмах P(D > nu + 5*sigma) около
# 3e-7: продавать сверх этого уровня практически бессмысленно.
PNLP_UPPER_BOUND_SIGMAS: float = 5.0

# Параметры SLSQP: предел итераций и допуск остановки по значению цели.
# ftol = 1e-8 — компромисс: точность плана и duals ~1e-7, но при более
# жёстком допуске (1e-9, 1e-10) SLSQP на некоторых сетях уже в оптимуме
# останавливается с ошибкой «Positive directional derivative for linesearch».
PNLP_MAX_ITERATIONS: int = 500
PNLP_FTOL: float = 1e-8

# Шаг по ёмкости для запасной оценки duals конечной разностью:
# pi[i] ~ V(C[i] + шаг) - V(C[i]), где V — оптимальная выручка PNLP.
PNLP_FINITE_DIFFERENCE_STEP: float = 1.0

# Множитель для третьей (запасной) стартовой точки PNLP: если SLSQP не сошёлся
# ни из плана DLP, ни из нулевого плана, он запускается ещё раз из плана
# PNLP_RETRY_START_SCALE * (план DLP) — внутри допустимого множества, но
# подальше от его границы.
PNLP_RETRY_START_SCALE: float = 0.5

# Решатель cvxpy для линейных задач (DLP, RLP). HIGHS — симплекс-метод:
# он даёт точное решение на вершине и двойственные оценки, совпадающие
# с scipy.optimize.linprog (там используется тот же движок HiGHS).
# Решатель по умолчанию в cvxpy (CLARABEL, метод внутренней точки) даёт
# шум порядка 1e-8 и на вырожденных задачах может вернуть другую точку
# двойственного оптимума. highspy входит в зависимости cvxpy, отдельно
# ставить ничего не нужно.
LP_SOLVER_NAME: str = "HIGHS"

# Статусы результата оптимизации (поле status в OptimizerResult).
OPTIMIZER_STATUS_OPTIMAL: str = "optimal"
OPTIMIZER_STATUS_INFEASIBLE: str = "infeasible"
OPTIMIZER_STATUS_FAILED: str = "failed"
ALLOWED_OPTIMIZER_STATUSES: tuple[str, ...] = (
    OPTIMIZER_STATUS_OPTIMAL,
    OPTIMIZER_STATUS_INFEASIBLE,
    OPTIMIZER_STATUS_FAILED,
)

EMSR_A: str = "EMSRa"
EMSR_B: str = "EMSRb"
ALL_EMSR_RULES: tuple[str, ...] = (EMSR_A, EMSR_B)
DEFAULT_EMSR_RULE: str = EMSR_B

METHOD_REOPT_EACH_DCP: str = "REOPT_EACH_DCP"
METHOD_ONE_SHOT: str = "ONE_SHOT"
METHOD_FCFS: str = "FCFS"
ALL_METHODS: tuple[str, ...] = (METHOD_REOPT_EACH_DCP, METHOD_ONE_SHOT, METHOD_FCFS)
DEFAULT_COMPARED_METHODS: tuple[str, ...] = (
    METHOD_REOPT_EACH_DCP,
    METHOD_ONE_SHOT,
    METHOD_FCFS,
)

# Пользовательские названия методов: 4DCP — пересчёт лимитов на каждом
# срезе, 1DCP — один расчёт на старте. Храним соответствие в одном месте,
# чтобы рабочие имена не показывались людям.
METHOD_NAMES: dict[str, str] = {
    "4DCP": METHOD_REOPT_EACH_DCP,
    "1DCP": METHOD_ONE_SHOT,
}

# Обратное соответствие: рабочее имя метода -> короткое пользовательское имя.
# Нужно для интерфейса и выгрузок, чтобы рабочие имена не показывались людям.
METHOD_SHORT_NAMES: dict[str, str] = {
    METHOD_REOPT_EACH_DCP: "4DCP",
    METHOD_ONE_SHOT: "1DCP",
    METHOD_FCFS: METHOD_FCFS,
}


def method_short_name(method_name: str) -> str:
    """Возвращает короткое пользовательское имя метода: 4DCP, 1DCP или FCFS.

    Входы:
        method_name: рабочее имя (REOPT_EACH_DCP, ONE_SHOT, FCFS) или
            псевдоним (4DCP, 1DCP).
    Выходы:
        str — короткое имя для интерфейса, таблиц и экспорта.
    Исключения:
        ValueError: имя не относится ни к одному известному методу.
    """
    canonical = METHOD_NAMES.get(method_name, method_name)
    if canonical not in METHOD_SHORT_NAMES:
        allowed_names = ", ".join(METHOD_SHORT_NAMES.values())
        raise ValueError(
            f"Неизвестный метод «{method_name}». "
            f"Допустимые имена: {allowed_names}."
        )
    return METHOD_SHORT_NAMES[canonical]

# ---------------------------------------------------------------------------
# Численные константы
# ---------------------------------------------------------------------------

# Допуск для сравнения вещественных чисел (нулевая скорректированная
# выручка, равенство лимитов, проверка эффективности не больше 1 и т. п.).
NUMERIC_TOLERANCE: float = 1e-9

# Эффективность в повторе, где выручка оракула равна нулю (0 / 0).
# Все методы в таком повторе тоже дают 0, поэтому считаем оптимум достигнутым.
# Число таких повторов отдельно сохраняется в итогах симуляции.
EFFICIENCY_WHEN_ORACLE_ZERO: float = 1.0

# ---------------------------------------------------------------------------
# Анализ чувствительности
# ---------------------------------------------------------------------------

# Сетки значений коэффициентов реального спроса для анализа чувствительности
# эффективности. Ось k1 перебирается при k2 = 0 (меняется среднее реального
# спроса, разброса нет), ось k2 — при k1 = 1 (среднее совпадает с прогнозом,
# меняется разброс). Обе сетки содержат 1.0, поэтому общая точка (1, 0)
# считается один раз и переиспользуется обеими осями.
SENSITIVITY_K1_GRID: tuple[float, ...] = (
    0.5,
    0.6,
    0.7,
    0.8,
    0.85,
    0.9,
    0.95,
    1.0,
    1.05,
    1.1,
    1.15,
    1.2,
    1.3,
    1.4,
    1.5,
)
SENSITIVITY_K2_GRID: tuple[float, ...] = (
    0.0,
    0.25,
    0.5,
    0.75,
    1.0,
    1.25,
    1.5,
    1.75,
    2.0,
    2.5,
    3.0,
    3.5,
    4.0,
    4.5,
    5.0,
)
# Число повторов R в каждой точке сетки чувствительности.
SENSITIVITY_REPLICATIONS_PER_POINT: int = 50

# Связка «оптимизатор + правило EMSR» для графиков чувствительности. На
# графиках сравниваются FCFS и два метода с этой связкой: 1DCP (лимиты
# считаются один раз на старте) и 4DCP (пересчёт на каждом срезе DCP).
DEFAULT_SENSITIVITY_OPTIMIZER: str = OPTIMIZER_DLP
DEFAULT_SENSITIVITY_EMSR_RULE: str = EMSR_B
