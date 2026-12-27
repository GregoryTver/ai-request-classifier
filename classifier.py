"""Классификация заявок студии «Линия» через OpenAI-совместимый API.

Основной путь — :class:`ModelClassifier`: заявка уходит в чат-модель
(эндпоинт ``/chat/completions``), а ответ проверяется на сервере.

По умолчанию используется ProxyAPI: ``https://api.proxyapi.ru/v1``,
ключ ProxyAPI, модель ``deepseek/deepseek-v4.1-flash``, оплата в рублях за
фактически израсходованные токены. Прямой DeepSeek включается заменой
``MODEL_BASE_URL``, ``MODEL_NAME`` и ``MODEL_API_KEY``.

Категорий ровно три:

* «Новый заказ» — человек хочет заказать новую работу;
* «Текущий заказ» — вопрос или изменение по существующему заказу;
* «Другое» — мало информации, другая тема или смешаны две категории.

Модель должна вернуть JSON с категорией, коротким описанием и признаком
необходимости ручной проверки. Пустой ответ и неизвестная категория
считаются ошибкой: заявка остаётся сохранённой, но без классификации
(:func:`unavailable_classification`).

Для проверки обработки ошибок без платных запросов есть
:class:`DemoClassifier` — он проходит тот же разбор ответа, но не ходит
в сеть.

Настройки соответствуют документации ProxyAPI и DeepSeek:

* адрес — ``https://api.proxyapi.ru/v1``, эндпоинт ``/chat/completions``;
* идентификатор модели состоит из вендора и названия: ``deepseek/…``;
* JSON-режим — ``response_format={"type": "json_object"}``, при этом в промпте
  обязательны слово «json» и пример формата;
* ``max_tokens`` ограничивает длину ответа (в JSON-режиме нераспознанный
  ответ API заменяет пробелами, поэтому пустой ответ — штатная ошибка);
* размышления включаются параметром ``reasoning_effort``; по умолчанию мы его
  не отправляем, чтобы не платить за токены размышлений.
"""

from __future__ import annotations

import json
import logging
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Callable, Mapping, Protocol

import settings

logger = logging.getLogger("liniya.classifier")

CATEGORIES: tuple[str, ...] = (
    "Новый заказ",
    "Текущий заказ",
    "Другое",
)
UNCLASSIFIED_CATEGORY = "Не определена"

CATEGORY_CODES: dict[str, str] = {
    "Новый заказ": "new",
    "Текущий заказ": "current",
    "Другое": "other",
    UNCLASSIFIED_CATEGORY: "unknown",
}

STATUS_MODEL = "Проверено моделью"
STATUS_UNAVAILABLE = "Классификация недоступна"
STATUS_PENDING = "Ожидает классификации"

REASON_PENDING = "обработка ещё не выполнялась"
REASON_NO_KEY = "ключ API не задан"
REASON_LIMIT = "дневной лимит обращений к модели исчерпан"
REASON_MODEL_ERROR = "модель не ответила"

# Конкретные причины сбоя — они показываются в карточке заявки.
REASON_AUTH = "ключ API не распознан сервисом модели"
REASON_BALANCE = "на балансе сервиса модели не хватает средств"
REASON_FORBIDDEN = "ключ API не имеет доступа к модели"
REASON_NO_MODEL = "модель не найдена: проверьте идентификатор"
REASON_RATE = "сервис модели ограничил частоту запросов"
REASON_SERVER = "сервис модели временно недоступен"
REASON_REQUEST = "сервис модели отклонил запрос"
REASON_NETWORK = "нет связи с API"
REASON_TIMEOUT = "сервис модели не ответил вовремя"
REASON_EMPTY_ANSWER = "модель вернула пустой ответ"
REASON_UNKNOWN_CATEGORY = "модель вернула неизвестную категорию"
REASON_BAD_JSON = "ответ модели не удалось разобрать"
REASON_TRUNCATED = "ответ модели обрезан по лимиту длины"
REASON_FILTERED = "ответ модели заблокирован проверкой содержимого"

# По умолчанию сервис работает через ProxyAPI: оплата в рублях, ключ ProxyAPI.
# Для прямого DeepSeek: MODEL_BASE_URL=https://api.deepseek.com,
# MODEL_NAME=deepseek-flash.
DEFAULT_BASE_URL = "https://api.proxyapi.ru/v1"
DEFAULT_MODEL = "deepseek/deepseek-v4.1-flash"
DEFAULT_TIMEOUT = 20.0
DEFAULT_MAX_TOKENS = 200
DEFAULT_DAILY_LIMIT = 5
MAX_DAILY_LIMIT = 100

# ProxyAPI управляет размышлениями параметром reasoning_effort. По умолчанию
# параметр не отправляем: часть моделей рассуждает всегда, а лишние токены
# размышлений тарифицируются как выходные.
REASONING_EFFORTS: tuple[str, ...] = ("minimal", "low", "medium", "high")
REASONING_OFF = {"", "0", "off", "none", "no", "нет", "выкл"}

MAX_SUMMARY_LENGTH = 200
MAX_MODEL_INPUT = 4000

TRUTHY = {"1", "true", "yes", "on", "да", "истина"}
FALSY = {"0", "false", "no", "off", "нет", "ложь"}


class ClassificationError(RuntimeError):
    """Модель недоступна или ответила так, что принять его нельзя.

    ``reason`` — короткая причина для карточки заявки: «нет связи с API
    DeepSeek», «на счёте DeepSeek закончились средства» и подобные.
    """

    def __init__(self, message: str, reason: str = REASON_MODEL_ERROR) -> None:
        super().__init__(message)
        self.reason = reason


@dataclass(frozen=True)
class Classification:
    """Результат разбора заявки."""

    category: str
    summary: str
    needs_review: bool
    source: str
    status: str

    @property
    def code(self) -> str:
        """Короткий машинный код категории (для CSS и выгрузок)."""

        return CATEGORY_CODES.get(self.category, "other")


class Classifier(Protocol):
    """Общий вид классификатора: имя для интерфейса и метод разбора."""

    name: str

    def classify(self, subject: str, body: str) -> Classification: ...


def unavailable_classification(reason: str) -> Classification:
    """Заявка без категории: модель не ответила, ключа нет или исчерпан лимит."""

    return Classification(
        category=UNCLASSIFIED_CATEGORY,
        summary="",
        needs_review=True,
        source=reason,
        status=STATUS_UNAVAILABLE,
    )


def pending_classification() -> Classification:
    """Заявка, которую ещё не пытались разобрать."""

    return Classification(
        category=UNCLASSIFIED_CATEGORY,
        summary="",
        needs_review=True,
        source=REASON_PENDING,
        status=STATUS_PENDING,
    )


_CATEGORY_ALIASES: dict[str, str] = {
    "новый заказ": "Новый заказ",
    "новые заказы": "Новый заказ",
    "новая работа": "Новый заказ",
    "текущий заказ": "Текущий заказ",
    "существующий заказ": "Текущий заказ",
    "текущий проект": "Текущий заказ",
    "другое": "Другое",
    "прочее": "Другое",
}


def canonical_category(value: object) -> str | None:
    """Приводит категорию из ответа модели к одной из трёх или возвращает None."""

    text = " ".join(str(value or "").split()).strip(" .,:;!?\"'«»")
    folded = text.casefold()
    if not folded:
        return None
    for category in CATEGORIES:
        if folded == category.casefold():
            return category
    return _CATEGORY_ALIASES.get(folded)


def clean_summary(value: object, limit: int = MAX_SUMMARY_LENGTH) -> str:
    """Убирает переводы строк и обрезает описание до разумной длины."""

    text = " ".join(str(value or "").split())
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


def parse_flag(value: object, *, default: bool = True) -> bool:
    """Разбирает признак ручной проверки; непонятное значение считаем «нужна»."""

    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return bool(value)
    if isinstance(value, str):
        folded = value.strip().casefold()
        if folded in TRUTHY:
            return True
        if folded in FALSY:
            return False
    return default


def classification_from_answer(content: object, *, source: str) -> Classification:
    """Проверяет ответ модели и собирает результат.

    Пустой ответ, неразобранный JSON и неизвестная категория — ошибка:
    вызывающий код сохранит заявку без классификации.
    """

    if not isinstance(content, str) or not content.strip():
        raise ClassificationError(
            "Модель вернула пустой ответ.",
            REASON_EMPTY_ANSWER,
        )

    parsed = parse_model_answer(content)
    category = canonical_category(parsed.get("category"))
    if category is None:
        received = clean_summary(parsed.get("category"), 60) or "поле отсутствует"
        raise ClassificationError(
            f"Неизвестная категория в ответе модели: {received}.",
            REASON_UNKNOWN_CATEGORY,
        )

    description = parsed.get("description")
    if description is None:
        description = parsed.get("summary")
        if description is not None:
            logger.warning("Модель вернула описание в поле summary, а не description.")

    needs_review = parse_flag(parsed.get("needs_review"), default=True)
    if category == "Другое" and not needs_review:
        # Для категории «Другое» ручная проверка обязательна.
        needs_review = True

    if "needs_review" not in parsed:
        logger.warning("В ответе модели нет поля needs_review — считаем, что нужна проверка.")

    return Classification(
        category=category,
        summary=clean_summary(description),
        needs_review=needs_review,
        source=source,
        status=STATUS_MODEL,
    )


# --- Промпт ------------------------------------------------------------------

SYSTEM_PROMPT = (
    "Ты — помощник учебной студии «Линия». Студия делает лендинги и небольшие "
    "сайты для малого бизнеса.\n"
    "Разложи заявку клиента ровно по одной категории:\n"
    "— «Новый заказ»: человек хочет заказать новую работу;\n"
    "— «Текущий заказ»: вопрос или изменение по существующему заказу;\n"
    "— «Другое»: недостаточно информации, другая тема или в обращении "
    "смешаны две категории.\n"
    "Ответ верни строго в формате json, без пояснений и без markdown:\n"
    '{"category": "Новый заказ", "description": "короткое описание заявки '
    'одной фразой", "needs_review": false}\n'
    "Поле needs_review ставь true, если заявку должен посмотреть человек: "
    "мало данных, непонятная тема или смешаны две категории."
)


def build_user_prompt(subject: str, body: str) -> str:
    """Текст заявки для модели с ограничением длины."""

    text = f"Тема: {subject}\n\nТекст заявки:\n{body}".strip()
    if len(text) > MAX_MODEL_INPUT:
        text = text[:MAX_MODEL_INPUT].rstrip() + "…"
    return text


# --- Ответ сервиса модели ----------------------------------------------------

_JSON_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)


def extract_content(data: object) -> str:
    """Достаёт текст ответа из OpenAI-совместимого JSON."""

    if not isinstance(data, Mapping):
        raise ClassificationError(
            "Сервис модели вернул не объект JSON.",
            REASON_BAD_JSON,
        )
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ClassificationError(
            "В ответе модели нет ни одного варианта ответа.",
            REASON_BAD_JSON,
        )
    first = choices[0]
    if not isinstance(first, Mapping):
        raise ClassificationError("Неожиданный формат ответа модели.", REASON_BAD_JSON)

    finish_reason = first.get("finish_reason")
    if finish_reason == "length":
        raise ClassificationError(
            "Ответ модели обрезан: не хватило лимита длины.",
            REASON_TRUNCATED,
        )
    if finish_reason == "content_filter":
        raise ClassificationError(
            "Ответ модели заблокирован проверкой содержимого.",
            REASON_FILTERED,
        )

    message = first.get("message")
    if not isinstance(message, Mapping):
        raise ClassificationError("В ответе модели нет сообщения.", REASON_BAD_JSON)
    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        raise ClassificationError("Модель вернула пустой ответ.", REASON_EMPTY_ANSWER)
    return content


def parse_model_answer(content: str) -> Mapping[str, object]:
    """Разбирает JSON из ответа модели, терпя markdown-обёртку."""

    text = _JSON_FENCE_RE.sub("", content.strip()).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end <= start:
        raise ClassificationError(
            "В ответе модели нет JSON-объекта.",
            REASON_BAD_JSON,
        )
    try:
        parsed = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ClassificationError(
            f"Не удалось разобрать JSON модели: {exc}",
            REASON_BAD_JSON,
        ) from exc
    if not isinstance(parsed, Mapping):
        raise ClassificationError(
            "Модель вернула JSON, но не объект.",
            REASON_BAD_JSON,
        )
    return parsed


Transport = Callable[[str, bytes, Mapping[str, str], float], object]
Getter = Callable[[str, Mapping[str, str], float], object]

# Коды ответа DeepSeek и понятная причина для карточки заявки.
_HTTP_REASONS: dict[int, str] = {
    400: REASON_REQUEST,
    401: REASON_AUTH,
    402: REASON_BALANCE,
    403: REASON_FORBIDDEN,
    404: REASON_NO_MODEL,
    429: REASON_RATE,
    502: REASON_SERVER,
    503: REASON_SERVER,
    504: REASON_SERVER,
}


def _reason_for_status(status: int) -> str:
    if status in _HTTP_REASONS:
        return _HTTP_REASONS[status]
    if status >= 500:
        return REASON_SERVER
    return REASON_REQUEST


def _request_json(
    method: str,
    url: str,
    payload: bytes | None,
    headers: Mapping[str, str],
    timeout: float,
) -> object:
    """Отправляет запрос к API и возвращает разобранный JSON.

    Любая ошибка превращается в :class:`ClassificationError` с короткой
    причиной; текст ошибки проходит через маскирование, поэтому ключ API не
    может попасть в лог или на страницу.
    """

    request = urllib.request.Request(
        url,
        data=payload,
        headers=dict(headers),
        method=method,
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", "replace")[:300].strip()
        except Exception:  # noqa: BLE001 — тело ошибки необязательно
            detail = ""
        detail = settings.mask_secrets(detail)
        message = f"Сервис модели ответил ошибкой {exc.code}."
        if detail:
            message += f" {detail}"
        raise ClassificationError(message, _reason_for_status(exc.code)) from exc
    except urllib.error.URLError as exc:
        raise ClassificationError(
            f"Не удалось связаться с сервисом модели: {exc.reason}",
            REASON_NETWORK,
        ) from exc
    except (TimeoutError, OSError) as exc:
        raise ClassificationError(
            f"Сервис модели не ответил вовремя: {exc}",
            REASON_TIMEOUT,
        ) from exc

    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ClassificationError(
            "Сервис модели вернул не JSON.",
            REASON_BAD_JSON,
        ) from exc


def http_json_transport(
    url: str,
    payload: bytes,
    headers: Mapping[str, str],
    timeout: float,
) -> object:
    """POST-запрос к чат-модели (по умолчанию — urllib)."""

    return _request_json("POST", url, payload, headers, timeout)


def http_get_json(url: str, headers: Mapping[str, str], timeout: float) -> object:
    """GET-запрос к API: баланс, список моделей. Бесплатно и без токенов."""

    return _request_json("GET", url, None, headers, timeout)


class ModelClassifier:
    """Классификация через OpenAI-совместимый API (ProxyAPI или DeepSeek)."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = DEFAULT_BASE_URL,
        model: str = DEFAULT_MODEL,
        timeout: float = DEFAULT_TIMEOUT,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        reasoning: str = "",
        json_mode: bool = True,
        transport: Transport = http_json_transport,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.reasoning = reasoning
        self.json_mode = json_mode
        self._transport = transport
        self.name = f"модель {model}"

    @property
    def endpoint(self) -> str:
        return f"{self.base_url}/chat/completions"

    def build_payload(self, subject: str, body: str) -> dict[str, object]:
        payload: dict[str, object] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(subject, body)},
            ],
            "temperature": 0,
            "max_tokens": self.max_tokens,
            "stream": False,
        }
        if self.json_mode:
            payload["response_format"] = {"type": "json_object"}
        if self.reasoning:
            # ProxyAPI принимает reasoning_effort на /v1/chat/completions.
            payload["reasoning_effort"] = self.reasoning
        return payload

    def classify(self, subject: str, body: str) -> Classification:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = json.dumps(
            self.build_payload(subject, body),
            ensure_ascii=False,
        ).encode("utf-8")

        data = self._transport(self.endpoint, payload, headers, self.timeout)
        return classification_from_answer(extract_content(data), source=self.name)


# --- Демонстрационный режим --------------------------------------------------

DEMO_NAME = "демонстрационный режим"
DEMO_REPLIES: tuple[str, ...] = (
    "ok",
    "empty",
    "spaces",
    "unknown",
    "broken",
    "error",
    "no_flag",
)

_DEMO_DESCRIPTIONS: dict[str, str] = {
    "Новый заказ": "Заявка на новую работу (демонстрационный режим).",
    "Текущий заказ": "Обращение по текущему заказу (демонстрационный режим).",
    "Другое": "Данных мало или смешаны категории (демонстрационный режим).",
}

_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "Новый заказ",
        (
            "новый сайт",
            "нового сайта",
            "нужен сайт",
            "сделать сайт",
            "заказать",
            "с нуля",
            "лендинг",
            "одностраничн",
            "визитк",
            "сайт-визит",
            "интернет-магазин",
            "корпоративн",
            "портфолио",
            "промо",
            "разработ",
            "сверстать",
            "дизайн",
        ),
    ),
    (
        "Текущий заказ",
        (
            "правк",
            "поправ",
            "исправ",
            "измен",
            "помен",
            "заменить",
            "доработ",
            "переработ",
            "переделать",
            "обновить",
            "добавить на сайт",
            "текущ",
            "существующ",
            "редактир",
            "на нашем сайте",
            "счёт",
            "счет",
            "договор",
            "макет",
            "когда будет готов",
            "статус заказа",
        ),
    ),
)


def rule_category(subject: str, body: str) -> str:
    """Категория по ключевым словам — только для демонстрационного режима."""

    subject_text = subject.casefold()
    full_text = f"{subject_text}\n{body.casefold()}"

    scores: dict[str, int] = {}
    for category, keywords in _RULES:
        score = 0
        for keyword in keywords:
            if keyword in full_text:
                score += 1
            if keyword in subject_text:
                score += 2
        scores[category] = score

    best = max(scores.values())
    if best == 0:
        return "Другое"
    return next(name for name, _ in _RULES if scores[name] == best)


class DemoClassifier:
    """Демонстрационный режим: тот же разбор ответа, но без сети и оплаты.

    Значение ``reply`` задаёт, что «ответит» модель:

    * ``ok`` — правильный JSON;
    * ``empty`` — пустая строка;
    * ``spaces`` — только пробелы (штатный сбой JSON-режима DeepSeek);
    * ``unknown`` — неизвестная категория;
    * ``broken`` — не JSON;
    * ``error`` — ошибка связи;
    * ``no_flag`` — JSON без признака ручной проверки.
    """

    def __init__(self, reply: str = "ok") -> None:
        chosen = (reply or "ok").strip().casefold()
        self.reply = chosen if chosen in DEMO_REPLIES else "ok"
        self.name = f"{DEMO_NAME} (ответ: {self.reply})"

    def build_content(self, subject: str, body: str) -> str:
        """Готовит строку ответа — так же, как её вернул бы сервис модели."""

        category = rule_category(subject, body)
        answer: dict[str, object] = {
            "category": category,
            "description": _DEMO_DESCRIPTIONS[category],
            "needs_review": category == "Другое",
        }

        if self.reply == "empty":
            return ""
        if self.reply == "spaces":
            return " " * 40
        if self.reply == "unknown":
            answer["category"] = "Срочно и дорого"
            return json.dumps(answer, ensure_ascii=False)
        if self.reply == "broken":
            return "{категория: Новый заказ"
        if self.reply == "no_flag":
            answer.pop("needs_review")
        return json.dumps(answer, ensure_ascii=False)

    def classify(self, subject: str, body: str) -> Classification:
        if self.reply == "error":
            raise ClassificationError("демонстрационный сбой связи с моделью")
        return classification_from_answer(
            self.build_content(subject, body),
            source=self.name,
        )


# --- Выбор классификатора ----------------------------------------------------


def _first_env(env: Mapping[str, str], *names: str) -> str:
    for name in names:
        value = (env.get(name) or "").strip()
        if value:
            return value
    return ""


def _float_env(env: Mapping[str, str], name: str, default: float) -> float:
    raw = (env.get(name) or "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        logger.warning("Не понимаю значение %s=%r, беру %.0f с.", name, raw, default)
        return default
    return min(max(value, 1.0), 120.0)


def _int_env(env: Mapping[str, str], name: str, default: int, low: int, high: int) -> int:
    raw = (env.get(name) or "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        logger.warning("Не понимаю значение %s=%r, беру %d.", name, raw, default)
        return default
    return min(max(value, low), high)


def _flag_env(env: Mapping[str, str], name: str, default: bool) -> bool:
    raw = (env.get(name) or "").strip().casefold()
    if not raw:
        return default
    if raw in TRUTHY:
        return True
    if raw in FALSY:
        return False
    return default


def api_key_from_env(env: Mapping[str, str] | None = None) -> str:
    """Ключ доступа к API из окружения или ``.env`` (значение не логируется)."""

    return _first_env(
        os.environ if env is None else env,
        "MODEL_API_KEY",
        "DEEPSEEK_API_KEY",
        "CLASSIFIER_API_KEY",
        "OPENAI_API_KEY",
    )


def reasoning_from_env(env: Mapping[str, str]) -> str:
    """Уровень размышлений из MODEL_REASONING (пусто — не отправлять вовсе)."""

    raw = (env.get("MODEL_REASONING") or "").strip().casefold()
    if raw in REASONING_OFF:
        return ""
    if raw in REASONING_EFFORTS:
        return raw
    logger.warning(
        "Не понимаю значение MODEL_REASONING=%r, беру пустое (без размышлений).",
        raw,
    )
    return ""


def daily_limit(env: Mapping[str, str] | None = None) -> int:
    """Сколько обращений к модели разрешено в день (включая неуспешные)."""

    return _int_env(
        os.environ if env is None else env,
        "MODEL_DAILY_LIMIT",
        DEFAULT_DAILY_LIMIT,
        1,
        MAX_DAILY_LIMIT,
    )


def build_classifier(env: Mapping[str, str] | None = None) -> Classifier | None:
    """Выбирает модель, демонстрационный режим или «без классификации»."""

    env = os.environ if env is None else env
    mode = (env.get("MODEL_MODE") or env.get("CLASSIFIER_MODE") or "auto")
    mode = mode.strip().casefold()

    if mode in {"demo", "демо", "offline"}:
        return DemoClassifier(reply=(env.get("DEMO_MODEL_REPLY") or "ok"))

    api_key = api_key_from_env(env)
    if not api_key:
        if mode in {"model", "api", "online"}:
            logger.warning(
                "MODEL_MODE=%s, но ключ API не задан — заявки сохраняются "
                "без классификации.",
                mode,
            )
        return None

    return ModelClassifier(
        api_key=api_key,
        base_url=_first_env(
            env,
            "MODEL_BASE_URL",
            "DEEPSEEK_BASE_URL",
            "CLASSIFIER_BASE_URL",
        )
        or DEFAULT_BASE_URL,
        model=_first_env(
            env,
            "MODEL_NAME",
            "DEEPSEEK_MODEL",
            "CLASSIFIER_MODEL",
        )
        or DEFAULT_MODEL,
        timeout=_float_env(
            env,
            "MODEL_TIMEOUT",
            _float_env(env, "CLASSIFIER_TIMEOUT", DEFAULT_TIMEOUT),
        ),
        max_tokens=_int_env(
            env,
            "MODEL_MAX_TOKENS",
            DEFAULT_MAX_TOKENS,
            32,
            2000,
        ),
        reasoning=reasoning_from_env(env),
        json_mode=_flag_env(
            env,
            "MODEL_JSON_MODE",
            _flag_env(env, "CLASSIFIER_JSON_MODE", True),
        ),
    )


def describe_classifier(chosen: Classifier | None) -> str:
    """Строка для запуска сервера: чем разбираются заявки."""

    if chosen is None:
        return (
            "выключена: ключ API не задан "
            "(добавьте MODEL_API_KEY в файл .env)"
        )
    if isinstance(chosen, ModelClassifier):
        reasoning = (
            f"размышления: {chosen.reasoning}"
            if chosen.reasoning
            else "размышления не запрашиваются"
        )
        return (
            f"модель {chosen.model} ({chosen.endpoint}), "
            f"ответ до {chosen.max_tokens} токенов, {reasoning}"
        )
    if isinstance(chosen, DemoClassifier):
        return f"демонстрационный режим без запросов к API (ответ: {chosen.reply})"
    return chosen.name


def _auth_headers(api_key: str) -> dict[str, str]:
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def balance_endpoint(base_url: str) -> tuple[str, str]:
    """Адрес проверки баланса и единица измерения для известных провайдеров."""

    parts = urllib.parse.urlsplit(base_url)
    host = parts.netloc.lower()
    if host.endswith("proxyapi.ru"):
        return f"{parts.scheme}://{parts.netloc}/proxyapi/balance", "₽"
    if host.endswith("deepseek.com"):
        return f"{parts.scheme}://{parts.netloc}/user/balance", "USD"
    return "", ""


def check_model_access(
    chosen: Classifier | None,
    *,
    getter: Getter = http_get_json,
    timeout: float = DEFAULT_TIMEOUT,
) -> list[str]:
    """Бесплатно проверяет ключ, баланс и доступные модели.

    Возвращает строки отчёта для команды ``--check-model``. Запросы к модели
    не выполняются, деньги не расходуются.
    """

    if chosen is None:
        return [
            "Ключ API не найден: добавьте MODEL_API_KEY в файл .env.",
            "Без ключа заявки сохраняются, но не классифицируются.",
        ]
    if isinstance(chosen, DemoClassifier):
        return [
            "Включён демонстрационный режим: запросы к API не выполняются.",
            f"Ответ демонстрационной модели: {chosen.reply}.",
        ]

    lines = [
        f"Адрес API: {chosen.base_url}",
        f"Модель в настройках: {chosen.model}",
    ]
    if chosen.reasoning:
        lines.append(f"Размышления: {chosen.reasoning}")
    headers = _auth_headers(chosen.api_key)

    try:
        models = getter(f"{chosen.base_url}/models", headers, timeout)
    except ClassificationError as exc:
        lines.append(
            f"Ключ не принят: {settings.mask_secrets(exc, (chosen.api_key,))}"
        )
        lines.append(
            "Проверьте, что ключ выдан тем же сервисом, на который указывает "
            "адрес API: у ProxyAPI — ключ из console.proxyapi.ru, у DeepSeek — "
            "ключ с platform.deepseek.com."
        )
        return lines

    ids = [
        str(item.get("id"))
        for item in (models.get("data") or [])
        if isinstance(item, Mapping) and item.get("id")
    ] if isinstance(models, Mapping) else []
    lines.append(f"Доступно моделей: {len(ids)}")

    short_name = chosen.model.split("/")[-1].casefold()
    matched = [
        item
        for item in ids
        if item.casefold() == chosen.model.casefold()
        or item.split("/")[-1].casefold() == short_name
    ]
    if matched:
        lines.append(f"Модель доступна: {matched[0]}")
    else:
        examples = ", ".join(ids[:5]) if ids else "список пуст"
        lines.append(
            f"Внимание: модель «{chosen.model}» в списке не найдена. "
            f"Примеры доступных: {examples}"
        )

    endpoint, currency = balance_endpoint(chosen.base_url)
    if not endpoint:
        lines.append("Баланс смотрите в кабинете вашего провайдера.")
        return lines

    try:
        balance = getter(endpoint, headers, timeout)
    except ClassificationError as exc:
        lines.append(f"Баланс запросить не удалось: {exc}")
        if "403" in str(exc):
            lines.append(
                "У ключа ProxyAPI может быть выключено разрешение "
                "«Запрос баланса» — включите его в настройках ключа."
            )
        return lines

    available, description = _describe_balance(balance, currency)
    lines.append(f"Баланс: {description}")
    if not available:
        lines.append(
            "Пополните баланс в кабинете провайдера: пока там пусто, запросы "
            "отклоняются с ошибкой 402."
        )
        return lines

    if matched:
        lines.append("Ключ и баланс в порядке — можно запускать сервис.")
    return lines


def _describe_balance(balance: object, currency: str = "") -> tuple[bool, str]:
    """Разбирает ответ о балансе ProxyAPI (``{"balance": …}``) или DeepSeek."""

    if not isinstance(balance, Mapping):
        return False, "ответ сервиса непонятен"

    if "balance" in balance:  # ProxyAPI: {"balance": 1234.56}
        try:
            amount = float(balance["balance"])
        except (TypeError, ValueError):
            return True, f"{balance['balance']} {currency}".strip()
        return amount > 0, f"{amount:.2f} {currency}".strip()

    available = bool(balance.get("is_available"))
    infos = balance.get("balance_infos")
    parts: list[str] = []
    if isinstance(infos, list):
        for info in infos:
            if isinstance(info, Mapping):
                parts.append(
                    f"{info.get('total_balance', '?')} {info.get('currency', '')}".strip()
                )
    text = ", ".join(parts) if parts else "данных нет"
    if not available:
        text += " (недостаточно для запросов)"
    return available, text
