"""Настройки сервиса: чтение файла ``.env`` и сокрытие секретов.

Сервис использует только стандартную библиотеку, поэтому разбор ``.env``
сделан вручную. Поддерживаются строки ``КЛЮЧ=значение``, комментарии через
``#``, пустые строки, необязательный префикс ``export`` и кавычки вокруг
значения. Значения из настоящего окружения имеют приоритет над файлом.

Модуль также умеет вырезать секреты из любых сообщений: ключ API не должен
попадать в логи, на страницу или в текст ошибок.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Iterable, Mapping, MutableMapping

# Переменные, значения которых нельзя показывать в логах и сообщениях.
SECRET_ENV_NAMES: tuple[str, ...] = (
    "MODEL_API_KEY",
    "DEEPSEEK_API_KEY",
    "CLASSIFIER_API_KEY",
    "OPENAI_API_KEY",
)

MASK = "***"

_LINE_RE = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")
_KEY_LIKE_RE = re.compile(r"\bsk-[A-Za-z0-9_\-]{6,}")
_BEARER_RE = re.compile(r"(?i)\bbearer\s+\S+")


def parse_env_file(text: str) -> dict[str, str]:
    """Разбирает содержимое ``.env`` в словарь, не трогая окружение."""

    values: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _LINE_RE.match(line)
        if match is None:
            continue
        name, raw_value = match.group(1), match.group(2).strip()
        if raw_value[:1] in {'"', "'"}:
            quote = raw_value[0]
            end = raw_value.find(quote, 1)
            value = raw_value[1:end] if end != -1 else raw_value[1:]
        else:
            value = raw_value.split("#", 1)[0].strip()
        values[name] = value
    return values


def load_env_file(
    path: str | Path,
    env: MutableMapping[str, str] | None = None,
) -> list[str]:
    """Дополняет окружение значениями из файла.

    Возвращает только имена загруженных переменных — значения не логируются.
    Уже заданные в окружении переменные не перезаписываются.
    """

    target: MutableMapping[str, str] = os.environ if env is None else env
    file_path = Path(path)
    if not file_path.is_file():
        return []

    try:
        text = file_path.read_text(encoding="utf-8")
    except OSError:
        return []

    loaded: list[str] = []
    for name, value in parse_env_file(text).items():
        if not value or target.get(name):
            continue
        target[name] = value
        loaded.append(name)
    return loaded


def collect_secrets(env: Mapping[str, str] | None = None) -> tuple[str, ...]:
    """Значения секретных переменных, которые нужно вырезать из сообщений."""

    source: Mapping[str, str] = os.environ if env is None else env
    secrets: list[str] = []
    for name in SECRET_ENV_NAMES:
        value = (source.get(name) or "").strip()
        if len(value) >= 8:
            secrets.append(value)
    return tuple(secrets)


def mask_secrets(text: object, secrets: Iterable[str] = ()) -> str:
    """Убирает из текста ключи API: известные значения и похожие на ключ строки."""

    masked = _BEARER_RE.sub(f"Bearer {MASK}", str(text))
    masked = _KEY_LIKE_RE.sub(MASK, masked)
    for secret in secrets:
        if secret:
            masked = masked.replace(secret, MASK)
    return masked


def describe_loaded(names: Iterable[str]) -> str:
    """Строка для запуска сервера: какие переменные взяты из ``.env``."""

    listed = ", ".join(sorted(set(names)))
    return f"настройки из .env: {listed}" if listed else "файл .env не найден или пуст"
