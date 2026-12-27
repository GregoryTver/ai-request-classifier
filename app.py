"""Мини-сервис заявок учебной студии «Линия».

Сервер использует только стандартную библиотеку Python: форма с проверкой
полей, список заявок и классификация через DeepSeek API.

Порядок обработки новой заявки:

1. заявка сохраняется в SQLite — она не потеряется, даже если модель молчит;
2. тема и текст уходят в модель (не больше дневного лимита обращений);
3. ответ проверяется и записывается в ту же самую заявку.

Если модель не ответила, ключа нет или исчерпан лимит, заявка остаётся
сохранённой со состоянием «Классификация недоступна»; повторная обработка
(``--reclassify``) обновляет эту же запись, а не создаёт новую.
"""

from __future__ import annotations

import argparse
import html
import logging
import os
import sqlite3
import sys
import threading
import webbrowser
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from string import Template
from urllib.parse import parse_qs, quote, urlparse

import classifier
import settings
from classifier import Classification, Classifier, describe_classifier

BASE_DIR = Path(__file__).resolve().parent
TEMPLATE_PATH = BASE_DIR / "templates" / "index.html"
STATIC_DIR = BASE_DIR / "static"
DEFAULT_DB_PATH = BASE_DIR / "data" / "appeals.db"
DEFAULT_ENV_PATH = BASE_DIR / ".env"
EXPORT_DEFAULT_PATH = BASE_DIR / "data" / "appeals.html"

MAX_SUBJECT_LENGTH = 80
MAX_BODY_LENGTH = 2000
MAX_REQUEST_BYTES = 64 * 1024

PAGE_TEMPLATE = Template(TEMPLATE_PATH.read_text(encoding="utf-8"))
APPEALS_TEMPLATE = Template(
    (BASE_DIR / "templates" / "appeals.html").read_text(encoding="utf-8")
)
STATIC_FILES = {
    "/static/style.css": ("style.css", "text/css; charset=utf-8"),
    "/static/favicon.svg": ("favicon.svg", "image/svg+xml"),
}

CSP = (
    "default-src 'self'; style-src 'self'; img-src 'self' data:; "
    "base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
)

logger = logging.getLogger("liniya")


@dataclass(frozen=True)
class Appeal:
    """Одна сохранённая заявка."""

    id: int
    subject: str
    body: str
    status: str
    category: str
    summary: str
    needs_review: bool
    classified_by: str
    created_at: str

    @property
    def category_code(self) -> str:
        """Короткий код категории для оформления карточки."""

        return classifier.CATEGORY_CODES.get(self.category, "other")

    @property
    def status_code(self) -> str:
        """Короткий код состояния обработки для оформления карточки."""

        return _STATUS_CODES.get(self.status, "pending")

    @property
    def is_classified(self) -> bool:
        """Категорию поставила модель."""

        return self.status == classifier.STATUS_MODEL


_SCHEMA = """
CREATE TABLE IF NOT EXISTS appeals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    subject TEXT NOT NULL CHECK (length(subject) BETWEEN 1 AND 80),
    body TEXT NOT NULL CHECK (length(body) BETWEEN 1 AND 2000),
    status TEXT NOT NULL DEFAULT 'Ожидает классификации',
    category TEXT NOT NULL DEFAULT 'Не определена',
    summary TEXT NOT NULL DEFAULT '',
    needs_review INTEGER NOT NULL DEFAULT 1,
    classified_by TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS model_usage (
    day TEXT PRIMARY KEY,
    calls INTEGER NOT NULL DEFAULT 0 CHECK (calls >= 0)
);
"""

# Колонки, добавленные после первой версии сервиса: старые базы обновляются
# на месте, заявки при этом не теряются.
_ADDED_COLUMNS: tuple[tuple[str, str], ...] = (
    ("category", "TEXT NOT NULL DEFAULT 'Не определена'"),
    ("summary", "TEXT NOT NULL DEFAULT ''"),
    ("classified_by", "TEXT NOT NULL DEFAULT ''"),
    ("needs_review", "INTEGER NOT NULL DEFAULT 1"),
)

_STATUS_CODES = {
    classifier.STATUS_MODEL: "model",
    classifier.STATUS_UNAVAILABLE: "unavailable",
    classifier.STATUS_PENDING: "pending",
}

_APPEAL_COLUMNS = (
    "id, subject, body, status, category, summary, needs_review, "
    "classified_by, created_at"
)

# Состояния, которые понимает текущая версия сервиса.
_KNOWN_STATUSES = (
    classifier.STATUS_MODEL,
    classifier.STATUS_UNAVAILABLE,
    classifier.STATUS_PENDING,
)


def current_timestamp() -> str:
    """Текущее локальное время в виде ISO 8601 (с часовым поясом)."""

    return datetime.now().astimezone().isoformat(timespec="seconds")


def today() -> str:
    """Сегодняшняя дата по местному времени — ключ дневного счётчика."""

    return datetime.now().astimezone().date().isoformat()


class AppealStore:
    """Хранилище заявок и счётчика обращений к модели в SQLite."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as connection:
            connection.executescript(_SCHEMA)
            _add_missing_columns(connection)
            reset = _reset_legacy_rows(connection)
        if reset:
            logger.info(
                "Заявок из прошлых версий переведено в «%s»: %s. "
                "Разобрать их можно командой --reclassify.",
                classifier.STATUS_PENDING,
                reset,
            )

    def _connect(self) -> sqlite3.Connection:
        # isolation_level=None — управляем транзакциями сами: счётчик обращений
        # к модели должен увеличиваться атомарно при нескольких потоках сервера.
        connection = sqlite3.connect(self.db_path, timeout=5.0, isolation_level=None)
        connection.row_factory = sqlite3.Row
        return connection

    def add(
        self,
        subject: str,
        body: str,
        classification: Classification | None = None,
    ) -> Appeal:
        """Сохраняет заявку (по умолчанию — ещё не разобранную)."""

        if classification is None:
            classification = classifier.pending_classification()
        created_at = current_timestamp()
        with closing(self._connect()) as connection:
            cursor = connection.execute(
                "INSERT INTO appeals "
                "(subject, body, status, category, summary, needs_review, "
                "classified_by, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    subject,
                    body,
                    classification.status,
                    classification.category,
                    classification.summary,
                    int(classification.needs_review),
                    classification.source,
                    created_at,
                ),
            )
            appeal_id = int(cursor.lastrowid)
        return Appeal(
            id=appeal_id,
            subject=subject,
            body=body,
            status=classification.status,
            category=classification.category,
            summary=classification.summary,
            needs_review=classification.needs_review,
            classified_by=classification.source,
            created_at=created_at,
        )

    def update_classification(
        self,
        appeal_id: int,
        classification: Classification,
    ) -> Appeal | None:
        """Записывает результат разбора в уже сохранённую заявку."""

        with closing(self._connect()) as connection:
            cursor = connection.execute(
                "UPDATE appeals SET status = ?, category = ?, summary = ?, "
                "needs_review = ?, classified_by = ? WHERE id = ?",
                (
                    classification.status,
                    classification.category,
                    classification.summary,
                    int(classification.needs_review),
                    classification.source,
                    appeal_id,
                ),
            )
            if cursor.rowcount == 0:
                return None
        return self.get(appeal_id)

    def get(self, appeal_id: int) -> Appeal | None:
        with closing(self._connect()) as connection:
            row = connection.execute(
                f"SELECT {_APPEAL_COLUMNS} FROM appeals WHERE id = ?",
                (appeal_id,),
            ).fetchone()
        return _row_to_appeal(row) if row is not None else None

    def list_all(self) -> list[Appeal]:
        with closing(self._connect()) as connection:
            rows = connection.execute(
                f"SELECT {_APPEAL_COLUMNS} FROM appeals ORDER BY id DESC"
            ).fetchall()
        return [_row_to_appeal(row) for row in rows]

    def count(self) -> int:
        with closing(self._connect()) as connection:
            row = connection.execute("SELECT COUNT(*) AS total FROM appeals").fetchone()
        return int(row["total"])

    def list_unclassified(self) -> list[Appeal]:
        """Заявки без категории: их можно разобрать повторно."""

        with closing(self._connect()) as connection:
            rows = connection.execute(
                f"SELECT {_APPEAL_COLUMNS} FROM appeals "
                "WHERE status IN (?, ?) OR category = ? ORDER BY id",
                (
                    classifier.STATUS_PENDING,
                    classifier.STATUS_UNAVAILABLE,
                    classifier.UNCLASSIFIED_CATEGORY,
                ),
            ).fetchall()
        return [_row_to_appeal(row) for row in rows]

    def model_calls(self, day: str) -> int:
        """Сколько обращений к модели уже сделано в этот день."""

        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT calls FROM model_usage WHERE day = ?",
                (day,),
            ).fetchone()
        return int(row["calls"]) if row is not None else 0

    def register_model_attempt(self, day: str, limit: int) -> bool:
        """Занимает одну попытку обращения к модели.

        Возвращает False, если дневной лимит уже исчерпан. Попытка считается
        израсходованной даже при ошибке модели, поэтому счётчик увеличивается
        до самого запроса.
        """

        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                row = connection.execute(
                    "SELECT calls FROM model_usage WHERE day = ?",
                    (day,),
                ).fetchone()
                used = int(row["calls"]) if row is not None else 0
                if used >= limit:
                    connection.execute("ROLLBACK")
                    return False
                connection.execute(
                    "INSERT INTO model_usage (day, calls) VALUES (?, 1) "
                    "ON CONFLICT(day) DO UPDATE SET calls = calls + 1",
                    (day,),
                )
                connection.execute("COMMIT")
            except Exception:
                connection.execute("ROLLBACK")
                raise
        return True

    def reset_model_calls(self, day: str) -> None:
        """Обнуляет счётчик обращений за указанный день."""

        with closing(self._connect()) as connection:
            connection.execute("DELETE FROM model_usage WHERE day = ?", (day,))


def _add_missing_columns(connection: sqlite3.Connection) -> None:
    """Дополняет старую базу новыми колонками."""

    existing = {
        row["name"] for row in connection.execute("PRAGMA table_info(appeals)")
    }
    for name, definition in _ADDED_COLUMNS:
        if name not in existing:
            connection.execute(f"ALTER TABLE appeals ADD COLUMN {name} {definition}")


def _reset_legacy_rows(connection: sqlite3.Connection) -> int:
    """Возвращает в очередь заявки со состояниями прошлых версий сервиса.

    Раньше категории ставили правила по ключевым словам, а состояния
    назывались иначе. Такие заявки снова ждут классификации моделью; тексты
    заявок при этом не меняются.
    """

    placeholders = ", ".join("?" * len(_KNOWN_STATUSES))
    cursor = connection.execute(
        "UPDATE appeals SET status = ?, category = ?, summary = '', "
        "needs_review = 1, classified_by = '' "
        f"WHERE status NOT IN ({placeholders})",
        (
            classifier.STATUS_PENDING,
            classifier.UNCLASSIFIED_CATEGORY,
            *_KNOWN_STATUSES,
        ),
    )
    return cursor.rowcount


def _row_to_appeal(row: sqlite3.Row) -> Appeal:
    return Appeal(
        id=row["id"],
        subject=row["subject"],
        body=row["body"],
        status=row["status"],
        category=row["category"],
        summary=row["summary"],
        needs_review=bool(row["needs_review"]),
        classified_by=row["classified_by"],
        created_at=row["created_at"],
    )


def validate_appeal(subject_raw: str, body_raw: str) -> tuple[str, str, dict[str, str]]:
    """Нормализует поля и возвращает текст ошибок для каждого поля."""

    subject = " ".join(subject_raw.split())
    body = body_raw.replace("\r\n", "\n").replace("\r", "\n").strip()
    errors: dict[str, str] = {}

    if not subject:
        errors["subject"] = "Укажите тему: коротко опишите, о чём заявка."
    elif len(subject) > MAX_SUBJECT_LENGTH:
        errors["subject"] = (
            f"Сократите тему до {MAX_SUBJECT_LENGTH} символов: сейчас {len(subject)}."
        )

    if not body:
        errors["body"] = "Добавьте текст заявки: опишите задачу или вопрос."
    elif len(body) > MAX_BODY_LENGTH:
        errors["body"] = (
            f"Сократите текст до {MAX_BODY_LENGTH} символов: сейчас {len(body)}."
        )

    return subject, body, errors


def format_created_at(value: str) -> str:
    """Показывает дату в понятном виде; при ошибке возвращает исходную строку."""

    try:
        moment = datetime.fromisoformat(value)
    except ValueError:
        return value
    return moment.strftime("%d.%m.%Y, %H:%M")


def requests_word(count: int) -> str:
    """Склонение слова «заявка» для подписи количества."""

    last_two = abs(count) % 100
    last_one = last_two % 10
    if 11 <= last_two <= 19:
        return "заявок"
    if last_one == 1:
        return "заявка"
    if 2 <= last_one <= 4:
        return "заявки"
    return "заявок"


def _escape(value: object) -> str:
    return html.escape(str(value), quote=True)


def _comparable(value: str) -> str:
    """Текст без разницы в регистре, пробелах и краевой пунктуации."""

    return " ".join(value.split()).casefold().strip(" .,:;!?…«»\"'")


def summary_to_show(appeal: Appeal) -> str:
    """Описание к показу или пустая строка, если оно повторяет саму заявку."""

    summary = appeal.summary.strip()
    if not summary:
        return ""

    short_summary = _comparable(summary)
    if not short_summary:
        return ""
    if short_summary in {_comparable(appeal.subject), _comparable(appeal.body)}:
        return ""
    if _comparable(appeal.body).startswith(short_summary):
        return ""
    return summary


def reason_text(reason: str, daily_limit: int) -> str:
    """Понятная причина, по которой классификации нет."""

    if reason == classifier.REASON_LIMIT:
        return f"дневной лимит обращений к модели исчерпан ({daily_limit} в день)"
    if reason == classifier.REASON_NO_KEY:
        return "ключ API не задан — добавьте DEEPSEEK_API_KEY в файл .env"
    if reason == classifier.REASON_MODEL_ERROR:
        return "модель не ответила или вернула ответ, который нельзя принять"
    if reason == classifier.REASON_PENDING:
        return "обработка ещё не выполнялась"
    return reason or "обработка ещё не выполнялась"


def render_review(appeal: Appeal) -> str:
    """Значок необходимости ручной проверки."""

    if appeal.needs_review:
        return '<span class="review review--needed">Нужна ручная проверка</span>'
    if appeal.is_classified:
        return '<span class="review review--done">Проверка не требуется</span>'
    return ""


def render_requests(appeals: list[Appeal]) -> str:
    if not appeals:
        return (
            '<div class="empty-state">'
            '<span class="empty-mark" aria-hidden="true"></span>'
            '<p class="empty-title">Пока нет сохранённых заявок</p>'
            '<p class="empty-text">Заполните форму — первая заявка сразу появится здесь.</p>'
            "</div>"
        )

    cards: list[str] = []
    for appeal in appeals:
        summary_html = ""
        summary = summary_to_show(appeal)
        if summary:
            summary_html = f'  <p class="request-summary">{_escape(summary)}</p>\n'
        source_html = ""
        if appeal.classified_by:
            source_html = (
                f'<span class="classified-by">{_escape(appeal.classified_by)}</span>'
            )
        cards.append(
            f'<article class="request-card" id="appeal-{appeal.id}">\n'
            '  <header class="request-head">\n'
            '    <div class="request-meta">\n'
            f'      <p class="request-number">Заявка № {appeal.id}</p>\n'
            '      <p class="request-date">'
            f'<time datetime="{_escape(appeal.created_at)}">'
            f"{_escape(format_created_at(appeal.created_at))}</time></p>\n"
            "    </div>\n"
            f'    <span class="status status--{appeal.status_code}">'
            f"{_escape(appeal.status)}</span>\n"
            "  </header>\n"
            '  <p class="request-tags">\n'
            f'    <span class="category category--{appeal.category_code}">'
            f"{_escape(appeal.category)}</span>\n"
            f"    {render_review(appeal)}\n"
            f"    {source_html}\n"
            "  </p>\n"
            f'  <h3 class="request-subject">{_escape(appeal.subject)}</h3>\n'
            f"{summary_html}"
            f'  <p class="request-body">{_escape(appeal.body)}</p>\n'
            "</article>"
        )
    return '<div class="request-list">\n' + "\n".join(cards) + "\n</div>"


def category_counts(appeals: list[Appeal]) -> dict[str, int]:
    """Сколько заявок в каждой категории (плюс неразобранные)."""

    counts = {name: 0 for name in classifier.CATEGORIES}
    counts[classifier.UNCLASSIFIED_CATEGORY] = 0
    for appeal in appeals:
        key = (
            appeal.category
            if appeal.category in counts
            else classifier.UNCLASSIFIED_CATEGORY
        )
        counts[key] += 1
    return counts


def filter_appeals(
    appeals: list[Appeal],
    *,
    category: str | None = None,
    review_only: bool = False,
) -> list[Appeal]:
    """Отбор заявок для простого списка."""

    chosen: list[Appeal] = appeals
    if category in classifier.CATEGORIES or category == classifier.UNCLASSIFIED_CATEGORY:
        chosen = [appeal for appeal in chosen if appeal.category == category]
    if review_only:
        chosen = [appeal for appeal in chosen if appeal.needs_review]
    return chosen


def render_stats(appeals: list[Appeal]) -> str:
    """Сводка: сколько всего заявок и сколько ждут ручной проверки."""

    review_count = sum(1 for appeal in appeals if appeal.needs_review)
    chips = [
        f'<span class="stat"><span class="stat-value">{len(appeals)}</span> всего</span>',
        (
            '<span class="stat"><span class="stat-value">'
            f"{review_count}</span> ждут ручной проверки</span>"
        ),
    ]
    return '<div class="stats">' + "\n  ".join(chips) + "</div>"


def render_filters(
    appeals: list[Appeal],
    *,
    active_category: str | None = None,
    review_only: bool = False,
) -> str:
    """Ссылки-фильтры по категориям и по ручной проверке."""

    counts = category_counts(appeals)
    review_count = sum(1 for appeal in appeals if appeal.needs_review)
    items = [
        (
            "Все",
            len(appeals),
            "/appeals",
            active_category is None and not review_only,
        )
    ]
    for name in (*classifier.CATEGORIES, classifier.UNCLASSIFIED_CATEGORY):
        items.append(
            (
                name,
                counts[name],
                f"/appeals?category={quote(name)}",
                active_category == name and not review_only,
            )
        )
    items.append(
        (
            "Ждут проверки",
            review_count,
            "/appeals?review=1",
            review_only,
        )
    )

    links = []
    for title, count, href, is_active in items:
        active_class = " filter--active" if is_active else ""
        links.append(
            f'<a class="filter{active_class}" href="{_escape(href)}">'
            f"{_escape(title)} <span class=\"filter-count\">{count}</span></a>"
        )
    return (
        '<nav class="filters" aria-label="Фильтры списка заявок">'
        '<span class="filters-label">Показать:</span>\n  '
        + "\n  ".join(links)
        + "</nav>"
    )


def render_appeals_table(appeals: list[Appeal], daily_limit: int) -> str:
    """Компактная таблица заявок для страницы /appeals."""

    if not appeals:
        return (
            '<div class="empty-state">'
            '<span class="empty-mark" aria-hidden="true"></span>'
            '<p class="empty-title">Пока нет поступивших заявок</p>'
            '<p class="empty-text">Заполните форму на главной странице — '
            "заявка появится здесь.</p>"
            "</div>"
        )

    rows: list[str] = []
    for appeal in appeals:
        description = summary_to_show(appeal)
        if not description:
            description = reason_text(appeal.classified_by, daily_limit)
        check = (
            "нужна"
            if appeal.needs_review
            else "не требуется"
        )
        review_class = "review--needed" if appeal.needs_review else "review--done"
        rows.append(
            "<tr>\n"
            f'    <td class="cell-number">{appeal.id}</td>\n'
            '    <td class="cell-date">'
            f'<time datetime="{_escape(appeal.created_at)}">'
            f"{_escape(format_created_at(appeal.created_at))}</time></td>\n"
            "    <td>"
            f'<span class="category category--{appeal.category_code}">'
            f"{_escape(appeal.category)}</span></td>\n"
            f'    <td><span class="review {review_class}">{check}</span></td>\n'
            f'    <td class="cell-subject">{_escape(appeal.subject)}</td>\n'
            f'    <td class="cell-body">{_escape(appeal.body)}</td>\n'
            f'    <td class="cell-summary">{_escape(description)}</td>\n'
            "  </tr>"
        )

    return (
        '<div class="table-scroll">\n'
        '<table class="appeals-table">\n'
        "  <thead>\n"
        "    <tr>\n"
        '      <th scope="col">№</th>\n'
        '      <th scope="col">Дата</th>\n'
        '      <th scope="col">Категория</th>\n'
        '      <th scope="col">Ручная проверка</th>\n'
        '      <th scope="col">Тема</th>\n'
        '      <th scope="col">Текст заявки</th>\n'
        '      <th scope="col">Описание или причина</th>\n'
        "    </tr>\n"
        "  </thead>\n"
        "  <tbody>\n  "
        + "\n  ".join(rows)
        + "\n  </tbody>\n</table>\n</div>"
    )


def render_appeals_page(
    store: AppealStore,
    *,
    category: str | None = None,
    review_only: bool = False,
    daily_limit: int = classifier.DEFAULT_DAILY_LIMIT,
) -> str:
    """Страница ``/appeals``: простой список поступивших заявок."""

    appeals = store.list_all()
    shown = filter_appeals(appeals, category=category, review_only=review_only)

    return APPEALS_TEMPLATE.substitute(
        stats_html=render_stats(appeals),
        filters_html=render_filters(
            appeals,
            active_category=category,
            review_only=review_only,
        ),
        count_text=_escape(f"{len(shown)} {requests_word(len(shown))}"),
        table_html=render_appeals_table(shown, daily_limit),
    )


def build_standalone_page(
    store: AppealStore,
    *,
    daily_limit: int = classifier.DEFAULT_DAILY_LIMIT,
    generated_at: str | None = None,
) -> str:
    """Автономный HTML со списком заявок: открывается одним файлом, без сервера.

    Стили встроены в файл, внешних ссылок нет — страница работает из
    проводника по двойному щелчку и без доступа к сети.
    """

    appeals = store.list_all()
    styles = (STATIC_DIR / "style.css").read_text(encoding="utf-8")
    moment = generated_at or datetime.now().astimezone().strftime("%d.%m.%Y, %H:%M")

    return (
        "<!doctype html>\n"
        '<html lang="ru">\n'
        "<head>\n"
        '  <meta charset="utf-8">\n'
        '  <meta name="viewport" content="width=device-width, initial-scale=1">\n'
        "  <title>Поступившие заявки — студия «Линия»</title>\n"
        '  <meta name="description" content="Снимок списка заявок студии «Линия».">\n'
        "  <style>\n"
        f"{styles}\n"
        "  </style>\n"
        "  <style>\n"
        "    .snapshot-note {\n"
        "      display: flex;\n"
        "      align-items: center;\n"
        "      gap: 10px;\n"
        "      margin-bottom: 18px;\n"
        "      padding: 11px 14px;\n"
        "      border: 1px dashed var(--line-strong);\n"
        "      border-radius: 12px;\n"
        "      background: var(--surface-soft);\n"
        "      color: var(--muted);\n"
        "      font-size: 13px;\n"
        "    }\n"
        "    @media print {\n"
        "      body { background: #fff; }\n"
        "      .table-scroll { overflow: visible; }\n"
        "      .appeals-table thead th { position: static; }\n"
        "    }\n"
        "  </style>\n"
        "</head>\n"
        "<body>\n"
        '  <div class="page">\n'
        '    <header class="site-header">\n'
        '      <span class="brand">\n'
        '        <span class="brand-mark" aria-hidden="true">\n'
        '          <svg viewBox="0 0 32 32" width="32" height="32" fill="none">\n'
        '            <path d="M5 10.5h22" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"/>\n'
        '            <path d="M5 16h13" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"/>\n'
        '            <path d="M5 21.5h22" stroke="#ef8a66" stroke-width="2.2" stroke-linecap="round"/>\n'
        "          </svg>\n"
        "        </span>\n"
        '        <span class="brand-text">\n'
        '          <span class="brand-name">Линия</span>\n'
        '          <span class="brand-note">учебная студия</span>\n'
        "        </span>\n"
        "      </span>\n"
        '      <p class="site-tagline">Лендинги и небольшие сайты для малого бизнеса</p>\n'
        "    </header>\n"
        "    <main>\n"
        '      <section class="intro" aria-labelledby="page-title">\n'
        '        <p class="eyebrow">Поступившие заявки</p>\n'
        '        <h1 id="page-title">Список заявок</h1>\n'
        '        <p class="lead">Снимок списка заявок: категория, описание от модели '
        "и отметка ручной проверки. Новые заявки — сверху.</p>\n"
        "      </section>\n"
        '      <p class="snapshot-note">Файл-снимок от '
        f"{_escape(moment)}. Он не обновляется сам: чтобы получить свежий список, "
        "запустите <code>python app.py --export</code> снова.</p>\n"
        f"      {render_stats(appeals)}\n"
        '      <section class="panel list-panel" aria-labelledby="list-title">\n'
        '        <div class="list-heading">\n'
        "          <div>\n"
        '            <h2 id="list-title">Заявки</h2>\n'
        f'            <p class="panel-subtitle">Всего: {_escape(f"{len(appeals)} {requests_word(len(appeals))}")}.</p>\n'
        "          </div>\n"
        "        </div>\n"
        f"        {render_appeals_table(appeals, daily_limit)}\n"
        "      </section>\n"
        "    </main>\n"
        '    <footer class="site-footer">\n'
        "      <span>Студия «Линия»</span>\n"
        '      <span class="footer-separator" aria-hidden="true"></span>\n'
        "      <span>Заявки хранятся локально</span>\n"
        "    </footer>\n"
        "  </div>\n"
        "</body>\n"
        "</html>\n"
    )


def notice_html(appeal: Appeal, daily_limit: int) -> str:
    """Сообщение после сохранения заявки."""
    if appeal.is_classified:
        check = (
            "Нужна ручная проверка."
            if appeal.needs_review
            else "Ручная проверка не требуется."
        )
        return (
            '<div class="notice notice--success" role="status">'
            '<span class="notice-mark" aria-hidden="true">✓</span>'
            f"<p><strong>Заявка № {appeal.id} сохранена.</strong> "
            f"Категория: «{_escape(appeal.category)}». {check}</p>"
            "</div>"
        )

    return (
        '<div class="notice notice--waiting" role="status">'
        '<span class="notice-mark" aria-hidden="true">…</span>'
        "<p><strong>Заявка сохранена, классификация пока недоступна.</strong> "
        f"Заявка № {appeal.id}. Причина: "
        f"{_escape(reason_text(appeal.classified_by, daily_limit))}.</p>"
        "</div>"
    )


def render_page(
    store: AppealStore,
    *,
    subject_value: str = "",
    body_value: str = "",
    errors: dict[str, str] | None = None,
    created_id: int | None = None,
    daily_limit: int = classifier.DEFAULT_DAILY_LIMIT,
) -> str:
    errors = errors or {}
    subject_error = errors.get("subject", "")
    body_error = errors.get("body", "")
    appeals = store.list_all()

    notice = ""
    if created_id is not None:
        created = store.get(created_id)
        if created is not None:
            notice = notice_html(created, daily_limit)

    form_alert = ""
    if errors:
        form_alert = (
            '<div class="form-alert" role="alert">'
            "<strong>Заявка не сохранена.</strong> "
            "Исправьте ошибки в отмеченных полях."
            "</div>"
        )

    return PAGE_TEMPLATE.substitute(
        notice=notice,
        form_alert=form_alert,
        subject_value=_escape(subject_value),
        subject_field_class=" field--error" if subject_error else "",
        subject_invalid=' aria-invalid="true"' if subject_error else "",
        subject_error_hidden="" if subject_error else " hidden",
        subject_error=_escape(subject_error),
        body_value=_escape(body_value),
        body_field_class=" field--error" if body_error else "",
        body_invalid=' aria-invalid="true"' if body_error else "",
        body_error_hidden="" if body_error else " hidden",
        body_error=_escape(body_error),
        count_text=_escape(f"{len(appeals)} {requests_word(len(appeals))}"),
        requests_html=render_requests(appeals),
    )


def classify_saved_appeal(
    store: AppealStore,
    chosen: Classifier | None,
    appeal: Appeal,
    *,
    daily_limit: int,
    day: str | None = None,
) -> tuple[Classification, str]:
    """Разбирает уже сохранённую заявку и обновляет её же запись.

    Возвращает результат и код исхода: ``ok``, ``no_key``, ``limit``
    или ``error``. Новых заявок здесь не создаётся.
    """

    day = today() if day is None else day

    if chosen is None:
        result = classifier.unavailable_classification(classifier.REASON_NO_KEY)
        store.update_classification(appeal.id, result)
        return result, "no_key"

    if not store.register_model_attempt(day, daily_limit):
        result = classifier.unavailable_classification(classifier.REASON_LIMIT)
        store.update_classification(appeal.id, result)
        return result, "limit"

    try:
        result = chosen.classify(appeal.subject, appeal.body)
    except Exception as exc:  # noqa: BLE001 — сеть и ответы модели разнообразны
        safe_reason = settings.mask_secrets(exc, settings.collect_secrets())
        logger.warning(
            "Заявка № %s: классификация не удалась (%s).",
            appeal.id,
            safe_reason,
        )
        # Причина сбоя показывается в карточке: «нет связи с API DeepSeek»,
        # «на счёте DeepSeek закончились средства» и т. п.
        reason = getattr(exc, "reason", classifier.REASON_MODEL_ERROR)
        result = classifier.unavailable_classification(reason)
        store.update_classification(appeal.id, result)
        return result, "error"

    store.update_classification(appeal.id, result)
    return result, "ok"


class AppealsHTTPServer(ThreadingHTTPServer):
    """HTTP-сервер, который хранит хранилище заявок и настройки классификации."""

    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        store: AppealStore,
        chosen: Classifier | None,
        daily_limit: int,
    ) -> None:
        self.store = store
        self.classifier = chosen
        self.daily_limit = daily_limit
        super().__init__(server_address, AppHandler)


class AppHandler(BaseHTTPRequestHandler):
    server_version = "LiniyaAppeals/2.0"

    @property
    def appeal_store(self) -> AppealStore:
        server = self.server
        if isinstance(server, AppealsHTTPServer):
            return server.store
        raise RuntimeError("Сервер запущен без хранилища заявок.")

    @property
    def appeal_classifier(self) -> Classifier | None:
        server = self.server
        if isinstance(server, AppealsHTTPServer):
            return server.classifier
        raise RuntimeError("Сервер запущен без настроек классификации.")

    @property
    def daily_limit(self) -> int:
        server = self.server
        if isinstance(server, AppealsHTTPServer):
            return server.daily_limit
        raise RuntimeError("Сервер запущен без настроек классификации.")

    def do_GET(self) -> None:  # noqa: N802 (имя задано стандартной библиотекой)
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self._show_index(parsed.query)
        elif parsed.path == "/appeals":
            self._show_appeals(parsed.query)
        elif parsed.path in STATIC_FILES:
            self._serve_static(parsed.path)
        else:
            self._send_error_page(
                HTTPStatus.NOT_FOUND,
                "Такой страницы нет. Проверьте адрес или вернитесь к форме заявки.",
            )

    def do_POST(self) -> None:  # noqa: N802 (имя задано стандартной библиотекой)
        if urlparse(self.path).path != "/requests":
            self._send_error_page(
                HTTPStatus.NOT_FOUND,
                "Такой страницы нет. Заявки принимаются по адресу /requests.",
            )
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_error_page(
                HTTPStatus.BAD_REQUEST,
                "Не удалось прочитать запрос. Обновите страницу и попробуйте ещё раз.",
            )
            return

        if content_length < 0:
            self._send_error_page(
                HTTPStatus.BAD_REQUEST,
                "Не удалось прочитать запрос. Обновите страницу и попробуйте ещё раз.",
            )
            return

        if content_length > MAX_REQUEST_BYTES:
            self._send_error_page(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                "Запрос слишком большой. Сократите текст заявки и попробуйте ещё раз.",
            )
            return

        raw_body = self.rfile.read(content_length) if content_length else b""
        try:
            decoded_body = raw_body.decode("utf-8")
        except UnicodeDecodeError:
            decoded_body = raw_body.decode("utf-8", errors="replace")

        try:
            fields = parse_qs(
                decoded_body,
                keep_blank_values=True,
                max_num_fields=10,
            )
        except ValueError:
            self._send_error_page(
                HTTPStatus.BAD_REQUEST,
                "Не удалось прочитать данные формы. Обновите страницу и попробуйте ещё раз.",
            )
            return

        subject_raw = fields.get("subject", [""])[-1]
        body_raw = fields.get("body", [""])[-1]
        subject, body, errors = validate_appeal(subject_raw, body_raw)

        if errors:
            page = render_page(
                self.appeal_store,
                subject_value=subject_raw,
                body_value=body_raw,
                errors=errors,
                daily_limit=self.daily_limit,
            )
            self._send_html(HTTPStatus.UNPROCESSABLE_ENTITY, page)
            return

        # 1) Сначала сохраняем заявку: даже при сбое модели она не потеряется.
        appeal = self.appeal_store.add(subject, body)

        # 2) Затем просим модель разобрать её и 3) обновляем эту же запись.
        classify_saved_appeal(
            self.appeal_store,
            self.appeal_classifier,
            appeal,
            daily_limit=self.daily_limit,
        )

        self.send_response(HTTPStatus.SEE_OTHER)
        self.send_header("Location", f"/?created={appeal.id}")
        self.send_header("Content-Length", "0")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

    def _show_index(self, query: str) -> None:
        created_id: int | None = None
        created_values = parse_qs(query).get("created", [])
        if created_values:
            try:
                created_id = int(created_values[-1])
            except ValueError:
                created_id = None
        page = render_page(
            self.appeal_store,
            created_id=created_id,
            daily_limit=self.daily_limit,
        )
        self._send_html(HTTPStatus.OK, page)

    def _show_appeals(self, query: str) -> None:
        """Страница /appeals — простой список поступивших заявок."""

        params = parse_qs(query)
        raw_category = (params.get("category") or [""])[-1].strip()
        review_only = (params.get("review") or [""])[-1].strip().casefold() in {
            "1",
            "true",
            "on",
            "да",
        }
        known = (*classifier.CATEGORIES, classifier.UNCLASSIFIED_CATEGORY)
        category = raw_category if raw_category in known else None
        page = render_appeals_page(
            self.appeal_store,
            category=category,
            review_only=review_only,
            daily_limit=self.daily_limit,
        )
        self._send_html(HTTPStatus.OK, page)

    def _serve_static(self, path: str) -> None:
        filename, content_type = STATIC_FILES[path]
        try:
            payload = (STATIC_DIR / filename).read_bytes()
        except OSError:
            self._send_error_page(HTTPStatus.NOT_FOUND, "Файл не найден.")
            return

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(payload)

    def _send_html(self, status: HTTPStatus, page: str) -> None:
        payload = page.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", CSP)
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(payload)

    def _send_error_page(self, status: HTTPStatus, message: str) -> None:
        page = (
            '<!doctype html><html lang="ru"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            f"<title>{status.value} — студия «Линия»</title>"
            '<link rel="icon" href="/static/favicon.svg" type="image/svg+xml">'
            '<link rel="stylesheet" href="/static/style.css"></head>'
            '<body class="error-page"><main class="error-card">'
            '<p class="eyebrow">Студия «Линия»</p>'
            f"<h1>{status.value}</h1>"
            f"<p>{_escape(message)}</p>"
            '<p><a class="text-link" href="/">← Вернуться к заявкам</a></p>'
            "</main></body></html>"
        )
        self._send_html(status, page)

    def log_message(self, format: str, *args: object) -> None:
        # Ключ API в логи не попадает: строки запроса его не содержат.
        logger.info("%s — %s", self.address_string(), format % args)


def create_server(
    host: str,
    port: int,
    db_path: str | Path,
    chosen: Classifier | None = None,
    daily_limit: int | None = None,
) -> AppealsHTTPServer:
    """Создаёт сервер, хранилище и настройки классификации.

    Порт 0 означает свободный порт. Если классификатор не передан, он
    выбирается по переменным окружения (которое уже дополнено файлом .env).
    """

    if chosen is None:
        chosen = classifier.build_classifier()
    if daily_limit is None:
        daily_limit = classifier.daily_limit()
    return AppealsHTTPServer(
        (host, port),
        AppealStore(db_path),
        chosen,
        daily_limit,
    )


PORT_FALLBACK_ATTEMPTS = 10


def create_server_with_fallback(
    host: str,
    port: int,
    db_path: str | Path,
    chosen: Classifier | None = None,
    daily_limit: int | None = None,
    attempts: int = PORT_FALLBACK_ATTEMPTS,
) -> tuple[AppealsHTTPServer, bool]:
    """Создаёт сервер, подбирая свободный порт, если заданный занят."""

    if port == 0:
        return create_server(host, 0, db_path, chosen, daily_limit), False

    last_error: OSError | None = None
    for offset in range(max(1, attempts)):
        candidate = port + offset
        if candidate > 65535:
            break
        try:
            return (
                create_server(host, candidate, db_path, chosen, daily_limit),
                candidate != port,
            )
        except OSError as exc:
            last_error = exc
    if last_error is None:
        last_error = OSError(f"Не удалось подобрать свободный порт начиная с {port}.")
    raise last_error


def reclassify_pending(
    store: AppealStore,
    chosen: Classifier | None,
    *,
    daily_limit: int,
    day: str | None = None,
) -> list[tuple[Appeal, Classification, str]]:
    """Разбирает заявки без категории, обновляя их же записи.

    Возвращает список «заявка — результат — исход». Новых заявок не создаёт;
    при исчерпании дневного лимита останавливается.
    """

    results: list[tuple[Appeal, Classification, str]] = []
    for appeal in store.list_unclassified():
        result, outcome = classify_saved_appeal(
            store,
            chosen,
            appeal,
            daily_limit=daily_limit,
            day=day,
        )
        results.append((store.get(appeal.id) or appeal, result, outcome))
        if outcome == "limit":
            break
    return results


def run_reclassify(
    db_path: Path,
    chosen: Classifier | None,
    daily_limit: int,
) -> int:
    """Команда ``--reclassify``: обновляет заявки, оставшиеся без категории."""

    try:
        store = AppealStore(db_path)
    except sqlite3.Error as exc:
        print(f"Не удалось открыть базу данных «{db_path}»: {exc}")
        return 1

    day = today()
    before = store.count()
    queue_size = len(store.list_unclassified())
    print()
    print(f"База данных: {store.db_path}")
    print(f"Классификация: {describe_classifier(chosen)}")
    print(
        f"Обращений к модели сегодня: {store.model_calls(day)} из {daily_limit}"
    )
    print(f"Заявок без категории: {queue_size}")

    results = reclassify_pending(store, chosen, daily_limit=daily_limit)
    updated = 0
    for appeal, result, outcome in results:
        if outcome == "limit":
            print("  Дневной лимит обращений исчерпан — остальные не обработаны.")
        elif outcome == "ok":
            updated += 1
            check = "нужна ручная проверка" if result.needs_review else "проверка не нужна"
            print(
                f"  № {appeal.id}: {result.category} — {result.summary or 'без описания'} "
                f"({check})"
            )
        else:
            print(
                f"  № {appeal.id}: классификация недоступна — "
                f"{result.source or outcome}"
            )

    left = len(store.list_unclassified())
    print(
        f"Обновлено заявок: {updated}. Осталось без категории: {left}. "
        f"Всего заявок: {before} (новых не создавалось)."
    )
    print()
    return 0


def run_export(
    db_path: Path,
    target: Path,
    daily_limit: int,
    *,
    open_after: bool = True,
) -> int:
    """Команда ``--export``: сохраняет список заявок в один HTML-файл."""

    try:
        store = AppealStore(db_path)
    except sqlite3.Error as exc:
        print(f"Не удалось открыть базу данных «{db_path}»: {exc}")
        return 1

    page = build_standalone_page(store, daily_limit=daily_limit)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(page, encoding="utf-8")
    except OSError as exc:
        print(f"Не удалось записать файл «{target}»: {exc}")
        return 1

    full_path = target.resolve()
    print()
    print(f"Список заявок сохранён одним файлом: {full_path}")
    print(f"Заявок в файле: {store.count()}")
    print("Открыть можно двойным щелчком — сервер и сеть не нужны.")
    print()

    if open_after:
        try:
            webbrowser.open(full_path.as_uri())
        except Exception as exc:  # noqa: BLE001 — браузер может быть недоступен
            logger.warning("Не удалось открыть файл в браузере: %s", exc)
    return 0


def run_check_model(chosen: Classifier | None) -> int:
    """Команда ``--check-model``: бесплатная проверка ключа и баланса."""

    print()
    print(f"Классификация: {describe_classifier(chosen)}")
    for line in classifier.check_model_access(chosen):
        print(f"  {line}")
    print()
    return 0


def run_usage(db_path: Path, daily_limit: int) -> int:
    """Команда ``--usage``: показывает дневной счётчик обращений."""

    store = AppealStore(db_path)
    day = today()
    used = store.model_calls(day)
    print()
    print(f"База данных: {store.db_path}")
    print(
        f"Обращений к модели за {day}: {used} из {daily_limit} "
        f"(осталось {max(0, daily_limit - used)})"
    )
    print()
    return 0


def run_reset_usage(db_path: Path) -> int:
    """Команда ``--reset-usage``: обнуляет дневной счётчик обращений."""

    store = AppealStore(db_path)
    day = today()
    store.reset_model_calls(day)
    print()
    print(f"Счётчик обращений к модели за {day} обнулён.")
    print()
    return 0


def open_browser_later(url: str, delay: float = 0.6) -> threading.Timer:
    """Открывает браузер в отдельном потоке, чтобы не задерживать сервер."""

    def open_it() -> None:
        try:
            opened = webbrowser.open(url)
        except Exception as exc:  # noqa: BLE001 — браузер может быть недоступен
            logger.warning("Не удалось открыть браузер: %s", exc)
            return
        if not opened:
            logger.info("Браузер не открылся сам. Адрес: %s", url)

    timer = threading.Timer(delay, open_it)
    timer.daemon = True
    timer.start()
    return timer


_TRUE_VALUES = {"1", "true", "yes", "on", "да"}


def _env_flag(name: str) -> bool:
    """Читает переменную окружения как переключатель (1, true, yes, on)."""

    return (os.environ.get(name) or "").strip().casefold() in _TRUE_VALUES


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Мини-сервис заявок учебной студии «Линия».",
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("HOST", "127.0.0.1"),
        help="Адрес сервера (по умолчанию 127.0.0.1 — только этот компьютер).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("PORT", "8000")),
        help="Порт сервера (по умолчанию 8000).",
    )
    parser.add_argument(
        "--db",
        default=os.environ.get("DB_PATH", str(DEFAULT_DB_PATH)),
        help="Путь к файлу базы данных SQLite (по умолчанию data/appeals.db).",
    )
    parser.add_argument(
        "--classifier",
        choices=("auto", "model", "demo"),
        default="auto",
        help=(
            "auto — DeepSeek при наличии ключа, иначе без классификации; "
            "model — только DeepSeek; demo — демонстрационный режим без "
            "запросов к API (по умолчанию auto)."
        ),
    )
    parser.add_argument(
        "--reclassify",
        action="store_true",
        help="Разобрать сохранённые заявки без категории и выйти.",
    )
    parser.add_argument(
        "--usage",
        action="store_true",
        help="Показать, сколько обращений к модели сделано сегодня, и выйти.",
    )
    parser.add_argument(
        "--check-model",
        action="store_true",
        help=(
            "Проверить ключ, баланс и доступные модели DeepSeek "
            "(бесплатные запросы, модель не вызывается) и выйти."
        ),
    )
    parser.add_argument(
        "--export",
        nargs="?",
        const=str(EXPORT_DEFAULT_PATH),
        default=None,
        metavar="ПУТЬ",
        help=(
            "Сохранить список заявок одним HTML-файлом и открыть его "
            "(по умолчанию data/appeals.html)."
        ),
    )
    parser.add_argument(
        "--reset-usage",
        action="store_true",
        help="Обнулить дневной счётчик обращений к модели и выйти.",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        default=_env_flag("NO_BROWSER"),
        help="Не открывать браузер автоматически при запуске сервера.",
    )
    return parser.parse_args(argv)


def classifier_from_args(args: argparse.Namespace) -> Classifier | None:
    """Классификатор с учётом ключа --classifier."""

    if args.classifier == "demo":
        return classifier.DemoClassifier(
            reply=os.environ.get("DEMO_MODEL_REPLY", "ok")
        )
    if args.classifier == "model":
        chosen = classifier.build_classifier(dict(os.environ, CLASSIFIER_MODE="model"))
        if chosen is None:
            print(
                "Ключ API не найден в окружении и в файле .env — "
                "заявки будут сохраняться без классификации."
            )
        return chosen
    return classifier.build_classifier()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(message)s",
        datefmt="%H:%M:%S",
    )

    env_path = Path(os.environ.get("ENV_FILE") or DEFAULT_ENV_PATH)
    loaded_names = settings.load_env_file(env_path)

    db_path = Path(args.db).expanduser()
    chosen = classifier_from_args(args)
    limit = classifier.daily_limit()

    if args.usage:
        return run_usage(db_path, limit)
    if args.check_model:
        return run_check_model(chosen)
    if args.export:
        return run_export(
            db_path,
            Path(args.export).expanduser(),
            limit,
            open_after=not args.no_browser,
        )
    if args.reset_usage:
        return run_reset_usage(db_path)
    if args.reclassify:
        return run_reclassify(db_path, chosen, limit)

    try:
        server, port_changed = create_server_with_fallback(
            args.host,
            args.port,
            db_path,
            chosen,
            limit,
        )
    except sqlite3.Error as exc:
        print(f"Не удалось открыть базу данных «{db_path}»: {exc}")
        return 1
    except OSError as exc:
        print(f"Не удалось запустить сервер на {args.host}:{args.port}: {exc}")
        print("Возможно, порт уже занят. Попробуйте другой, например: python app.py --port 8001")
        return 1

    display_host = "127.0.0.1" if args.host in {"0.0.0.0", "::"} else args.host
    if ":" in display_host and not display_host.startswith("["):
        display_host = f"[{display_host}]"
    url = f"http://{display_host}:{server.server_port}/"

    print()
    print("Студия «Линия» — сервис заявок")
    if port_changed:
        print(f"Порт {args.port} занят, поэтому взят порт {server.server_port}.")
    print(f"Адрес в браузере: {url}")
    print(f"База данных: {server.store.db_path}")
    print(f"Классификация: {describe_classifier(chosen)}")
    print(settings.describe_loaded(loaded_names))
    print(
        f"Обращений к модели сегодня: {server.store.model_calls(today())} "
        f"из {limit}"
    )
    if args.no_browser:
        print("Браузер не открываю: включён режим --no-browser.")
    else:
        print("Браузер откроется автоматически (отключить: --no-browser).")
    print("Остановить сервер: Ctrl+C")
    print()
    sys.stdout.flush()

    if not args.no_browser:
        open_browser_later(url)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nСервер остановлен. Заявки сохранены в базе данных.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
