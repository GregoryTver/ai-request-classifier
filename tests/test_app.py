"""Тесты сервиса заявок: HTTP, хранилище, порядок обработки и лимит модели."""

from __future__ import annotations

import http.client
import os
import sqlite3
import threading
import unittest
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from unittest import mock
from urllib.parse import quote, urlencode

import app
import classifier

TESTS_DIR = Path(__file__).resolve().parent
TEST_DB_PATH = TESTS_DIR / "_test_appeals.db"
STORE_DB_PATH = TESTS_DIR / "_test_store.db"
LAUNCH_DB_PATH = TESTS_DIR / "_test_launch.db"

SECRET = "sk-test-1234567890abcdef"
NO_KEY_ENV = {
    "MODEL_API_KEY": "",
    "DEEPSEEK_API_KEY": "",
    "CLASSIFIER_API_KEY": "",
    "OPENAI_API_KEY": "",
}


def delete_db(path: Path) -> None:
    """Убирает файл базы вместе со служебными файлами SQLite."""

    for suffix in ("", "-journal", "-wal", "-shm"):
        Path(f"{path}{suffix}").unlink(missing_ok=True)


def model_answer(
    category: str = "Новый заказ",
    description: str = "Нужен новый сайт.",
    needs_review: bool = False,
) -> str:
    return (
        '{"category": "%s", "description": "%s", "needs_review": %s}'
        % (category, description, "true" if needs_review else "false")
    )


class FailingClassifier:
    """Классификатор, который всегда падает."""

    name = "сломанная модель"

    def __init__(self, message: str = "модель недоступна") -> None:
        self.message = message

    def classify(self, subject: str, body: str) -> classifier.Classification:
        raise classifier.ClassificationError(self.message)


class RecordingClassifier:
    """Запоминает состояние базы в момент вызова."""

    name = "записывающий классификатор"

    def __init__(self, store: app.AppealStore) -> None:
        self.store = store
        self.row_ids_at_call: list[list[int]] = []

    def classify(self, subject: str, body: str) -> classifier.Classification:
        self.row_ids_at_call.append([appeal.id for appeal in self.store.list_all()])
        return classifier.classification_from_answer(
            model_answer("Текущий заказ", "Правки в текущем проекте."),
            source=self.name,
        )


class ValidationTests(unittest.TestCase):
    def test_empty_fields_are_rejected(self) -> None:
        subject, body, errors = app.validate_appeal("   ", "\n\t ")
        self.assertEqual(subject, "")
        self.assertEqual(body, "")
        self.assertEqual(set(errors), {"subject", "body"})

    def test_length_limits_are_inclusive(self) -> None:
        subject, body, errors = app.validate_appeal("т" * 80, "б" * 2000)
        self.assertEqual(errors, {})
        self.assertEqual(len(subject), 80)
        self.assertEqual(len(body), 2000)

    def test_values_over_limits_report_current_length(self) -> None:
        _, _, errors = app.validate_appeal("т" * 81, "б" * 2001)
        self.assertIn("сейчас 81", errors["subject"])
        self.assertIn("сейчас 2001", errors["body"])

    def test_subject_is_cleaned_and_body_keeps_line_breaks(self) -> None:
        subject, body, errors = app.validate_appeal(
            "  Лендинг   для кофейни ",
            " Первая строка\r\n\r\nВторая строка \n",
        )
        self.assertEqual(errors, {})
        self.assertEqual(subject, "Лендинг для кофейни")
        self.assertEqual(body, "Первая строка\n\nВторая строка")

    def test_word_forms(self) -> None:
        cases = {
            0: "заявок",
            1: "заявка",
            2: "заявки",
            4: "заявки",
            5: "заявок",
            11: "заявок",
            21: "заявка",
            111: "заявок",
        }
        for count, expected in cases.items():
            with self.subTest(count=count):
                self.assertEqual(app.requests_word(count), expected)

    def test_today_is_an_iso_date(self) -> None:
        self.assertRegex(app.today(), r"^\d{4}-\d{2}-\d{2}$")


class HttpTestCase(unittest.TestCase):
    """Общая обвязка HTTP-тестов: временная база и запущенный сервер."""

    def setUp(self) -> None:
        self.db_path = TEST_DB_PATH
        delete_db(self.db_path)
        self.server: app.AppealsHTTPServer | None = None
        self.thread: threading.Thread | None = None
        self._start_server()
        self.addCleanup(self._cleanup)

    def _cleanup(self) -> None:
        self._stop_server()
        delete_db(self.db_path)

    def _start_server(self, chosen: object = "default", limit: int = 5) -> None:
        if chosen == "default":
            chosen = classifier.DemoClassifier("ok")
        server = app.create_server("127.0.0.1", 0, self.db_path, chosen, limit)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.server = server
        self.thread = thread

    def _stop_server(self) -> None:
        if self.server is None:
            return
        self.server.shutdown()
        self.server.server_close()
        if self.thread is not None:
            self.thread.join(timeout=5)
        self.server = None
        self.thread = None

    def request(
        self,
        method: str,
        path: str,
        fields: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], str]:
        connection = http.client.HTTPConnection(
            "127.0.0.1",
            self.server.server_port,
            timeout=10,
        )
        body = None
        headers: dict[str, str] = {}
        if fields is not None:
            body = urlencode(fields).encode("utf-8")
            headers["Content-Type"] = "application/x-www-form-urlencoded"
        try:
            connection.request(method, path, body=body, headers=headers)
            response = connection.getresponse()
            payload = response.read().decode("utf-8")
            response_headers = {
                name.lower(): value for name, value in response.getheaders()
            }
            return response.status, response_headers, payload
        finally:
            connection.close()

    def submit(
        self,
        subject: str = "Лендинг для кофейни",
        body: str = "Нужен одностраничный сайт с меню.",
    ) -> tuple[int, dict[str, str], str]:
        return self.request("POST", "/requests", {"subject": subject, "body": body})


class HttpTests(HttpTestCase):
    """Главная страница: форма заявки и список сохранённых заявок."""

    # --- Основные страницы ---

    def test_index_page_has_form_and_empty_list(self) -> None:
        status, headers, page = self.request("GET", "/")

        self.assertEqual(status, 200)
        self.assertEqual(headers["content-type"], "text/html; charset=utf-8")
        self.assertIn('lang="ru"', page)
        for text in (
            "Тема",
            "Текст заявки",
            "Отправить заявку",
            "Сохранённые заявки",
            "Пока нет сохранённых заявок",
            "0 заявок",
        ):
            self.assertIn(text, page)
        self.assertIn('name="subject"', page)
        self.assertIn('maxlength="80"', page)
        self.assertNotIn("DEEPSEEK_API_KEY", page)
        self.assertEqual(self.server.store.list_all(), [])

    def test_static_css_is_served_with_new_styles(self) -> None:
        status, headers, css = self.request("GET", "/static/style.css")

        self.assertEqual(status, 200)
        self.assertEqual(headers["content-type"], "text/css; charset=utf-8")
        for selector in (".submit-button", ".category--current", ".review--needed", ".notice--waiting"):
            self.assertIn(selector, css)

    # --- Успешная классификация ---

    def test_valid_appeal_is_saved_then_classified(self) -> None:
        subject = "Лендинг для кофейни"
        body = "Нужен одностраничный сайт с меню и формой заказа."

        status, headers, _ = self.submit(subject, body)

        self.assertEqual(status, 303)
        self.assertEqual(headers["location"], "/?created=1")

        appeals = self.server.store.list_all()
        self.assertEqual(len(appeals), 1)
        saved = appeals[0]
        self.assertEqual(saved.id, 1)
        self.assertEqual(saved.subject, subject)
        self.assertEqual(saved.status, classifier.STATUS_MODEL)
        self.assertEqual(saved.category, "Новый заказ")
        self.assertFalse(saved.needs_review)
        self.assertTrue(saved.summary)
        self.assertIn("демонстрационный", saved.classified_by)
        self.assertIsNotNone(datetime.fromisoformat(saved.created_at).tzinfo)

        status, _, page = self.request("GET", headers["location"])
        self.assertEqual(status, 200)
        self.assertIn("Заявка № 1 сохранена", page)
        self.assertIn("Категория: «Новый заказ»", page)
        self.assertIn("Проверено моделью", page)
        self.assertIn("Проверка не требуется", page)
        self.assertIn('class="category category--new"', page)
        self.assertIn('class="status status--model"', page)
        self.assertIn(saved.summary, page)
        self.assertEqual(page.count(body), 1)

    def test_other_category_asks_for_manual_review(self) -> None:
        status, _, _ = self.submit("Привет", "Хорошая погода, просто пишу.")

        self.assertEqual(status, 303)
        saved = self.server.store.list_all()[0]
        self.assertEqual(saved.category, "Другое")
        self.assertTrue(saved.needs_review)

        _, _, page = self.request("GET", "/")
        self.assertIn("Нужна ручная проверка", page)
        self.assertIn('class="category category--other"', page)
        self.assertNotIn("Проверка не требуется", page)

    def test_current_order_category(self) -> None:
        self.submit("Правки на сайте", "Поправьте заголовок на главной.")

        saved = self.server.store.list_all()[0]
        self.assertEqual(saved.category, "Текущий заказ")

        _, _, page = self.request("GET", "/")
        self.assertIn('class="category category--current"', page)

    # --- Ошибки модели ---

    def test_bad_model_answers_keep_the_appeal(self) -> None:
        expected_reasons = {
            "empty": classifier.REASON_EMPTY_ANSWER,
            "spaces": classifier.REASON_EMPTY_ANSWER,
            "unknown": classifier.REASON_UNKNOWN_CATEGORY,
            "broken": classifier.REASON_BAD_JSON,
            "error": classifier.REASON_MODEL_ERROR,
        }
        for reply, expected_reason in expected_reasons.items():
            with self.subTest(reply=reply):
                self._stop_server()
                delete_db(self.db_path)
                self._start_server(classifier.DemoClassifier(reply))

                with self.assertLogs("liniya", level="WARNING"):
                    status, headers, _ = self.submit("Сайт для пекарни", "Нужен сайт.")

                self.assertEqual(status, 303)
                appeals = self.server.store.list_all()
                self.assertEqual(len(appeals), 1, "заявка должна сохраниться ровно один раз")
                saved = appeals[0]
                self.assertEqual(saved.category, classifier.UNCLASSIFIED_CATEGORY)
                self.assertTrue(saved.needs_review)
                self.assertEqual(saved.classified_by, expected_reason)

                _, _, page = self.request("GET", headers["location"])
                self.assertIn("Заявка сохранена, классификация пока недоступна", page)
                self.assertIn("Заявка № 1", page)
                self.assertIn("Классификация недоступна", page)
                self.assertIn('class="category category--unknown"', page)
                self.assertIn("Нужна ручная проверка", page)
                self.assertIn(expected_reason, page)

    def test_answer_without_review_flag_is_classified_but_flagged(self) -> None:
        self._stop_server()
        delete_db(self.db_path)
        self._start_server(classifier.DemoClassifier("no_flag"))

        with self.assertLogs("liniya", level="WARNING"):
            status, headers, _ = self.submit("Лендинг для пекарни", "Нужен сайт.")

        self.assertEqual(status, 303)
        saved = self.server.store.list_all()[0]
        self.assertEqual(saved.status, classifier.STATUS_MODEL)
        self.assertEqual(saved.category, "Новый заказ")
        self.assertTrue(saved.needs_review, "без флага нужна ручная проверка")

        _, _, page = self.request("GET", headers["location"])
        self.assertIn("Нужна ручная проверка", page)

    def test_error_from_model_is_logged_without_key(self) -> None:
        environment = dict(NO_KEY_ENV, DEEPSEEK_API_KEY=SECRET)
        with mock.patch.dict(os.environ, environment):
            self._stop_server()
            delete_db(self.db_path)
            self._start_server(FailingClassifier(f"ошибка 401, ключ {SECRET} неверный"))

            with self.assertLogs("liniya", level="WARNING") as captured:
                status, headers, _ = self.submit("Сайт", "Текст заявки.")

            self.assertEqual(status, 303)
            saved = self.server.store.list_all()[0]
            self.assertEqual(saved.classified_by, classifier.REASON_MODEL_ERROR)
            self.assertNotIn(SECRET, saved.classified_by)

            _, _, page = self.request("GET", headers["location"])
            self.assertNotIn(SECRET, page)
            for record in captured.records:
                message = record.getMessage()
                self.assertNotIn(SECRET, message)
                self.assertNotIn(SECRET, str(record.args))

    def test_no_key_keeps_appeal_without_classification(self) -> None:
        with mock.patch.dict(os.environ, NO_KEY_ENV):
            self._stop_server()
            delete_db(self.db_path)
            self._start_server(None)

            status, headers, _ = self.submit("Сайт для пекарни", "Нужен сайт.")

        self.assertEqual(status, 303)
        saved = self.server.store.list_all()[0]
        self.assertEqual(saved.classified_by, classifier.REASON_NO_KEY)
        self.assertEqual(saved.status, classifier.STATUS_UNAVAILABLE)
        self.assertEqual(self.server.store.model_calls(app.today()), 0)

        _, _, page = self.request("GET", headers["location"])
        self.assertIn("Заявка сохранена, классификация пока недоступна", page)
        self.assertIn("ключ API не задан", page)

    # --- Дневной лимит ---

    def test_daily_limit_stops_model_calls(self) -> None:
        self._stop_server()
        delete_db(self.db_path)
        self._start_server(classifier.DemoClassifier("ok"), limit=2)

        for index in range(2):
            status, _, _ = self.submit(f"Заявка {index}", "Нужен новый сайт.")
            self.assertEqual(status, 303)
            self.assertEqual(
                self.server.store.list_all()[0].status,
                classifier.STATUS_MODEL,
            )

        status, headers, _ = self.submit("Третья заявка", "Нужен новый сайт.")

        self.assertEqual(status, 303)
        self.assertEqual(self.server.store.model_calls(app.today()), 2)
        saved = self.server.store.list_all()[0]
        self.assertEqual(saved.id, 3)
        self.assertEqual(saved.status, classifier.STATUS_UNAVAILABLE)
        self.assertEqual(saved.classified_by, classifier.REASON_LIMIT)

        _, _, page = self.request("GET", headers["location"])
        self.assertIn("Заявка сохранена, классификация пока недоступна", page)
        self.assertIn("дневной лимит обращений к модели исчерпан", page)
        self.assertEqual(len(self.server.store.list_all()), 3)

    def test_failed_attempt_spends_the_limit(self) -> None:
        self._stop_server()
        delete_db(self.db_path)
        self._start_server(classifier.DemoClassifier("error"), limit=2)

        with self.assertLogs("liniya", level="WARNING"):
            for index in range(2):
                self.submit(f"Заявка {index}", "Текст заявки.")

        self.assertEqual(self.server.store.model_calls(app.today()), 2)

    # --- Проверка полей формы ---

    def test_empty_submission_is_not_saved_and_shows_errors(self) -> None:
        status, _, page = self.request(
            "POST",
            "/requests",
            {"subject": "   ", "body": "\r\n\t "},
        )

        self.assertEqual(status, 422)
        self.assertIn("Заявка не сохранена", page)
        self.assertIn("Укажите тему", page)
        self.assertIn("Добавьте текст заявки", page)
        self.assertEqual(page.count('class="field field--error"'), 2)
        self.assertEqual(self.server.store.list_all(), [])
        self.assertEqual(self.server.store.model_calls(app.today()), 0)

    def test_required_fields_and_limits_are_validated_separately(self) -> None:
        cases = [
            ({"subject": "", "body": "Хочу сайт"}, "Укажите тему"),
            (
                {"subject": "т" * 81, "body": "Хочу сайт"},
                "Сократите тему до 80 символов: сейчас 81.",
            ),
            ({"subject": "Хочу сайт", "body": ""}, "Добавьте текст заявки"),
            (
                {"subject": "Хочу сайт", "body": "б" * 2001},
                "Сократите текст до 2000 символов: сейчас 2001.",
            ),
        ]
        for fields, expected_message in cases:
            with self.subTest(expected_message=expected_message):
                status, _, page = self.request("POST", "/requests", fields)
                self.assertEqual(status, 422)
                self.assertIn(expected_message, page)
                self.assertEqual(page.count('class="field field--error"'), 1)
                self.assertEqual(self.server.store.list_all(), [])

    def test_entered_values_survive_validation_error(self) -> None:
        long_subject = "а" * 81
        body = "Этот текст не должен потеряться."

        status, _, page = self.request(
            "POST",
            "/requests",
            {"subject": long_subject, "body": body},
        )

        self.assertEqual(status, 422)
        self.assertIn(f'value="{long_subject}"', page)
        self.assertIn(f">{body}</textarea>", page)
        self.assertEqual(self.server.store.list_all(), [])

    def test_html_is_escaped(self) -> None:
        subject = "<script>alert(1)</script>"
        body = "<img src=x onerror=alert(1)>"

        status, headers, _ = self.submit(subject, body)
        self.assertEqual(status, 303)

        _, _, page = self.request("GET", headers["location"])

        self.assertNotIn(subject, page)
        self.assertNotIn(body, page)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", page)
        self.assertIn("&lt;img src=x onerror=alert(1)&gt;", page)

    # --- Порядок и сохранность ---

    def test_new_appeals_are_shown_newest_first(self) -> None:
        for subject in ("Сайт для пекарни", "Правки для кофейни"):
            status, _, _ = self.submit(subject, "Текст заявки.")
            self.assertEqual(status, 303)

        _, _, page = self.request("GET", "/")

        self.assertLess(page.index("Правки для кофейни"), page.index("Сайт для пекарни"))
        self.assertIn("2 заявки", page)

    def test_data_survives_server_restart(self) -> None:
        subject = "Проверка сохранения"
        body = "Заявка должна остаться после перезапуска сервера."
        status, _, _ = self.submit(subject, body)
        self.assertEqual(status, 303)
        self.assertTrue(self.db_path.exists())

        self._stop_server()
        self._start_server()

        status, _, page = self.request("GET", "/")

        self.assertEqual(status, 200)
        self.assertIn(subject, page)
        self.assertIn(body, page)
        self.assertIn("Заявка № 1", page)
        self.assertEqual(len(self.server.store.list_all()), 1)


class AppealsPageTests(HttpTestCase):
    """Страница /appeals — простой список поступивших заявок."""

    def test_empty_page(self) -> None:
        status, headers, page = self.request("GET", "/appeals")

        self.assertEqual(status, 200)
        self.assertEqual(headers["content-type"], "text/html; charset=utf-8")
        self.assertIn("Список заявок", page)
        self.assertIn("Пока нет поступивших заявок", page)
        self.assertIn("0 заявок", page)

    def test_table_shows_appeals_and_classification(self) -> None:
        self.submit("Лендинг для кофейни", "Нужен одностраничный сайт с меню.")
        self.submit("Привет", "Просто пишу.")

        status, _, page = self.request("GET", "/appeals")

        self.assertEqual(status, 200)
        for needle in (
            "Ручная проверка",
            "Описание или причина",
            "Текст заявки",
            "Лендинг для кофейни",
            "Нужен одностраничный сайт с меню.",
            "Новый заказ",
            "Другое",
            'class="appeals-table"',
            "2 заявки",
            "ждут ручной проверки",
        ):
            self.assertIn(needle, page)
        # Заявка «Другое» требует ручной проверки, обычная — нет.
        self.assertIn("нужна", page)
        self.assertIn("не требуется", page)

    def test_filter_by_category(self) -> None:
        self.submit("Лендинг для кофейни", "Нужен одностраничный сайт.")
        self.submit("Привет", "Просто пишу.")

        status, _, page = self.request("GET", f"/appeals?category={quote('Другое')}")

        self.assertEqual(status, 200)
        self.assertIn("Просто пишу.", page)
        self.assertNotIn("Нужен одностраничный сайт.", page)
        self.assertIn("1 заявка", page)
        self.assertIn("filter--active", page)

    def test_filter_by_manual_review(self) -> None:
        self.submit("Лендинг для кофейни", "Нужен одностраничный сайт.")
        self.submit("Привет", "Просто пишу.")

        status, _, page = self.request("GET", "/appeals?review=1")

        self.assertEqual(status, 200)
        self.assertIn("Просто пишу.", page)
        self.assertNotIn("Нужен одностраничный сайт.", page)
        self.assertIn("1 заявка", page)

    def test_unknown_filter_shows_everything(self) -> None:
        self.submit("Лендинг", "Нужен сайт.")

        status, _, page = self.request("GET", f"/appeals?category={quote('Ерунда')}")

        self.assertEqual(status, 200)
        self.assertIn("Нужен сайт.", page)
        self.assertIn("1 заявка", page)

    def test_unclassified_appeal_shows_reason(self) -> None:
        self.server.store.add("Заявка без разбора", "Текст заявки.")

        status, _, page = self.request("GET", "/appeals")

        self.assertEqual(status, 200)
        self.assertIn("Заявка без разбора", page)
        self.assertIn(classifier.REASON_PENDING, page)
        self.assertIn("Не определена", page)

    def test_html_is_escaped_in_table(self) -> None:
        subject = "<script>alert(1)</script>"
        self.submit(subject, "Текст заявки.")

        _, _, page = self.request("GET", "/appeals")

        self.assertNotIn(subject, page)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", page)

    def test_main_page_links_to_appeals_list(self) -> None:
        _, _, page = self.request("GET", "/")

        self.assertIn('href="/appeals"', page)

    def test_appeals_page_links_back_to_form(self) -> None:
        _, _, page = self.request("GET", "/appeals")

        self.assertIn('href="/"', page)
        self.assertIn("К форме заявки", page)


class ExportTests(unittest.TestCase):
    """Команда --export: список заявок одним автономным HTML-файлом."""

    def setUp(self) -> None:
        self.db_path = STORE_DB_PATH
        self.target = TESTS_DIR / "_test_export.html"
        delete_db(self.db_path)
        self.target.unlink(missing_ok=True)
        self.addCleanup(delete_db, self.db_path)
        self.addCleanup(self.target.unlink, True)
        self.store = app.AppealStore(self.db_path)

    def export(self, **kwargs: object) -> int:
        return app.run_export(
            self.db_path,
            self.target,
            classifier.DEFAULT_DAILY_LIMIT,
            **{"open_after": False, **kwargs},
        )

    def test_standalone_file_is_created(self) -> None:
        self.store.add(
            "Лендинг для кофейни",
            "Нужен одностраничный сайт с меню.",
            classifier.classification_from_answer(
                model_answer("Новый заказ", "Нужен лендинг с меню."),
                source="модель deepseek/deepseek-v4.1-flash",
            ),
        )
        self.store.add("Заявка без разбора", "Текст заявки.")

        code = self.export()

        self.assertEqual(code, 0)
        self.assertTrue(self.target.exists())
        page = self.target.read_text(encoding="utf-8")
        for needle in (
            "<!doctype html",
            "<style>",
            ".appeals-table",
            "Список заявок",
            "Файл-снимок от",
            "2 заявки",
            "Лендинг для кофейни",
            "Нужен лендинг с меню.",
            "Заявка без разбора",
            classifier.REASON_PENDING,
            "Новый заказ",
            "Не определена",
        ):
            self.assertIn(needle, page)
        # Файл автономный: ни внешних стилей, ни ссылок на сервер.
        self.assertNotIn('link rel="stylesheet"', page)
        self.assertNotIn("/static/", page)
        self.assertNotIn("http://127.0.0.1", page)

    def test_empty_database_has_empty_state(self) -> None:
        self.assertEqual(self.export(), 0)

        page = self.target.read_text(encoding="utf-8")

        self.assertIn("Пока нет поступивших заявок", page)
        self.assertIn("0 заявок", page)

    def test_html_is_escaped_in_export(self) -> None:
        subject = "<script>alert(1)</script>"
        self.store.add(subject, "Текст заявки.")

        self.export()
        page = self.target.read_text(encoding="utf-8")

        self.assertNotIn(subject, page)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", page)

    def test_file_opens_in_browser(self) -> None:
        self.store.add("Сайт", "Нужен сайт.")

        with mock.patch.object(app.webbrowser, "open", return_value=True) as opened:
            code = app.run_export(
                self.db_path,
                self.target,
                classifier.DEFAULT_DAILY_LIMIT,
            )

        self.assertEqual(code, 0)
        opened.assert_called_once()
        self.assertTrue(opened.call_args.args[0].startswith("file:///"))

    def test_bad_path_reports_error(self) -> None:
        blocker = TESTS_DIR / "_test_export_blocker"
        blocker.write_text("не папка", encoding="utf-8")
        self.addCleanup(blocker.unlink, True)

        code = app.run_export(
            self.db_path,
            blocker / "nested.html",
            classifier.DEFAULT_DAILY_LIMIT,
            open_after=False,
        )

        self.assertEqual(code, 1)

    def test_export_default_path_from_cli(self) -> None:
        self.assertEqual(
            app.parse_args(["--export"]).export,
            str(app.EXPORT_DEFAULT_PATH),
        )
        self.assertEqual(app.parse_args(["--export", "мой.html"]).export, "мой.html")
        self.assertIsNone(app.parse_args([]).export)

    def test_cli_command_writes_file(self) -> None:
        self.store.add("Лендинг", "Нужен сайт для пекарни.")

        code = app.main(
            [
                "--export",
                str(self.target),
                "--no-browser",
                "--db",
                str(self.db_path),
            ]
        )

        self.assertEqual(code, 0)
        self.assertTrue(self.target.exists())
        self.assertIn("Нужен сайт для пекарни.", self.target.read_text(encoding="utf-8"))


class StoreTests(unittest.TestCase):
    """Хранилище: миграция старой базы и дневной счётчик обращений."""

    def setUp(self) -> None:
        self.db_path = STORE_DB_PATH
        delete_db(self.db_path)
        self.addCleanup(delete_db, self.db_path)

    def test_old_database_gains_new_columns(self) -> None:
        connection = sqlite3.connect(self.db_path)
        connection.executescript(
            "CREATE TABLE appeals ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "subject TEXT NOT NULL, "
            "body TEXT NOT NULL, "
            "status TEXT NOT NULL DEFAULT 'Ожидает классификации', "
            "created_at TEXT NOT NULL);"
            "INSERT INTO appeals (subject, body, status, created_at) "
            "VALUES ('Старая заявка', 'Текст старой заявки.', "
            "'Ожидает классификации', '2026-01-01T10:00:00+03:00');"
        )
        connection.commit()
        connection.close()

        store = app.AppealStore(self.db_path)

        old = store.list_all()[0]
        self.assertEqual(old.subject, "Старая заявка")
        self.assertEqual(old.category, classifier.UNCLASSIFIED_CATEGORY)
        self.assertTrue(old.needs_review)
        self.assertEqual(old.status, classifier.STATUS_PENDING)
        self.assertEqual([appeal.id for appeal in store.list_unclassified()], [1])

    def test_legacy_rows_are_queued_for_classification(self) -> None:
        connection = sqlite3.connect(self.db_path)
        connection.executescript(
            "CREATE TABLE appeals ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "subject TEXT NOT NULL, "
            "body TEXT NOT NULL, "
            "status TEXT NOT NULL, "
            "category TEXT NOT NULL DEFAULT 'Не определена', "
            "summary TEXT NOT NULL DEFAULT '', "
            "classified_by TEXT NOT NULL DEFAULT '', "
            "created_at TEXT NOT NULL);"
            "INSERT INTO appeals (subject, body, status, category, summary, "
            "classified_by, created_at) VALUES "
            "('Старая заявка', 'Текст.', 'Проверено правилами', 'Новый сайт', "
            "'Текст.', 'правила', '2026-01-01T10:00:00+03:00'), "
            "('Новая заявка', 'Текст.', 'Проверено моделью', 'Текущий заказ', "
            "'Описание.', 'модель deepseek-flash', '2026-01-02T10:00:00+03:00');"
        )
        connection.commit()
        connection.close()

        with self.assertLogs("liniya", level="INFO") as captured:
            store = app.AppealStore(self.db_path)

        self.assertIn("--reclassify", " ".join(r.getMessage() for r in captured.records))
        legacy = store.get(1)
        self.assertEqual(legacy.status, classifier.STATUS_PENDING)
        self.assertEqual(legacy.category, classifier.UNCLASSIFIED_CATEGORY)
        self.assertTrue(legacy.needs_review)
        self.assertEqual(legacy.classified_by, "")

        fresh = store.get(2)
        self.assertEqual(fresh.status, classifier.STATUS_MODEL)
        self.assertEqual(fresh.category, "Текущий заказ")
        self.assertEqual(fresh.summary, "Описание.")
        # Колонка needs_review появилась только сейчас, поэтому у старых строк
        # безопасное значение «нужна проверка» — его не сбрасываем.
        self.assertTrue(fresh.needs_review)
        self.assertEqual([appeal.id for appeal in store.list_unclassified()], [1])

    def test_model_usage_table_exists(self) -> None:
        store = app.AppealStore(self.db_path)
        connection = sqlite3.connect(self.db_path)

        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        connection.close()

        self.assertIn("model_usage", tables)
        self.assertEqual(store.model_calls("2026-12-16"), 0)

    def test_attempts_are_counted_and_limited(self) -> None:
        store = app.AppealStore(self.db_path)
        day = "2026-12-16"

        self.assertTrue(store.register_model_attempt(day, 2))
        self.assertTrue(store.register_model_attempt(day, 2))
        self.assertFalse(store.register_model_attempt(day, 2))
        self.assertEqual(store.model_calls(day), 2)

        store.reset_model_calls(day)
        self.assertEqual(store.model_calls(day), 0)
        self.assertTrue(store.register_model_attempt(day, 2))

    def test_counter_is_separate_for_each_day(self) -> None:
        store = app.AppealStore(self.db_path)

        store.register_model_attempt("2026-12-16", 5)
        store.register_model_attempt("2026-12-17", 5)

        self.assertEqual(store.model_calls("2026-12-16"), 1)
        self.assertEqual(store.model_calls("2026-12-17"), 1)

    def test_update_classification_reports_unknown_appeal(self) -> None:
        store = app.AppealStore(self.db_path)

        result = store.update_classification(
            999,
            classifier.pending_classification(),
        )

        self.assertIsNone(result)

    def test_unclassified_list_excludes_classified(self) -> None:
        store = app.AppealStore(self.db_path)
        classified = store.add(
            "Сайт",
            "Текст.",
            classifier.classification_from_answer(model_answer(), source="модель test"),
        )
        pending = store.add("Без ключа", "Текст.")
        store.update_classification(
            pending.id,
            classifier.unavailable_classification(classifier.REASON_LIMIT),
        )

        self.assertEqual([appeal.id for appeal in store.list_unclassified()], [pending.id])
        self.assertEqual(store.count(), 2)
        self.assertEqual(store.get(classified.id).category, "Новый заказ")


class PipelineTests(unittest.TestCase):
    """Порядок обработки: сначала сохранение, потом модель."""

    def setUp(self) -> None:
        self.db_path = STORE_DB_PATH
        delete_db(self.db_path)
        self.addCleanup(delete_db, self.db_path)
        self.store = app.AppealStore(self.db_path)

    def test_appeal_is_stored_before_model_call(self) -> None:
        appeal = self.store.add("Лендинг", "Нужен сайт для кофейни.")
        recorder = RecordingClassifier(self.store)

        result, outcome = app.classify_saved_appeal(
            self.store,
            recorder,
            appeal,
            daily_limit=5,
        )

        self.assertEqual(outcome, "ok")
        self.assertEqual(recorder.row_ids_at_call, [[appeal.id]])
        self.assertEqual(result.category, "Текущий заказ")
        self.assertEqual(self.store.count(), 1)

    def test_failed_model_updates_the_same_appeal(self) -> None:
        appeal = self.store.add("Лендинг", "Нужен сайт.")

        result, outcome = app.classify_saved_appeal(
            self.store,
            FailingClassifier(),
            appeal,
            daily_limit=5,
        )

        self.assertEqual(outcome, "error")
        self.assertEqual(self.store.count(), 1)
        updated = self.store.get(appeal.id)
        self.assertEqual(updated.status, classifier.STATUS_UNAVAILABLE)
        self.assertEqual(updated.classified_by, classifier.REASON_MODEL_ERROR)
        self.assertTrue(updated.needs_review)
        self.assertEqual(result.category, classifier.UNCLASSIFIED_CATEGORY)

    def test_reclassify_updates_row_without_creating_new(self) -> None:
        appeal = self.store.add("Лендинг", "Нужен сайт для кофейни.")
        app.classify_saved_appeal(
            self.store,
            FailingClassifier(),
            appeal,
            daily_limit=5,
        )
        self.assertEqual(self.store.count(), 1)

        results = app.reclassify_pending(
            self.store,
            classifier.DemoClassifier("ok"),
            daily_limit=5,
        )

        self.assertEqual(self.store.count(), 1)
        self.assertEqual([result[0].id for result in results], [appeal.id])
        updated = self.store.get(appeal.id)
        self.assertEqual(updated.status, classifier.STATUS_MODEL)
        self.assertEqual(updated.category, "Новый заказ")

    def test_reclassify_stops_at_daily_limit(self) -> None:
        first = self.store.add("Сайт раз", "Нужен сайт.")
        second = self.store.add("Сайт два", "Нужен сайт.")

        results = app.reclassify_pending(
            self.store,
            classifier.DemoClassifier("ok"),
            daily_limit=1,
        )

        self.assertEqual([item[2] for item in results], ["ok", "limit"])
        self.assertEqual(self.store.get(first.id).status, classifier.STATUS_MODEL)
        self.assertEqual(self.store.get(second.id).status, classifier.STATUS_UNAVAILABLE)
        self.assertEqual(self.store.get(second.id).classified_by, classifier.REASON_LIMIT)
        self.assertEqual(self.store.model_calls(app.today()), 1)
        self.assertEqual(self.store.count(), 2)


class RenderTests(unittest.TestCase):
    """Показ описания и признака ручной проверки."""

    @staticmethod
    def make_appeal(
        summary: str = "",
        subject: str = "Тема заявки",
        body: str = "Текст заявки.",
        category: str = "Новый заказ",
        status: str = classifier.STATUS_MODEL,
        needs_review: bool = False,
    ) -> app.Appeal:
        return app.Appeal(
            id=1,
            subject=subject,
            body=body,
            status=status,
            category=category,
            summary=summary,
            needs_review=needs_review,
            classified_by="модель test-model",
            created_at="2026-12-16T16:00:00+03:00",
        )

    def test_empty_summary_is_not_shown(self) -> None:
        self.assertEqual(app.summary_to_show(self.make_appeal()), "")

    def test_summary_equal_to_body_or_subject_is_hidden(self) -> None:
        body = "Хочу новый лендинг для компании"
        subject = "Сделай лендинг"

        self.assertEqual(app.summary_to_show(self.make_appeal(body, body=body)), "")
        self.assertEqual(app.summary_to_show(self.make_appeal(subject, subject=subject)), "")

    def test_summary_prefix_of_body_is_hidden(self) -> None:
        appeal = self.make_appeal(
            "Поправьте заголовок",
            body="Поправьте заголовок на главной странице.",
        )

        self.assertEqual(app.summary_to_show(appeal), "")

    def test_real_summary_is_shown_once(self) -> None:
        appeal = self.make_appeal(
            "Нужен лендинг с меню и формой заказа.",
            body="Хотим одностраничник: меню, фото, форма заказа.",
        )

        html = app.render_requests([appeal])

        self.assertIn("request-summary", html)
        self.assertIn("Нужен лендинг с меню и формой заказа.", html)
        self.assertEqual(html.count(appeal.body), 1)

    def test_review_badges(self) -> None:
        needed = app.render_requests([self.make_appeal(needs_review=True)])
        done = app.render_requests([self.make_appeal(needs_review=False)])

        self.assertIn("review--needed", needed)
        self.assertIn("Нужна ручная проверка", needed)
        self.assertIn("review--done", done)
        self.assertIn("Проверка не требуется", done)

    def test_notice_for_classified_appeal(self) -> None:
        notice = app.notice_html(self.make_appeal(), daily_limit=5)

        self.assertIn("Заявка № 1 сохранена", notice)
        self.assertIn("Категория: «Новый заказ»", notice)
        self.assertIn("notice--success", notice)

    def test_notice_for_unclassified_appeal(self) -> None:
        appeal = self.make_appeal(
            category=classifier.UNCLASSIFIED_CATEGORY,
            status=classifier.STATUS_UNAVAILABLE,
            needs_review=True,
        )
        appeal = replace(appeal, classified_by=classifier.REASON_LIMIT)

        notice = app.notice_html(appeal, daily_limit=5)

        self.assertIn("Заявка сохранена, классификация пока недоступна", notice)
        self.assertIn("дневной лимит обращений к модели исчерпан (5 в день)", notice)
        self.assertIn("notice--waiting", notice)

    def test_reason_texts(self) -> None:
        self.assertIn(".env", app.reason_text(classifier.REASON_NO_KEY, 5))
        self.assertIn("5", app.reason_text(classifier.REASON_LIMIT, 5))
        self.assertIn("модель", app.reason_text(classifier.REASON_MODEL_ERROR, 5))
        self.assertIn("не выполнялась", app.reason_text(classifier.REASON_PENDING, 5))
        self.assertEqual(app.reason_text("свой текст", 5), "свой текст")


class LaunchTests(unittest.TestCase):
    """Запуск: браузер, режимы классификации, отчёты."""

    def setUp(self) -> None:
        self.db_path = LAUNCH_DB_PATH
        delete_db(self.db_path)
        self.addCleanup(delete_db, self.db_path)

    def test_browser_opens_after_short_delay(self) -> None:
        with mock.patch.object(app.webbrowser, "open", return_value=True) as opened:
            timer = app.open_browser_later("http://127.0.0.1:8000/", delay=0.01)
            timer.join(timeout=5)

        opened.assert_called_once_with("http://127.0.0.1:8000/")

    def test_browser_errors_do_not_break_server(self) -> None:
        with mock.patch.object(
            app.webbrowser,
            "open",
            side_effect=RuntimeError("браузер недоступен"),
        ):
            with self.assertLogs("liniya", level="WARNING"):
                app.open_browser_later("http://127.0.0.1:8000/", delay=0.01).join(timeout=5)

    def test_no_browser_flag_reads_environment(self) -> None:
        self.assertFalse(app.parse_args([]).no_browser)
        with mock.patch.dict(os.environ, {"NO_BROWSER": "1"}):
            self.assertTrue(app.parse_args([]).no_browser)
        self.assertTrue(app.parse_args(["--no-browser"]).no_browser)

    def test_classifier_flag_demo(self) -> None:
        chosen = app.classifier_from_args(app.parse_args(["--classifier", "demo"]))

        self.assertIsInstance(chosen, classifier.DemoClassifier)

    def test_classifier_flag_model_without_key_is_none(self) -> None:
        with mock.patch.dict(os.environ, NO_KEY_ENV):
            chosen = app.classifier_from_args(app.parse_args(["--classifier", "model"]))

        self.assertIsNone(chosen)

    def test_classifier_flag_auto_without_key_is_none(self) -> None:
        with mock.patch.dict(os.environ, NO_KEY_ENV):
            chosen = app.classifier_from_args(app.parse_args([]))

        self.assertIsNone(chosen)

    def test_free_port_is_kept(self) -> None:
        server, changed = app.create_server_with_fallback(
            "127.0.0.1",
            0,
            self.db_path,
            classifier.DemoClassifier("ok"),
            5,
        )
        try:
            self.assertFalse(changed)
            self.assertGreater(server.server_port, 0)
            self.assertIsInstance(server.store, app.AppealStore)
            self.assertEqual(server.daily_limit, 5)
        finally:
            server.server_close()

    def test_busy_port_is_replaced_by_next_free(self) -> None:
        asked_ports: list[int] = []
        real_create_server = app.create_server

        def fake_create(host, port, db, chosen=None, limit=None):
            asked_ports.append(port)
            if port == 8129:
                raise OSError("адрес уже используется")
            return real_create_server(host, 0, db, chosen, limit)

        with mock.patch.object(app, "create_server", side_effect=fake_create):
            server, changed = app.create_server_with_fallback(
                "127.0.0.1",
                8129,
                self.db_path,
                classifier.DemoClassifier("ok"),
                5,
                attempts=3,
            )
        try:
            self.assertTrue(changed)
            self.assertEqual(asked_ports, [8129, 8130])
        finally:
            server.server_close()

    def test_all_busy_ports_end_with_error(self) -> None:
        with mock.patch.object(
            app,
            "create_server",
            side_effect=OSError("адрес уже используется"),
        ) as failing:
            with self.assertRaises(OSError):
                app.create_server_with_fallback(
                    "127.0.0.1",
                    8129,
                    self.db_path,
                    classifier.DemoClassifier("ok"),
                    5,
                    attempts=3,
                )

        self.assertEqual(failing.call_count, 3)

    def test_usage_report_and_reset(self) -> None:
        store = app.AppealStore(self.db_path)
        store.register_model_attempt(app.today(), 5)
        store.register_model_attempt(app.today(), 5)

        self.assertEqual(app.run_usage(self.db_path, 5), 0)
        self.assertEqual(store.model_calls(app.today()), 2)

        self.assertEqual(app.run_reset_usage(self.db_path), 0)
        self.assertEqual(app.AppealStore(self.db_path).model_calls(app.today()), 0)

    def test_reclassify_report_keeps_one_row(self) -> None:
        store = app.AppealStore(self.db_path)
        store.add("Сайт", "Нужен сайт для пекарни.")

        code = app.run_reclassify(self.db_path, classifier.DemoClassifier("ok"), 5)

        final = app.AppealStore(self.db_path)
        self.assertEqual(code, 0)
        self.assertEqual(final.count(), 1)
        self.assertEqual(final.list_all()[0].category, "Новый заказ")


class _nothing:
    """Пустой контекстный менеджер для веток без ожидаемых предупреждений."""

    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc_info: object) -> bool:
        return False


if __name__ == "__main__":
    unittest.main()
