"""Тесты классификатора: категории, проверка ответа, DeepSeek и демо-режим."""

from __future__ import annotations

import io
import json
import unittest
import urllib.error
from unittest import mock

import classifier


def model_answer(content: str, finish_reason: str = "stop") -> dict[str, object]:
    """Ответ сервиса модели в формате OpenAI."""

    return {
        "choices": [
            {
                "finish_reason": finish_reason,
                "message": {"role": "assistant", "content": content},
            }
        ]
    }


class FakeTransport:
    """Подменяет HTTP: запоминает запрос и отдаёт заготовленный ответ."""

    def __init__(self, response: object) -> None:
        self.response = response
        self.calls: list[tuple[str, dict[str, object], dict[str, str], float]] = []

    def __call__(
        self,
        url: str,
        payload: bytes,
        headers: dict[str, str],
        timeout: float,
    ) -> object:
        self.calls.append(
            (url, json.loads(payload.decode("utf-8")), dict(headers), timeout)
        )
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


class CategoryTests(unittest.TestCase):
    def test_three_categories(self) -> None:
        self.assertEqual(
            classifier.CATEGORIES,
            ("Новый заказ", "Текущий заказ", "Другое"),
        )

    def test_codes_are_unique(self) -> None:
        codes = [classifier.CATEGORY_CODES[name] for name in classifier.CATEGORIES]

        self.assertEqual(len(codes), len(set(codes)))
        self.assertEqual(classifier.CATEGORY_CODES[classifier.UNCLASSIFIED_CATEGORY], "unknown")

    def test_canonical_category_accepts_exact_and_case(self) -> None:
        for value in ("Новый заказ", "новый заказ", "«Новый заказ»", " ТЕКУЩИЙ ЗАКАЗ "):
            with self.subTest(value=value):
                self.assertIn(classifier.canonical_category(value), classifier.CATEGORIES)

    def test_canonical_category_aliases(self) -> None:
        self.assertEqual(classifier.canonical_category("текущий проект"), "Текущий заказ")
        self.assertEqual(classifier.canonical_category("прочее"), "Другое")

    def test_unknown_category_returns_none(self) -> None:
        for value in ("Срочно", "", "   ", None, "Новый сайт"):
            with self.subTest(value=value):
                self.assertIsNone(classifier.canonical_category(value))


class AnswerValidationTests(unittest.TestCase):
    def answer(self, payload: object, source: str = "модель test") -> classifier.Classification:
        content = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
        return classifier.classification_from_answer(content, source=source)

    def test_valid_answer(self) -> None:
        result = self.answer(
            {
                "category": "Новый заказ",
                "description": "Нужен лендинг для кофейни.",
                "needs_review": False,
            }
        )

        self.assertEqual(result.category, "Новый заказ")
        self.assertEqual(result.summary, "Нужен лендинг для кофейни.")
        self.assertFalse(result.needs_review)
        self.assertEqual(result.status, classifier.STATUS_MODEL)
        self.assertEqual(result.source, "модель test")
        self.assertEqual(result.code, "new")

    def test_markdown_fence_is_tolerated(self) -> None:
        result = self.answer(
            '```json\n{"category": "Текущий заказ", "description": "Правки", '
            '"needs_review": false}\n```'
        )

        self.assertEqual(result.category, "Текущий заказ")

    def test_other_category_always_needs_review(self) -> None:
        result = self.answer(
            {"category": "Другое", "description": "Мало данных", "needs_review": False}
        )

        self.assertTrue(result.needs_review)

    def test_missing_flag_means_review_needed(self) -> None:
        with self.assertLogs("liniya.classifier", level="WARNING"):
            result = self.answer({"category": "Новый заказ", "description": "Сайт"})

        self.assertTrue(result.needs_review)

    def test_flag_parses_strings_and_numbers(self) -> None:
        cases = {
            "true": True,
            "да": True,
            "1": True,
            "false": False,
            "нет": False,
            "0": False,
            1: True,
            0: False,
            False: False,
            True: True,
            "непонятно": True,
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                result = self.answer(
                    {"category": "Новый заказ", "description": "Сайт", "needs_review": raw}
                )
                self.assertEqual(result.needs_review, expected)

    def test_description_is_trimmed_and_shortened(self) -> None:
        result = self.answer(
            {
                "category": "Новый заказ",
                "description": "  первая\n\nвторая   строка  ",
                "needs_review": False,
            }
        )
        self.assertEqual(result.summary, "первая вторая строка")

        long_result = self.answer(
            {
                "category": "Новый заказ",
                "description": "слово " * 200,
                "needs_review": False,
            }
        )
        self.assertEqual(len(long_result.summary), classifier.MAX_SUMMARY_LENGTH)
        self.assertTrue(long_result.summary.endswith("…"))

    def test_summary_field_is_accepted_with_warning(self) -> None:
        with self.assertLogs("liniya.classifier", level="WARNING"):
            result = self.answer(
                {"category": "Текущий заказ", "summary": "Правки", "needs_review": True}
            )

        self.assertEqual(result.summary, "Правки")

    def test_empty_answer_is_rejected(self) -> None:
        for content in ("", "   ", "\n\t"):
            with self.subTest(content=content):
                with self.assertRaises(classifier.ClassificationError):
                    classifier.classification_from_answer(content, source="модель test")

    def test_unknown_category_is_rejected(self) -> None:
        with self.assertRaises(classifier.ClassificationError) as ctx:
            self.answer(
                {"category": "Срочно и дорого", "description": "Что-то", "needs_review": True}
            )

        self.assertIn("Срочно и дорого", str(ctx.exception))

    def test_missing_category_is_rejected(self) -> None:
        with self.assertRaises(classifier.ClassificationError):
            self.answer({"description": "Без категории", "needs_review": False})

    def test_broken_json_is_rejected(self) -> None:
        for content in ("{категория: Новый заказ", "не json", "[]", "[1, 2]"):
            with self.subTest(content=content):
                with self.assertRaises(classifier.ClassificationError):
                    classifier.classification_from_answer(content, source="модель test")

    def test_missing_description_is_accepted_as_empty(self) -> None:
        result = self.answer({"category": "Новый заказ", "needs_review": False})

        self.assertEqual(result.summary, "")

    def test_unavailable_classification(self) -> None:
        result = classifier.unavailable_classification(classifier.REASON_LIMIT)

        self.assertEqual(result.category, classifier.UNCLASSIFIED_CATEGORY)
        self.assertEqual(result.status, classifier.STATUS_UNAVAILABLE)
        self.assertEqual(result.code, "unknown")
        self.assertTrue(result.needs_review)
        self.assertFalse(result.summary)

    def test_pending_classification(self) -> None:
        result = classifier.pending_classification()

        self.assertEqual(result.status, classifier.STATUS_PENDING)
        self.assertTrue(result.needs_review)


class ExtractContentTests(unittest.TestCase):
    def test_valid_payload(self) -> None:
        self.assertEqual(extract(model_answer('{"a": 1}')), '{"a": 1}')

    def test_bad_payloads(self) -> None:
        cases: list[object] = [
            None,
            {},
            {"choices": []},
            {"choices": [{}]},
            {"choices": [{"message": {}}]},
            {"choices": [{"message": {"content": "   "}}]},
            {"choices": [{"message": {"content": None}}]},
        ]
        for payload in cases:
            with self.subTest(payload=payload):
                with self.assertRaises(classifier.ClassificationError):
                    extract(payload)

    def test_truncated_answer_is_rejected(self) -> None:
        with self.assertRaises(classifier.ClassificationError) as ctx:
            extract(model_answer('{"category": "Новое"', finish_reason="length"))

        self.assertIn("обрезан", str(ctx.exception))

    def test_filtered_answer_is_rejected(self) -> None:
        with self.assertRaises(classifier.ClassificationError):
            extract(model_answer("{}", finish_reason="content_filter"))


def extract(data: object) -> str:
    return classifier.extract_content(data)


class ModelClassifierTests(unittest.TestCase):
    def make(
        self,
        content: str = '{"category": "Новый заказ", "description": "Сайт", "needs_review": false}',
        **kwargs: object,
    ) -> classifier.ModelClassifier:
        self.transport = FakeTransport(model_answer(content))
        return classifier.ModelClassifier(
            api_key="test-key",
            base_url="https://api.example.com/v1/",
            model="test-model",
            timeout=7.0,
            transport=self.transport,
            **kwargs,
        )

    def test_request_matches_deepseek_documentation(self) -> None:
        clf = self.make()

        result = clf.classify("Лендинг", "Нужен сайт для кофейни.")

        self.assertEqual(result.category, "Новый заказ")
        url, payload, headers, timeout = self.transport.calls[0]
        self.assertEqual(url, "https://api.example.com/v1/chat/completions")
        self.assertEqual(timeout, 7.0)
        self.assertEqual(payload["model"], "test-model")
        self.assertEqual(payload["response_format"], {"type": "json_object"})
        self.assertEqual(payload["max_tokens"], classifier.DEFAULT_MAX_TOKENS)
        self.assertEqual(payload["temperature"], 0)
        self.assertFalse(payload["stream"])
        self.assertEqual(headers["Authorization"], "Bearer test-key")
        self.assertEqual(headers["Content-Type"], "application/json")
        # Размышления по умолчанию не запрашиваем: это лишние платные токены.
        self.assertNotIn("reasoning_effort", payload)
        self.assertNotIn("thinking", payload)

    def test_prompt_contains_json_word_and_example(self) -> None:
        clf = self.make()

        clf.classify("Тема", "Текст.")

        _, payload, _, _ = self.transport.calls[0]
        system_text = payload["messages"][0]["content"]
        self.assertIn("json", system_text.lower())
        self.assertIn("needs_review", system_text)
        self.assertIn("Новый заказ", system_text)
        self.assertEqual([m["role"] for m in payload["messages"]], ["system", "user"])
        self.assertIn("Тема", payload["messages"][1]["content"])

    def test_reasoning_effort_is_sent_when_asked(self) -> None:
        clf = self.make(reasoning="minimal")

        clf.classify("Тема", "Текст.")

        _, payload, _, _ = self.transport.calls[0]
        self.assertEqual(payload["reasoning_effort"], "minimal")
        self.assertNotIn("thinking", payload)

    def test_max_tokens_and_json_mode_are_configurable(self) -> None:
        clf = self.make(max_tokens=64, json_mode=False)

        clf.classify("Тема", "Текст.")

        _, payload, _, _ = self.transport.calls[0]
        self.assertEqual(payload["max_tokens"], 64)
        self.assertNotIn("response_format", payload)

    def test_long_body_is_truncated(self) -> None:
        clf = self.make()

        clf.classify("Тема", "а" * 10_000)

        _, payload, _, _ = self.transport.calls[0]
        user_text = payload["messages"][1]["content"]
        self.assertLessEqual(len(user_text), classifier.MAX_MODEL_INPUT + 1)
        self.assertTrue(user_text.endswith("…"))

    def test_empty_key_means_no_authorization_header(self) -> None:
        self.transport = FakeTransport(
            model_answer('{"category": "Другое", "description": "Мало", "needs_review": true}')
        )
        clf = classifier.ModelClassifier(api_key="", model="local", transport=self.transport)

        clf.classify("Тема", "Текст.")

        _, _, headers, _ = self.transport.calls[0]
        self.assertNotIn("Authorization", headers)

    def test_model_errors_bubble_up(self) -> None:
        clf = self.make()
        self.transport.response = classifier.ClassificationError("ошибка 401")

        with self.assertRaises(classifier.ClassificationError):
            clf.classify("Тема", "Текст.")

    def test_answer_is_validated(self) -> None:
        clf = self.make('{"category": "Неизвестно", "description": "x", "needs_review": true}')

        with self.assertRaises(classifier.ClassificationError):
            clf.classify("Тема", "Текст.")


class TransportTests(unittest.TestCase):
    def test_http_error_becomes_classification_error(self) -> None:
        error = urllib.error.HTTPError(
            "https://api.example.com/chat/completions",
            401,
            "Unauthorized",
            {},
            io.BytesIO(b'{"error": "bad key"}'),
        )
        self.addCleanup(error.close)

        with mock.patch.object(classifier.urllib.request, "urlopen", side_effect=error):
            with self.assertRaises(classifier.ClassificationError) as ctx:
                classifier.http_json_transport("https://x/y", b"{}", {}, 5.0)

        self.assertIn("401", str(ctx.exception))

    def test_error_body_cannot_leak_key_like_text(self) -> None:
        error = urllib.error.HTTPError(
            "https://api.example.com/chat/completions",
            401,
            "Unauthorized",
            {},
            io.BytesIO(b'{"error": "key sk-1234567890abcdef is invalid"}'),
        )
        self.addCleanup(error.close)

        with mock.patch.object(classifier.urllib.request, "urlopen", side_effect=error):
            with self.assertRaises(classifier.ClassificationError) as ctx:
                classifier.http_json_transport("https://x/y", b"{}", {}, 5.0)

        self.assertNotIn("sk-1234567890abcdef", str(ctx.exception))
        self.assertIn(classifier.settings.MASK, str(ctx.exception))

    def test_connection_error(self) -> None:
        with mock.patch.object(
            classifier.urllib.request,
            "urlopen",
            side_effect=urllib.error.URLError("нет сети"),
        ):
            with self.assertRaises(classifier.ClassificationError):
                classifier.http_json_transport("https://x/y", b"{}", {}, 5.0)

    def test_non_json_response(self) -> None:
        response = mock.MagicMock()
        response.read.return_value = b"<html>502</html>"
        response.__enter__ = mock.MagicMock(return_value=response)
        response.__exit__ = mock.MagicMock(return_value=False)

        with mock.patch.object(classifier.urllib.request, "urlopen", return_value=response):
            with self.assertRaises(classifier.ClassificationError):
                classifier.http_json_transport("https://x/y", b"{}", {}, 5.0)


class DemoClassifierTests(unittest.TestCase):
    def test_ok_reply_is_classified(self) -> None:
        clf = classifier.DemoClassifier("ok")

        result = clf.classify("Лендинг для кофейни", "Нужен одностраничный сайт с меню.")

        self.assertEqual(result.category, "Новый заказ")
        self.assertFalse(result.needs_review)
        self.assertTrue(result.summary)
        self.assertEqual(result.status, classifier.STATUS_MODEL)
        self.assertIn("демонстрационный", result.source)

    def test_current_order_reply(self) -> None:
        result = classifier.DemoClassifier("ok").classify(
            "Правки на сайте",
            "Поправьте заголовок на главной.",
        )

        self.assertEqual(result.category, "Текущий заказ")
        self.assertFalse(result.needs_review)

    def test_other_reply_needs_review(self) -> None:
        result = classifier.DemoClassifier("ok").classify("Привет", "Хорошая погода.")

        self.assertEqual(result.category, "Другое")
        self.assertTrue(result.needs_review)

    def test_failure_replies_raise(self) -> None:
        cases = {
            "empty": "пустой",
            "spaces": "пустой",
            "unknown": "Неизвестная категория",
            "broken": "JSON",
        }
        for reply, expected in cases.items():
            with self.subTest(reply=reply):
                with self.assertRaises(classifier.ClassificationError) as ctx:
                    classifier.DemoClassifier(reply).classify("Тема", "Текст заявки.")
                self.assertIn(expected, str(ctx.exception))

    def test_error_reply_raises_connection_error(self) -> None:
        with self.assertRaises(classifier.ClassificationError) as ctx:
            classifier.DemoClassifier("error").classify("Тема", "Текст заявки.")

        self.assertIn("сбой связи", str(ctx.exception))

    def test_no_flag_reply_requires_review(self) -> None:
        with self.assertLogs("liniya.classifier", level="WARNING"):
            result = classifier.DemoClassifier("no_flag").classify(
                "Лендинг",
                "Нужен сайт.",
            )

        self.assertTrue(result.needs_review)

    def test_unknown_reply_falls_back_to_ok(self) -> None:
        self.assertEqual(classifier.DemoClassifier("что-то").reply, "ok")

    def test_every_documented_reply_is_supported(self) -> None:
        for reply in classifier.DEMO_REPLIES:
            with self.subTest(reply=reply):
                self.assertIn(classifier.DemoClassifier(reply).reply, classifier.DEMO_REPLIES)

    def test_demo_does_not_touch_network(self) -> None:
        with mock.patch.object(
            classifier.urllib.request,
            "urlopen",
            side_effect=AssertionError("демо-режим не должен ходить в сеть"),
        ):
            result = classifier.DemoClassifier("ok").classify("Лендинг", "Нужен сайт.")

        self.assertEqual(result.status, classifier.STATUS_MODEL)


class RuleCategoryTests(unittest.TestCase):
    def test_new_order_keywords(self) -> None:
        self.assertEqual(
            classifier.rule_category("Лендинг для пекарни", "Хочу сайт с нуля."),
            "Новый заказ",
        )

    def test_current_order_keywords(self) -> None:
        self.assertEqual(
            classifier.rule_category("Правки в проекте", "Поправьте заголовок."),
            "Текущий заказ",
        )

    def test_unknown_text_is_other(self) -> None:
        self.assertEqual(classifier.rule_category("Привет", "Хорошая погода."), "Другое")


class BuildClassifierTests(unittest.TestCase):
    def test_without_key_there_is_no_classifier(self) -> None:
        self.assertIsNone(classifier.build_classifier({}))

    def test_model_mode_without_key_is_still_none(self) -> None:
        with self.assertLogs("liniya.classifier", level="WARNING"):
            self.assertIsNone(classifier.build_classifier({"CLASSIFIER_MODE": "model"}))

    def test_key_creates_deepseek_client(self) -> None:
        chosen = classifier.build_classifier({"DEEPSEEK_API_KEY": "sk-secret-value"})

        self.assertIsInstance(chosen, classifier.ModelClassifier)
        self.assertEqual(chosen.model, classifier.DEFAULT_MODEL)
        self.assertEqual(chosen.model, "deepseek/deepseek-v4.1-flash")
        self.assertEqual(chosen.endpoint, "https://api.proxyapi.ru/v1/chat/completions")
        self.assertEqual(chosen.reasoning, "")
        self.assertEqual(chosen.max_tokens, classifier.DEFAULT_MAX_TOKENS)

    def test_settings_from_environment(self) -> None:
        chosen = classifier.build_classifier(
            {
                "MODEL_API_KEY": "sk-secret-value",
                "MODEL_NAME": "deepseek/deepseek-v4-pro",
                "MODEL_BASE_URL": "https://api.example.com/v1/",
                "MODEL_MAX_TOKENS": "512",
                "MODEL_TIMEOUT": "5",
                "MODEL_REASONING": "low",
            }
        )

        self.assertEqual(chosen.model, "deepseek/deepseek-v4-pro")
        self.assertEqual(chosen.endpoint, "https://api.example.com/v1/chat/completions")
        self.assertEqual(chosen.max_tokens, 512)
        self.assertEqual(chosen.timeout, 5.0)
        self.assertEqual(chosen.reasoning, "low")

    def test_old_variable_names_still_work(self) -> None:
        chosen = classifier.build_classifier(
            {
                "DEEPSEEK_API_KEY": "sk-secret-value",
                "DEEPSEEK_MODEL": "deepseek-flash",
                "DEEPSEEK_BASE_URL": "https://api.deepseek.com",
                "CLASSIFIER_TIMEOUT": "9",
                "CLASSIFIER_MODE": "model",
            }
        )

        self.assertIsInstance(chosen, classifier.ModelClassifier)
        self.assertEqual(chosen.model, "deepseek-flash")
        self.assertEqual(chosen.endpoint, "https://api.deepseek.com/chat/completions")
        self.assertEqual(chosen.timeout, 9.0)

    def test_reasoning_values(self) -> None:
        cases = {
            "": "",
            "off": "",
            "none": "",
            "minimal": "minimal",
            "HIGH": "high",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                chosen = classifier.build_classifier(
                    {"MODEL_API_KEY": "sk-secret-value", "MODEL_REASONING": raw}
                )
                self.assertEqual(chosen.reasoning, expected)

    def test_unknown_reasoning_value_warns(self) -> None:
        with self.assertLogs("liniya.classifier", level="WARNING"):
            chosen = classifier.build_classifier(
                {"MODEL_API_KEY": "sk-secret-value", "MODEL_REASONING": "как-нибудь"}
            )

        self.assertEqual(chosen.reasoning, "")

    def test_max_tokens_is_limited(self) -> None:
        cases = {"10": 32, "100000": 2000, "200": 200, "абв": 200}
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                context = (
                    self.assertLogs("liniya.classifier", level="WARNING")
                    if raw == "абв"
                    else _nothing()
                )
                with context:
                    chosen = classifier.build_classifier(
                        {"DEEPSEEK_API_KEY": "sk-secret-value", "MODEL_MAX_TOKENS": raw}
                    )
                self.assertEqual(chosen.max_tokens, expected)

    def test_demo_mode(self) -> None:
        chosen = classifier.build_classifier(
            {"CLASSIFIER_MODE": "demo", "DEMO_MODEL_REPLY": "unknown"}
        )

        self.assertIsInstance(chosen, classifier.DemoClassifier)
        self.assertEqual(chosen.reply, "unknown")

    def test_daily_limit_default_and_bounds(self) -> None:
        self.assertEqual(classifier.daily_limit({}), classifier.DEFAULT_DAILY_LIMIT)
        self.assertEqual(classifier.daily_limit({"MODEL_DAILY_LIMIT": "3"}), 3)
        self.assertEqual(classifier.daily_limit({"MODEL_DAILY_LIMIT": "0"}), 1)
        self.assertEqual(classifier.daily_limit({"MODEL_DAILY_LIMIT": "1000"}), classifier.MAX_DAILY_LIMIT)


class FailureReasonTests(unittest.TestCase):
    """Причина сбоя должна быть понятной: она показывается в карточке заявки."""

    def test_status_codes_map_to_reasons(self) -> None:
        cases = {
            400: classifier.REASON_REQUEST,
            401: classifier.REASON_AUTH,
            402: classifier.REASON_BALANCE,
            403: classifier.REASON_FORBIDDEN,
            404: classifier.REASON_NO_MODEL,
            429: classifier.REASON_RATE,
            500: classifier.REASON_SERVER,
            502: classifier.REASON_SERVER,
            503: classifier.REASON_SERVER,
            504: classifier.REASON_SERVER,
        }
        for status, expected in cases.items():
            with self.subTest(status=status):
                self.assertEqual(classifier._reason_for_status(status), expected)

    def test_error_keeps_message_and_reason(self) -> None:
        error = classifier.ClassificationError("подробность", classifier.REASON_BALANCE)

        self.assertEqual(str(error), "подробность")
        self.assertEqual(error.reason, classifier.REASON_BALANCE)
        self.assertEqual(
            classifier.ClassificationError("без причины").reason,
            classifier.REASON_MODEL_ERROR,
        )

    def test_payment_required_means_no_money(self) -> None:
        error = urllib.error.HTTPError(
            "https://api.example.com/chat/completions",
            402,
            "Payment Required",
            {},
            io.BytesIO(b'{"error": "Insufficient Balance"}'),
        )
        self.addCleanup(error.close)

        with mock.patch.object(classifier.urllib.request, "urlopen", side_effect=error):
            with self.assertRaises(classifier.ClassificationError) as ctx:
                classifier.http_json_transport("https://x/y", b"{}", {}, 5.0)

        self.assertEqual(ctx.exception.reason, classifier.REASON_BALANCE)

    def test_network_failure_reason(self) -> None:
        with mock.patch.object(
            classifier.urllib.request,
            "urlopen",
            side_effect=urllib.error.URLError("нет сети"),
        ):
            with self.assertRaises(classifier.ClassificationError) as ctx:
                classifier.http_json_transport("https://x/y", b"{}", {}, 5.0)

        self.assertEqual(ctx.exception.reason, classifier.REASON_NETWORK)

    def test_answer_reasons(self) -> None:
        cases = [
            ("", classifier.REASON_EMPTY_ANSWER),
            ("   ", classifier.REASON_EMPTY_ANSWER),
            ("{категория: сайт", classifier.REASON_BAD_JSON),
            ('{"category": "Срочно"}', classifier.REASON_UNKNOWN_CATEGORY),
        ]
        for content, expected in cases:
            with self.subTest(content=content):
                with self.assertRaises(classifier.ClassificationError) as ctx:
                    classifier.classification_from_answer(content, source="модель test")
                self.assertEqual(ctx.exception.reason, expected)

    def test_truncated_answer_reason(self) -> None:
        with self.assertRaises(classifier.ClassificationError) as ctx:
            classifier.extract_content(model_answer("{}", finish_reason="length"))

        self.assertEqual(ctx.exception.reason, classifier.REASON_TRUNCATED)

    def test_filtered_answer_reason(self) -> None:
        with self.assertRaises(classifier.ClassificationError) as ctx:
            classifier.extract_content(model_answer("{}", finish_reason="content_filter"))

        self.assertEqual(ctx.exception.reason, classifier.REASON_FILTERED)


class CheckModelAccessTests(unittest.TestCase):
    """Команда --check-model: бесплатная проверка ключа и баланса."""

    KEY = "sk-check-secret-123456"

    def getter(self, balance: object, models: object, calls: list | None = None):
        def fake(url: str, headers: dict[str, str], timeout: float) -> object:
            if calls is not None:
                calls.append((url, dict(headers)))
            if url.endswith("/models"):
                if isinstance(models, Exception):
                    raise models
                return models
            if isinstance(balance, Exception):
                raise balance
            return balance

        return fake

    def make_classifier(self) -> classifier.ModelClassifier:
        return classifier.ModelClassifier(api_key=self.KEY)

    def test_missing_key_is_explained(self) -> None:
        text = " ".join(classifier.check_model_access(None))

        self.assertIn("MODEL_API_KEY", text)

    def test_demo_mode_is_explained(self) -> None:
        text = " ".join(classifier.check_model_access(classifier.DemoClassifier("ok")))

        self.assertIn("демонстрационный", text)

    def test_balance_and_models_are_reported(self) -> None:
        balance = {"balance": 1234.56}
        models = {
            "data": [
                {"id": "deepseek/deepseek-v4.1-flash"},
                {"id": "openai/gpt-5-mini"},
            ]
        }

        text = " ".join(
            classifier.check_model_access(
                self.make_classifier(),
                getter=self.getter(balance, models),
            )
        )

        self.assertIn("1234.56 ₽", text)
        self.assertIn("Модель доступна: deepseek/deepseek-v4.1-flash", text)
        self.assertIn("можно запускать сервис", text)

    def test_zero_balance_asks_to_top_up(self) -> None:
        balance = {"balance": 0}
        models = {"data": [{"id": "deepseek/deepseek-v4.1-flash"}]}

        text = " ".join(
            classifier.check_model_access(
                self.make_classifier(),
                getter=self.getter(balance, models),
            )
        )

        self.assertIn("0.00 ₽", text)
        self.assertIn("Пополните баланс в кабинете провайдера", text)
        self.assertNotIn("можно запускать", text)

    def test_rejected_key_is_reported_without_secret(self) -> None:
        error = classifier.ClassificationError(
            f"Сервис модели ответил ошибкой 401. {self.KEY}",
            classifier.REASON_AUTH,
        )

        text = " ".join(
            classifier.check_model_access(
                self.make_classifier(),
                getter=self.getter({}, error),
            )
        )

        self.assertIn("Ключ не принят", text)
        self.assertIn("console.proxyapi.ru", text)
        self.assertNotIn(self.KEY, text)

    def test_unknown_model_suggests_available_ones(self) -> None:
        balance = {"balance": 100}
        models = {"data": [{"id": "openai/gpt-5-mini"}]}

        text = " ".join(
            classifier.check_model_access(
                self.make_classifier(),
                getter=self.getter(balance, models),
            )
        )

        self.assertIn("не найдена", text)
        self.assertIn("openai/gpt-5-mini", text)

    def test_short_model_name_is_recognised(self) -> None:
        balance = {"balance": 100}
        models = {"data": [{"id": "deepseek/deepseek-v4.1-flash"}]}
        chosen = classifier.ModelClassifier(api_key=self.KEY, model="deepseek-v4.1-flash")

        text = " ".join(
            classifier.check_model_access(chosen, getter=self.getter(balance, models))
        )

        self.assertIn("Модель доступна", text)

    def test_bearer_header_is_sent(self) -> None:
        calls: list[tuple[str, dict[str, str]]] = []
        balance = {"balance": 10}

        classifier.check_model_access(
            self.make_classifier(),
            getter=self.getter(balance, {"data": []}, calls),
        )

        self.assertEqual(len(calls), 2)
        for url, headers in calls:
            self.assertEqual(headers.get("Authorization"), f"Bearer {self.KEY}")
            self.assertTrue(url.startswith("https://api.proxyapi.ru/"), url)

        self.assertEqual(calls[0][0], "https://api.proxyapi.ru/v1/models")
        self.assertEqual(calls[1][0], "https://api.proxyapi.ru/proxyapi/balance")

    def test_balance_endpoint_for_both_providers(self) -> None:
        self.assertEqual(
            classifier.balance_endpoint("https://api.proxyapi.ru/v1"),
            ("https://api.proxyapi.ru/proxyapi/balance", "₽"),
        )
        self.assertEqual(
            classifier.balance_endpoint("https://api.deepseek.com"),
            ("https://api.deepseek.com/user/balance", "USD"),
        )
        self.assertEqual(classifier.balance_endpoint("http://127.0.0.1:11434/v1"), ("", ""))

    def test_deepseek_balance_shape_is_understood(self) -> None:
        available, text = classifier._describe_balance(
            {
                "is_available": True,
                "balance_infos": [{"currency": "USD", "total_balance": "5.00"}],
            },
            "USD",
        )

        self.assertTrue(available)
        self.assertIn("5.00 USD", text)

    def test_balance_permission_hint(self) -> None:
        error = classifier.ClassificationError(
            "Сервис модели ответил ошибкой 403.",
            classifier.REASON_FORBIDDEN,
        )

        text = " ".join(
            classifier.check_model_access(
                self.make_classifier(),
                getter=self.getter(error, {"data": []}),
            )
        )

        self.assertIn("Запрос баланса", text)

    def test_check_model_command_returns_zero(self) -> None:
        self.assertEqual(app_run_check_model(None), 0)


def app_run_check_model(chosen: object) -> int:
    import app

    return app.run_check_model(chosen)


class DescribeClassifierTests(unittest.TestCase):
    def test_none_mentions_env(self) -> None:
        text = classifier.describe_classifier(None)

        self.assertIn("ключ API не задан", text)
        self.assertIn(".env", text)

    def test_model_description_has_no_key(self) -> None:
        chosen = classifier.ModelClassifier(api_key="sk-secret-value", model="test-model")

        text = classifier.describe_classifier(chosen)

        self.assertIn("test-model", text)
        self.assertIn("chat/completions", text)
        self.assertNotIn("sk-secret-value", text)

    def test_demo_description(self) -> None:
        text = classifier.describe_classifier(classifier.DemoClassifier("ok"))

        self.assertIn("демонстрационный", text)


class _nothing:
    """Пустой контекстный менеджер для веток без ожидаемых предупреждений."""

    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc_info: object) -> bool:
        return False


if __name__ == "__main__":
    unittest.main()
