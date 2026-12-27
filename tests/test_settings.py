"""Тесты настроек: разбор .env и сокрытие секретов."""

from __future__ import annotations

import unittest
import shutil
from pathlib import Path

import settings

TESTS_DIR = Path(__file__).resolve().parent
TMP_DIR = TESTS_DIR / "_tmp_settings"


class ParseEnvFileTests(unittest.TestCase):
    def test_simple_pairs(self) -> None:
        parsed = settings.parse_env_file("A=1\nB=два\n")

        self.assertEqual(parsed, {"A": "1", "B": "два"})

    def test_comments_and_blank_lines(self) -> None:
        text = "# комментарий\n\nA=1\n   # ещё комментарий\nB=2\n"

        self.assertEqual(settings.parse_env_file(text), {"A": "1", "B": "2"})

    def test_quotes_and_trailing_comments(self) -> None:
        text = (
            'A="значение с пробелами"\n'
            "B='одинарные кавычки'\n"
            "C=значение # хвостовой комментарий\n"
            'D="значение" # комментарий\n'
        )

        self.assertEqual(
            settings.parse_env_file(text),
            {
                "A": "значение с пробелами",
                "B": "одинарные кавычки",
                "C": "значение",
                "D": "значение",
            },
        )

    def test_export_prefix_and_spaces(self) -> None:
        parsed = settings.parse_env_file("export A = 1\nB  =  2\n")

        self.assertEqual(parsed, {"A": "1", "B": "2"})

    def test_empty_value_is_kept(self) -> None:
        self.assertEqual(settings.parse_env_file("KEY=\n"), {"KEY": ""})

    def test_broken_lines_are_ignored(self) -> None:
        parsed = settings.parse_env_file("просто текст\n1KEY=значение\nA=1\n")

        self.assertEqual(parsed, {"A": "1"})

    def test_last_value_wins(self) -> None:
        self.assertEqual(settings.parse_env_file("A=1\nA=2\n"), {"A": "2"})


class LoadEnvFileTests(unittest.TestCase):
    def setUp(self) -> None:
        # Временную папку держим внутри проекта: системный Temp может быть
        # недоступен на запись в ограниченном окружении.
        shutil.rmtree(TMP_DIR, ignore_errors=True)
        TMP_DIR.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, TMP_DIR, True)
        self.path = TMP_DIR / ".env"

    def test_missing_file_is_not_an_error(self) -> None:
        self.assertEqual(settings.load_env_file(self.path, {}), [])

    def test_values_are_loaded_and_names_returned(self) -> None:
        self.path.write_text("A=1\nB=2\n", encoding="utf-8")
        env: dict[str, str] = {}

        loaded = settings.load_env_file(self.path, env)

        self.assertEqual(env, {"A": "1", "B": "2"})
        self.assertEqual(sorted(loaded), ["A", "B"])

    def test_real_environment_wins(self) -> None:
        self.path.write_text("A=из-файла\nB=из-файла\n", encoding="utf-8")
        env = {"A": "из-окружения"}

        loaded = settings.load_env_file(self.path, env)

        self.assertEqual(env, {"A": "из-окружения", "B": "из-файла"})
        self.assertEqual(loaded, ["B"])

    def test_empty_values_are_skipped(self) -> None:
        self.path.write_text("A=\nB=2\n", encoding="utf-8")
        env: dict[str, str] = {}

        settings.load_env_file(self.path, env)

        self.assertEqual(env, {"B": "2"})

    def test_describe_loaded_lists_names_only(self) -> None:
        self.assertIn("DEEPSEEK_API_KEY", settings.describe_loaded(["DEEPSEEK_API_KEY"]))
        self.assertIn("не найден", settings.describe_loaded([]))


class MaskSecretsTests(unittest.TestCase):
    def test_known_secret_is_masked(self) -> None:
        self.assertEqual(
            settings.mask_secrets("ключ sk-abcdefghijkl неверный", ["sk-abcdefghijkl"]),
            "ключ *** неверный",
        )

    def test_key_like_string_is_masked_without_list(self) -> None:
        masked = settings.mask_secrets("Authorization: Bearer sk-1234567890abcdef")

        self.assertNotIn("sk-1234567890abcdef", masked)
        self.assertIn(settings.MASK, masked)

    def test_plain_text_is_untouched(self) -> None:
        self.assertEqual(settings.mask_secrets("обычная ошибка сети"), "обычная ошибка сети")

    def test_collect_secrets_ignores_short_values(self) -> None:
        env = {"DEEPSEEK_API_KEY": "short", "OPENAI_API_KEY": "sk-verylongvalue"}

        secrets = settings.collect_secrets(env)

        self.assertEqual(secrets, ("sk-verylongvalue",))

    def test_collect_secrets_from_real_environment(self) -> None:
        self.assertEqual(settings.collect_secrets({}), ())


if __name__ == "__main__":
    unittest.main()
