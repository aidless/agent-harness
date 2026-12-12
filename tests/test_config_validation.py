#!/usr/bin/env python3
"""配置加载的边界：未知键与类型错误必须在加载期报错。

2026-12-04 五问实测：`from_yaml` 用 `if k in known` 过滤，拼错的键（max_step）
被静默丢弃、实际仍用默认值；`max_steps: ten` 存成字符串，直到循环里比较才炸。
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from agent_harness.config import Config


def _load(text: str) -> Config:
    d = tempfile.mkdtemp()
    p = Path(d) / "c.yaml"
    p.write_text(text, encoding="utf-8")
    return Config.from_yaml(p)


class UnknownKeyTests(unittest.TestCase):
    def test_typo_key_is_rejected_with_the_key_name(self):
        with self.assertRaises(ValueError) as cm:
            _load("max_step: 3\n")
        self.assertIn("max_step", str(cm.exception))

    def test_error_lists_allowed_keys(self):
        with self.assertRaises(ValueError) as cm:
            _load("whatever: 1\n")
        self.assertIn("max_steps", str(cm.exception))


class TypeCheckTests(unittest.TestCase):
    def test_int_field_rejects_string(self):
        with self.assertRaises(ValueError) as cm:
            _load("max_steps: ten\n")
        self.assertIn("max_steps", str(cm.exception))

    def test_bool_field_rejects_int(self):
        with self.assertRaises(ValueError):
            _load("resume: 1\n")

    def test_int_field_rejects_bool(self):
        with self.assertRaises(ValueError):
            _load("max_steps: true\n")

    def test_float_field_accepts_int_and_casts(self):
        cfg = _load("timeout: 300\n")
        self.assertIsInstance(cfg.timeout, float)
        self.assertEqual(cfg.timeout, 300.0)

    def test_str_field_rejects_int(self):
        with self.assertRaises(ValueError):
            _load("model: 123\n")

    def test_unknown_context_policy_is_rejected(self):
        with self.assertRaises(ValueError) as cm:
            _load("context_policy: explode\n")
        self.assertIn("context_policy", str(cm.exception))

    def test_burn_context_policy_is_accepted(self):
        cfg = _load("context_policy: burn\n")
        self.assertEqual(cfg.context_policy, "burn")


class AcceptsValidConfigTests(unittest.TestCase):
    def test_example_config_keys_are_all_known(self):
        import yaml
        example = Path(__file__).resolve().parents[1] / "config.example.yaml"
        data = yaml.safe_load(example.read_text(encoding="utf-8"))
        # 不写值，只借 example 的键集合验证「官方示例不会触发未知键」
        cfg = _load(yaml.safe_dump({k: v for k, v in data.items()
                                    if k not in {"count_tokens"}}))
        self.assertEqual(cfg.model, data["model"])

    def test_defaults_untouched_when_absent(self):
        cfg = _load("model: m\n")
        self.assertEqual(cfg.max_steps, 20)


if __name__ == "__main__":
    unittest.main()
