"""CLI 读任务入口：--file "-" 必须走 stdin（变异扫描曾漏掉 == → !=）。"""
import io
import sys
from types import SimpleNamespace

from agent_harness.__main__ import read_task


def test_read_task_from_stdin(monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO("  hello world  \n"))
    assert read_task(SimpleNamespace(file="-", task=[])) == "hello world"


def test_read_task_from_file(tmp_path):
    p = tmp_path / "task.txt"
    p.write_text("write a file\n", encoding="utf-8")
    assert read_task(SimpleNamespace(file=str(p), task=[])) == "write a file"


def test_read_task_from_words():
    assert read_task(SimpleNamespace(file=None, task=["do", "it"])) == "do it"


class _FakeLLM:
    def __init__(self, cfg): self.cfg = cfg
    def __enter__(self): return self
    def __exit__(self, *a): return False


class _EmptyAnswerAgent:
    def __init__(self, cfg, llm, schemas, impls, tracer): pass
    def run(self, task):
        return {"answer": "", "steps": 1, "tool_calls": 0,
                "finished": True, "error": "", "messages": []}


def test_empty_answer_prints_placeholder(monkeypatch, capsys):
    import agent_harness.__main__ as cli
    monkeypatch.setattr(cli, "LLM", _FakeLLM)
    monkeypatch.setattr(cli, "Agent", _EmptyAnswerAgent)
    assert cli.main(["task", "do it"]) == 0
    assert "(no answer)" in capsys.readouterr().out


def test_context_policy_flag_overrides_config(monkeypatch):
    import agent_harness.__main__ as cli
    seen = {}

    class _CaptureAgent(_EmptyAnswerAgent):
        def __init__(self, cfg, *args):
            seen["policy"] = cfg.context_policy

    monkeypatch.setattr(cli, "LLM", _FakeLLM)
    monkeypatch.setattr(cli, "Agent", _CaptureAgent)
    assert cli.main(["task", "do it", "--context-policy", "burn"]) == 0
    assert seen["policy"] == "burn"
