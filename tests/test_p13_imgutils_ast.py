"""The imgutils names-parser breakage that Python 3.14 turns into a hard failure.

`imgutils/generic/yolo.py` checks `isinstance(node, (ast.Str, ast.Num))` while reading a
model's embedded class-names dict. Those aliases are gone in 3.14, so opening any model
that carries names metadata dies at session open with
`AttributeError: module 'ast' has no attribute 'Str'` -- which is what an operator on
3.14 saw, while every 3.13 environment sailed past it with a DeprecationWarning.

The tests here do not assert a Python version. They hand the repair a parser that cannot
run, and a parser that can, and check which of each it touches: the same question
`_repair_names_parser()` asks at runtime.
"""

from __future__ import annotations

import sys
import types

import pytest

from animetext_studio.engines import detection as D


def _stub_module(parser):
    """A stand-in for `imgutils.generic.yolo` whose helper is `parser`."""

    mod = types.ModuleType("imgutils.generic.yolo")
    mod._safe_eval_names_str = parser          # type: ignore[attr-defined]
    return mod


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch):
    """Each test answers the question afresh, whatever ran before it."""

    monkeypatch.setattr(D, "_NAMES_PARSER_REPAIRED", None)


def _ast_without_the_aliases():
    """`ast` as Python 3.14 sees it: the deprecated names, and the hook serving them, gone."""

    import ast
    import types

    drop = {"Str", "Num", "Bytes", "Ellipsis", "__getattr__"}
    mod = types.ModuleType("ast")
    mod.__dict__.update({k: v for k, v in vars(ast).items() if k not in drop})
    return mod


def _broken(names_str):
    """Raise the way 3.14 does, on any Python: the name reached for is not there."""

    ast314 = _ast_without_the_aliases()
    return isinstance(ast314.parse(names_str, mode="eval").body, ast314.Str)


def _healthy(names_str):
    import ast

    return ast.literal_eval(str(names_str))


class TestTheReplacementParser:
    def test_int_keys_and_string_values(self):
        assert D._names_from_metadata("{0: 'text', 1: 'speech'}") == {
            0: "text", 1: "speech"}

    def test_string_keys_are_allowed_too(self):
        assert D._names_from_metadata("{'a': 1}") == {"a": 1}

    def test_only_literals_are_evaluated(self):
        # The upstream promise: nothing here may execute.
        with pytest.raises(RuntimeError):
            D._names_from_metadata("{0: __import__('os').system('echo hi')}")

    def test_a_non_mapping_is_refused(self):
        with pytest.raises(RuntimeError):
            D._names_from_metadata("[1, 2]")

    def test_a_nested_value_is_refused(self):
        with pytest.raises(RuntimeError):
            D._names_from_metadata("{0: {'deep': 1}}")

    def test_garbage_is_refused_not_thrown_through(self):
        with pytest.raises(RuntimeError):
            D._names_from_metadata("not a dict at all (")


class TestTheRepair:
    def test_a_parser_that_cannot_run_is_replaced(self):
        mod = _stub_module(_broken)
        assert D._repair_names_parser(mod) is True
        assert mod._safe_eval_names_str("{0: 'x'}") == {0: "x"}
        assert D.names_parser_repaired() is True

    def test_a_parser_that_runs_is_left_alone(self):
        mod = _stub_module(_healthy)
        assert D._repair_names_parser(mod) is False
        assert mod._safe_eval_names_str is _healthy
        assert D.names_parser_repaired() is False

    def test_repairing_twice_changes_nothing_the_second_time(self):
        mod = _stub_module(_broken)
        assert D._repair_names_parser(mod) is True
        assert D._repair_names_parser(mod) is False   # it runs now; leave it be

    def test_no_imgutils_is_not_reported_as_a_failure(self, monkeypatch):
        monkeypatch.setattr(D, "_yolo_module", lambda: None)
        assert D._repair_names_parser() is False
        assert D.names_parser_repaired() is None      # unknown, not "fine"

    def test_the_module_is_found_without_running_the_eager_package_init(self, monkeypatch):
        """D16: a minimal install cannot import `imgutils.generic`; the module is still there."""

        mod = _stub_module(_healthy)
        monkeypatch.setitem(sys.modules, "imgutils.generic.yolo", mod)
        assert D._yolo_module() is mod

    def test_a_module_without_the_helper_is_left_alone(self):
        assert D._repair_names_parser(types.ModuleType("imgutils.generic.yolo")) is False


class TestTheFaultItself:
    def test_the_stub_fails_with_the_operators_exact_message(self):
        """A simulation is only worth its message: this is the line that was reported."""

        with pytest.raises(AttributeError, match="no attribute 'Str'"):
            _broken("{0: 'a', 1: 'b'}")

    def test_the_replacement_handles_what_the_real_models_carry(self):
        """AnimeText's yolos ship int keys with short string labels, and nothing else."""

        assert D._names_from_metadata(
            "{0: 'text', 1: 'info', 2: 'decoration', 3: 'background'}"
        ) == {0: "text", 1: "info", 2: "decoration", 3: "background"}
