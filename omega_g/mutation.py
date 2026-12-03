"""Mutation Forge — EXP-O-PLAN §5-I2.

Run the repair idea backwards: start from clean code whose tests pass, inject one small AST bug, keep the mutant
only if at least one test now fails ("killed"). The original source is a guaranteed-correct fix, so every kept
mutant is a repair task with ground truth — the raw material for multi-turn agentic trajectories
(read → grep → diff → pytest → traceback → diff → pytest ✓).

Mutants that no test kills are dropped: either the mutation is semantically equivalent or the tests are too weak,
and in both cases the task would teach the model nothing true.

``inprocess_runner`` executes code inside this interpreter and is only for trusted, generated sources (tests of
this module, the forge's own synthesised libraries). Model-written code must go through the sandboxed subprocess
runner (EXP-O-PLAN §3.2-P5).
"""

from __future__ import annotations

import ast
import hashlib
import sys
import tempfile
import types
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Optional

_CMP_FLIP = {ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt, ast.Eq: ast.NotEq,
             ast.NotEq: ast.Eq}


def _is_candidate(op: str, node: ast.AST) -> bool:
    if op == "flip_comparison":
        return isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _CMP_FLIP
    if op == "swap_boolop":
        return isinstance(node, ast.BoolOp)
    if op == "swap_arith":
        return isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub))
    if op == "int_constant":
        return isinstance(node, ast.Constant) and type(node.value) is int
    if op == "off_by_one_range":
        return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "range" \
            and 1 <= len(node.args) <= 3
    if op == "drop_round":
        return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "round" \
            and len(node.args) >= 1
    if op == "negate_if":
        return isinstance(node, ast.If)
    return False


OPERATORS = ("flip_comparison", "swap_boolop", "swap_arith", "int_constant", "off_by_one_range", "drop_round",
             "negate_if")


def _apply(op: str, node: ast.AST) -> ast.AST:
    if op == "flip_comparison":
        node.ops = [_CMP_FLIP[type(node.ops[0])]()]
    elif op == "swap_boolop":
        node.op = ast.Or() if isinstance(node.op, ast.And) else ast.And()
    elif op == "swap_arith":
        node.op = ast.Sub() if isinstance(node.op, ast.Add) else ast.Add()
    elif op == "int_constant":
        node.value = node.value + 1
    elif op == "off_by_one_range":
        stop_i = 0 if len(node.args) == 1 else 1
        node.args[stop_i] = ast.BinOp(left=node.args[stop_i], op=ast.Sub(), right=ast.Constant(1))
    elif op == "drop_round":
        return node.args[0]
    elif op == "negate_if":
        node.test = ast.UnaryOp(op=ast.Not(), operand=node.test)
    return node


class _Mutator(ast.NodeTransformer):
    def __init__(self, op: str, target: int):
        self.op, self.target, self.count, self.lineno = op, target, 0, None

    def generic_visit(self, node: ast.AST) -> ast.AST:
        # Post-order: children first, so site numbering is identical in the probe pass and the mutating pass.
        node = super().generic_visit(node)
        if _is_candidate(self.op, node):
            if self.count == self.target:
                self.lineno = getattr(node, "lineno", None)
                node = _apply(self.op, node)
            self.count += 1
        return node


@dataclass(frozen=True)
class Mutant:
    operator: str
    site: int
    lineno: Optional[int]
    source: str


def enumerate_mutants(source: str, operators: tuple[str, ...] = OPERATORS) -> list[Mutant]:
    """Every single-site mutant of ``source`` that changes the program text."""
    baseline = ast.unparse(ast.parse(source))
    out = []
    for op in operators:
        probe = _Mutator(op, -1)
        probe.visit(ast.parse(source))
        for site in range(probe.count):
            m = _Mutator(op, site)
            tree = ast.fix_missing_locations(m.visit(ast.parse(source)))
            text = ast.unparse(tree)
            if text != baseline:
                out.append(Mutant(op, site, m.lineno, text))
    return out


RunResult = tuple[bool, list[str]]  # (all tests passed, names of failing tests)
Runner = Callable[[str, str], RunResult]


def inprocess_runner(module_name: str = "target") -> Runner:
    """Run ``test_*`` functions of the test source against the module source, in this interpreter (trusted only)."""

    def run(module_src: str, test_src: str) -> RunResult:
        mod = types.ModuleType(module_name)
        saved = sys.modules.get(module_name)
        sys.modules[module_name] = mod
        failures: list[str] = []
        try:
            try:
                exec(compile(module_src, f"<{module_name}>", "exec"), mod.__dict__)
            except Exception as exc:  # noqa: BLE001 - a mutant may not even import
                return False, [f"<import>: {type(exc).__name__}"]
            ns: dict = {"__name__": f"test_{module_name}"}
            exec(compile(test_src, f"<test_{module_name}>", "exec"), ns)
            for name, fn in sorted(ns.items()):
                if name.startswith("test_") and callable(fn):
                    try:
                        fn()
                    except Exception:  # noqa: BLE001 - any exception is a test failure
                        failures.append(name)
        finally:
            if saved is None:
                sys.modules.pop(module_name, None)
            else:
                sys.modules[module_name] = saved
        return not failures, failures

    return run


def pytest_runner(module_name: str = "target", timeout_s: float = 60.0) -> Runner:
    """Subprocess runner on a throwaway workspace, via OMEGA-NANO's hermetic ``run_pytest``."""
    from omega_nano.brain.repair import run_pytest

    def run(module_src: str, test_src: str) -> RunResult:
        with tempfile.TemporaryDirectory(prefix="omega-forge-") as tmp:
            ws = Path(tmp)
            (ws / f"{module_name}.py").write_text(module_src, encoding="utf-8")
            (ws / "tests").mkdir()
            (ws / "tests" / f"test_{module_name}.py").write_text(test_src, encoding="utf-8")
            res = run_pytest(ws, "tests", timeout_s)
            if res.failed == 999:
                raise RuntimeError(f"verifier infrastructure error, not a test result: {res.summary}")
            return res.passed, [f.function for f in res.failures]

    return run


@dataclass(frozen=True)
class RepairTask:
    id: str
    operator: str
    lineno: Optional[int]
    module_name: str
    buggy_source: str
    fixed_source: str
    test_source: str
    failing_tests: tuple[str, ...]

    def to_dict(self) -> dict:
        return asdict(self)


def forge(module_src: str, test_src: str, runner: Runner, module_name: str = "target",
          operators: tuple[str, ...] = OPERATORS) -> list[RepairTask]:
    """Repair tasks from every killed mutant; raises if the clean code does not pass its own tests."""
    ok, failing = runner(module_src, test_src)
    if not ok:
        raise ValueError(f"clean source fails its tests: {failing}")
    fixed = ast.unparse(ast.parse(module_src))
    tasks = []
    for m in enumerate_mutants(module_src, operators):
        passed, failing = runner(m.source, test_src)
        if passed:
            continue  # equivalent mutant or weak tests: no ground-truth task
        digest = hashlib.sha256(m.source.encode("utf-8")).hexdigest()[:12]
        tasks.append(RepairTask(f"mut-{m.operator}-{m.site}-{digest}", m.operator, m.lineno, module_name,
                                m.source, fixed, test_src, tuple(failing)))
    return tasks
