"""Leak detection between training data and sealed benchmarks (EXP-O-PLAN §6.1 rule 2).

Two independent signals:

- word n-gram overlap (default n=13) on normalised text — catches copied prose and problem statements;
- a normalised-AST fingerprint of every function and module — catches copied code even after identifiers are renamed.

A training example with any hit is rejected. The gate for O3 is zero hits.
"""

from __future__ import annotations

import ast
import builtins
import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

from .numbers import normalize_digits

_WORD = re.compile(r"[^\W_]+", re.UNICODE)
_BUILTINS = frozenset(dir(builtins))
TEXT_SUFFIXES = {".json", ".md", ".txt", ".jsonl", ".yaml", ".yml", ".toml", ".cfg", ".ini"}


def normalize_text(text: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(normalize_digits(text))]


def ngrams(words: list[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


class _Canon(ast.NodeTransformer):
    """Rename every identifier to a positional placeholder so renaming cannot hide a copy."""

    def __init__(self) -> None:
        self.names: dict[str, str] = {}

    def _n(self, name: str) -> str:
        if name in _BUILTINS:  # keep max/min/range distinct, or every small function would collide
            return name
        return self.names.setdefault(name, f"v{len(self.names)}")

    def visit_Name(self, node: ast.Name) -> ast.AST:
        return ast.copy_location(ast.Name(id=self._n(node.id), ctx=node.ctx), node)

    def visit_arg(self, node: ast.arg) -> ast.AST:
        node.arg = self._n(node.arg)
        node.annotation = None
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        node.name = self._n(node.name)
        node.returns = None
        if node.body and isinstance(node.body[0], ast.Expr) and isinstance(getattr(node.body[0], "value", None),
                                                                            ast.Constant) \
                and isinstance(node.body[0].value.value, str) and len(node.body) > 1:
            node.body = node.body[1:]  # docstrings are prose, handled by the n-gram signal
        self.generic_visit(node)
        return node

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
        node.name = self._n(node.name)
        self.generic_visit(node)
        return node

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        self.generic_visit(node)
        node.attr = self._n(node.attr)
        return node


def _fingerprint(node: ast.AST) -> str:
    canon = _Canon().visit(ast.parse(ast.unparse(node)))
    return hashlib.sha256(ast.dump(canon, annotate_fields=False).encode("utf-8")).hexdigest()


def code_fingerprints(source: str, min_statements: int = 2) -> set[str]:
    """Fingerprints of the module and of every function/class with at least ``min_statements`` statements."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()
    out = {_fingerprint(tree)} if len(tree.body) >= min_statements else set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) \
                and sum(1 for _ in ast.walk(node) if isinstance(_, ast.stmt)) > min_statements:
            out.add(_fingerprint(node))
    return out


@dataclass
class LeakReport:
    ngram_hits: int = 0
    ast_hits: int = 0
    examples: list[str] = field(default_factory=list)

    @property
    def clean(self) -> bool:
        return self.ngram_hits == 0 and self.ast_hits == 0


class LeakIndex:
    def __init__(self, n: int = 13):
        self.n = n
        self.grams: set[tuple[str, ...]] = set()
        self.fps: set[str] = set()
        self.files = 0

    def add_text(self, text: str) -> None:
        self.grams |= ngrams(normalize_text(text), self.n)

    def add_code(self, source: str) -> None:
        self.fps |= code_fingerprints(source)
        self.add_text(source)

    @classmethod
    def from_dir(cls, root: str | Path, n: int = 13) -> "LeakIndex":
        """Index every text and Python file under a sealed suite directory (read-only)."""
        idx = cls(n)
        for path in sorted(Path(root).rglob("*")):
            if not path.is_file():
                continue
            if path.suffix == ".py":
                idx.add_code(path.read_text(encoding="utf-8", errors="replace"))
            elif path.suffix in TEXT_SUFFIXES:
                idx.add_text(path.read_text(encoding="utf-8", errors="replace"))
            else:
                continue
            idx.files += 1
        return idx

    def check(self, text: str = "", code: str = "") -> LeakReport:
        rep = LeakReport()
        for blob in (text, code):
            hits = ngrams(normalize_text(blob), self.n) & self.grams
            rep.ngram_hits += len(hits)
            rep.examples += [" ".join(h) for h in list(hits)[:3]]
        if code:
            rep.ast_hits = len(code_fingerprints(code) & self.fps)
        return rep
