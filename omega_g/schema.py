"""Verified training-example schema, JSONL shards and SHA-256 manifests (EXP-O-PLAN §8-O3).

An example enters a training shard only if ``validate`` returns no errors. The schema makes the forge's promises
mechanical: no example without an executed verifier pass, no example without a clean leak check, and no source code
without a licence on the allow-list.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

LICENSE_ALLOWLIST = frozenset({"generated", "MIT", "BSD-2-Clause", "BSD-3-Clause", "Apache-2.0", "CC0-1.0",
                               "PSF-2.0", "Unlicense"})
TASK_FAMILIES = frozenset({"agentic_diff", "debug", "math", "logic", "ledger", "physics", "abstention", "retrieval",
                           "long_context", "bilingual", "multimodal", "other"})
ROLES = frozenset({"system", "user", "assistant", "tool"})
_SHA = re.compile(r"^[0-9a-f]{64}$")


@dataclass
class TrainingExample:
    id: str
    task_family: str
    lang: str  # "en" | "ar" | "mixed"
    generator: str  # e.g. "mutation_forge@0.1.0"
    seed: int
    source_license: str
    teacher: str  # model id, or "synthetic" for traces built from a known fix
    messages: list[dict]
    verifier: str  # e.g. "pytest", "math", "ledger", "units", "npv", "abstention"
    verdict: str  # must be "pass" to be trainable
    exec_log_sha256: str
    leak_check: str  # must be "clean"
    synthetic_trace: bool = False
    tools: list[dict] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    def validate(self) -> list[str]:
        errs = []
        if not self.id:
            errs.append("id is empty")
        if self.task_family not in TASK_FAMILIES:
            errs.append(f"unknown task_family {self.task_family!r}")
        if self.lang not in ("en", "ar", "mixed"):
            errs.append(f"lang must be en|ar|mixed, got {self.lang!r}")
        if self.source_license not in LICENSE_ALLOWLIST:
            errs.append(f"licence {self.source_license!r} is not on the allow-list")
        if self.verdict != "pass":
            errs.append("verdict must be 'pass' (accepted_without_execution must stay 0)")
        if not _SHA.match(self.exec_log_sha256 or ""):
            errs.append("exec_log_sha256 must be a 64-hex SHA-256 of the verifier log")
        if self.leak_check != "clean":
            errs.append("leak_check must be 'clean'")
        if not self.messages:
            errs.append("messages is empty")
        for i, m in enumerate(self.messages):
            if m.get("role") not in ROLES:
                errs.append(f"messages[{i}].role invalid: {m.get('role')!r}")
            if not isinstance(m.get("content", ""), str):
                errs.append(f"messages[{i}].content must be a string")
        if self.messages and self.messages[-1].get("role") != "assistant":
            errs.append("the last message must be the assistant's final answer")
        return errs

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, sort_keys=True)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_shard(examples: Iterable[TrainingExample], path: str | Path) -> dict:
    """Write a JSONL shard (LF line endings, UTF-8). Raises if any example is invalid."""
    path = Path(path)
    lines, n = [], 0
    for ex in examples:
        errs = ex.validate()
        if errs:
            raise ValueError(f"example {ex.id}: {errs}")
        lines.append(ex.to_json())
        n += 1
    data = ("\n".join(lines) + "\n").encode("utf-8") if lines else b""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return {"file": path.name, "examples": n, "sha256": sha256_bytes(data), "bytes": len(data)}


def write_manifest(shard_dir: str | Path, extra: dict | None = None) -> dict:
    shard_dir = Path(shard_dir)
    shards = []
    for p in sorted(shard_dir.glob("*.jsonl")):
        data = p.read_bytes()
        shards.append({"file": p.name, "examples": data.count(b"\n"), "sha256": sha256_bytes(data),
                       "bytes": len(data)})
    manifest = {"schema": "omega_g.TrainingExample@1", "shards": shards,
                "total_examples": sum(s["examples"] for s in shards)} | (extra or {})
    (shard_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def verify_manifest(shard_dir: str | Path) -> list[str]:
    """Mismatches between the manifest and the shards on disk (empty list = intact)."""
    shard_dir = Path(shard_dir)
    manifest = json.loads((shard_dir / "manifest.json").read_text(encoding="utf-8"))
    problems = []
    listed = {s["file"] for s in manifest["shards"]}
    for s in manifest["shards"]:
        p = shard_dir / s["file"]
        if not p.is_file():
            problems.append(f"missing shard {s['file']}")
        elif sha256_bytes(p.read_bytes()) != s["sha256"]:
            problems.append(f"hash mismatch {s['file']}")
    for p in shard_dir.glob("*.jsonl"):
        if p.name not in listed:
            problems.append(f"unlisted shard {p.name}")
    return problems


def read_shard(path: str | Path) -> list[TrainingExample]:
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(TrainingExample(**json.loads(line)))
    return out
