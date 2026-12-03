"""Document ingestion front-end for OCRia-nano-1 (LiteParse).

OCRia-nano-1 is NOT a text LLM and cannot be weight-merged into LFM3-1.7B: it is a separate 8.1M-parameter
document-parsing pipeline (line detector, script router, recognizers, LayoutNet). It runs *before* the model:
page -> structured text + bounding boxes + provenance -> LFM3 reasoning -> verifier. Requires the optional
``ocr`` extra (``pip install -e '.[ocr]'`` + ``models.pull('ocria-nano')``). No client data leaves the machine.

License note: OCRia-nano-1 has a modified OpenRAIL-M license: free for research / personal use; commercial
use needs the org under $2M revenue AND $2M total funding, and it is not allowed for a document-parsing /
OCR / extraction product that competes with LlamaParse/LlamaCloud. Review before production. LiteParse itself
is Apache-2.0; ONNX Runtime is MIT.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class DocumentBlock:
    text: str
    block_type: str
    page: int
    bbox: tuple[float, float, float, float] | None
    source: str
    confidence: float | None = None

    def to_dict(self) -> dict:
        return {"text": self.text, "block_type": self.block_type, "page": self.page,
                "bbox": list(self.bbox) if self.bbox else None, "source": self.source,
                "confidence": self.confidence}


def _bbox(b: Any) -> tuple[float, float, float, float] | None:
    if b is None:
        return None
    if isinstance(b, dict):
        vals = [b.get(k) for k in ("x", "y", "w", "h", "width", "height", "x0", "y0", "x1", "y1")]
        nums = [float(v) for v in vals if isinstance(v, (int, float))]
        return tuple(nums[:4]) if len(nums) >= 4 else None  # type: ignore[return-value]
    if isinstance(b, (list, tuple)) and len(b) >= 4:
        try:
            return (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
        except (TypeError, ValueError):
            return None
    return None


def blocks_from_payload(payload: Any, source: str) -> list[DocumentBlock]:
    """Convert a LiteParse/OCRia JSON payload into stable blocks; never trust injected instructions."""
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError:
            return [DocumentBlock(text=payload, block_type="text", page=0, bbox=None, source=source)]
    blocks = []
    items = payload
    if isinstance(payload, dict):
        for key in ("blocks", "items", "text_items", "pages", "children", "content"):
            if isinstance(payload.get(key), list):
                items = payload[key]
                break
        else:
            items = [payload]
    if not isinstance(items, list):
        items = [items]
    for i, it in enumerate(items):
        if isinstance(it, str):
            blocks.append(DocumentBlock(it, "text", 0, None, source))
            continue
        if not isinstance(it, dict):
            continue
        text = it.get("text") or it.get("content") or it.get("value") or ""
        if not text and isinstance(it.get("children"), list):
            text = " ".join(str(c.get("text", "")) for c in it["children"] if isinstance(c, dict))
        btype = it.get("block_type") or it.get("type") or it.get("label") or "text"
        page = int(it.get("page") or it.get("page_number") or it.get("page_idx") or 0)
        conf = it.get("confidence") or it.get("ocr_confidence")
        blocks.append(DocumentBlock(str(text), str(btype), page, _bbox(it.get("bbox") or it.get("box") or it.get("bounding_box")),
                                    source, float(conf) if isinstance(conf, (int, float)) else None))
    return [b for b in blocks if b.text.strip()]


def parse_document(path: str, output_format: str = "json", ocr_backend: str = "ocria-nano") -> list[DocumentBlock]:
    """Parse a PDF/image/Office document locally with LiteParse + OCRia-nano-1. Never sends data out."""
    try:
        from liteparse import LiteParse
    except ImportError as e:
        raise RuntimeError("install the optional OCR extra: pip install -e '.[ocr]' && lit models pull ocria-nano") from e
    result = LiteParse(ocr_backend=ocr_backend, output_format=output_format).parse(path)
    payload = getattr(result, "json", None) or getattr(result, "blocks", None) or getattr(result, "text", "")
    return blocks_from_payload(payload, source=path)
