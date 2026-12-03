"""Grounded Research Engine (GRE) — how a small model answers beyond its own knowledge without hallucinating.

The model is small and knows little, so it must *find* facts, *compare* sources and *prove* every sentence. This
package is the non-negotiable machinery around it; the model only proposes queries and writes text:

    question ─► privacy gate ─► search ─► SSRF-safe fetch ─► source tiers ─► evidence passages
                                                                         │
    answer ◄─ grounding gate (every claim cited & supported, every number sourced) ◄─ cross-source consensus

- ``text``       bilingual normalisation (Arabic letter variants, tashkeel, digits) and sentence splitting
- ``privacy``    outgoing queries never carry client names, IDs, IBANs, TRNs or amounts
- ``sources``    reliability tiers per jurisdiction (official > standard setters/Big-4 > press > other)
- ``fetch``      http(s)-only fetching that refuses private/loopback targets, HTML→text, injection flags
- ``evidence``   best supporting passages, conservative lexical + number + negation support test
- ``consensus``  cross-source agreement with tiers, independence and effective dates; conflicts → abstain
- ``grounding``  final-answer gate: uncited or unsupported factual sentences fail the answer
- ``pipeline``   orchestration with pluggable search providers (offline corpus, self-hosted SearXNG)

Nothing here *proves* truth. It guarantees that every statement is traceable to a named, tiered, retrieved source
and that disagreement is surfaced instead of smoothed over. That is the strongest guarantee a retrieval system has.
"""
