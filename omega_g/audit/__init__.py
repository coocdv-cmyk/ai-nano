"""Audit engine tools the model drives (OMEGA-AUDIT, ``RESEARCH/EXP-O-AUDIT-PLAN.md``).

- ``classify``    trial-balance account → financial-statement caption (EN/AR), with confidence, abstention and a
                  memory of auditor decisions that improves it immediately, without retraining
- ``statements``  trial balance + mapping → statement of financial position and profit or loss, with invariants
- ``analytics``   ratios, period-on-period variance analysis, materiality
- ``forensics``   Benford first-digit test, journal-entry tests (weekend, round, threshold, period-end, duplicates)

These are deterministic engines: the model calls them and explains their output; it never replaces them.
"""
