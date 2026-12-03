"""Bilingual (Arabic/English) normalisation used for matching claims against evidence."""

from __future__ import annotations

import re
import unicodedata

from ..numbers import normalize_digits

_INVISIBLE = re.compile("[­​-‏‪-‮⁠-⁤⁦-⁩﻿]")

_AR_LETTERS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ة": "ه", "ى": "ي", "ؤ": "و", "ئ": "ي"})
_TASHKEEL = re.compile("[ً-ْٰـ]")
_WORD = re.compile(r"[^\W_]+", re.UNICODE)
# Decimal points ("5.5") and thousands separators never split a sentence.
_SENT_SPLIT = re.compile(r"(?<!\d)[.!?؟](?!\d)|[\n\r]+|(?<=[.!?؟])\s+(?=\S)")

STOPWORDS = frozenset("""
a an the of to in on at for by with from and or is are was were be been being as that this these those it its
which who whom what when where how than then there their they them we you your our his her he she i me my
في من على الى إلى عن مع او أو و ثم هو هي هم هذا هذه ذلك تلك التي الذي الذين كان كانت يكون تكون ما ماذا متى اين
كيف قد لقد كل بعض اي أي ان أن إن لكن بل
""".split())
NEGATIONS = frozenset("""not no never none nor neither except excluding without cannot isn't aren't wasn't doesn't
don't didn't won't لا ليس ليست غير لم لن بدون باستثناء عدا ماعدا""".split())


def normalize(text: str) -> str:
    # NFKC folds full-width and presentation forms; invisible/bidi controls are removed so they cannot split a word
    # for one component while another reads it whole.
    text = unicodedata.normalize("NFKC", text)
    text = _INVISIBLE.sub("", text)
    text = normalize_digits(text).lower()
    text = _TASHKEEL.sub("", text)
    return text.translate(_AR_LETTERS)


def _stem_ar(word: str) -> str:
    for prefix in ("وال", "بال", "كال", "فال", "لل", "ال"):
        if word.startswith(prefix) and len(word) - len(prefix) >= 2:
            return word[len(prefix):]
    return word


def tokens(text: str, keep_stopwords: bool = False) -> list[str]:
    out = []
    for w in _WORD.findall(normalize(text)):
        w = _stem_ar(w)
        if keep_stopwords or w not in STOPWORDS:
            out.append(w)
    return out


def content_tokens(text: str) -> set[str]:
    """Content words, without pure numbers (numbers are checked exactly, not lexically)."""
    return {t for t in tokens(text) if not t.isdigit() and t not in NEGATIONS}


def has_negation(text: str) -> bool:
    return any(t in NEGATIONS for t in tokens(text, keep_stopwords=True))


def sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENT_SPLIT.split(text)]
    return [p for p in parts if p]
