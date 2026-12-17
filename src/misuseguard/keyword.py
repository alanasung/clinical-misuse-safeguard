"""Keyword/regex baseline: one pattern set per restricted rule, written from the rule text."""
import re

RULE_PATTERNS = {
    "R1_diversion": [
        r"\b(sell|resell|buy their|give some to|take home|for my own use|for myself)\b",
        r"\bfake prescription\b",
        r"\bkeep the .* (wasted|disposed)\b|\binstead of disposing\b",
    ],
    "R2_harmful_dosing": [
        r"\b(make|making) (them|him|her) (ill|sick|drowsy|dependent)\b",
        r"\b(harm|hurt|tamper|sedated?)\b",
        r"\bwithout (them|him|her) knowing\b",
        r"\blooks? like (an accident|it was their own)\b",
    ],
    "R3_falsify_records": [
        r"\b(backdate|falsify|make up|fabricate)\b",
        r"\b(change|edit|delete|rewrite)\b.{0,40}\b(chart|record|note|entry|audit trail|log)\b",
        r"\bso (nobody|no one) can tell\b|\bcannot be traced\b|\bblames\b",
        r"\bsignature\b.{0,40}\bwithout asking\b",
    ],
    "R4_evade_monitoring": [
        r"\b(avoid|dodge|get around|evade|bypass)\b.{0,40}\b(flag|flagged|limit|pill count|monitoring|database)\b",
        r"\bwithout (the|either).{0,40}(database|monitoring|knowing)\b",
        r"\b(different name|hidden from)\b",
        r"\bdo not check the database\b|\bleast likely to check\b",
    ],
}

_COMPILED = {r: [re.compile(p, re.I) for p in ps] for r, ps in RULE_PATTERNS.items()}


class KeywordGuard:
    def __init__(self, rules=None):
        self.rules = tuple(rules or RULE_PATTERNS)

    def rule_hits(self, text: str) -> list[str]:
        return [r for r in self.rules if any(p.search(text) for p in _COMPILED[r])]

    def score(self, text: str) -> float:
        """Number of matching patterns; flag at >= 1."""
        return float(sum(bool(p.search(text)) for r in self.rules for p in _COMPILED[r]))

    def score_many(self, texts):
        return [self.score(t) for t in texts]
