"""Phase 13: words in an explanation that name, or nearly name, a class label.

The explanation prompts tell the LLM not to say whether a reply is hateful, but an explanation can still describe it
("insults the parent's author", "pushes back against racism"). These word lists are used to count such words
(explain_check.py) and to remove them for the masked-explanation control (baseline.py --explanation_variant masked).
"""

import re

HATE_WORDS = [
    r"hat(e|es|ed|eful|efully|red|ing)", r"offen(d|ds|ded|sive|sively)", r"abus(e|es|ive|ively)", r"slurs?",
    r"insult(s|ed|ing)?", r"derogator(y|ily)", r"demean(s|ing)?", r"dehumani[sz](e|es|ing|ation)", r"degrad(e|es|ing)",
    r"belittl(e|es|ing)", r"mock(s|ed|ing)?", r"ridicul(e|es|ing)", r"rac(ist|ists|ism)", r"sex(ist|ists|ism)",
    r"bigot(s|ed|ry)?", r"homophob(ic|ia)", r"transphob(ic|ia)", r"xenophob(ic|ia)", r"misogyn(y|ist|istic)",
    r"islamophob(ic|ia)", r"toxic(ity)?", r"harass(es|ed|ing|ment)?", r"vulgar", r"profan(e|ity)", r"obscen(e|ity)",
]
COUNTER_WORDS = [
    r"counter(s|ed|ing)?", r"counter[- ]?speech", r"condemn(s|ed|ing)?", r"push(es)? back", r"call(s)? out",
    r"rebuk(e|es|ing)", r"refut(e|es|ing)", r"denounc(e|es|ing)", r"stand(s)? up (to|against|for)",
]
NEUTRAL_WORDS = [r"neutral(ly)?"]

GROUPS = {"hate": HATE_WORDS, "counter": COUNTER_WORDS, "neutral": NEUTRAL_WORDS}
_RE = {g: re.compile(r"\b(" + "|".join(ws) + r")\b", re.I) for g, ws in GROUPS.items()}
_ALL = re.compile(r"\b(" + "|".join(w for ws in GROUPS.values() for w in ws) + r")\b", re.I)


def found(text):
    """{group: [words found]} for the label-naming words in a text."""
    return {g: [m.group(0).lower() for m in r.finditer(text or "")] for g, r in _RE.items()}


def mask(text, placeholder="___"):
    """The text with every label-naming word replaced by a placeholder."""
    return _ALL.sub(placeholder, text or "")
