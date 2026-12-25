"""High-precision English self-declarations in ordinary AfD comments only."""

from __future__ import annotations

from html import unescape
import re


# Reject the whole comment on ambiguity. In particular, never salvage a new
# stance by dropping the crossed-out or quoted part of an apparent revision.
_UNSAFE = re.compile(
    r"""[<>"“”‘?`]|(?<!\w)['’]|['’](?!\w)|~~|\{\{|:\s*\n"""
    r"|\b(?:not|never|neither|nor|no\s*(?=[.!,:]|$)|against|oppose\w*|disagree\w*)\b"
    r"|n['’]t\b"
    r"|\b(?:if|unless|until|provided|assuming|pending|subject to|conditional\w*|would|could|might|maybe|perhaps|"
    r"probably|possibly|unsure|uncertain|lean\w*|but|or|otherwise|instead|rather|except)\b"
    r"|\b(?:said|says?|wrote|writes?|quoted?|reports?|reported|asked|argued|suggested|according|"
    r"voted|votes|previously|formerly|originally|earlier|changed?|changing|switch\w*|"
    r"withdraw\w*|withdrew|retract\w*|revis\w*|struck|strik\w*|sarcas\w*|kidding|joking)\b"
    r"|\bas (?:an? )?(?:part|section|subsection|paragraph|mention|entry)\b"
    r"|\b(?:merg\w*|redirect\w*|transwiki|userfy|draftify|rename\w*|move[ds]?|split|"
    r"undelete|neutral|abstain|relist\w*|close|deletion|deleting|deleted|keeping|retain)\b",
    re.IGNORECASE,
)
_STANCE = re.compile(r"\b(?:keep|delete)\b", re.IGNORECASE)
_START = re.compile(
    r"(?:^|(?<=[.!]) ) *(?:[:#*]+ *)?(?:comment\b[ :–—-]*)?"
    r"(?:(?P<self>i vote(?: to| for)?|my vote(?: is|:)(?: to)?)\s+)?"
    r"(?P<side>keep|delete)\b",
    re.IGNORECASE | re.MULTILINE,
)
_REASON = re.compile(
    r"^[.!,:;–—-]|^(?:per|because|since|as|due to|fails|meets)\b"
    r"|^(?:no|insufficient|enough) (?:reliable )?(?:sources?|coverage|evidence|notability)\b"
    r"|^(?:this|it|there|the (?:article|subject|sources?)) (?:is|are|has|have|meets|fails)\b",
    re.IGNORECASE,
)

# Strong formatting separates the stated position from the accompanying
# argument. A negative description of sources need not negate that position.
_HEADER = re.compile(r"^[*:# ]*(?:comment[: ]+)?(keep|delete) *: +\w", re.I)
_FINAL = re.compile(r"(?:^|[.,;!] +)i say (keep|delete)(?: it)?[.!] *(?:--)?$", re.I)
_CONFLICT = re.compile(
    r"[<>]|~~|\{\{|\b(?:if|unless|provided|pending|until|subject to|assuming|conditional\w*|"
    r"would|could|might|maybe|perhaps|possibly|instead|rather|otherwise|except|"
    r"vot\w*|oppose\w*|against|disagree\w*|neutral|abstain|merg\w*|redirect\w*|"
    r"delet(?:ion|ing|ed)|keep(?:ing|ers?)|retain|retention|actually[, ]+no|"
    r"userfy|draftify|transwiki|relist\w*|split|undelete|withdraw\w*|retract\w*|"
    r"chang\w*|struck|revis\w*|previous\w*|formerly|said|says|quoted?|wrote|"
    r"joking|kidding|sarcas\w*|as (?:a )?(?:section|part)|not (?:my|a|the) (?:position|view|choice)|"
    r"i (?:do not|don['’]t|never)|not (?:to )?(?:keep|delete))\b", re.I)


def explicit_stance(text: str) -> int | None:
    """Return +1 for delete, -1 for keep, or None to abstain.

    Require an explicit header, self-declaration or a single stance word
    opening a sentence. Avoid imperatives such as "keep in mind".
    """
    text = re.sub(r"'''|\*\*|</?(?:b|strong)>", "", unescape(text), flags=re.IGNORECASE)
    text = re.sub(r"[^\S\n]+", " ", text).strip()
    framed = re.split(r'<small>\s*<span class="autosigned">', text, maxsplit=1, flags=re.I)[0].strip()
    if match := _HEADER.match(framed) or _FINAL.search(framed):
        sides = _STANCE.findall(framed.lower())
        # Allow a restated conclusion, never another side or a change of mind.
        restated = re.search(r"[.!] +(?:a +)?(?:clear |definite |strong )?(?:keep|delete)[.!]$", framed, re.I)
        if len(set(sides)) != 1 or _CONFLICT.search(framed) or (len(sides) > 1 and not (
                len(sides) == 2 and restated)):
            return None
        return 1 if match[1].lower() == "delete" else -1
    if _UNSAFE.search(text) or len(_STANCE.findall(text)) != 1:
        return None
    match = _START.search(text)
    if not match or re.search(r"\bvote\b", text[:match.start()] + text[match.end():], re.I):
        return None
    rest = text[match.end():].strip()
    if match["self"]:
        rest = re.sub(r"^(?:it|(?:this|the) (?:article|page))\b", "", rest, flags=re.I).strip()
    if rest and not _REASON.match(rest):
        return None
    return 1 if match["side"].lower() == "delete" else -1
