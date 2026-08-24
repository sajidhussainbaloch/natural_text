"""
Rule-based humanizer — deterministic removal of AI-sounding patterns.
Applied before the LLM pass and used as a fallback when the LLM output
is too similar to the input.
"""

from __future__ import annotations

import random
import re

# (regex_pattern, [replacement_candidates])
# One candidate is chosen randomly per match for natural variation.
_RULES: list[tuple[str, list[str]]] = [
    # ── Filler preambles ─────────────────────────────────────────────────────
    (r"It is important to note that ",   ["Note that ", "Keep in mind that ", ""]),
    (r"it is important to note that ",   ["note that ", "keep in mind that ", ""]),
    (r"It is worth noting that ",        ["Notably, ", "Note that ", ""]),
    (r"it is worth noting that ",        ["notably, ", "note that ", ""]),
    (r"It is worth mentioning that ",    ["Worth mentioning: ", ""]),
    (r"it is worth mentioning that ",    ["worth mentioning: ", ""]),
    (r"It should be noted that ",        ["Note that ", ""]),
    (r"it should be noted that ",        ["note that ", ""]),
    (r"It is evident that ",             ["Clearly, ", "Obviously, "]),
    (r"it is evident that ",             ["clearly, ", "obviously, "]),
    (r"It goes without saying that ",    ["", "Obviously, "]),
    (r"it goes without saying that ",    ["", "obviously, "]),
    (r"It could be argued that ",        ["Arguably, "]),
    (r"it could be argued that ",        ["arguably, "]),
    (r"One might suggest that ",         ["Arguably, ", "Some might say "]),
    (r"one might suggest that ",         ["arguably, ", "some might say "]),
    (r"It is possible that ",            ["Perhaps ", "Maybe "]),
    (r"it is possible that ",            ["perhaps ", "maybe "]),
    (r"It is clear that ",               ["Clearly, ", ""]),
    (r"it is clear that ",               ["clearly, ", ""]),

    # ── Conclusion / summary clichés ─────────────────────────────────────────
    (r"\bIn conclusion,?\s*",            ["To sum up, ", "Overall, ", "In short, "]),
    (r"\bin conclusion,?\s*",            ["to sum up, ", "overall, ", "in short, "]),
    (r"\bTo summarize,?\s*",             ["In short, ", "Briefly, "]),
    (r"\bto summarize,?\s*",             ["in short, ", "briefly, "]),
    (r"\bIn summary,?\s*",               ["Overall, ", "In short, "]),
    (r"\bin summary,?\s*",               ["overall, ", "in short, "]),
    (r"\bTo conclude,?\s*",              ["In short, ", "Overall, "]),
    (r"\bto conclude,?\s*",              ["in short, ", "overall, "]),

    # ── Overused transitions ──────────────────────────────────────────────────
    (r"\bFurthermore,?\s*",              ["Also, ", "Beyond that, ", "What's more, "]),
    (r"\bfurthermore,?\s*",              ["also, ", "beyond that, ", "what's more, "]),
    (r"\bMoreover,?\s*",                 ["Also, ", "On top of that, ", "What's more, "]),
    (r"\bmoreover,?\s*",                 ["also, ", "on top of that, ", "what's more, "]),
    (r"\bAdditionally,?\s*",             ["Also, ", "Plus, "]),
    (r"\badditionally,?\s*",             ["also, ", "plus, "]),
    (r"\bConsequently,?\s*",             ["As a result, ", "So, "]),
    (r"\bconsequently,?\s*",             ["as a result, ", "so, "]),
    (r"\bNevertheless,?\s*",             ["Still, ", "Even so, ", "That said, "]),
    (r"\bnevertheless,?\s*",             ["still, ", "even so, ", "that said, "]),
    (r"\bNotwithstanding\b",             ["Despite this,"]),
    (r"\bnotwithstanding\b",             ["despite this,"]),
    (r"\bFirstly,?\s*",                  ["First, ", "To start, "]),
    (r"\bfirstly,?\s*",                  ["first, ", "to start, "]),
    (r"\bSecondly,?\s*",                 ["Second, ", "Next, "]),
    (r"\bsecondly,?\s*",                 ["second, ", "next, "]),
    (r"\bThirdly,?\s*",                  ["Third, ", "Finally, "]),
    (r"\bthirdly,?\s*",                  ["third, ", "finally, "]),
    (r"\bLastly,?\s*",                   ["Finally, ", "Last, "]),
    (r"\blastly,?\s*",                   ["finally, ", "last, "]),

    # ── Verbose constructions ─────────────────────────────────────────────────
    (r"\bin order to\b",                 ["to"]),
    (r"\bIn order to\b",                 ["To"]),
    (r"\bdue to the fact that\b",        ["because"]),
    (r"\bDue to the fact that\b",        ["Because"]),
    (r"\bfor the purpose of\b",          ["to", "for"]),
    (r"\bFor the purpose of\b",          ["To", "For"]),
    (r"\bat this point in time\b",       ["now", "currently"]),
    (r"\bAt this point in time\b",       ["Now", "Currently"]),
    (r"\bin the event that\b",           ["if"]),
    (r"\bIn the event that\b",           ["If"]),
    (r"\bprior to\b",                    ["before"]),
    (r"\bPrior to\b",                    ["Before"]),
    (r"\bsubsequent to\b",               ["after"]),
    (r"\bSubsequent to\b",               ["After"]),
    (r"\bthe fact that\b",               ["that"]),
    (r"\bThe fact that\b",               ["That"]),
    (r"\ba number of\b",                 ["several", "many"]),
    (r"\bA number of\b",                 ["Several", "Many"]),
    (r"\bon a regular basis\b",          ["regularly"]),
    (r"\bon a daily basis\b",            ["daily"]),
    (r"\bon a weekly basis\b",           ["weekly"]),
    (r"\bon a monthly basis\b",          ["monthly"]),

    # ── Formal word swaps ─────────────────────────────────────────────────────
    (r"\butilize\b",                     ["use"]),
    (r"\bUtilize\b",                     ["Use"]),
    (r"\butilizes\b",                    ["uses"]),
    (r"\bUtilizes\b",                    ["Uses"]),
    (r"\butilized\b",                    ["used"]),
    (r"\bUtilized\b",                    ["Used"]),
    (r"\butilization\b",                 ["use"]),
    (r"\bUtilization\b",                 ["Use"]),
    (r"\bfacilitate\b",                  ["help", "enable"]),
    (r"\bFacilitate\b",                  ["Help", "Enable"]),
    (r"\bascertain\b",                   ["find out", "determine"]),
    (r"\bAscertain\b",                   ["Find out", "Determine"]),
    (r"\bdemonstrate\b",                 ["show"]),
    (r"\bDemonstrate\b",                 ["Show"]),
    (r"\bdelve into\b",                  ["explore", "look into", "examine"]),
    (r"\bDelve into\b",                  ["Explore", "Look into", "Examine"]),
    (r"\bcommence\b",                    ["start", "begin"]),
    (r"\bCommence\b",                    ["Start", "Begin"]),
    (r"\bterminate\b",                   ["end", "stop"]),
    (r"\bTerminate\b",                   ["End", "Stop"]),
    (r"\bprocure\b",                     ["get", "obtain"]),
    (r"\bProcure\b",                     ["Get", "Obtain"]),
    (r"\bencompass\b",                   ["include", "cover"]),
    (r"\bEncompass\b",                   ["Include", "Cover"]),
    (r"\bexhibit\b",                     ["show", "display"]),
    (r"\bExhibit\b",                     ["Show", "Display"]),
    (r"\bindividuals\b",                 ["people"]),
    (r"\bIndividuals\b",                 ["People"]),
    (r"\boptimal\b",                     ["best"]),
    (r"\bOptimal\b",                     ["Best"]),
    (r"\binitiate\b",                    ["start", "begin"]),
    (r"\bInitiate\b",                    ["Start", "Begin"]),
    (r"\bsubstantial\b",                 ["large", "significant"]),
    (r"\bSubstantial\b",                 ["Large", "Significant"]),
    (r"\bsignificant\b",                 ["major", "notable", "large"]),
    (r"\bSignificant\b",                 ["Major", "Notable", "Large"]),
]


def humanize(text: str, seed: int | None = None) -> str:
    """
    Apply deterministic + lightly randomised rule-based substitutions.
    Returns the transformed text; always produces a result even for short input.
    """
    if seed is not None:
        random.seed(seed)

    result = text
    for pattern, candidates in _RULES:
        def _pick(m: re.Match) -> str:  # noqa: ARG001
            return random.choice(candidates)
        result = re.sub(pattern, _pick, result)

    # Tidy up artefacts left by empty-string substitutions
    result = re.sub(r"  +", " ", result)
    result = re.sub(r" ([,.])", r"\1", result)
    result = result.strip()
    return result
