"""
Grammar checking via LanguageTool (language-tool-python).

language-tool-python automatically downloads and manages a local
LanguageTool Java server on first use.  Java 8+ must be installed.

Usage:
    checker = GrammarChecker()
    result  = checker.check("This are wrong.")
    print(result.error_count)       # 1
    print(result.errors[0].message) # e.g. "Subject-verb agreement"
"""

from __future__ import annotations

from dataclasses import dataclass, field

import config as cfg


@dataclass
class GrammarError:
    message: str
    context: str
    offset: int
    length: int
    replacements: list[str] = field(default_factory=list)


@dataclass
class GrammarResult:
    error_count: int
    errors: list[GrammarError] = field(default_factory=list)


class GrammarChecker:
    """
    Wrapper around language_tool_python.LanguageTool.
    The Java server is started lazily on first call to check().
    """

    def __init__(self, language: str | None = None) -> None:
        self._language = language or cfg.GRAMMAR_LANGUAGE
        self._tool = None  # lazy init

    def _ensure_tool(self) -> None:
        if self._tool is not None:
            return
        try:
            import language_tool_python
        except ImportError as e:
            raise ImportError(
                "language-tool-python is required: pip install language-tool-python"
            ) from e
        # LanguageTool() auto-downloads the server jar if needed.
        self._tool = language_tool_python.LanguageTool(self._language)

    def check(self, text: str) -> GrammarResult:
        """Run grammar check on *text* and return a GrammarResult."""
        if not cfg.GRAMMAR_ENABLED:
            return GrammarResult(error_count=0)

        self._ensure_tool()
        raw_matches = self._tool.check(text)  # type: ignore[union-attr]

        errors = [
            GrammarError(
                message=m.message,
                context=m.context,
                offset=m.offset,
                length=m.error_length,
                replacements=list(m.replacements[:3]),  # top 3 suggestions
            )
            for m in raw_matches
        ]
        return GrammarResult(error_count=len(errors), errors=errors)

    def close(self) -> None:
        """Shut down the LanguageTool Java server."""
        if self._tool is not None:
            self._tool.close()
            self._tool = None
