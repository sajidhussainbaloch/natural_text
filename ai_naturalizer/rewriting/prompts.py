"""
Prompt templates for each rewriting style.
Uses TinyLlama chat format: <|system|>...</s>\n<|user|>...</s>\n<|assistant|>
Kept intentionally short — small models follow concise instructions better.
"""

_SYS_ACADEMIC = (
    "You are a writing editor. Paraphrase the text below using different words "
    "and sentence structures. Keep all facts. Use clear, direct academic language."
)
_SYS_GENERAL = (
    "You are a writing editor. Paraphrase the text below using different, "
    "conversational words. Keep all facts. Sound natural and human."
)
_SYS_PLAIN = (
    "You are a writing editor. Rewrite the text below using short sentences "
    "and simple, everyday words. Keep all facts."
)

# TinyLlama-1.1B-Chat native template
_TMPL = "<|system|>\n{sys}</s>\n<|user|>\n{text}</s>\n<|assistant|>\n"

_TEMPLATES: dict[str, str] = {
    "academic": _TMPL.replace("{sys}", _SYS_ACADEMIC),
    "general":  _TMPL.replace("{sys}", _SYS_GENERAL),
    "plain":    _TMPL.replace("{sys}", _SYS_PLAIN),
}


def build_rewrite_prompt(text: str, style: str = "academic") -> str:
    template = _TEMPLATES.get(style, _TEMPLATES["academic"])
    return template.replace("{text}", text.strip())
