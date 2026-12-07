"""Tiny, safe placeholder rendering: {{contact.first_name}} or {{contact.first_name|there}}.

No code execution, only dotted lookups into a dict, with an optional default after `|`.
"""

import re
from typing import Any

_PLACEHOLDER = re.compile(r"\{\{\s*([a-zA-Z_][\w.]*)\s*(?:\|\s*([^}]*?)\s*)?\}\}")


def _lookup(context: dict[str, Any], path: str) -> Any:
    value: Any = context
    for part in path.split("."):
        if part.startswith("_"):  # no access to private or dunder attributes
            return None
        if isinstance(value, dict):
            value = value.get(part)
        else:
            value = getattr(value, part, None)
        if value is None:
            return None
    return value


def render(template: str, context: dict[str, Any]) -> str:
    def replace(match: re.Match[str]) -> str:
        value = _lookup(context, match.group(1))
        if value is None or value == "":
            return match.group(2) or ""
        return str(value)

    text = _PLACEHOLDER.sub(replace, template)
    # Tidy gaps left by empty placeholders ("Hi , this is" -> "Hi, this is").
    text = re.sub(r"\s+([,.!?])", r"\1", text)
    return re.sub(r"[ \t]{2,}", " ", text).strip()
