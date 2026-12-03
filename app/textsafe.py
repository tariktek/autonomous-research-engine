"""Removal of invisible / terminal-active characters from untrusted text (SEC-02, Sprint 3
security review M1).

Web text, search titles and LLM output may carry ESC / C1 control sequences (terminal OSC-52
clipboard writes, OSC-8 links, screen redraws), NUL bytes (rejected by Postgres) and
zero-width / bidi format characters (hidden text, spoofed ordering, delimiter look-alikes).
They are removed where text enters the system (extraction, search hits, LLM fields before they
are stored) and again where it leaves (Markdown rendering, CLI output).
"""

import re

# C0 except TAB/LF/CR, DEL and C1: replaced by a space so neighbouring words stay apart.
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
# Zero-width, joiners, bidi embeddings/overrides/isolates, word joiner, invisible operators, BOM.
_FORMAT = re.compile(r"[؜​-‏‪-‮⁠-⁤⁦-⁩﻿]")


def strip_unsafe(text: str) -> str:
    """Drop format characters and turn control characters into spaces (TAB/LF/CR are kept)."""
    return _CONTROL.sub(" ", _FORMAT.sub("", text))


def strip_unsafe_opt(text: str | None) -> str | None:
    return None if text is None else strip_unsafe(text)
