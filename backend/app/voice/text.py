"""Turn streamed agent text into speakable sentences, so speech can start before the reply is done."""

import re

_ABBREV = {"mr", "mrs", "ms", "dr", "st", "vs", "etc", "e.g", "i.e", "approx", "no", "jr", "sr", "prof"}
_SENTENCE_END = re.compile(r"[.!?]+[\"')\]]*\s")
_SOFT_BREAK = re.compile(r"[,;:]\s|\s[—–-]\s")


def clean_for_speech(text: str) -> str:
    text = re.sub(r"[*_#`]+", "", text)
    text = text.replace("&", " and ")
    return re.sub(r"\s+", " ", text).strip()


class SentenceChunker:
    """Feed text deltas; get back complete sentences (or clauses, if a sentence runs long)."""

    def __init__(self, min_chars: int = 10, soft_max: int = 160):
        self.min_chars = min_chars
        self.soft_max = soft_max
        self.buf = ""

    def feed(self, delta: str) -> list[str]:
        self.buf += delta
        out: list[str] = []
        while True:
            cut = self._find_cut()
            if cut is None:
                break
            piece, self.buf = self.buf[:cut], self.buf[cut:]
            piece = clean_for_speech(piece)
            if piece:
                out.append(piece)
        return out

    def flush(self) -> list[str]:
        piece, self.buf = clean_for_speech(self.buf), ""
        return [piece] if piece else []

    def _find_cut(self) -> int | None:
        for m in _SENTENCE_END.finditer(self.buf):
            end = m.end()
            if end < self.min_chars:
                continue
            word = self.buf[: m.start()].rsplit(None, 1)[-1].lower() if self.buf[: m.start()].strip() else ""
            if word.rstrip(".") in _ABBREV and self.buf[m.start()] == ".":
                continue
            return end
        if len(self.buf) > self.soft_max:
            breaks = [m.end() for m in _SOFT_BREAK.finditer(self.buf[: self.soft_max]) if m.end() > 40]
            if breaks:
                return breaks[-1]
            space = self.buf.rfind(" ", 40, self.soft_max)
            if space > 0:
                return space + 1
        return None
