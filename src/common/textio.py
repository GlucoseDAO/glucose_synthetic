"""Read text the way it arrives, write it the way we store it.

Three people edit the ledger files from three machines. A commit from a Windows laptop wrote
five cells of `ARMS.md` with the Windows-1252 em dash (byte 0x97) inside an otherwise UTF-8
file, and every strict reader -- dashboard, arms, ledger -- died with UnicodeDecodeError while
the tick relayed the death as pending kills (2026-09-19). Readers therefore decode tolerantly
and report what they had to repair; writers emit UTF-8 with LF, so the file converges on one
form the next time anything writes it. Any incoming text may carry LF, CRLF or bare CR.
"""
from __future__ import annotations

import io
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

#: Windows-1252 bytes that are not valid UTF-8 on their own, and what they mean.
_CP1252 = "cp1252"


@dataclass(frozen=True)
class TextDefects:
    """What a tolerant read had to repair. Empty means the file was already UTF-8 with LF."""
    non_utf8_bytes: int = 0
    non_utf8_lines: tuple[int, ...] = field(default_factory=tuple)   # 1-based, first ten
    crlf_lines: int = 0
    cr_only_lines: int = 0

    def __bool__(self) -> bool:
        return bool(self.non_utf8_bytes or self.crlf_lines or self.cr_only_lines)

    def describe(self, name: str) -> list[str]:
        out: list[str] = []
        if self.non_utf8_bytes:
            where = ", ".join(str(n) for n in self.non_utf8_lines)
            out.append(f"{name}: {self.non_utf8_bytes} byte(s) are not UTF-8 (Windows-1252, e.g. an em dash "
                       f"typed on a laptop) at line(s) {where}; read as Windows-1252 and repaired on the next write")
        if self.crlf_lines or self.cr_only_lines:
            out.append(f"{name}: {self.crlf_lines} CRLF and {self.cr_only_lines} bare-CR line ending(s); "
                       "read as LF and repaired on the next write")
        return out


def decode_tolerant(data: bytes) -> tuple[str, TextDefects]:
    """UTF-8 with a per-byte Windows-1252 fallback, and every line ending normalised to LF."""
    text = data.decode("utf-8", errors="surrogateescape")
    bad = 0
    lines: list[int] = []
    if any("\udc80" <= ch <= "\udcff" for ch in text):
        out: list[str] = []
        line = 1
        for ch in text:
            if "\udc80" <= ch <= "\udcff":
                bad += 1
                if len(lines) < 10 and (not lines or lines[-1] != line):
                    lines.append(line)
                byte = bytes([ord(ch) - 0xDC00])
                try:
                    out.append(byte.decode(_CP1252))
                except UnicodeDecodeError:
                    out.append("\ufffd")
            else:
                if ch == "\n":
                    line += 1
                out.append(ch)
        text = "".join(out)
    crlf = text.count("\r\n")
    cr_only = text.count("\r") - crlf
    if crlf or cr_only:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
    return text, TextDefects(bad, tuple(lines), crlf, cr_only)


def read_text_tolerant(path: Path) -> str:
    return decode_tolerant(Path(path).read_bytes())[0]


def text_defects(path: Path) -> TextDefects:
    return decode_tolerant(Path(path).read_bytes())[1]


def open_text_tolerant(path: Path) -> io.StringIO:
    """A file-like over the repaired text, for csv.DictReader and friends."""
    return io.StringIO(read_text_tolerant(path))


def write_text_clean(path: Path, text: str) -> None:
    """UTF-8, LF, atomic. The only form we store."""
    # A temp name of this writer's own: two writers sharing `<name>.tmp` renamed each other's
    # file, and one crashed on a rename whose source had already gone (2026-09-26).
    target = Path(path)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    tmp = Path(tmp_name)
    with os.fdopen(fd, "wb") as handle:
        handle.write(text.replace("\r\n", "\n").replace("\r", "\n").encode("utf-8"))
    if target.exists():
        os.chmod(tmp, target.stat().st_mode & 0o7777)
    else:
        os.chmod(tmp, 0o644)
    tmp.replace(target)
