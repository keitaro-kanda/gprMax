"""
ask_input.py
============

各スクリプトのオプションを、実行時に input() で尋ねるための小さな関数。
[ ] の中が既定値で、何も入力せずに Enter を押すと既定値になる。
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence


def ask_text(prompt: str, default: str) -> str:
    s = input(f"{prompt} [{default}]: ").strip()
    return s or default


def ask_path(prompt: str, default: Path) -> Path:
    return Path(ask_text(prompt, str(default))).expanduser()


def ask_float(prompt: str, default: float) -> float:
    while True:
        s = input(f"{prompt} [{default:g}]: ").strip()
        if not s:
            return default
        try:
            return float(s)
        except ValueError:
            print("  数値を入力してください")


def ask_yes(prompt: str, default: bool) -> bool:
    mark = "Y/n" if default else "y/N"
    while True:
        s = input(f"{prompt} [{mark}]: ").strip().lower()
        if not s:
            return default
        if s in ("y", "yes"):
            return True
        if s in ("n", "no"):
            return False
        print("  y か n を入力してください")


def ask_list(prompt: str, choices: Optional[Sequence[str]] = None) -> Optional[List[str]]:
    """空白区切りで複数を入力。Enter だけなら None（= 全て）。choices を渡すと、その中の値だけを受け付ける"""
    hint = f"（{' / '.join(choices)}、" if choices else "（"
    while True:
        s = input(f"{prompt} {hint}空白区切り。Enter で全て）: ").strip()
        if not s:
            return None
        vals = s.split()
        bad = [v for v in vals if choices and v not in choices]
        if not bad:
            return vals
        print(f"  使えない値: {' '.join(bad)}")
