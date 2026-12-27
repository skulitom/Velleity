"""Give a graphics card a rest when it gets hot."""

from __future__ import annotations

import shutil
import subprocess
import time


def gpu_temperature() -> int | None:
    """The hottest NVIDIA card in Celsius, or None if there isn't one to ask."""
    if not shutil.which("nvidia-smi"):
        return None
    asked = subprocess.run(
        ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    readings = [int(word) for word in asked.stdout.split() if word.isdigit()]
    return max(readings) if asked.returncode == 0 and readings else None


class Rest:
    """Call this after every training step. It checks the card every few steps and waits if it is too hot."""

    def __init__(self, limit: int = 75, cool_by: int = 15, every: int = 5, read=gpu_temperature, wait=time.sleep):
        self.limit = limit
        self.resume = limit - cool_by
        self.every = every
        self.seconds_rested = 0
        self._read = read
        self._wait = wait
        self._steps = 0

    def __call__(self, *_) -> None:
        self._steps += 1
        if self._steps % self.every:
            return
        heat = self._read()
        if heat is None or heat < self.limit:
            return
        print(f"card at {heat} C, resting until it is down to {self.resume} C", flush=True)
        while heat is not None and heat > self.resume:
            self._wait(5)
            self.seconds_rested += 5
            heat = self._read()
