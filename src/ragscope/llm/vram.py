"""Peak GPU memory while a block runs, polled from `nvidia-smi` (None without a GPU)."""

import shutil
import subprocess
import threading

_QUERY = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]


class PeakVRAM:
    """Context manager: `.peak_mib` is the highest used memory seen (MiB, summed over GPUs)."""

    def __init__(self, interval: float = 0.5) -> None:
        self.interval = interval
        self.peak_mib: int | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _sample(self) -> int | None:
        try:
            out = subprocess.run(_QUERY, capture_output=True, text=True, timeout=5, check=True)
        except (OSError, subprocess.SubprocessError):
            return None
        values = [int(v) for v in out.stdout.split() if v.strip().isdigit()]
        return sum(values) if values else None

    def _record(self) -> None:
        used = self._sample()
        if used is not None:
            self.peak_mib = used if self.peak_mib is None else max(self.peak_mib, used)

    def _poll(self) -> None:
        while not self._stop.wait(self.interval):
            self._record()

    def __enter__(self) -> "PeakVRAM":
        if shutil.which("nvidia-smi") is None:
            return self
        self._record()
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        if self._thread is not None:
            self._stop.set()
            self._thread.join()
            self._record()
