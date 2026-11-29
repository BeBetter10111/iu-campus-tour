import time


class Timer:
    """Frame timer: clamped delta time plus an FPS counter refreshed every `fps_interval` s."""

    def __init__(self, max_dt=0.1, fps_interval=0.5):
        self.max_dt = max_dt            # long frames (window drag, breakpoints) count as max_dt
        self.fps_interval = fps_interval
        self.dt = 0.0
        self.total = 0.0
        self.fps = 0.0
        self.fps_updated = False        # True on the frame where fps was recomputed
        self._last = time.perf_counter()
        self._acc = 0.0
        self._frames = 0

    def tick(self, fps_cap=0):
        """Wait if needed to respect `fps_cap` (0 = unlimited), then return this frame's dt."""
        if fps_cap > 0:
            wait = 1.0 / fps_cap - (time.perf_counter() - self._last)
            if wait > 0:
                time.sleep(wait)
        now = time.perf_counter()
        raw, self._last = now - self._last, now
        self.dt = min(raw, self.max_dt)
        self.total += self.dt

        self._acc += raw
        self._frames += 1
        self.fps_updated = self._acc >= self.fps_interval
        if self.fps_updated:
            self.fps = self._frames / self._acc
            self._acc, self._frames = 0.0, 0
        return self.dt
