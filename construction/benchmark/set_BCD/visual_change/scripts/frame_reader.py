"""
Unified video frame reader that returns RGB frames at requested timestamps.

decord is fast and used by default, but its bundled ffmpeg cannot decode AV1
(a chunk of the MedVidQA YouTube rips are AV1) and raises "cannot find video
stream". For those we fall back to PyAV, which decodes AV1 fine.

API:
  r = open_reader(path)
  r.fps, r.nframes, r.duration
  r.frames_at(times_sec)  -> uint8 ndarray (len(times), H, W, 3), nearest frame
"""

import numpy as np


class _DecordReader:
    def __init__(self, path):
        from decord import VideoReader, cpu
        self.vr = VideoReader(path, ctx=cpu(0))
        self.fps = float(self.vr.get_avg_fps())
        self.nframes = len(self.vr)
        self.duration = self.nframes / self.fps if self.fps else 0.0

    def frames_at(self, times):
        idx = np.clip((np.asarray(times) * self.fps).astype(int), 0, self.nframes - 1)
        return self.vr.get_batch(list(idx)).asnumpy()


class _PyAVReader:
    def __init__(self, path):
        import av
        self.path = path
        self.container = av.open(path)
        self.stream = self.container.streams.video[0]
        self.fps = float(self.stream.average_rate)
        self.duration = (float(self.stream.duration * self.stream.time_base)
                         if self.stream.duration else
                         float(self.container.duration / 1_000_000) if self.container.duration else 0.0)
        self.nframes = self.stream.frames or int(self.duration * self.fps)

    def frames_at(self, times):
        import av
        times = list(np.asarray(times, dtype=float))
        out = [None] * len(times)
        order = sorted(range(len(times)), key=lambda i: times[i])
        tb = self.stream.time_base
        # seek to just before the earliest requested time (keyframe, backward)
        start_t = max(0.0, times[order[0]] - 1.0)
        try:
            self.container.seek(int(start_t / tb), stream=self.stream,
                                backward=True, any_frame=False)
        except Exception:
            self.container.seek(0)
        oi = 0
        last = None
        for frame in self.container.decode(self.stream):
            t = float(frame.pts * tb) if frame.pts is not None else (last_t if last is not None else 0.0)
            last_t = t
            img = None
            while oi < len(order) and t >= times[order[oi]]:
                if img is None:
                    img = frame.to_ndarray(format="rgb24")
                out[order[oi]] = img
                oi += 1
            last = frame
            if oi >= len(order):
                break
        # any leftover (requested time past EOF) -> last decoded frame
        if last is not None:
            fallback = last.to_ndarray(format="rgb24")
            for i in range(len(out)):
                if out[i] is None:
                    out[i] = fallback
        return np.stack(out, axis=0)


class _RobustReader:
    """Prefer decord; transparently fall back to PyAV whenever decord fails.

    decord opens some codecs (AV1, certain VP9) fine but errors only later,
    inside get_batch, and only for certain seek positions ("Error sending
    packet"). A single test-decode can't catch that, so we fall back lazily on
    *any* decode error and retry the same request through PyAV.
    """

    def __init__(self, path):
        self.path = path
        self._pyav = None
        try:
            self._decord = _DecordReader(path)
            self.fps = self._decord.fps
            self.nframes = self._decord.nframes
            self.duration = self._decord.duration
        except Exception:
            self._decord = None
            self._ensure_pyav()

    def _ensure_pyav(self):
        if self._pyav is None:
            self._pyav = _PyAVReader(self.path)
            self.fps = self._pyav.fps
            self.nframes = self._pyav.nframes
            self.duration = self._pyav.duration
        return self._pyav

    def frames_at(self, times):
        if self._decord is not None:
            try:
                return self._decord.frames_at(times)
            except Exception:
                self._decord = None          # give up on decord for this file
        return self._ensure_pyav().frames_at(times)


def open_reader(path):
    return _RobustReader(path)
