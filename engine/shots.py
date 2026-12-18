"""Shot-boundary (scene-cut) detection with colour histograms.

Hard cuts: the HSV histogram distance between consecutive sampled frames jumps above a fixed
threshold, or far above the recent average (adaptive threshold, so that busy footage with a lot
of motion does not produce false cuts).
Gradual transitions (fades, dissolves): the distance to the frame one second earlier is large
while no hard cut happened in that second."""
from collections import deque

import cv2
import numpy as np

from . import config as C


def histogram(frame_rgb):
    hsv = cv2.cvtColor(cv2.resize(frame_rgb, (160, 90), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2HSV)
    h = cv2.calcHist([hsv], [0, 1, 2], None, [16, 6, 6], [0, 180, 0, 256, 0, 256])
    return cv2.normalize(h, h).flatten()


def distance(h1, h2):
    return float(cv2.compareHist(h1, h2, cv2.HISTCMP_BHATTACHARYYA))


class CutDetector:
    """Feed sampled frames in order with update(). A cut is reported once the transition is over,
    as the time where the new shot starts (the middle of a dissolve)."""

    def __init__(self, sample_fps, threshold=C.CUT_THRESHOLD, k=C.CUT_ADAPTIVE_K,
                 min_shot=C.MIN_SHOT_SECONDS, gradual=0.55):
        self.threshold, self.k, self.min_shot, self.gradual = threshold, k, min_shot, gradual
        self.recent = deque(maxlen=max(4, int(2 * sample_fps)))        # last ~2 s of distances
        self.history = deque(maxlen=max(2, int(round(sample_fps))) + 1)  # (t, hist) over ~1 s
        self.last_cut = 0.0
        self.prev = None
        self.run = None        # [first t, last t, first distance] of a transition in progress
        self.distances = []    # (t, d), useful for plotting

    def update(self, frame_rgb, t):
        h = histogram(frame_rgb)
        cut = None
        if self.prev is not None:
            d = distance(self.prev, h)
            self.distances.append((t, d))
            if self.run is not None:
                if d > max(0.12, 0.4 * self.run[2]) and t - self.run[0] < 3.0:
                    self.run[1] = t                      # transition still going on
                else:
                    first, last = self.run[0], self.run[1]
                    cut = first if last == first else (first + last) / 2
                    self._reset(cut)
            else:
                r = np.array(self.recent) if self.recent else np.zeros(1)
                adaptive = r.mean() + self.k * r.std() + 0.05
                if t - self.last_cut >= self.min_shot and (d > self.threshold or (d > 0.15 and d > adaptive)):
                    self.run = [t, t, d]
                elif len(self.history) == self.history.maxlen and t - self.last_cut >= 1.5:
                    t0, h0 = self.history[0]
                    if distance(h0, h) > self.gradual:   # slow fade without any big single step
                        cut = (t0 + t) / 2
                        self._reset(cut)
                if self.run is None:
                    self.recent.append(d)
        self.history.append((t, h))
        self.prev = h
        return cut

    def finish(self):
        """Call at the end of the video: returns a cut still waiting to be reported, if any."""
        if self.run is None:
            return None
        cut = self.run[0] if self.run[1] == self.run[0] else (self.run[0] + self.run[1]) / 2
        self.run = None
        return cut

    def _reset(self, cut):
        self.last_cut = cut
        self.run = None
        self.recent.clear()
        self.history.clear()
