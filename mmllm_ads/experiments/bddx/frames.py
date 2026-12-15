"""Frame sampling for LightRAG-Driver (Sec. 6.3.2-6.3.3).

Sensor-guided selection: a per-frame change score from the vehicle signals
(speed, steering, braking); the 4 highest-scoring frames with a minimum temporal gap
are kept (focus on decisive moments: braking onset, turn start ...).

SafeAuto's BDD-X release exposes speed / course / curvature / acceleration, so:
  steering angle  -> |delta course| (heading change; wrap-around handled)
  brake pressure  -> max(0, -acceleration)
Each term is normalised by its per-clip max before summing.

Pure-Python selection logic; video decoding (OpenCV) only in `read_frames`.
"""

from __future__ import annotations

from itertools import combinations


def _abs_diff(xs: list[float], wrap: float | None = None) -> list[float]:
    out = [0.0]
    for a, b in zip(xs, xs[1:]):
        d = b - a
        if wrap:
            d = (d + wrap / 2) % wrap - wrap / 2
        out.append(abs(d))
    return out


def _normalise(xs: list[float]) -> list[float]:
    m = max((abs(x) for x in xs), default=0.0)
    return [x / m for x in xs] if m > 0 else [0.0 for _ in xs]


def sensor_scores(car_info: dict) -> list[float]:
    """Change score per sensor sample."""
    n = max((len(v) for v in car_info.values()), default=0)
    if n == 0:
        return []

    def get(k):
        v = car_info.get(k) or []
        return (list(v) + [v[-1]] * (n - len(v)))[:n] if v else [0.0] * n

    speed = _normalise(_abs_diff(get("speed")))
    steer = _normalise(_abs_diff(get("course"), wrap=360.0))
    brake = _normalise([max(0.0, -a) for a in get("acceleration")])
    return [s + t + b for s, t, b in zip(speed, steer, brake)]


def frame_scores(car_info: dict, n_frames: int) -> list[float]:
    """Map sensor-sample scores onto video frame indices (linear time alignment)."""
    s = sensor_scores(car_info)
    if not s or n_frames <= 0:
        return [0.0] * max(n_frames, 0)
    if n_frames == 1:
        return [s[0]]
    return [s[round(f * (len(s) - 1) / (n_frames - 1))] for f in range(n_frames)]


def uniform_indices(n_frames: int, k: int) -> list[int]:
    """k evenly spaced indices (repeats allowed when the clip has fewer than k frames)."""
    if n_frames <= 0:
        return []
    if k == 1:
        return [n_frames // 2]
    return [round(i * (n_frames - 1) / (k - 1)) for i in range(k)]


def select_by_score(scores: list[float], k: int = 4, min_gap: int | None = None) -> list[int]:
    """Top-k frames by score with a minimum temporal gap; returned in chronological order.
    Ties are broken towards uniform coverage, so a flat signal degrades to uniform sampling."""
    n = len(scores)
    if n == 0:
        return []
    if n <= k:  # short clip: every frame, padded by repeating the last one -> always k
        return list(range(n)) + [n - 1] * (k - n)
    gap = min_gap if min_gap is not None else max(1, n // (2 * k))
    uni = uniform_indices(n, k)
    tie = [min(abs(i - u) for u in uni) for i in range(n)]
    order = sorted(range(n), key=lambda i: (-scores[i], tie[i], i))
    chosen: list[int] = []
    for i in order:
        if all(abs(i - j) >= gap for j in chosen):
            chosen.append(i)
            if len(chosen) == k:
                break
    for i in uni:  # top up if the gap constraint was too strict
        if len(chosen) == k:
            break
        if i not in chosen:
            chosen.append(i)
    return sorted(chosen)


def sensor_indices(car_info: dict, n_frames: int, k: int = 4) -> list[int]:
    return select_by_score(frame_scores(car_info, n_frames), k)


def all_pairs(k: int = 4) -> list[tuple[int, int]]:
    """The 6 unordered pairs (1,2),(1,3),(1,4),(2,3),(2,4),(3,4) (0-based here)."""
    return list(combinations(range(k), 2))


# --------------------------------------------------------------------------- video IO
def n_frames(video: str) -> int:
    import cv2

    cap = cv2.VideoCapture(video)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n <= 0:  # container without a frame count: decode to count
        n = 0
        while cap.grab():
            n += 1
    cap.release()
    return n


def read_frames(video: str, indices: list[int]):
    """Decode the requested frames as PIL RGB images (sequential read; robust for short clips)."""
    import cv2
    from PIL import Image

    want = set(indices)
    got = {}
    cap = cv2.VideoCapture(video)
    i = 0
    while want - got.keys():
        ok, frame = cap.read()
        if not ok:
            break
        if i in want:
            got[i] = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        i += 1
    cap.release()
    if not got:
        raise RuntimeError(f"could not decode {video}")
    last = got[max(got)]
    return [got.get(j, last) for j in indices]
