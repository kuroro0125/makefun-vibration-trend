"""Vibration trend classifier.

Reads one JSON line {"timestamps": [...], "values": [...]} from
MAKEFUN_INPUT_DIR/<stem>.in and writes {"label": ..., "onset_time": ...}
to MAKEFUN_OUTPUT_DIR/<stem>.out.

Method (log10 amplitude space, robust throughout):
  1. Separate inactive "floor" readings from active ones with the largest
     gap in the sorted log values, guarded so a real low baseline is
     never mistaken for the floor.
  2. Drop isolated single-reading glitches from fitting (they still count
     as active readings for the insufficient-data rules).
  3. Apply the insufficient-data rules A (too few active readings) and
     B (active span too short) first; they take precedence over shape.
  4. Piecewise-constant segmentation (binary segmentation on prefix
     sums) of the de-glitched active log values, validated with window
     medians so daily/weekly cycles do not fake a change.
  5. Classify from the segment levels: spike (middle elevation with
     recovery), step (flat, one transition, flat), sustained rise
     (levels still climbing at the end, or rising before the jump too),
     otherwise no change. Rule C (a short elevated tail only) yields
     insufficient_data.
"""

import json
import math
import os
import statistics
import sys

LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)

# --- tunables -----------------------------------------------------------
FLOOR_GAP = 0.18        # min log gap that may separate floor from active
FLOOR_MED_MAX = 0.13    # floor cluster median (raw amplitude) at most this
FLOOR_RANGE_MAX = 0.8   # floor cluster log range at most this
GLITCH_DEV = 0.5        # dex away from neighbour median to be a glitch
GLITCH_NB_SPREAD = 0.15  # neighbours must agree this tightly
SPLIT_MIN_N = 4         # fewest readings on either side of a split
SPLIT_MIN_DIFF = 0.06   # min level jump (dex) for a split
SPLIT_T = 6.0           # min t-statistic for a split
MERGE_DIFF = 0.06       # merge adjacent segments closer than this (dex)
VALIDATE_DIFF = 0.06    # window-median jump needed to keep a boundary
VALIDATE_K = 10         # readings per validation window
SPIKE_MIN_ELEV = 0.15  # dex above both neighbours for a spike
SPIKE_MIN_DAYS = 2.0
SPIKE_MIN_N = 5
STEP_MIN_RISE = 0.08    # dex end-vs-start rise for step / rise
RISE_SPAN = 0.08        # dex a slope must cover to count as rising
RISE_T = 3.0            # min t-statistic of a rising slope
RULE_C_ELEV = 0.25      # dex a tail must rise to trigger rule C
RULE_C_DAYS = 7.0


def median(xs):
    return statistics.median(xs)


def split_floor(ts, ys):
    """Return a boolean mask: True where the reading is floor (inactive).

    The floor is a tight cluster of very low values, separated from the
    active values by the largest gap in the sorted log values.  A split
    is accepted only when the gap is wide, the lower cluster is a low
    absolute level, and its spread is bounded, so a genuine low
    baseline or a low operating level is never called floor.
    """
    n = len(ys)
    order = sorted(range(n), key=lambda i: ys[i])
    sy = [ys[i] for i in order]
    best_gap = 0.0
    best_k = -1
    for k in range(n - 1):
        g = sy[k + 1] - sy[k]
        if g > best_gap:
            best_gap = g
            best_k = k
    if best_k < 0 or best_gap < FLOOR_GAP:
        return [False] * n
    lo = sy[: best_k + 1]
    if 10 ** median(lo) > FLOOR_MED_MAX:
        return [False] * n
    if lo[-1] - lo[0] > FLOOR_RANGE_MAX:
        return [False] * n
    cut = sy[best_k + 1]
    return [y < cut for y in ys]


def flag_glitches(ys):
    """Flag isolated single readings far from both neighbours."""
    n = len(ys)
    bad = [False] * n
    for i in range(n):
        lo = max(0, i - 3)
        hi = min(n, i + 4)
        nb = [ys[j] for j in range(lo, hi) if j != i]
        if len(nb) < 2:
            continue
        med = median(nb)
        spread = max(nb) - min(nb)
        if abs(ys[i] - med) > GLITCH_DEV and spread < GLITCH_NB_SPREAD * 4:
            # neighbours agree with each other but not with this reading
            if max(nb) - min(nb) < 0.6:
                bad[i] = True
    return bad


def robust_sigma(diffs):
    """Noise scale from first differences of consecutive log values."""
    if len(diffs) < 4:
        return 0.05
    med = median(diffs)
    mad = median([abs(d - med) for d in diffs])
    s = 1.4826 * mad / math.sqrt(2.0)
    return max(s, 0.01)


def segment(ys, sigma):
    """Binary segmentation; returns list of (start, end, level)."""
    n = len(ys)
    pref = [0.0] * (n + 1)
    pref2 = [0.0] * (n + 1)
    for i, y in enumerate(ys):
        pref[i + 1] = pref[i] + y
        pref2[i + 1] = pref2[i] + y * y

    def sse(a, b):
        # sum of squared errors of ys[a:b] around its mean
        m = b - a
        if m <= 0:
            return 0.0
        s = pref[b] - pref[a]
        s2 = pref2[b] - pref2[a]
        return s2 - s * s / m

    def mean(a, b):
        return (pref[b] - pref[a]) / (b - a)

    segs = [(0, n)]

    def try_split(a, b):
        if b - a < 2 * SPLIT_MIN_N:
            return None
        base = sse(a, b)
        cands = []
        for k in range(a + SPLIT_MIN_N, b - SPLIT_MIN_N + 1):
            cands.append((base - sse(a, k) - sse(k, b), k))
        # best gain first: an outlier-isolating split can win on gain
        # yet fail the checks, and must not block a real split behind it
        cands.sort(reverse=True)
        for gain, k in cands:
            m1 = mean(a, k)
            m2 = mean(k, b)
            diff = abs(m2 - m1)
            if diff < SPLIT_MIN_DIFF:
                continue
            # t-statistic of the mean difference under the robust noise
            se = sigma * math.sqrt(1.0 / (k - a) + 1.0 / (b - k))
            if se <= 0 or diff / se < SPLIT_T:
                continue
            return k
        return None

    changed = True
    while changed and len(segs) < 12:
        changed = False
        out = []
        for a, b in segs:
            k = try_split(a, b)
            if k is None:
                out.append((a, b))
            else:
                out.append((a, k))
                out.append((k, b))
                changed = True
        segs = out
    res = []
    for a, b in segs:
        res.append((a, b, median(ys[a:b])))
    return res


def merge_segments(segs):
    """Merge adjacent segments whose levels are within MERGE_DIFF."""
    if not segs:
        return segs
    out = [list(segs[0])]
    for a, b, lv in segs[1:]:
        if abs(lv - out[-1][2]) < MERGE_DIFF:
            out[-1][1] = b
            out[-1][2] = (out[-1][2] + lv) / 2.0
        else:
            out.append([a, b, lv])
    return [(a, b, lv) for a, b, lv in out]


def validate_boundaries(ts, ys, segs):
    """Drop a boundary whose adjacent window medians barely differ.

    The windows sit just outside the transition (two readings clear
    of it) and span about ten readings each, so a daily/weekly cycle
    has mostly averaged out inside a window while a real level change
    still shows its full size.  A short elevated segment (a spike)
    keeps its boundaries because the windows beside it are still
    inside the spike and the recovery.
    """
    if len(segs) <= 1:
        return segs
    keep = [segs[0]]
    for seg in segs[1:]:
        a, b, lv = seg
        pa, pb, _ = keep[-1]
        before = ys[max(pa, a - VALIDATE_K - 2): a - 2] if a - 2 > pa else ys[pa:a]
        after = ys[a + 2: min(b, a + 2 + VALIDATE_K)]
        if not before:
            before = ys[pa:a]
        if not after:
            after = ys[a:b]
        if before and after and abs(median(after) - median(before)) < VALIDATE_DIFF:
            # no real jump: extend the previous segment over this one
            keep[-1] = (pa, b, median(ys[pa:b]))
        else:
            keep.append(seg)
    return keep


def lin_slope(ts, ys):
    """Slope, its t-statistic, and slope*span for y ~ t (least squares)."""
    n = len(ts)
    if n < 4:
        return 0.0, 0.0, 0.0
    mt = sum(ts) / n
    my = sum(ys) / n
    sxx = sum((t - mt) ** 2 for t in ts)
    if sxx <= 0:
        return 0.0, 0.0, 0.0
    sxy = sum((t - mt) * (y - my) for t, y in zip(ts, ys))
    slope = sxy / sxx
    resid = [y - (my + slope * (t - mt)) for t, y in zip(ts, ys)]
    s2 = sum(r * r for r in resid) / max(n - 2, 1)
    se = math.sqrt(s2 / sxx) if s2 > 0 else 0.0
    tstat = abs(slope) / se if se > 0 else (999.0 if slope != 0 else 0.0)
    return slope, tstat, slope * (ts[-1] - ts[0])


def classify(ts, ys, active_idx, glitch):
    """ts/ys: active readings only (glitches flagged separately)."""
    n = len(ts)
    # --- rules A / B (precedence over shape) ---------------------------
    if n < 15:
        return "insufficient_data", None
    if ts[-1] - ts[0] < 14.0:
        return "insufficient_data", None

    fit_t = [t for t, g in zip(ts, glitch) if not g]
    fit_y = [y for y, g in zip(ys, glitch) if not g]
    if len(fit_y) < 8:
        return "insufficient_data", None

    diffs = [fit_y[i + 1] - fit_y[i] for i in range(len(fit_y) - 1)]
    sigma = robust_sigma(diffs)
    segs = merge_segments(segment(fit_y, sigma))
    # segment levels are medians; recompute boundaries on fit arrays
    segs = validate_boundaries(fit_t, fit_y, segs)
    segs = merge_segments(segs)

    # segment descriptors on the fit arrays
    desc = []
    for a, b, lv in segs:
        desc.append(
            {
                "a": a,
                "b": b,
                "level": lv,
                "t0": fit_t[a],
                "t1": fit_t[b - 1],
                "n": b - a,
            }
        )
    # --- drop short bumps between agreeing neighbours (transients) ----
    # A restart transient is a brief elevation whose neighbours sit on
    # the same level; a spike's neighbours do not agree this closely
    # and it is longer / has more readings, so it survives this.
    merged_desc = []
    i = 0
    while i < len(desc):
        if (
            0 < i < len(desc) - 1
            and desc[i]["n"] <= 5
            and desc[i]["t1"] - desc[i]["t0"] <= 2.5
            and abs(desc[i - 1]["level"] - desc[i + 1]["level"]) < 0.06
        ):
            a = desc[i - 1]["a"]
            b = desc[i + 1]["b"]
            merged_desc[-1] = {
                "a": a,
                "b": b,
                "level": median(fit_y[a:b]),
                "t0": desc[i - 1]["t0"],
                "t1": desc[i + 1]["t1"],
                "n": b - a,
            }
            i += 2
            continue
        merged_desc.append(desc[i])
        i += 1
    desc = merged_desc
    k = len(desc)
    first = desc[0]["level"]
    last = desc[-1]["level"]

    # --- rule C: only a short elevated tail ----------------------------
    if k >= 2:
        tail = desc[-1]
        prev = desc[-2]
        if 2 <= tail["n"] <= 5 and tail["level"] - prev["level"] >= RULE_C_ELEV:
            # the tail must still be elevated at its end (not a decayed
            # restart transient) and close in time to the departure
            mid = (fit_t[prev["b"] - 1] + fit_t[tail["a"]]) / 2.0
            if fit_t[-1] - mid < RULE_C_DAYS:
                # no earlier confirmed change before the tail?
                earlier = desc[:-2] if k > 2 else []
                ok = all(abs(d["level"] - first) < RULE_C_ELEV for d in earlier)
                if ok:
                    return "insufficient_data", None

    # --- spike: a middle run elevated, recovered at the end ------------
    if k >= 3:
        for i in range(1, k - 1):
            if desc[i]["level"] - max(first, last) >= SPIKE_MIN_ELEV:
                # extend over consecutive elevated segments
                j = i
                while (
                    j + 1 < k - 1
                    and desc[j + 1]["level"] - max(first, last) >= SPIKE_MIN_ELEV
                ):
                    j += 1
                run = desc[i: j + 1]
                dur = run[-1]["t1"] - run[0]["t0"]
                cnt = sum(d["n"] for d in run)
                if (
                    dur >= SPIKE_MIN_DAYS
                    and cnt >= SPIKE_MIN_N
                    and abs(last - first) < SPIKE_MIN_ELEV
                ):
                    return "spike_recovery", run[0]["t0"]
                break

    # --- cycles: levels that zig-zag without a net rise ---------------
    diffs_lv = [desc[i + 1]["level"] - desc[i]["level"] for i in range(k - 1)]
    turns = sum(
        1
        for a, b in zip(diffs_lv, diffs_lv[1:])
        if (a > 0) != (b > 0) and abs(a) > 0.03 and abs(b) > 0.03
    )
    if turns >= 2 and abs(last - first) < 0.08:
        return "no_change", None

    # --- step vs sustained rise ----------------------------------------
    # main transition: the largest adjacent level jump whose new level
    # then holds (later segments never return to the pre-jump level);
    # a transient's jump fails this, so it cannot steal the onset
    jumps = [desc[i + 1]["level"] - desc[i]["level"] for i in range(k - 1)]
    sustained = []
    for i in range(k - 1):
        pre = desc[i]["level"]
        ok = all(d["level"] >= pre - 0.05 for d in desc[i + 1:])
        sustained.append(ok)
    cand = [i for i in range(len(jumps)) if sustained[i] and jumps[i] > 0]
    if not jumps or (max(jumps) < STEP_MIN_RISE and last - first < STEP_MIN_RISE):
        # no real rise anywhere: check a slow overall drift
        slope, tstat, span_rise = lin_slope(fit_t, fit_y)
        if span_rise >= 0.15 and tstat >= RISE_T:
            onset = estimate_onset(fit_t, fit_y, first, span_rise)
            return "sustained_rise", onset or fit_t[0]
        return "no_change", None

    ji = max(cand, key=lambda i: jumps[i]) if cand else max(
        range(len(jumps)), key=lambda i: jumps[i]
    )
    onset_t = fit_t[desc[ji + 1]["a"]]
    # slopes before and after the main transition
    pre_t = fit_t[: desc[ji + 1]["a"]]
    pre_y = fit_y[: desc[ji + 1]["a"]]
    post_t = fit_t[desc[ji + 1]["a"]:]
    post_y = fit_y[desc[ji + 1]["a"]:]
    _, pre_tstat, pre_span = lin_slope(pre_t, pre_y)
    _, post_tstat, post_span = lin_slope(post_t, post_y)
    rising_after = post_span >= RISE_SPAN and post_tstat >= RISE_T
    rising_before = pre_span >= RISE_SPAN and pre_tstat >= RISE_T
    if rising_after or rising_before:
        # a gradual rise: the segment boundary is cycle-contaminated,
        # so locate the departure with the running-median crossing
        onset = estimate_onset(fit_t, fit_y, first, last - first)
        return "sustained_rise", onset or onset_t
    if last - first >= STEP_MIN_RISE:
        # a sharp transition: the segment boundary is the onset
        return "step_stable", onset_t
    # a bump that is neither spike, step nor rise: a temporary effect
    return "no_change", None


def estimate_onset(fit_t, fit_y, base_level, total_rise):
    """First time a 7-reading running median leaves the early baseline.

    The threshold sits a little above the baseline's own wobble (the
    running medians of the first third of the series measure it), so a
    daily/weekly cycle does not trigger it, while a real departure
    does.  The returned time is the centre reading of the first window
    that crosses and stays up, which tracks the departure itself
    rather than the segment boundary after it.
    """
    n = len(fit_t)
    if n < 7:
        return None
    w = 7
    half = w // 2
    med = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        med.append(median(fit_y[lo:hi]))
    early = med[: max(7, n // 3)]
    wobble = statistics.pstdev(early) if len(early) > 1 else 0.04
    thr = base_level + max(0.08, 2.5 * wobble)
    for i in range(n):
        if med[i] >= thr:
            nxt = med[i: i + 5]
            if len(nxt) >= 3 and median(nxt) >= base_level + 0.05:
                return fit_t[i]
    return None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = [f for f in os.listdir(in_dir) if f.endswith(".in")]
    if not names:
        return 1
    for name in names:
        stem = name[: -len(".in")]
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            data = json.load(fh)
        ts = [float(t) for t in data["timestamps"]]
        vs = [float(v) for v in data["values"]]
        ys = [math.log10(v) if v > 0 else -9.0 for v in vs]
        floor = split_floor(ts, ys)
        ats = [t for t, f in zip(ts, floor) if not f]
        ays = [y for y, f in zip(ys, floor) if not f]
        glitch = flag_glitches(ays)
        label, onset = classify(ats, ays, list(range(len(ats))), glitch)
        if label in ("sustained_rise", "step_stable", "spike_recovery"):
            if onset is None:
                onset = ats[0]
            onset = min(max(onset, ts[0]), ts[-1])
        else:
            onset = None
        out = {"label": label, "onset_time": onset}
        os.makedirs(out_dir, exist_ok=True)
        with open(
            os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8"
        ) as fh:
            fh.write(json.dumps(out) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
