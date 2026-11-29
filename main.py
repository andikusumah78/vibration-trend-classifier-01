"""Vibration trend classification and onset estimation.

make.fun bounty: u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08
(Python, pure standard library only; deterministic; no network.)

Reads every ``.in`` file in ``MAKEFUN_INPUT_DIR`` (default ``/input``): one
UTF-8 JSON line with ``timestamps`` and ``values`` (equal-length arrays).
Writes a matching ``.out`` file per input in ``MAKEFUN_OUTPUT_DIR``
(default ``/output``), same stem, one UTF-8 JSON line::

    {"label": <label>, "onset_time": <number|null>}

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data. ``onset_time`` is a finite time inside the input time
range for a change, else null.

Method (log-space, so a ratio is a shift):
  * floor detection: inactive periods log a tight low cluster of readings;
    runs of >= 2 floor readings are inactive, singleton floor-like readings
    are glitches and still count as active (rules A/B count them).
  * rules A (< 15 active readings) and B (active span < 14 days) take
    precedence and give insufficient_data.
  * isolated glitches are removed for level estimation only: a reading far
    from a stable level on both sides; a reading on a ramp/step edge is kept.
  * binary segmentation (L2 cost on log values) finds level segments; the
    baseline is the lowest level among segments spanning >= 10 days.
  * a spike is an elevated middle segment that recovers (segment test, then
    a sliding-window scan for short spikes one split cannot isolate).
  * a persistent change is the first segment >= 1.20x baseline whose later
    segments all stay >= 1.12x; its onset is found by walking back from the
    segment boundary while the forward 3-reading median stays >= 1.15x
    baseline; a step onset is refined by a local two-constant change-point
    MLE, and a change across a > 4 day silence starts at the gap midpoint.
  * rise vs step: the level is still rising if the second half of the
    post-change stretch is >= 1.18x the first half, or the last segment's
    fitted slope implies >= 18% rise over its span.
  * rule C: a clear upward departure only at the very end, with 2-5
    elevated readings and a tail span < 7 days, is insufficient_data
    (a restart transient or a return to an earlier high regime is not).
"""

import json
import math
import os
import statistics
import sys


def median(xs):
    return statistics.median(xs)


def classify(t, v):
    n = len(t)
    if n < 15:
        return "insufficient_data", None
    # ---------- floor detection ----------
    order = sorted(range(n), key=lambda i: v[i])
    sv = [v[i] for i in order]
    med_all = median(v)
    floor_thr = None
    best_gap = 1.0
    best_i = -1
    for i in range(n - 1):
        lo, hi = sv[i], sv[i + 1]
        if lo <= 0:
            continue
        if i + 1 > 0.6 * n:
            break
        if lo >= med_all:
            break
        r = hi / lo
        if r > best_gap:
            best_gap = r
            best_i = i
    if best_i >= 0 and best_gap >= 1.35:
        s = sv[best_i]
        upper = sv[best_i + 1:]
        if s <= 0.45 * median(upper):
            floor_thr = math.sqrt(s * sv[best_i + 1])
    is_floor = [False] * n
    if floor_thr is not None:
        for i in range(n):
            if v[i] < floor_thr:
                is_floor[i] = True
    # inactive runs (>= 2 consecutive floor readings); singletons are
    # glitches and count as active
    active = [True] * n
    i = 0
    while i < n:
        if is_floor[i]:
            j = i
            while j < n and is_floor[j]:
                j += 1
            if j - i >= 2:
                for k in range(i, j):
                    active[k] = False
            i = j
        else:
            i += 1
    at = [t[i] for i in range(n) if active[i]]
    av = [v[i] for i in range(n) if active[i]]
    na = len(at)
    # ---------- rules A / B ----------
    if na < 15:
        return "insufficient_data", None
    if at[-1] - at[0] < 14:
        return "insufficient_data", None
    # ---------- glitch removal for level estimation ----------
    lv = [math.log(max(x, 1e-12)) for x in av]
    keep = [True] * na
    for i in range(na):
        before = lv[max(0, i - 3):i]
        after = lv[i + 1:i + 4]
        if before and after:
            mb = median(before)
            ma = median(after)
            # an isolated excursion: far from a STABLE level on both sides.
            # (a reading on a ramp/step edge has before and after far apart:
            # that is a real departure, not a glitch)
            if abs(mb - ma) < 0.25 and abs(lv[i] - mb) > 0.35 and abs(lv[i] - ma) > 0.35:
                keep[i] = False
        elif before or after:
            # at the series edge: only one side to judge by; remove only a
            # huge excursion (a lone glitch), never a real departure
            m = median(before or after)
            if abs(lv[i] - m) > 0.9:
                keep[i] = False
    ct = [at[i] for i in range(na) if keep[i]]
    cv = [lv[i] for i in range(na) if keep[i]]
    nc = len(ct)
    # ---------- binary segmentation on log values ----------
    ps = [0.0]
    ps2 = [0.0]
    for x in cv:
        ps.append(ps[-1] + x)
        ps2.append(ps2[-1] + x * x)

    def seg_cost(a, b):
        m = b - a
        if m <= 0:
            return 0.0
        s = ps[b] - ps[a]
        s2 = ps2[b] - ps2[a]
        return s2 - s * s / m

    def seg_mean(a, b):
        return (ps[b] - ps[a]) / (b - a)

    MIN_SEG = 4
    SHIFT = math.log(1.15)

    def best_split(a, b):
        base = seg_cost(a, b)
        best = (0.0, -1)
        for i in range(a + MIN_SEG, b - MIN_SEG + 1):
            m1 = seg_mean(a, i)
            m2 = seg_mean(i, b)
            if abs(m2 - m1) < SHIFT:
                continue
            imp = base - seg_cost(a, i) - seg_cost(i, b)
            if imp > best[0]:
                best = (imp, i)
        return best

    total_var = seg_cost(0, nc) / max(nc - 1, 1)
    segs = [(0, nc)]
    changed = True
    while changed:
        changed = False
        new_segs = []
        for (a, b) in segs:
            if b - a < 2 * MIN_SEG:
                new_segs.append((a, b))
                continue
            imp, idx = best_split(a, b)
            if idx > 0 and imp > 6.0 * total_var:
                new_segs.append((a, idx))
                new_segs.append((idx, b))
                changed = True
            else:
                new_segs.append((a, b))
        segs = new_segs
    levels = [math.exp(seg_mean(a, b)) for (a, b) in segs]
    merged = [[segs[0][0], segs[0][1], levels[0]]]
    for k in range(1, len(segs)):
        if max(levels[k], merged[-1][2]) / max(min(levels[k], merged[-1][2]), 1e-12) < 1.12:
            merged[-1][1] = segs[k][1]
            merged[-1][2] = math.exp(seg_mean(merged[-1][0], merged[-1][1]))
        else:
            merged.append([segs[k][0], segs[k][1], levels[k]])
    long_segs = [m for m in merged if ct[m[1] - 1] - ct[m[0]] >= 10.0]
    base = min((m[2] for m in long_segs), default=merged[0][2])
    last = merged[-1][2]
    mx = max(m[2] for m in merged)

    def refine_onset(boundary_idx, base_level):
        # walk back from the segment boundary while the forward 3-reading
        # median stays above base*1.15: the rise began where the level last
        # left baseline. A forward window adds less lag than a centred one
        # on slow rises.
        thr = math.log(base_level * 1.15)
        sm = [median(cv[j:min(nc, j + 3)]) for j in range(nc)]
        k = boundary_idx
        while k > 0 and sm[k - 1] >= thr:
            k -= 1
        return ct[k]

    def gap_midpoint(onset):
        # a change whose first elevated reading follows a > 4 day silence in
        # the cleaned series began somewhere in that silence: midpoint
        for j in range(nc):
            if abs(ct[j] - onset) < 1e-9:
                if j > 0 and ct[j] - ct[j - 1] > 4.0:
                    return (ct[j - 1] + ct[j]) / 2.0
                return onset
        return onset

    def mle_onset(onset0, label, fallback=None):
        if fallback is None:
            fallback = onset0
        # local change-point MLE around the walk-back onset: step = two
        # constants in log space
        i0 = min(range(nc), key=lambda i: abs(ct[i] - onset0))
        lo_t = onset0 - 18.0
        hi_t = onset0 + 8.0

        def sse_step(i):
            return seg_cost(0, i) + seg_cost(i, nc)

        fn = sse_step
        best_i, best_sse = i0, fn(i0)
        for i in range(nc):
            if ct[i] < lo_t or ct[i] > hi_t:
                continue
            if i < 6 or nc - i < 7:
                continue
            s = fn(i)
            if s < best_sse:
                best_sse, best_i = s, i
        # accept only a clear improvement over the anchor onset
        if best_sse < 0.92 * fn(i0):
            return ct[best_i]
        return fallback

    def tail_departure():
        # returns (count, tail_level, tail_start_idx, pre_level) for a suffix
        # of elevated readings, or None
        thr = 1.3 * base
        j = nc - 1
        cnt = 0
        while j >= 0 and math.exp(cv[j]) >= thr:
            cnt += 1
            j -= 1
        if cnt == 0:
            return None
        tail_start = j + 1
        tail_level = math.exp(median(cv[tail_start:]))
        pre = cv[max(0, tail_start - 5):tail_start]
        pre_level = math.exp(median(pre)) if pre else base
        return (cnt, tail_level, tail_start, pre_level)

    # ---------- spike ----------
    spike_idx = -1
    for k in range(1, len(merged) - 1):
        a, b, lv_ = merged[k]
        if (lv_ >= 1.5 * base and b - a >= 5 and ct[b - 1] - ct[a] >= 2.0
                and last <= 1.35 * base and last <= 0.70 * lv_):
            spike_idx = k
            break
    if spike_idx < 0:
        # relaxed fallback: an elevated middle segment that does not persist
        for k in range(1, len(merged) - 1):
            a, b, lv_ = merged[k]
            if (lv_ >= 1.4 * base and b - a >= 3 and ct[b - 1] - ct[a] >= 1.5
                    and last <= 1.15 * base and last <= 0.80 * lv_):
                spike_idx = k
                break
    if spike_idx >= 0:
        # onset: first reading >= 1.5x base whose next two readings are >= 1.4x base
        onset = ct[merged[spike_idx][0]]
        for j in range(nc - 2):
            if math.exp(cv[j]) >= 1.5 * base and math.exp(cv[j + 1]) >= 1.4 * base \
                    and math.exp(cv[j + 2]) >= 1.4 * base:
                onset = ct[j]
                break
        return "spike_recovery", gap_midpoint(onset)

    # sliding-window spike scan: a short middle elevation cannot be split out
    # by binary segmentation (one split cannot isolate a middle segment), so
    # scan windows around high readings directly against their surroundings.
    # pre/post levels use medians, so one low outlier cannot fake a recovery.
    max_read = math.exp(max(cv)) if cv else 0.0
    if max_read >= 1.4 * base:
        med_all = median(cv)
        peaks = [i for i in range(nc)
                 if cv[i] >= med_all + math.log(1.5) and i >= 3 and i <= nc - 4]
        # keep the scan bounded on very long series: a spike's peak readings
        # are the highest, so take the 200 highest, skipping near-duplicates
        peaks.sort(key=lambda i: cv[i], reverse=True)
        taken = []
        for i in peaks:
            if all(abs(i - j) > 15 for j in taken):
                taken.append(i)
            if len(taken) >= 200:
                break
        peaks = taken
        best_sp = None
        for p in peaks:
            for L in (3, 5, 8, 12, 20):
                for i in range(max(0, p - L + 1), min(p + 1, nc - L + 1)):
                    j = i + L
                    if ct[j - 1] - ct[i] < 1.5:
                        continue
                    mw = seg_mean(i, j)
                    pre = cv[max(0, i - 15):i]
                    post = cv[j:j + 15]
                    if len(pre) < 3 or len(post) < 3:
                        continue
                    mp = median(pre)
                    mq = median(post)
                    if (mw - mp >= math.log(1.5) and mw - mq >= math.log(1.5)
                            and mq - mp <= math.log(1.35)):
                        score = mw - max(mp, mq)
                        if best_sp is None or score > best_sp[0]:
                            best_sp = (score, i, j, math.exp(mp))
        if best_sp is not None:
            _, i, j, pre_level = best_sp
            onset = ct[i]
            for k in range(max(0, i - 2), min(nc - 2, j)):
                if (math.exp(cv[k]) >= 1.5 * pre_level
                        and math.exp(cv[k + 1]) >= 1.4 * pre_level
                        and math.exp(cv[k + 2]) >= 1.4 * pre_level):
                    onset = ct[k]
                    break
            return "spike_recovery", gap_midpoint(onset)

    # ---------- persistent change (step / rise) ----------
    dep = -1
    for k in range(1, len(merged)):
        if merged[k][2] >= 1.20 * base and min(m[2] for m in merged[k:]) >= 1.12 * base:
            dep = k
            break
    if dep >= 0:
        onset = refine_onset(merged[dep][0], base)
        # confirmation counts (active readings, glitches included)
        post = [j for j in range(na) if at[j] >= onset - 1e-9]
        pre = [j for j in range(na) if at[j] < onset - 1e-9]
        post_elev = [j for j in range(nc) if ct[j] >= onset - 1e-9
                     and math.exp(cv[j]) >= 1.3 * base]
        if len(post_elev) <= 5 and post:
            t_pre_last = at[pre[-1]] if pre else at[0]
            mid = (t_pre_last + at[post[0]]) / 2.0
            tail = at[-1] - mid
            if tail < 7.0:
                # rule C territory: too few elevated readings at the very end
                if len(post_elev) <= 1:
                    return "no_change", None
                return "insufficient_data", None
        # rise vs step: is the level still rising at the end? compare the
        # two halves of the post-change stretch, plus the last segment's slope
        post_idx = [i for i in range(nc) if ct[i] >= onset - 1e-9]
        half_rising = False
        if len(post_idx) >= 8:
            h = len(post_idx) // 2
            first = median([cv[i] for i in post_idx[:h]])
            second = median([cv[i] for i in post_idx[h:]])
            half_rising = math.exp(second - first) >= 1.18
        la, lb, _ = merged[-1]
        rise_frac = 0.0
        if lb - la >= 5:
            xs = ct[la:lb]
            ys = cv[la:lb]
            mx_ = sum(xs) / len(xs)
            my = sum(ys) / len(ys)
            num = sum((x - mx_) * (y - my) for x, y in zip(xs, ys))
            den = sum((x - mx_) ** 2 for x in xs)
            slope = num / den if den > 0 else 0.0
            span_days = xs[-1] - xs[0]
            rise_frac = math.exp(slope * span_days) - 1 if span_days > 0 else 0.0
        still_rising = half_rising or (rise_frac >= 0.18)
        if still_rising:
            return "sustained_rise", gap_midpoint(onset)
        return "step_stable", gap_midpoint(mle_onset(ct[merged[dep][0]], 'step_stable', onset))

    # ---------- rule C: tail-only departure ----------
    td = tail_departure()
    if td is not None:
        cnt, tail_level, tail_start, pre_level = td
        if 2 <= cnt <= 5 and pre_level <= 1.15 * base:
            # exclusions: restart transient / return to an earlier high regime
            t_first_tail = ct[tail_start]
            prev_idx = tail_start - 1
            gap_before = t_first_tail - ct[prev_idx] if prev_idx >= 0 else 0.0
            # floor run just before the tail?
            raw_before_floor = False
            bi = 0
            while bi < n and t[bi] < t_first_tail:
                bi += 1
            if bi > 0 and is_floor[bi - 1]:
                raw_before_floor = True
            if raw_before_floor and gap_before > 2.0:
                return "no_change", None
            # return to an earlier high regime?
            earlier = [m[2] for m in merged[:-1]]
            if earlier and max(earlier) >= 1.3 * base and tail_level <= 1.15 * max(earlier):
                return "no_change", None
            t_pre_last = ct[tail_start - 1] if tail_start > 0 else ct[0]
            mid = (t_pre_last + t_first_tail) / 2.0
            if at[-1] - mid < 7.0:
                return "insufficient_data", None

    if mx < 1.20 * base and last < 1.20 * base:
        return "no_change", None
    return "no_change", None


def classify_case(data):
    """Classify one parsed input dict; returns (label, onset_time)."""
    ts = data["timestamps"]
    vs = data["values"]
    if len(ts) != len(vs):
        raise ValueError("timestamps and values differ in length")
    label, onset = classify(ts, vs)
    if onset is not None:
        onset = min(max(onset, ts[0]), ts[-1])
        onset = round(onset, 4)
    return label, onset


def fallback_label(data):
    """Best-effort label when classify() itself fails: rules A/B on the raw
    arrays, else no_change."""
    try:
        ts = data["timestamps"]
        vs = data["values"]
        if len(ts) < 15 or len(vs) < 15 or len(ts) != len(vs):
            return "insufficient_data"
        if ts[-1] - ts[0] < 14:
            return "insufficient_data"
    except Exception:
        return "insufficient_data"
    return "no_change"


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    for name in names:
        stem = name[:-3]
        out_path = os.path.join(out_dir, stem + ".out")
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
                data = json.load(fh)
            label, onset = classify_case(data)
        except Exception:
            try:
                with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
                    data = json.load(fh)
                label = fallback_label(data)
            except Exception:
                label = "insufficient_data"
            onset = None
        line = json.dumps({"label": label, "onset_time": onset},
                          separators=(",", ":")) + "\n"
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(line)


if __name__ == "__main__":
    main()
