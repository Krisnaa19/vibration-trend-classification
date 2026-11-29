#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one JSON line per case from MAKEFUN_INPUT_DIR (default /input):
    {"timestamps": [...], "values": [...]}
Writes one JSON line per case to MAKEFUN_OUTPUT_DIR (default /output):
    {"label": <one of five labels>, "onset_time": <number or null>}

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data.

Pure Python standard library. Deterministic: no wall clock, no randomness,
no network, no model calls.

Method (summary):
  1. Active readings: values above H/10 where H is the 75th percentile of
     all values. This drops the low "inactive floor" readings a sensor logs
     while the machine is off.
  2. Rules A/B on the active set (glitches kept for counting): fewer than
     15 active readings, or an active span under 14 days, is
     insufficient_data.
  3. Isolated single-reading glitches are removed for trend fitting only:
     a reading more than 4x away from the median of its neighbours, with
     no neighbour at a similar level, is a glitch. Recurring levels are
     never glitches. Dense bursts (many readings within 0.02 days) are
     collapsed to a single median point so one burst cannot dominate a
     quarter or a fit.
  4. Shape: a transient elevation far above the upper envelope that
     recovers is checked FIRST (spike_recovery). Otherwise a net rise is
     tested on the first vs last quarter using p25 and median (a recurring
     operating level can lift the upper envelope alone, so the p75 is not
     used here). A net rise -> onset scan, then step vs sustained_rise by
     whether the post-onset level keeps climbing; a sustained rise gets
     its onset refined by a flat+linear changepoint, which is robust to
     the slow baseline drift that fools a level threshold.
  5. A detected change is only confirmed when enough clean readings
     bracket the onset (>=6 strictly before spanning >=10 days, >=7 at or
     after onset spanning >=14 days). An unconfirmed tail departure is
     insufficient_data (rule C), unless it follows an inactive gap, in
     which case it is a restart transient and the series is no_change.
"""

import json
import math
import os
import sys

# Tunable thresholds (validated against the 8 dev examples).
ACTIVE_DIVISOR = 10.0      # active threshold T = H / ACTIVE_DIVISOR
GLITCH_FACTOR = 4.0        # glitch if >4x away from neighbour median
BURST_GAP = 0.02           # days; readings closer than this collapse
CHANGE_RATIO = 1.10        # net rise: p25 and median must both rise by this
SPIKE_RATIO = 1.40         # peak bin vs upper-envelope baseline = spike
ONSET_THR = 1.10           # rise departure: after-window median >= base*this
SPIKE_THR = 1.35           # spike departure: after-window median >= base*this
SPIKE_WB_MULT = 1.45       # walk-backward: elevated means > base * this
RISE_RATIO = 1.25          # post-onset late/early level ratio -> sustained
MIN_ACTIVE = 15            # rule A
MIN_ACTIVE_SPAN = 14.0     # rule B (days)
MIN_PRE_COUNT = 6          # confirmed change: readings strictly before onset
MIN_PRE_SPAN = 10.0        # confirmed change: pre-onset span (days)
MIN_POST_COUNT = 7         # confirmed change: readings at/after onset
MIN_POST_SPAN = 14.0       # confirmed change: post-onset span (days)
GAP_FACTOR = 3.0           # gap > GAP_FACTOR * median interval = inactive
SCAN_W = 5                 # readings per window in the departure scans
RULE_C_MAX_TAIL = 5        # rule C: 2..5 elevated tail readings
RULE_C_MAX_SPAN = 7.0      # rule C: tail span under 7 days


def percentile(sorted_vals, q):
    """q in [0, 1]; linear interpolation. sorted_vals must be sorted."""
    n = len(sorted_vals)
    if n == 0:
        return None
    if n == 1:
        return sorted_vals[0]
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def median(vals):
    return percentile(sorted(vals), 0.5)


def p75(vals):
    return percentile(sorted(vals), 0.75)


def remove_glitches(ts, vs):
    """Drop isolated single-reading glitches. Returns (clean_ts, clean_vs).

    A reading is a glitch when it lies more than GLITCH_FACTOR away from
    the median of its (up to 3 before + 3 after) neighbours AND no
    neighbour sits at a similar level (within 2x). A recurring level is
    therefore never removed, and a genuine step/spike survives because its
    first elevated reading has an elevated neighbour.
    """
    n = len(ts)
    keep = [True] * n
    for i in range(n):
        nb = []
        for j in range(max(0, i - 3), min(n, i + 4)):
            if j != i:
                nb.append(vs[j])
        if not nb:
            continue
        m = median(nb)
        v = vs[i]
        if m is None or m <= 0:
            continue
        if v > GLITCH_FACTOR * m or v < m / GLITCH_FACTOR:
            similar = 0
            for nv in nb:
                if v / 2.0 <= nv <= 2.0 * v:
                    similar += 1
            if similar == 0:
                keep[i] = False
    return ([ts[i] for i in range(n) if keep[i]],
            [vs[i] for i in range(n) if keep[i]])


def collapse_bursts(ts, vs):
    """Collapse runs of readings < burst_gap days apart to one median point.

    A dense burst (many readings in a fraction of a day) is one observation
    for level purposes; left uncollapsed it would dominate a quarter's
    statistics and distort least-squares fits. The gap is RELATIVE to the
    median sampling interval (and capped absolutely): a uniformly dense
    series must not collapse wholesale.
    """
    n = len(ts)
    if n < 3:
        return ts, vs
    gaps = [ts[i + 1] - ts[i] for i in range(n - 1) if ts[i + 1] - ts[i] > 0]
    if not gaps:
        return ts, vs
    med_gap = median(gaps)
    if med_gap is None or med_gap <= 0:
        return ts, vs
    burst_gap = min(BURST_GAP, med_gap / 5.0)
    out_t, out_v = [], []
    i = 0
    while i < n:
        j = i
        while j + 1 < n and ts[j + 1] - ts[j] < burst_gap:
            j += 1
        out_t.append(median(ts[i:j + 1]))
        out_v.append(median(vs[i:j + 1]))
        i = j + 1
    return out_t, out_v


def bin_levels(ts, vs, nbins=8):
    """Equal-count bins; returns list of (t_mid, p75_level, count)."""
    n = len(ts)
    out = []
    for b in range(nbins):
        lo = b * n // nbins
        hi = (b + 1) * n // nbins
        if hi <= lo:
            continue
        out.append(((ts[lo] + ts[hi - 1]) / 2.0, p75(vs[lo:hi]), hi - lo))
    return out


def find_rise_onset(ct, cv, baseline):
    """Earliest index k where the level departs from baseline and STAYS up.

    The SCAN_W readings from k sit above baseline * ONSET_THR and the next
    SCAN_W readings are still above it (persistence: a noise blip or a
    brief transient reverts, a real departure does not). Also requires a
    modest upward jump from the immediately preceding window. Returns
    (onset_time, k) or (None, None). The onset is the midpoint between the
    last pre-departure reading and the first post-departure reading.
    """
    n = len(ct)
    w = SCAN_W
    if n < 3 * w:
        return None, None
    thr = baseline * ONSET_THR
    for k in range(w, n - 2 * w + 1):
        before = median(cv[k - w:k])
        after = median(cv[k:k + w])
        persist = median(cv[k + w:k + 2 * w])
        if before is None or after is None or persist is None:
            continue
        if after >= thr and persist >= thr and after >= before * 1.05:
            return (ct[k - 1] + ct[k]) / 2.0, k
    return None, None


def find_spike_onset(ct, cv, baseline):
    """Earliest index k where the level jumps above the spike threshold.

    No persistence requirement (a spike recovers by definition); the
    caller verifies elevation and recovery separately. Returns
    (onset_time, k) or (None, None).
    """
    n = len(ct)
    w = SCAN_W
    if n < 2 * w:
        return None, None
    thr = baseline * SPIKE_THR
    cap = baseline * 1.30
    for k in range(w, n - w + 1):
        before = median(cv[k - w:k])
        after = median(cv[k:k + w])
        if before is None or after is None:
            continue
        if before <= cap and after >= thr and after >= before * 1.10:
            return (ct[k - 1] + ct[k]) / 2.0, k
    return None, None


def find_spike_onset_walkback(ct, cv):
    """Spike onset by walking backward from the peak.

    A window-median threshold cannot be set reliably on bimodal data (the
    normal high operating level can sit above any fixed multiple of a
    mix-dependent baseline). Instead, take the global peak, estimate a
    local baseline from the readings safely before it, and walk backward
    until two consecutive readings sit at that baseline. The onset is the
    midpoint between the last baseline reading and the first elevated one.
    Returns (onset_time, k, baseline) or (None, None, None).
    """
    n = len(ct)
    if n < 10:
        return None, None, None
    peak_idx = max(range(n), key=lambda i: cv[i])
    # Local baseline: the UPPER level (p75) of the 10 readings ending 12
    # readings before the peak (safely before the spike's rising edge).
    # A median would sit between the two operating levels on bimodal data
    # and put the threshold at the normal high level itself.
    hi = max(1, peak_idx - 12)
    lo = max(0, hi - 10)
    if hi - lo < 3:
        lo, hi = 0, min(10, n)
    baseline = p75(cv[lo:hi])
    if baseline is None or baseline <= 0:
        return None, None, None
    thr = baseline * SPIKE_WB_MULT
    # Walk backward from the peak. Stop at two consecutive baseline
    # readings (a single dip inside the spike must not stop the walk).
    # The elevation starts just after that baseline pair.
    j = peak_idx
    consec_low = 0
    start = 0
    while j >= 0:
        if cv[j] <= thr:
            consec_low += 1
            if consec_low >= 2:
                start = j + 2
                break
        else:
            consec_low = 0
        j -= 1
    else:
        start = 0
    if start > peak_idx:
        return None, None, None
    if start == 0:
        return ct[0], 0, baseline
    return (ct[start - 1] + ct[start]) / 2.0, start, baseline


def _prefix_sums(ts, vs):
    n = len(ts)
    pt = [0.0] * (n + 1)
    pv = [0.0] * (n + 1)
    ptt = [0.0] * (n + 1)
    ptv = [0.0] * (n + 1)
    pvv = [0.0] * (n + 1)
    for i in range(n):
        t, v = ts[i], vs[i]
        pt[i + 1] = pt[i] + t
        pv[i + 1] = pv[i] + v
        ptt[i + 1] = ptt[i] + t * t
        ptv[i + 1] = ptv[i] + t * v
        pvv[i + 1] = pvv[i] + v * v
    return pt, pv, ptt, ptv, pvv


def _sse_const(P, i, j):
    _pt, pv, _ptt, _ptv, pvv = P
    n = j - i
    if n < 1:
        return 0.0
    Sv = pv[j] - pv[i]
    Svv = pvv[j] - pvv[i]
    return max(Svv - Sv * Sv / n, 0.0)


def _sse_line(P, i, j):
    pt, pv, ptt, ptv, pvv = P
    n = j - i
    if n < 2:
        return 0.0
    St = pt[j] - pt[i]
    Sv = pv[j] - pv[i]
    Stt = ptt[j] - ptt[i]
    Stv = ptv[j] - ptv[i]
    Svv = pvv[j] - pvv[i]
    den = n * Stt - St * St
    if den <= 0:
        return max(Svv - Sv * Sv / n, 0.0)
    b = (n * Stv - St * Sv) / den
    a = (Sv - b * St) / n
    return max(Svv - a * Sv - b * Stv, 0.0)


def changepoint_onset(ct, cv):
    """Flat-before + linear-after changepoint. Returns (onset_time, k).

    Fits a constant to the readings before the split and a line to the
    readings after it, and takes the split minimising total squared error.
    This finds where a gradual rise begins even when the baseline drifts
    slowly beforehand (a level threshold would fire on the drift). Used
    only to refine a sustained rise's onset.
    """
    n = len(ct)
    if n < 12:
        return None, None
    P = _prefix_sums(ct, cv)
    best_k, best = None, float("inf")
    for k in range(MIN_PRE_COUNT, n - MIN_POST_COUNT + 1):
        s = _sse_const(P, 0, k) + _sse_line(P, k, n)
        if s < best:
            best, best_k = s, k
    if best_k is None:
        return None, None
    return (ct[best_k - 1] + ct[best_k]) / 2.0, best_k


def post_level_ratio(ct, cv, onset_time):
    """p75 of late post-onset window / p75 of early post-onset window.

    The early window starts 15% into the post-onset span (past any finite
    ramp) and the late window covers the final 20% of the span.
    """
    t_end = ct[-1]
    span = t_end - onset_time
    if span <= 0:
        return 1.0
    early_vals = [v for t, v in zip(ct, cv)
                  if onset_time + 0.15 * span <= t < onset_time + 0.35 * span]
    late_vals = [v for t, v in zip(ct, cv)
                 if t >= onset_time + 0.80 * span]
    if len(early_vals) < 3 or len(late_vals) < 3:
        return 1.0
    e = p75(early_vals)
    l = p75(late_vals)
    if e is None or l is None or e <= 0:
        return 1.0
    return l / e


def confirm_change(ct, onset_time, last_active_t):
    """Confirmed-change requirements from the brief.

    >=6 clean readings strictly before onset spanning >=10 days, and >=7
    clean readings at/after onset spanning >=14 days (span measured from
    the onset midpoint to the last active reading).
    """
    pre = [t for t in ct if t < onset_time]
    if len(pre) < MIN_PRE_COUNT:
        return False
    if pre[-1] - pre[0] < MIN_PRE_SPAN:
        return False
    post = [t for t in ct if t >= onset_time]
    if len(post) < MIN_POST_COUNT:
        return False
    if last_active_t - onset_time < MIN_POST_SPAN:
        return False
    return True


def is_restart_transient(ct, onset_idx):
    """True when the departure follows an inactive gap.

    A restart transient rises right after the machine comes back from an
    inactive period (a long gap with no active readings). A gap much wider
    than the usual sampling interval just before the departure marks it.
    """
    if onset_idx <= 0 or onset_idx >= len(ct):
        return False
    gaps = [ct[i + 1] - ct[i] for i in range(len(ct) - 1)]
    gaps = [g for g in gaps if g > 0]
    if not gaps:
        return False
    med_gap = median(gaps)
    if med_gap is None or med_gap <= 0:
        return False
    gap_before = ct[onset_idx] - ct[onset_idx - 1]
    return gap_before > GAP_FACTOR * med_gap


def _ratio(early, late):
    if early is None or late is None or early <= 0:
        return 1.0
    return late / early


def check_rule_c(ct, cv, baseline, last_active_t):
    """Rule C: a clear upward departure only at the very end.

    Returns True when the tail holds 2-5 elevated readings (after
    excluding glitches) whose span from the departure midpoint to the last
    active reading is under 7 days. A restart transient (departure right
    after an inactive gap), a return to an earlier high regime, or a lone
    glitch does NOT trigger C.
    """
    n = len(ct)
    if n < 3 or baseline is None or baseline <= 0:
        return False
    # Elevated tail: run of readings >= baseline * 1.3 at the very end.
    thr = baseline * 1.30
    tail_start = n
    while tail_start > 0 and cv[tail_start - 1] >= thr:
        tail_start -= 1
    tail_count = n - tail_start
    if tail_count < 2 or tail_count > RULE_C_MAX_TAIL:
        return False
    if tail_start == 0:
        return False
    # The tail must be a CLEAR departure, not borderline noise.
    tail_level = median(cv[tail_start:])
    if tail_level is None or tail_level < baseline * 1.40:
        return False
    # Span from the departure midpoint to the last active reading.
    onset_mid = (ct[tail_start - 1] + ct[tail_start]) / 2.0
    if last_active_t - onset_mid >= RULE_C_MAX_SPAN:
        return False
    # Not a restart transient: no inactive gap just before the tail.
    gaps = [ct[i + 1] - ct[i] for i in range(n - 1)]
    gaps = [g for g in gaps if g > 0]
    if gaps:
        med_gap = median(gaps)
        if med_gap is not None and med_gap > 0:
            gap_before = ct[tail_start] - ct[tail_start - 1]
            if gap_before > GAP_FACTOR * med_gap:
                return False
    # Not a return to an earlier high regime: the tail level must not have
    # appeared earlier in the series.
    earlier = cv[:tail_start]
    if earlier:
        earlier_high = max(earlier)
        if tail_level <= earlier_high * 1.20:
            return False
    return True


def classify(ts, vs):
    """Return (label, onset_time). onset_time is None for non-change labels."""
    n = len(ts)
    if n == 0:
        return "insufficient_data", None
    # Pair, sort by time, truncate to the shorter array defensively.
    pairs = sorted(zip(ts, vs))
    ts = [p[0] for p in pairs]
    vs = [p[1] for p in pairs]

    # --- Active readings -------------------------------------------------
    h = p75(vs)
    if h is None or h <= 0:
        active_idx = list(range(n))
    else:
        thr = h / ACTIVE_DIVISOR
        active_idx = [i for i, v in enumerate(vs) if v > thr]
        if len(active_idx) < 4:
            active_idx = list(range(n))
    a_ts = [ts[i] for i in active_idx]
    a_vs = [vs[i] for i in active_idx]
    na = len(a_ts)
    last_active_t = a_ts[-1]

    # --- Rules A / B (active set, glitches kept for counting) ------------
    if na < MIN_ACTIVE:
        return "insufficient_data", None
    if a_ts[-1] - a_ts[0] < MIN_ACTIVE_SPAN:
        return "insufficient_data", None

    # --- Glitch removal + burst collapsing (trend fitting only) ----------
    ct, cv = remove_glitches(a_ts, a_vs)
    ct, cv = collapse_bursts(ct, cv)
    nc = len(ct)
    if nc < MIN_ACTIVE:
        return "insufficient_data", None

    # --- Quarter percentiles (first vs last quarter of clean readings) ---
    q = max(5, nc // 4)
    early_vals = sorted(cv[:q])
    late_vals = sorted(cv[-q:])
    early_p25 = percentile(early_vals, 0.25)
    early_med = percentile(early_vals, 0.50)
    early_p75 = percentile(early_vals, 0.75)
    late_p25 = percentile(late_vals, 0.25)
    late_med = percentile(late_vals, 0.50)
    late_p75 = percentile(late_vals, 0.75)
    if early_med is None or late_med is None or early_med <= 0:
        return "insufficient_data", None

    # --- Spike first: transient elevation that recovers ------------------
    # Upper-envelope baseline: the upper operating level of each end
    # (median of the values above that quarter's median), taking the lower
    # end. A raw p75 is mix-dependent on bimodal data: a quarter dominated
    # by the low level has a p75 below the true high level, which would let
    # ordinary high readings trigger a false spike onset.
    def _upper_level(vals, med):
        above = [v for v in vals if v > med]
        if not above:
            return None
        return median(above)

    early_upper = _upper_level(cv[:q], early_med)
    late_upper = _upper_level(cv[-q:], late_med)
    if early_upper is not None and late_upper is not None:
        spike_base = min(early_upper, late_upper)
    else:
        spike_base = None
    if spike_base is not None and spike_base > 0:
        bins = bin_levels(ct, cv, 8)
        max_bin = max(b[1] for b in bins)
        if max_bin / spike_base >= SPIKE_RATIO:
            onset_time, onset_idx, wb_base = find_spike_onset_walkback(
                ct, cv)
            if onset_time is not None and wb_base is not None:
                # Verify elevation AND recovery in the post-onset group,
                # against the walk-backward local baseline. The elevation
                # is the CONTIGUOUS run starting at the onset (ending at
                # two consecutive baseline readings): a global threshold
                # would also catch ordinary high operating-level readings
                # later in the series and pretend the spike never ended.
                thr = wb_base * SPIKE_WB_MULT
                elev_end = onset_idx
                consec_low = 0
                jj = onset_idx
                while jj < len(ct):
                    if cv[jj] <= thr:
                        consec_low += 1
                        if consec_low >= 2:
                            break
                    else:
                        consec_low = 0
                        elev_end = jj
                    jj += 1
                elev = [(ct[i], cv[i])
                        for i in range(onset_idx, elev_end + 1)]
                if len(elev) >= 2 and elev[-1][0] - elev[0][0] >= 1.0:
                    last_elev_t = elev[-1][0]
                    recovered = [v for t, v in zip(ct, cv)
                                 if t > last_elev_t and v <= wb_base * 1.15]
                    if len(recovered) >= 3:
                        if confirm_change(ct, onset_time, last_active_t):
                            return "spike_recovery", onset_time
                        return "insufficient_data", None

    # --- Net rise: p25 AND median must both move up ----------------------
    # A recurring operating level can lift the upper envelope alone, so the
    # p75 is deliberately not part of this test.
    r_p25 = _ratio(early_p25, late_p25)
    r_med = _ratio(early_med, late_med)
    if min(r_p25, r_med) >= CHANGE_RATIO:
        baseline = early_med
        onset_time, onset_idx = find_rise_onset(ct, cv, baseline)
        if onset_time is None:
            # No clean departure found; fall back to the changepoint.
            onset_time, onset_idx = changepoint_onset(ct, cv)
            if onset_time is None:
                return "no_change", None
        # Confirmed-change check.
        if not confirm_change(ct, onset_time, last_active_t):
            # Unconfirmed tail departure. A restart transient after an
            # inactive gap is a temporary effect -> no_change; anything
            # else is rule C / ambiguous -> insufficient_data.
            if is_restart_transient(ct, onset_idx):
                return "no_change", None
            return "insufficient_data", None
        # Step vs sustained rise: does the post-onset level keep climbing?
        if post_level_ratio(ct, cv, onset_time) >= RISE_RATIO:
            # Sustained rise: refine the onset with the changepoint, which
            # is robust to the slow baseline drift that fools a threshold.
            cp_time, cp_idx = changepoint_onset(ct, cv)
            if cp_time is not None and confirm_change(ct, cp_time,
                                                       last_active_t):
                onset_time, onset_idx = cp_time, cp_idx
            return "sustained_rise", onset_time
        return "step_stable", onset_time

    # No confirmed change. A clear upward departure only at the very end
    # is rule C (insufficient_data), not no_change.
    if check_rule_c(ct, cv, early_med, last_active_t):
        return "insufficient_data", None

    return "no_change", None


def process_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as f:
        data = json.loads(f.read())
    ts = [float(x) for x in data["timestamps"]]
    vs = [float(x) for x in data["values"]]
    label, onset = classify(ts, vs)
    out = {"label": label, "onset_time": onset}
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(out) + "\n")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        process_file(os.path.join(in_dir, name),
                     os.path.join(out_dir, stem + ".out"))


if __name__ == "__main__":
    main()
