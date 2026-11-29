# Vibration Trend Classification and Onset Estimation

Entry for the make.fun bounty
"Vibration Trend Classification and Onset Estimation"
(`u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08`).

## What it does

`main.py` (Python 3.13, standard library only) reads one JSON line per
case from `MAKEFUN_INPUT_DIR` (default `/input`):

```json
{"timestamps": [...], "values": [...]}
```

and writes one JSON line per case to `MAKEFUN_OUTPUT_DIR` (default
`/output`):

```json
{"label": "<one of five labels>", "onset_time": <number or null>}
```

Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data`. `onset_time` is the midpoint between the last
pre-change and first post-change readings for a change, and `null`
otherwise.

## Method

1. **Active readings** — values above H/10, where H is the 75th
   percentile of all values. This drops the low "inactive floor" readings
   a sensor logs while the machine is off.
2. **Rules A/B** — fewer than 15 active readings, or an active span
   under 14 days, is `insufficient_data` (glitches kept for counting).
3. **Glitch removal** — isolated single readings more than 4x from the
   median of their neighbours, with no neighbour at a similar level, are
   removed for trend fitting only. Recurring operating levels are never
   removed. Dense bursts (many readings within a tiny fraction of the
   median sampling interval) collapse to a single median point.
4. **Shape** — a transient elevation far above the upper envelope that
   recovers is checked first (`spike_recovery`, onset found by walking
   backward from the peak to the last baseline reading). Otherwise a net
   rise is tested on the first vs last quarter using p25 and median (a
   recurring operating level can lift the upper envelope alone, so the
   p75 is not used here). A net rise is split into `step_stable` vs
   `sustained_rise` by whether the post-onset level keeps climbing; a
   sustained rise gets its onset refined by a flat+linear changepoint,
   which is robust to the slow baseline drift that fools a level
   threshold.
5. **Confirmation** — a change is only confirmed with >=6 clean readings
   strictly before onset spanning >=10 days and >=7 at/after onset
   spanning >=14 days. An unconfirmed tail departure is
   `insufficient_data` (rule C), unless it follows an inactive gap, in
   which case it is a restart transient and the series is `no_change`.

Deterministic: no wall clock, no randomness, no network, no model calls.

## Verification

Passes all 8 provided dev examples (checked with the kit's reference
checker), plus synthetic rule-A/B/C, restart-transient, step, sustained
rise, spike, no-change, and 30,000-reading cases (0.3 s per case, under
the 1.2 s cap).
