[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/kuroro0125/makefun-vibration-trend/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/kuroro0125/makefun-vibration-trend/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

# Vibration Trend Classifier

Classifies an irregularly sampled vibration series and estimates when its
baseline changed. Built for make.fun's
[Vibration Trend Classification and Onset Estimation](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
bounty ($20, winner takes all).

## Run

`main.py` reads one JSON line `{"timestamps": [...], "values": [...]}` from
a `.in` file in `MAKEFUN_INPUT_DIR` (default `/input`) and writes one JSON
line `{"label": ..., "onset_time": ...}` to the matching `.out` file in
`MAKEFUN_OUTPUT_DIR` (default `/output`). Python 3.13, standard library
only, no network.

```sh
MAKEFUN_INPUT_DIR=./in MAKEFUN_OUTPUT_DIR=./out python3 main.py
```

## Labels

- `sustained_rise` — the baseline keeps rising through the end (linear,
  accelerating, two-stage, or slowing).
- `step_stable` — the baseline moves to a persistent higher plateau
  (abrupt, across a gap, or along a finite ramp).
- `spike_recovery` — a genuine multi-reading, multi-day elevation that
  peaks and then recovers toward the earlier baseline.
- `no_change` — the baseline stays essentially unchanged; temporary
  effects alone (restart transients, glitches, cycles) do not count.
- `insufficient_data` — fewer than 15 active readings, an active span
  under 14 days, or only a short elevated tail at the very end.

## Method

All analysis happens in log10 amplitude space, where the generator's
multiplicative noise and level changes are additive:

1. **Floor separation.** Inactive periods log low "floor" readings. The
   floor is the tight cluster of very low values separated from the
   active values by the largest gap in the sorted log values, accepted
   only when the gap is wide and the lower cluster is a low absolute
   level — so a genuine low baseline is never mistaken for floor.
2. **Glitch removal.** Isolated single readings far from both neighbours
   are excluded from fitting (they still count as active readings for
   the insufficient-data rules).
3. **Insufficient-data rules first.** Rules A (too few active readings)
   and B (active span too short) take precedence over shape; rule C
   (a short elevated tail only) is checked before any change is
   confirmed.
4. **Segmentation.** Binary segmentation on prefix sums finds
   piecewise-constant levels, validated with window medians so
   daily/weekly cycles do not fake a change. Short bumps between
   agreeing neighbours (restart transients) are merged away.
5. **Classification from the segment levels.** A middle elevation with
   recovery is a spike; a flat, one-transition, flat shape is a step;
   levels still climbing at the end (or rising before the jump too)
   are a sustained rise. Onsets come from the segment boundary for
   sharp transitions and from a running-median crossing of the early
   baseline for gradual rises.

## Verification

- All 8 public dev examples pass the kit's own checker (labels and
  onset within tolerance): 8/8, 100/100 dev points.
- A 14-case synthetic suite built to mirror the brief (linear and
  two-stage rises, abrupt/ramp steps, flat-topped spikes, transients,
  cycles, floor stretches, and all three insufficient-data rules)
  passes 14/14.
- A 30,000-reading input (the brief's maximum) runs in ~0.23 s,
  well inside the 1.2 s per-case cap.

## License

MIT. See [LICENSE](LICENSE).
