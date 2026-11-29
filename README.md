# Vibration Trend Classifier

[![Bounty](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![Rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/andikusumah78/vibration-trend-classifier-01/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![Reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/andikusumah78/vibration-trend-classifier-01/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Entry for make.fun's [Vibration Trend Classification and Onset Estimation](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08) bounty ($20 USDC).

A pure-stdlib Python classifier that reads vibration amplitude series
(`timestamps`, `values`) and labels each one `sustained_rise`,
`step_stable`, `spike_recovery`, `no_change` or `insufficient_data`, with an
estimated change onset time when there is one. It works in log space, so a
level ratio is a shift: it detects the low floor readings of inactive
periods, removes isolated glitches, segments the series into constant
levels, and tells a persistent step, a still-rising trend, and a spike that
recovers apart — including short spikes, steps across inactive gaps, and
tail-only departures that are too short to judge (rule C).

## Run

```sh
MAKEFUN_INPUT_DIR=/path/to/input MAKEFUN_OUTPUT_DIR=/path/to/output python3 main.py
```

Each `*.in` file (one JSON line: `{"timestamps": [...], "values": [...]}`)
produces a matching `*.out` file (one JSON line:
`{"label": ..., "onset_time": ...}`). Deterministic, no network, pure
Python 3.13 standard library.

## Referral

Built with make.fun — [try it yourself](https://make.fun/r/69w7r9cr).
