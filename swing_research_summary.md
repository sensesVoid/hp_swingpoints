# Swing Point Research: Summary & Conclusions

**Cross-asset analysis of high-probability reversal swings using ATR-thresholded ZigZag detection and triple-barrier labeling across Gold (XAUUSD), BTC, and EURUSD.**

---

## Data Scope

| Metric | Value |
|---|---|
| Instruments | Gold, BTC, EURUSD |
| Timeframe | M1 (1-minute bars) |
| Date range | 2019-12-31 to 2026-07-27 |
| Total bars | ~8M across 3 instruments |
| Intraday gaps >5min | Gold: 40 anomalous / BTC: 352 / EURUSD: 74 |

---

## Methodology

**Swing Detection**: ATR-thresholded ZigZag with `k = 2.0`. Validated via k-sweep on Gold — pivot count and swing duration change monotonically with k, confirming the detector behaves correctly. Average swing duration: ~23 min.

**Labeling**: Triple-barrier approach with `m = 4.0`. A swing is "real" if price reaches m × ATR beyond the pivot in the reversal direction; "fake" if price makes a new extreme past the pivot itself first. The `m=4.0` parameter was validated by m-sweep on Gold — producing a genuine informative split rather than a tautology.

---

## Core Results

### Overall Real/Fake Split

| Label | Count | % |
|---|---|---|
| Real | 303,053 | 58.5% |
| Fake | 214,513 | 41.4% |
| Unresolved | 86 | <0.1% |

**517,652 total pivots** across all three instruments.

### Split by Instrument

| Instrument | Real | Fake | Real % |
|---|---|---|---|
| Gold | 86,991 | 62,803 | 58.1% |
| BTC | 114,828 | 83,297 | 57.9% |
| EURUSD | 101,234 | 68,413 | 59.7% |

The split is remarkably consistent across all three instruments (58-60% real, 40-42% fake) despite very different volatility profiles — evidence the parameters generalize rather than overfit to Gold.

### Resolution Speed

Median bars to resolve:
- **Real swings**: 13.0 bars (~13 min)
- **Fake swings**: 17.0 bars (~17 min)

Real swings resolve faster — a meaningful signal for timing.

---

## Forward Travel Distance: The Key Finding

The gap in net displacement between real and fake swings **widens monotonically with time**:

| Horizon | Real (ATR) | Fake (ATR) | Gap |
|---|---|---|---|
| 10 bars | +3.18 | +1.14 | 2.05 |
| 25 bars | +4.15 | +0.03 | 4.12 |
| 50 bars | +4.43 | -0.38 | 4.80 |
| 100 bars | +4.48 | -0.44 | 4.92 |
| 200 bars | +4.50 | -0.48 | 4.98 |

Fake swings' net displacement turns **negative** over time (the prior trend reasserts itself), while real swings' gains hold. This is the strongest evidence that the labeling captures genuine, durable reversal behavior.

---

## Feature Analysis

### XGBoost Feature Importance (real vs. fake classification)

| Feature | Importance |
|---|---|
| MFE at 50 bars | 0.644 |
| MAE at 50 bars | 0.267 |
| Net at 50 bars | 0.078 |
| All others (12 features) | <0.003 combined |

Post-formation travel distance metrics alone drive 99% of predictive power. Pivot-candle characteristics and pre-formation confluence features contribute negligible independent information.

### Statistical Significance (Mann-Whitney U, Benjamini-Hochberg corrected)

**Large effect size (|r| >= 0.5) — practically meaningful:**
- MFE at 50b (|r|: 0.78-0.80)
- MAE at 50b (|r|: 0.69-0.72)
- Net at 50b (|r|: 0.54-0.58)

**Statistically significant but negligible effect size (|r| < 0.1) — not worth acting on:**
- Volume spike ratio
- ATR expansion ratio
- Retracement %
- Distance from round number
- Momentum deceleration ratio

**Not significant — no detectable difference:**
- Bars since prior pivot
- Wick-to-body ratio
- Prior leg size ATR
- HTF trend alignment (for BTC, EURUSD)

---

## Conclusions

1. **The methodology works.** The ATR-thresholded ZigZag detector combined with triple-barrier labeling produces a meaningful distinction between real reversal swings and fake ones, validated across three unrelated asset classes.

2. **Forward travel distance is the signal.** The only features with practically meaningful predictive power are post-formation MFE, MAE, and net displacement at 50+ bars. Candle-level features and pre-formation confluence metrics add negligible value.

3. **Real swings sustain; fake swings reverse.** The net displacement gap grows from ~2 ATR at 10 bars to ~5 ATR at 200 bars, with fake swings eventually moving against the reversal direction entirely.

4. **The framework generalizes.** Consistent 58-60% / 40-42% real/fake split across Gold, BTC, and EURUSD indicates the chosen parameters (k=2.0, m=4.0) are robust, not overfit.

5. **Next steps.** These validated results provide a strong basis for out-of-sample validation and live/backtested trading application of the signal.
