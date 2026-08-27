# src/swing_lib.py

import pandas as pd
import numpy as np

#Swing Detection: ATR-Thresholded ZigZag

def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean().astype("float32")


def detect_zigzag_swings(df: pd.DataFrame, atr: pd.Series, k: float = 2.0) -> pd.DataFrame:
    """ATR-thresholded ZigZag. Confirms a pivot once price moves k*ATR
    away from the running extreme, in the opposite direction."""
    pivots = []
    running_extreme = df["close"].iloc[0]
    running_extreme_time = df.index[0]
    direction = None

    closes = df["close"].values
    times = df.index
    atr_vals = atr.values

    for i in range(1, len(df)):
        price = closes[i]
        a = atr_vals[i]
        if np.isnan(a):
            continue

        if direction is None:
            if price > running_extreme:
                running_extreme, running_extreme_time, direction = price, times[i], "up"
            elif price < running_extreme:
                running_extreme, running_extreme_time, direction = price, times[i], "down"
            continue

        if direction == "up":
            if price > running_extreme:
                running_extreme, running_extreme_time = price, times[i]
            elif running_extreme - price >= k * a:
                pivots.append({"pivot_time": running_extreme_time, "pivot_price": running_extreme, "pivot_type": "high"})
                direction = "down"
                running_extreme, running_extreme_time = price, times[i]
        else:
            if price < running_extreme:
                running_extreme, running_extreme_time = price, times[i]
            elif price - running_extreme >= k * a:
                pivots.append({"pivot_time": running_extreme_time, "pivot_price": running_extreme, "pivot_type": "low"})
                direction = "up"
                running_extreme, running_extreme_time = price, times[i]

    pivots_df = pd.DataFrame(pivots)
    if len(pivots_df):
        pivots_df["bars_to_form"] = pivots_df["pivot_time"].diff().dt.total_seconds().div(60).fillna(0)
    return pivots_df

#Swing Labaling: Fake Vs Real Swings

def label_swings(df: pd.DataFrame, pivots: pd.DataFrame, atr: pd.Series,
                  m: float = 4.0, max_lookforward: int = 500) -> pd.DataFrame:
    """
    real       = price reaches m*ATR beyond the pivot in the reversal direction first
    fake       = price makes a new extreme past the pivot itself before that
    unresolved = neither happened within max_lookforward bars
    """
    closes_arr = df["close"].to_numpy()
    times_arr = df.index.to_numpy()
    atr_at = atr.reindex(df.index)

    results = []
    for _, row in pivots.iterrows():
        pivot_time = row["pivot_time"]
        pivot_price = row["pivot_price"]
        pivot_type = row["pivot_type"]

        a = atr_at.get(pivot_time, np.nan)
        if np.isnan(a):
            continue

        direction = 1 if pivot_type == "low" else -1
        reversal_target = pivot_price + direction * m * a
        invalidation_level = pivot_price

        pos = times_arr.searchsorted(np.datetime64(pivot_time), side="right")
        window = closes_arr[pos:pos + max_lookforward]

        label = "unresolved"
        bars_to_resolve = np.nan

        if direction == 1:
            hit_target_mask = window >= reversal_target
            hit_invalid_mask = window < invalidation_level
        else:
            hit_target_mask = window <= reversal_target
            hit_invalid_mask = window > invalidation_level

        target_idx = np.argmax(hit_target_mask) if hit_target_mask.any() else None
        invalid_idx = np.argmax(hit_invalid_mask) if hit_invalid_mask.any() else None

        if target_idx is not None and (invalid_idx is None or target_idx <= invalid_idx):
            label, bars_to_resolve = "real", int(target_idx) + 1
        elif invalid_idx is not None:
            label, bars_to_resolve = "fake", int(invalid_idx) + 1

        results.append({
            "pivot_time": pivot_time, "pivot_price": pivot_price, "pivot_type": pivot_type,
            "label": label, "bars_to_resolve": bars_to_resolve, "atr_at_pivot": a,
        })

    return pd.DataFrame(results)

#Engineer Features
def engineer_features(df: pd.DataFrame, labels: pd.DataFrame, atr: pd.Series) -> pd.DataFrame:
    feats = labels.copy()
    vol_avg20 = df["tick_volume"].rolling(20).mean()
    atr_avg100 = atr.rolling(100).mean()

    vol_spike, atr_expansion, wick_ratio = [], [], []
    for t in feats["pivot_time"]:
        if t not in df.index:
            vol_spike.append(np.nan); atr_expansion.append(np.nan); wick_ratio.append(np.nan)
            continue
        row = df.loc[t]
        v_avg = vol_avg20.get(t, np.nan)
        a_avg = atr_avg100.get(t, np.nan)
        vol_spike.append(row["tick_volume"] / v_avg if v_avg and v_avg > 0 else np.nan)
        a_now = atr.get(t, np.nan)
        atr_expansion.append(a_now / a_avg if a_avg and a_avg > 0 else np.nan)
        body = abs(row["close"] - row["open"])
        wick = (row["high"] - row["low"]) - body
        wick_ratio.append(wick / body if body > 0 else np.nan)

    feats["volume_spike_ratio"] = vol_spike
    feats["atr_expansion_ratio"] = atr_expansion
    feats["wick_to_body_ratio"] = wick_ratio
    return feats

#pre-formation features

def add_preformation_features(df: pd.DataFrame, features: pd.DataFrame, atr: pd.Series,
                               round_number_increment: float, sma_period: int = 200) -> pd.DataFrame:
    out = features.sort_values("pivot_time").reset_index(drop=True).copy()

    prev1_price = out["pivot_price"].shift(1)
    prev2_price = out["pivot_price"].shift(2)
    prev1_time = out["pivot_time"].shift(1)
    a = out["atr_at_pivot"]

    prior_leg_range = (prev1_price - prev2_price).abs()
    current_retracement = (prev1_price - out["pivot_price"]).abs()
    out["retracement_pct"] = (current_retracement / prior_leg_range * 100).where(prior_leg_range > 0)

    out["bars_since_prior_pivot"] = (out["pivot_time"] - prev1_time).dt.total_seconds() / 60
    out["prior_leg_size_atr"] = (prior_leg_range / a).replace([np.inf, -np.inf], np.nan)

    nearest_round = (out["pivot_price"] / round_number_increment).round() * round_number_increment
    out["dist_from_round_number_atr"] = ((out["pivot_price"] - nearest_round).abs() / a).replace([np.inf, -np.inf], np.nan)

    closes_arr = df["close"].to_numpy()
    times_arr = df.index.to_numpy()
    sma = df["close"].rolling(sma_period).mean()

    decel_ratios, trend_alignment = [], []
    for _, row in out.iterrows():
        t = row["pivot_time"]
        pos = times_arr.searchsorted(np.datetime64(t), side="left")

        if pos >= 10:
            recent_velocity = abs(closes_arr[pos - 1] - closes_arr[pos - 5])
            prior_velocity = abs(closes_arr[pos - 5] - closes_arr[pos - 10])
            decel_ratios.append(recent_velocity / prior_velocity if prior_velocity > 0 else np.nan)
        else:
            decel_ratios.append(np.nan)

        sma_val = sma.get(t, np.nan)
        if not np.isnan(sma_val) and not np.isnan(row["atr_at_pivot"]) and row["atr_at_pivot"] > 0:
            trend_alignment.append((row["pivot_price"] - sma_val) / row["atr_at_pivot"])
        else:
            trend_alignment.append(np.nan)

    out["momentum_deceleration_ratio"] = decel_ratios
    out["htf_trend_alignment_atr"] = trend_alignment
    return out

#Post-formation features (The distance traveled by price after the pivot formation, measured in ATR multiples)

def measure_travel_distance(df: pd.DataFrame, features: pd.DataFrame, atr: pd.Series,
                             horizons=(10, 25, 50, 100, 200)) -> pd.DataFrame:
    closes_arr = df["close"].to_numpy()
    times_arr = df.index.to_numpy()
    max_h = max(horizons)

    out = features.copy()
    horizon_data = {h: {"mfe": [], "mae": [], "net": []} for h in horizons}

    for _, row in features.iterrows():
        t = row["pivot_time"]
        direction = 1 if row["pivot_type"] == "low" else -1
        a = row["atr_at_pivot"]
        pivot_price = row["pivot_price"]

        pos = times_arr.searchsorted(np.datetime64(t), side="right")
        full_window = closes_arr[pos:pos + max_h]

        if len(full_window) == 0 or np.isnan(a) or a == 0:
            for h in horizons:
                horizon_data[h]["mfe"].append(np.nan); horizon_data[h]["mae"].append(np.nan); horizon_data[h]["net"].append(np.nan)
            continue

        moves_full = (full_window - pivot_price) * direction
        for h in horizons:
            moves = moves_full[:h]
            if len(moves) == 0:
                horizon_data[h]["mfe"].append(np.nan); horizon_data[h]["mae"].append(np.nan); horizon_data[h]["net"].append(np.nan)
            else:
                horizon_data[h]["mfe"].append(moves.max() / a)
                horizon_data[h]["mae"].append(moves.min() / a)
                horizon_data[h]["net"].append(moves[-1] / a)

    for h in horizons:
        out[f"mfe_atr_{h}b"] = horizon_data[h]["mfe"]
        out[f"mae_atr_{h}b"] = horizon_data[h]["mae"]
        out[f"net_atr_{h}b"] = horizon_data[h]["net"]

    return out

##Additional indicators for feature engineering

def compute_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes a curated, non-redundant set of technical indicators on the full
    M1 series. Returns a DataFrame of indicator columns aligned to df's index,
    to be looked up per-pivot afterward (same pattern as compute_atr).
    """
    high, low, close = df["high"], df["low"], df["close"]
    ind = pd.DataFrame(index=df.index)

    # ── Parabolic SAR (trend-following stop/reversal mechanism) ──
    af, af_max, af_step = 0.02, 0.2, 0.02
    sar = np.zeros(len(df))
    trend_up = np.zeros(len(df), dtype=bool)
    ep = high.iloc[0]
    sar[0] = low.iloc[0]
    trend_up[0] = True
    accel = af
    for i in range(1, len(df)):
        prev_sar = sar[i-1]
        if trend_up[i-1]:
            sar[i] = prev_sar + accel * (ep - prev_sar)
            sar[i] = min(sar[i], low.iloc[i-1], low.iloc[i-2] if i >= 2 else low.iloc[i-1])
            if low.iloc[i] < sar[i]:
                trend_up[i] = False
                sar[i] = ep
                ep = low.iloc[i]
                accel = af
            else:
                trend_up[i] = True
                if high.iloc[i] > ep:
                    ep = high.iloc[i]
                    accel = min(accel + af_step, af_max)
        else:
            sar[i] = prev_sar + accel * (ep - prev_sar)
            sar[i] = max(sar[i], high.iloc[i-1], high.iloc[i-2] if i >= 2 else high.iloc[i-1])
            if high.iloc[i] > sar[i]:
                trend_up[i] = True
                sar[i] = ep
                ep = high.iloc[i]
                accel = af
            else:
                trend_up[i] = False
                if low.iloc[i] < ep:
                    ep = low.iloc[i]
                    accel = min(accel + af_step, af_max)
    ind["sar"] = sar
    ind["sar_trend_up"] = trend_up

    # ── RSI (momentum oscillator, bounded 0-100) ──
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss
    ind["rsi_14"] = 100 - (100 / (1 + rs))

    # ── Stochastic Oscillator (different formula than RSI — worth comparing) ──
    low_14 = low.rolling(14).min()
    high_14 = high.rolling(14).max()
    ind["stoch_k"] = 100 * (close - low_14) / (high_14 - low_14)

    # ── ADX (trend STRENGTH, not direction — distinct from htf_trend_alignment_atr) ──
    plus_dm = (high.diff()).clip(lower=0)
    minus_dm = (-low.diff()).clip(lower=0)
    plus_dm[(plus_dm < minus_dm)] = 0
    minus_dm[(minus_dm < plus_dm)] = 0
    tr = pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)
    atr14 = tr.rolling(14).mean()
    plus_di = 100 * (plus_dm.rolling(14).mean() / atr14)
    minus_di = 100 * (minus_dm.rolling(14).mean() / atr14)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di)
    ind["adx"] = dx.rolling(14).mean()

    # ── Bollinger Band %B (position within bands, not band width — avoids
    #    duplicating atr_expansion_ratio) ──
    sma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    upper_bb = sma20 + 2 * std20
    lower_bb = sma20 - 2 * std20
    ind["bb_percent_b"] = (close - lower_bb) / (upper_bb - lower_bb)

    # ── Fast Moving Average (20-period — a SHORTER timescale than the
    #    200-period SMA already tested in htf_trend_alignment_atr) ──
    ind["fast_ma_20"] = sma20
    ind["price_vs_fast_ma_atr"] = (close - sma20) / atr14

    return ind



