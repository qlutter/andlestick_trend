from __future__ import annotations

import argparse
import json
import logging
import math
import time
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import yfinance as yf


@dataclass(frozen=True)
class EngineConfig:
    ticker_file: str
    output_dir: str
    period: str = "6mo"
    lookback: int = 20
    recent_window: int = 5
    marubozu_threshold: float = 0.05
    doji_threshold: float = 0.10
    long_shadow_threshold: float = 0.40
    sleep_seconds: float = 0.15
    min_history_rows: int = 25


def parse_args() -> EngineConfig:
    parser = argparse.ArgumentParser(
        description="Candlestick Trend V1 - aggregation-based daily trend scoring engine"
    )
    parser.add_argument("--ticker-file", default="ticker.txt", help="Path to ticker.txt")
    parser.add_argument("--output-dir", default="results", help="Directory to write outputs")
    parser.add_argument("--period", default="6mo", help="Yahoo Finance history period, e.g. 6mo, 1y")
    parser.add_argument("--lookback", type=int, default=20, help="Rolling daily window size")
    parser.add_argument("--recent-window", type=int, default=5, help="Recent sub-window inside lookback")
    parser.add_argument(
        "--marubozu-threshold",
        type=float,
        default=0.05,
        help="Max upper/lower shadow ratio for marubozu-like candles",
    )
    parser.add_argument(
        "--doji-threshold",
        type=float,
        default=0.10,
        help="Max body/range ratio for doji candles",
    )
    parser.add_argument(
        "--long-shadow-threshold",
        type=float,
        default=0.40,
        help="Min shadow/range ratio for long upper/lower shadow candles",
    )
    parser.add_argument(
        "--sleep-seconds",
        type=float,
        default=0.15,
        help="Small pause between ticker downloads",
    )
    parser.add_argument(
        "--min-history-rows",
        type=int,
        default=25,
        help="Minimum rows required after cleaning to score a ticker",
    )

    args = parser.parse_args()
    if args.recent_window >= args.lookback:
        raise ValueError("recent-window must be smaller than lookback")
    if args.min_history_rows < args.lookback:
        raise ValueError("min-history-rows must be >= lookback")

    return EngineConfig(**vars(args))


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )


def ensure_dir(path: str | Path) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def clamp(value: float, lower: float = -1.0, upper: float = 1.0) -> float:
    return float(max(lower, min(upper, value)))


def safe_div(numerator: float, denominator: float, default: float = 0.0) -> float:
    if denominator is None or abs(float(denominator)) < 1e-12 or pd.isna(denominator):
        return default
    return float(numerator) / float(denominator)


def scale_centered(value: float, scale: float) -> float:
    if scale <= 0:
        return 0.0
    return clamp(float(value) / float(scale), -1.0, 1.0)


def logistic_score(raw_value: float) -> float:
    return round(float(50.0 + 50.0 * math.tanh(raw_value)), 2)


def alert_score(raw_value: float, center: float = 1.0, sharpness: float = 2.2) -> float:
    return round(float(100.0 / (1.0 + math.exp(-sharpness * (raw_value - center)))), 2)


def round_frame(df: pd.DataFrame, decimals: int = 4) -> pd.DataFrame:
    rounded = df.copy()
    numeric_cols = rounded.select_dtypes(include=[np.number]).columns
    rounded[numeric_cols] = rounded[numeric_cols].round(decimals)
    return rounded


def read_tickers(file_path: str | Path) -> list[str]:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Ticker file not found: {path}")

    tickers: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        cleaned = line.strip().upper()
        if not cleaned or cleaned.startswith("#"):
            continue
        tickers.append(cleaned)

    unique_tickers = list(dict.fromkeys(tickers))
    if not unique_tickers:
        raise ValueError("No tickers found in ticker file")
    return unique_tickers


def fetch_daily_history(ticker: str, period: str, sleep_seconds: float) -> pd.DataFrame:
    history = yf.Ticker(ticker).history(
        period=period,
        interval="1d",
        auto_adjust=False,
        actions=False,
    )
    if sleep_seconds > 0:
        time.sleep(sleep_seconds)

    if history.empty:
        raise ValueError("No history returned")

    history = history.reset_index()
    if "Date" not in history.columns and "Datetime" in history.columns:
        history = history.rename(columns={"Datetime": "Date"})

    required_cols = ["Date", "Open", "High", "Low", "Close", "Volume"]
    missing_cols = [c for c in required_cols if c not in history.columns]
    if missing_cols:
        raise ValueError(f"Missing OHLCV columns: {missing_cols}")

    history = history[required_cols].copy()
    history["Date"] = pd.to_datetime(history["Date"], errors="coerce").dt.tz_localize(None)
    history = history.dropna(subset=["Date", "Open", "High", "Low", "Close"])
    history = history.sort_values("Date").reset_index(drop=True)
    return history


def build_candle_features(
    history: pd.DataFrame,
    marubozu_threshold: float,
    doji_threshold: float,
    long_shadow_threshold: float,
) -> pd.DataFrame:
    df = history.copy()

    df["bull"] = (df["Close"] > df["Open"]).astype(int)
    df["bear"] = (df["Close"] < df["Open"]).astype(int)
    df["neutral"] = (df["Close"] == df["Open"]).astype(int)

    df["body"] = (df["Close"] - df["Open"]).abs()
    df["upper"] = df["High"] - df[["Open", "Close"]].max(axis=1)
    df["lower"] = df[["Open", "Close"]].min(axis=1) - df["Low"]
    df["range"] = (df["High"] - df["Low"]).clip(lower=0.0)
    df["upper"] = df["upper"].clip(lower=0.0)
    df["lower"] = df["lower"].clip(lower=0.0)

    denom = df["range"].replace(0.0, np.nan)
    df["body_ratio"] = (df["body"] / denom).fillna(0.0)
    df["upper_ratio"] = (df["upper"] / denom).fillna(0.0)
    df["lower_ratio"] = (df["lower"] / denom).fillna(0.0)
    df["close_location"] = ((df["Close"] - df["Low"]) / denom).fillna(0.5).clip(0.0, 1.0)

    df["marubozu"] = (
        (df["upper_ratio"] <= marubozu_threshold)
        & (df["lower_ratio"] <= marubozu_threshold)
        & (df["body_ratio"] >= max(0.0, 1.0 - (2 * marubozu_threshold)))
    ).astype(int)
    df["doji"] = (df["body_ratio"] <= doji_threshold).astype(int)
    df["long_upper"] = (df["upper_ratio"] >= long_shadow_threshold).astype(int)
    df["long_lower"] = (df["lower_ratio"] >= long_shadow_threshold).astype(int)
    df["close_near_high"] = (df["close_location"] >= 0.70).astype(int)
    df["close_near_low"] = (df["close_location"] <= 0.30).astype(int)
    df["pct_change"] = df["Close"].pct_change().fillna(0.0)
    df["date"] = df["Date"].dt.strftime("%Y-%m-%d")
    return df


def directional_share(window: pd.DataFrame, direction_col: str, signal_col: str) -> float:
    direction_count = int(window[direction_col].sum())
    if direction_count == 0:
        return 0.0
    return float(window.loc[window[direction_col] == 1, signal_col].mean())


def build_interpretation(metrics: dict[str, Any]) -> str:
    notes: list[str] = []

    if metrics["bullish_count"] > metrics["bearish_count"]:
        notes.append("양봉 수 우세")
    elif metrics["bearish_count"] > metrics["bullish_count"]:
        notes.append("음봉 수 우세")

    if metrics["bullish_body_sum"] > metrics["bearish_body_sum"] * 1.10:
        notes.append("양봉 몸통 합 우세")
    elif metrics["bearish_body_sum"] > metrics["bullish_body_sum"] * 1.10:
        notes.append("음봉 몸통 합 우세")

    if metrics["marubozu_bull_share"] >= 0.25:
        notes.append("무꼬리 양봉 비중 높음")
    if metrics["marubozu_bear_share"] >= 0.25:
        notes.append("무꼬리 음봉 비중 높음")

    if metrics["long_lower_bull_share"] - metrics["long_upper_bear_share"] >= 0.15:
        notes.append("아랫꼬리 지지 우위")
    elif metrics["long_upper_bear_share"] - metrics["long_lower_bull_share"] >= 0.15:
        notes.append("윗꼬리 매도압력 우위")

    if metrics["doji_ratio"] >= 0.20:
        notes.append("도지 증가")
    if metrics["avg_upper_ratio"] >= 0.32:
        notes.append("윗꼬리 부담")
    if metrics["avg_lower_ratio"] >= 0.32:
        notes.append("아랫꼬리 변동성 큼")

    if metrics["recent_body_ratio_delta"] <= -0.05:
        notes.append("최근 5봉 몸통 약화")
    elif metrics["recent_body_ratio_delta"] >= 0.05:
        notes.append("최근 5봉 몸통 강화")

    if metrics["recent_close_location_delta"] <= -0.08:
        notes.append("최근 종가 위치 약화")
    elif metrics["recent_close_location_delta"] >= 0.08:
        notes.append("최근 종가 위치 개선")

    if not notes:
        notes.append("중립적 캔들 구조")

    return " / ".join(notes[:4])


def classify_trend(net_score: float, up_score: float, down_score: float, reversal_watch_score: float) -> str:
    if up_score >= 72 and net_score >= 20:
        return "Strong Uptrend"
    if up_score >= 60 and net_score >= 8:
        return "Uptrend"
    if down_score >= 72 and net_score <= -20:
        return "Strong Downtrend"
    if down_score >= 60 and net_score <= -8:
        return "Downtrend"
    if reversal_watch_score >= 65:
        return "Transition / Reversal Watch"
    return "Sideways / Mixed"


def summarize_ticker(
    ticker: str,
    features: pd.DataFrame,
    config: EngineConfig,
) -> dict[str, Any]:
    if len(features) < config.min_history_rows:
        raise ValueError(
            f"Not enough clean rows ({len(features)}) for min-history-rows={config.min_history_rows}"
        )

    window = features.tail(config.lookback).copy()
    if len(window) < config.lookback:
        raise ValueError(f"Not enough rows ({len(window)}) for lookback={config.lookback}")

    prev = window.iloc[: config.lookback - config.recent_window].copy()
    recent = window.tail(config.recent_window).copy()
    if prev.empty:
        raise ValueError("Previous window is empty; recent-window is too large")

    latest = features.iloc[-1]

    bullish_count = int(window["bull"].sum())
    bearish_count = int(window["bear"].sum())

    bullish_body_sum = float(window.loc[window["bull"] == 1, "body"].sum())
    bearish_body_sum = float(window.loc[window["bear"] == 1, "body"].sum())

    bullish_ratio = safe_div(bullish_count, config.lookback)
    bearish_ratio = safe_div(bearish_count, config.lookback)

    avg_body_ratio = float(window["body_ratio"].mean())
    avg_upper_ratio = float(window["upper_ratio"].mean())
    avg_lower_ratio = float(window["lower_ratio"].mean())

    long_upper_bear_share = directional_share(window, "bear", "long_upper")
    long_lower_bull_share = directional_share(window, "bull", "long_lower")
    marubozu_bull_share = directional_share(window, "bull", "marubozu")
    marubozu_bear_share = directional_share(window, "bear", "marubozu")

    doji_ratio = float(window["doji"].mean())
    close_near_high_ratio = float(window["close_near_high"].mean())
    close_near_low_ratio = float(window["close_near_low"].mean())
    close_location_avg = float(window["close_location"].mean())

    recent_body_ratio_delta = float(recent["body_ratio"].mean() - prev["body_ratio"].mean())
    recent_upper_ratio_delta = float(recent["upper_ratio"].mean() - prev["upper_ratio"].mean())
    recent_lower_ratio_delta = float(recent["lower_ratio"].mean() - prev["lower_ratio"].mean())
    recent_close_location_delta = float(recent["close_location"].mean() - prev["close_location"].mean())

    count_edge = bullish_ratio - bearish_ratio
    body_edge = safe_div(
        bullish_body_sum - bearish_body_sum,
        bullish_body_sum + bearish_body_sum,
        default=0.0,
    )
    tail_edge = long_lower_bull_share - long_upper_bear_share
    marubozu_edge = marubozu_bull_share - marubozu_bear_share
    close_edge = close_near_high_ratio - close_near_low_ratio

    body_delta_scaled = scale_centered(recent_body_ratio_delta, 0.20)
    upper_delta_scaled = scale_centered(recent_upper_ratio_delta, 0.20)
    lower_delta_scaled = scale_centered(recent_lower_ratio_delta, 0.20)
    close_loc_delta_scaled = scale_centered(recent_close_location_delta, 0.25)

    doji_penalty = clamp(doji_ratio / 0.30, 0.0, 1.0)
    upper_shadow_penalty = clamp(avg_upper_ratio / 0.45, 0.0, 1.0)
    lower_shadow_penalty = clamp(avg_lower_ratio / 0.45, 0.0, 1.0)

    up_raw = (
        1.30 * count_edge
        + 1.75 * body_edge
        + 1.15 * tail_edge
        + 0.95 * marubozu_edge
        + 0.90 * close_edge
        + 0.70 * body_delta_scaled
        - 0.55 * max(0.0, upper_delta_scaled)
        + 0.55 * close_loc_delta_scaled
        - 0.95 * doji_penalty
        - 0.70 * upper_shadow_penalty
    )

    down_raw = (
        1.30 * (-count_edge)
        + 1.75 * (-body_edge)
        + 1.15 * (long_upper_bear_share - long_lower_bull_share)
        + 0.95 * (marubozu_bear_share - marubozu_bull_share)
        + 0.90 * (close_near_low_ratio - close_near_high_ratio)
        + 0.70 * (-body_delta_scaled)
        - 0.55 * max(0.0, lower_delta_scaled)
        + 0.55 * (-close_loc_delta_scaled)
        - 0.95 * doji_penalty
        - 0.70 * lower_shadow_penalty
    )

    preliminary_up_score = logistic_score(up_raw)
    preliminary_down_score = logistic_score(down_raw)
    prevailing_is_up = preliminary_up_score >= preliminary_down_score
    trend_context = clamp((max(preliminary_up_score, preliminary_down_score) - 55.0) / 45.0, 0.0, 1.0)

    if prevailing_is_up:
        reversal_raw = (
            0.85 * doji_penalty
            + 0.75 * upper_shadow_penalty
            + 0.60 * max(0.0, upper_delta_scaled)
            + 0.60 * max(0.0, -body_delta_scaled)
            + 0.60 * max(0.0, -close_loc_delta_scaled)
            + 0.35 * trend_context
        )
    else:
        reversal_raw = (
            0.85 * doji_penalty
            + 0.75 * lower_shadow_penalty
            + 0.60 * max(0.0, lower_delta_scaled)
            + 0.60 * max(0.0, -body_delta_scaled)
            + 0.60 * max(0.0, close_loc_delta_scaled)
            + 0.35 * trend_context
        )

    up_score = logistic_score(up_raw)
    down_score = logistic_score(down_raw)
    reversal_watch_score = alert_score(reversal_raw)
    net_trend_score = round(up_score - down_score, 2)

    result: dict[str, Any] = {
        "ticker": ticker,
        "window_start": str(window["Date"].iloc[0].date()),
        "window_end": str(window["Date"].iloc[-1].date()),
        "latest_date": str(latest["Date"].date()),
        "latest_close": float(latest["Close"]),
        "latest_body_ratio": float(latest["body_ratio"]),
        "latest_upper_ratio": float(latest["upper_ratio"]),
        "latest_lower_ratio": float(latest["lower_ratio"]),
        "latest_close_location": float(latest["close_location"]),
        "bullish_count": bullish_count,
        "bearish_count": bearish_count,
        "bullish_ratio": bullish_ratio,
        "bearish_ratio": bearish_ratio,
        "bullish_body_sum": bullish_body_sum,
        "bearish_body_sum": bearish_body_sum,
        "avg_body_ratio": avg_body_ratio,
        "avg_upper_ratio": avg_upper_ratio,
        "avg_lower_ratio": avg_lower_ratio,
        "long_upper_bear_share": long_upper_bear_share,
        "long_lower_bull_share": long_lower_bull_share,
        "marubozu_bull_share": marubozu_bull_share,
        "marubozu_bear_share": marubozu_bear_share,
        "doji_ratio": doji_ratio,
        "close_near_high_ratio": close_near_high_ratio,
        "close_near_low_ratio": close_near_low_ratio,
        "close_location_avg": close_location_avg,
        "recent_body_ratio_delta": recent_body_ratio_delta,
        "recent_upper_ratio_delta": recent_upper_ratio_delta,
        "recent_lower_ratio_delta": recent_lower_ratio_delta,
        "recent_close_location_delta": recent_close_location_delta,
        "up_raw": up_raw,
        "down_raw": down_raw,
        "up_score": up_score,
        "down_score": down_score,
        "net_trend_score": net_trend_score,
        "reversal_watch_score": reversal_watch_score,
    }

    result["trend_state"] = classify_trend(
        net_score=net_trend_score,
        up_score=up_score,
        down_score=down_score,
        reversal_watch_score=reversal_watch_score,
    )
    result["interpretation"] = build_interpretation(result)
    return result


def make_markdown_table(df: pd.DataFrame, columns: list[str]) -> str:
    if df.empty:
        return "_No data available._\n"

    table = df[columns].copy()
    table = round_frame(table, decimals=4)

    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |"
    rows = [header, separator]

    for _, row in table.iterrows():
        rendered: list[str] = []
        for col in columns:
            value = row[col]
            if pd.isna(value):
                rendered.append("")
            else:
                rendered.append(str(value))
        rows.append("| " + " | ".join(rendered) + " |")
    return "\n".join(rows) + "\n"


def write_outputs(
    summary_df: pd.DataFrame,
    failures_df: pd.DataFrame,
    output_dir: Path,
    config: EngineConfig,
) -> None:
    summary_sorted = summary_df.sort_values(
        by=["net_trend_score", "up_score"], ascending=[False, False]
    ).reset_index(drop=True)
    down_sorted = summary_df.sort_values(
        by=["net_trend_score", "down_score"], ascending=[True, False]
    ).reset_index(drop=True)
    reversal_sorted = summary_df.sort_values(
        by=["reversal_watch_score", "net_trend_score"], ascending=[False, False]
    ).reset_index(drop=True)

    round_frame(summary_sorted).to_csv(output_dir / "summary_latest.csv", index=False)
    round_frame(summary_sorted.head(20)).to_csv(output_dir / "top_uptrend.csv", index=False)
    round_frame(down_sorted.head(20)).to_csv(output_dir / "top_downtrend.csv", index=False)
    round_frame(reversal_sorted.head(20)).to_csv(output_dir / "reversal_watch.csv", index=False)
    round_frame(failures_df).to_csv(output_dir / "failed_tickers.csv", index=False)

    run_meta = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": asdict(config),
        "processed_tickers": int(len(summary_df)),
        "failed_tickers": int(len(failures_df)),
    }
    (output_dir / "run_info.json").write_text(
        json.dumps(run_meta, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    top_cols = [
        "ticker",
        "trend_state",
        "net_trend_score",
        "up_score",
        "down_score",
        "reversal_watch_score",
        "interpretation",
    ]
    reversal_cols = [
        "ticker",
        "trend_state",
        "reversal_watch_score",
        "net_trend_score",
        "doji_ratio",
        "avg_upper_ratio",
        "avg_lower_ratio",
        "interpretation",
    ]

    lines: list[str] = []
    lines.append("# Candlestick Trend V1 Daily Report")
    lines.append("")
    lines.append(f"- Generated at (UTC): {run_meta['generated_at_utc']}")
    lines.append(f"- Lookback: {config.lookback} trading days")
    lines.append(f"- Recent sub-window: {config.recent_window} trading days")
    lines.append(f"- Processed tickers: {len(summary_df)}")
    lines.append(f"- Failed tickers: {len(failures_df)}")
    lines.append("")

    lines.append("## Top Uptrend Candidates")
    lines.append("")
    lines.append(make_markdown_table(summary_sorted.head(10), top_cols))

    lines.append("## Top Downtrend Candidates")
    lines.append("")
    lines.append(make_markdown_table(down_sorted.head(10), top_cols))

    lines.append("## Reversal Watch")
    lines.append("")
    lines.append(make_markdown_table(reversal_sorted.head(10), reversal_cols))

    if not failures_df.empty:
        lines.append("## Failed Tickers")
        lines.append("")
        lines.append(make_markdown_table(failures_df, ["ticker", "error"]))

    (output_dir / "daily_report.md").write_text("\n".join(lines), encoding="utf-8")


def run_engine(config: EngineConfig) -> None:
    output_dir = ensure_dir(config.output_dir)
    tickers = read_tickers(config.ticker_file)
    logging.info("Loaded %d tickers from %s", len(tickers), config.ticker_file)

    results: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []

    for idx, ticker in enumerate(tickers, start=1):
        logging.info("[%d/%d] Processing %s", idx, len(tickers), ticker)
        try:
            history = fetch_daily_history(
                ticker=ticker,
                period=config.period,
                sleep_seconds=config.sleep_seconds,
            )
            features = build_candle_features(
                history=history,
                marubozu_threshold=config.marubozu_threshold,
                doji_threshold=config.doji_threshold,
                long_shadow_threshold=config.long_shadow_threshold,
            )
            summary = summarize_ticker(ticker=ticker, features=features, config=config)
            results.append(summary)
        except Exception as exc:  # noqa: BLE001 - keep run alive per ticker
            logging.exception("Failed to process %s", ticker)
            failures.append({"ticker": ticker, "error": str(exc)})

    if not results:
        raise RuntimeError("No tickers were successfully processed")

    summary_df = pd.DataFrame(results)
    failures_df = pd.DataFrame(failures)
    write_outputs(summary_df=summary_df, failures_df=failures_df, output_dir=output_dir, config=config)
    logging.info("Finished. Success=%d, Failures=%d", len(summary_df), len(failures_df))


def main() -> None:
    setup_logging()
    config = parse_args()
    run_engine(config)


if __name__ == "__main__":
    main()
