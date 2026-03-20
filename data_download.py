"""
データ取得スクリプト
米国・日本の業種別ETFデータをyfinanceから取得し保存する
"""

import yfinance as yf
import pandas as pd
import numpy as np
import os

# ===== ティッカーリスト =====
US_TICKERS = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY", "XLC", "XLRE"]
JP_TICKERS = [
    "1617.T", "1618.T", "1619.T", "1620.T", "1621.T", "1622.T",
    "1623.T", "1624.T", "1625.T", "1626.T", "1627.T", "1628.T",
    "1629.T", "1630.T", "1631.T", "1632.T", "1633.T",
]

START_DATE = "2010-01-01"
END_DATE   = "2025-12-31"
DATA_DIR   = "results"


def download_ohlc(tickers: list[str], start: str, end: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """OHLCを取得し Open と Close を返す"""
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    open_  = raw["Open"]
    close_ = raw["Close"]
    if isinstance(open_.columns, pd.MultiIndex):
        open_  = open_.droplevel(0, axis=1)
        close_ = close_.droplevel(0, axis=1)
    # 単一銘柄の場合は列名をセット
    if len(tickers) == 1:
        open_.columns  = tickers
        close_.columns = tickers
    return open_, close_


def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    print("=== 米国ETF取得中 ===")
    us_open, us_close = download_ohlc(US_TICKERS, START_DATE, END_DATE)
    print(f"  US Close shape: {us_close.shape}")
    print(f"  Missing counts:\n{us_close.isnull().sum().to_string()}")

    print("\n=== 日本ETF取得中 ===")
    jp_open, jp_close = download_ohlc(JP_TICKERS, START_DATE, END_DATE)
    print(f"  JP Close shape: {jp_close.shape}")
    print(f"  Missing counts:\n{jp_close.isnull().sum().to_string()}")

    # 保存
    us_open.to_csv(f"{DATA_DIR}/us_open.csv")
    us_close.to_csv(f"{DATA_DIR}/us_close.csv")
    jp_open.to_csv(f"{DATA_DIR}/jp_open.csv")
    jp_close.to_csv(f"{DATA_DIR}/jp_close.csv")
    print(f"\nデータを {DATA_DIR}/ に保存しました")

    # 共通営業日の確認
    common_dates = us_close.dropna(how="all").index.intersection(
        jp_close.dropna(how="all").index
    )
    print(f"\n共通営業日数: {len(common_dates)}")
    print(f"期間: {common_dates[0].date()} 〜 {common_dates[-1].date()}")

    # 共通日付インデックスで保存
    pd.Series(common_dates, name="date").to_csv(f"{DATA_DIR}/common_dates.csv", index=False)


if __name__ == "__main__":
    main()
