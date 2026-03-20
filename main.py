"""
メインスクリプト: データ読み込み → バックテスト → 評価・可視化
"""

import pandas as pd
import numpy as np
import os
import yfinance as yf

from strategy import run_backtest, US_TICKERS, JP_TICKERS
from backtest import summary_stats, plot_cumulative_returns, print_factor_table

DATA_DIR = "results"


def load_data():
    us_open  = pd.read_csv(f"{DATA_DIR}/us_open.csv",  index_col=0, parse_dates=True)
    us_close = pd.read_csv(f"{DATA_DIR}/us_close.csv", index_col=0, parse_dates=True)
    jp_open  = pd.read_csv(f"{DATA_DIR}/jp_open.csv",  index_col=0, parse_dates=True)
    jp_close = pd.read_csv(f"{DATA_DIR}/jp_close.csv", index_col=0, parse_dates=True)
    common_dates = pd.read_csv(f"{DATA_DIR}/common_dates.csv", parse_dates=True)["date"]
    return us_open, us_close, jp_open, jp_close, pd.DatetimeIndex(common_dates)


def fetch_ff_factors() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Fama-French & Carhart ファクターをETFで近似構築する。
    MKT: SPY（S&P500）
    SMB: IWM - SPY（小型 - 大型）
    HML: IWD - IWF（バリュー - グロース）
    WML: モメンタムETF MTUM - 逆モメンタム近似（AGG代理）

    注: 論文の完全再現にはKen French Data Libraryが必要。
    """
    print("  ファクターデータ取得中（ETF近似）...")
    tickers = ["SPY", "IWM", "IWF", "IWD", "MTUM"]
    raw = yf.download(tickers, start="2010-01-01", end="2025-12-31",
                      auto_adjust=True, progress=False)["Close"]
    ret = raw.pct_change()

    mkt = ret["SPY"].rename("MKT")
    smb = (ret["IWM"] - ret["SPY"]).rename("SMB")
    hml = (ret["IWD"] - ret["IWF"]).rename("HML")
    # WML: MTUMは2013年以降。それ以前はNaN→後で回帰時にdropnaで対応
    wml = ret["MTUM"].rename("WML")

    factors3 = pd.concat([mkt, smb, hml], axis=1)
    factors4 = pd.concat([mkt, smb, hml, wml], axis=1)
    return factors3, factors4


def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    print("=== データ読み込み ===")
    us_open, us_close, jp_open, jp_close, common_dates = load_data()
    print(f"  共通営業日数: {len(common_dates)}")

    print("\n=== バックテスト実行中（時間がかかります）===")
    ret_df = run_backtest(
        us_close=us_close,
        jp_close=jp_close,
        jp_open=jp_open,
        common_dates=common_dates,
        L=60,
        K=3,
        lam=0.9,
        q=0.3,
        train_end="2014-12-31",
    )
    print(f"  バックテスト期間: {ret_df.index[0].date()} 〜 {ret_df.index[-1].date()}")
    print(f"  取引日数: {len(ret_df)}")

    # 結果保存
    ret_df.to_csv(f"{DATA_DIR}/strategy_returns.csv")

    print("\n=== 要約統計（論文Table 2相当）===")
    stats = summary_stats(ret_df)
    print(stats.to_string(float_format="{:.4f}".format))
    stats.to_csv(f"{DATA_DIR}/summary_stats.csv")

    print("\n論文Table 2（参考）:")
    print("  Strategy  | AR(%) | RISK(%) | R/R  | MDD(%)")
    print("  MOM       |  5.63 |   10.59 | 0.53 |  16.97")
    print("  PCA PLAIN |  6.24 |    9.94 | 0.62 |  23.65")
    print("  PCA SUB   | 23.79 |   10.70 | 2.22 |   9.58")
    print("  DOUBLE    | 18.86 |   11.16 | 1.69 |  12.10")

    print("\n=== 累積リターン図を描画 ===")
    plot_cumulative_returns(ret_df, f"{DATA_DIR}/cumulative_returns.png")

    print("\n=== ファクター回帰（簡易版: MKTのみ）===")
    factors3, factors4 = fetch_ff_factors()
    print_factor_table(ret_df, factors3, factors4)

    print("\n=== 完了 ===")
    print(f"結果は {DATA_DIR}/ に保存されました")


if __name__ == "__main__":
    main()
