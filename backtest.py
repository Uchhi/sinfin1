"""
バックテスト評価・可視化スクリプト
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
from statsmodels.stats.sandwich_covariance import cov_hac
import os


TRADING_DAYS = 252  # 年率換算用


def annualized_return(returns: pd.Series) -> float:
    """年率リターン（論文式(27)に相当、日次×252）"""
    return returns.mean() * TRADING_DAYS


def annualized_risk(returns: pd.Series) -> float:
    """年率リスク（論文式(28)に相当、日次×√252）"""
    return returns.std() * np.sqrt(TRADING_DAYS)


def sharpe_ratio(returns: pd.Series) -> float:
    """リスク・リターン比（論文式(29)）"""
    ar = annualized_return(returns)
    risk = annualized_risk(returns)
    return ar / risk if risk > 0 else np.nan


def max_drawdown(returns: pd.Series) -> float:
    """最大ドローダウン（論文式(30)）"""
    cum = (1 + returns).cumprod()
    peak = cum.cummax()
    dd = cum / peak - 1
    return dd.min()


def summary_stats(ret_df: pd.DataFrame) -> pd.DataFrame:
    """全戦略の要約統計を計算"""
    rows = []
    for col in ret_df.columns:
        r = ret_df[col].dropna()
        rows.append({
            "Strategy": col,
            "AR(%)": annualized_return(r) * 100,
            "RISK(%)": annualized_risk(r) * 100,
            "R/R": sharpe_ratio(r),
            "MDD(%)": max_drawdown(r) * 100,
        })
    df = pd.DataFrame(rows).set_index("Strategy")
    return df


def run_factor_regression(
    strategy_returns: pd.Series,
    factors: pd.DataFrame,
    lags: int = 5,
) -> dict:
    """
    ファクター回帰を実行してアルファとt値を返す
    Newey-West標準誤差（lags=5）
    """
    aligned = pd.concat([strategy_returns, factors], axis=1).dropna()
    y = aligned.iloc[:, 0]
    X = add_constant(aligned.iloc[:, 1:])

    model = OLS(y, X).fit()
    cov_nw = cov_hac(model, nlags=lags)
    se_nw = np.sqrt(np.diag(cov_nw))
    t_nw = model.params / se_nw

    alpha_daily = model.params["const"]
    alpha_annual = alpha_daily * TRADING_DAYS * 100
    t_alpha = t_nw["const"]

    return {
        "alpha_pct_yr": alpha_annual,
        "t_alpha": t_alpha,
        "params": model.params,
        "t_stats": t_nw,
        "adj_r2": model.rsquared_adj,
    }


def plot_cumulative_returns(ret_df: pd.DataFrame, save_path: str):
    """累積リターンのプロット（論文図2と同スケール）
    Y軸: 累積リターン（小数、0=0%、20=2000%）
    X軸: 2010〜2025年
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    # 論文と同じ色・ラベル・線スタイル
    styles = {
        "MOM":       dict(color="gray",   linestyle="-",  linewidth=1.2, label="MOM"),
        "PCA_PLAIN": dict(color="blue",   linestyle="--", linewidth=1.2, label="PCA PLAIN"),
        "PCA_SUB":   dict(color="red",    linestyle="-",  linewidth=1.8, label="PCA SUB"),
        "DOUBLE":    dict(color="orange", linestyle="-.", linewidth=1.2, label="DOUBLE"),
    }

    for col in ret_df.columns:
        r = ret_df[col].dropna()
        # 累積リターン（小数: 1.0 = 100%, 20.0 = 2000%）
        cum = (1 + r).cumprod() - 1
        ax.plot(cum.index, cum.values, **styles.get(col, dict(label=col)))

    # 論文と同じ軸範囲
    ax.set_xlim(pd.Timestamp("2015-01-01"), pd.Timestamp("2026-01-01"))
    ax.set_ylim(-1, 22)
    ax.set_yticks([0, 5, 10, 15, 20])

    ax.set_xlabel("Date", fontsize=11)
    ax.set_ylabel("Cumulative Return", fontsize=11)
    ax.set_title("Cumulative Returns of Lead-Lag Strategies\n(JP-US Sector ETF, 2010–2025)", fontsize=11)
    ax.legend(fontsize=10)
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(True, alpha=0.3, linestyle=":")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  累積リターン図を保存: {save_path}")


def print_factor_table(ret_df: pd.DataFrame, factors3: pd.DataFrame, factors4: pd.DataFrame):
    """ファクター回帰結果を表示（論文Table3, Table4相当）"""
    print("\n=== Fama-French 3ファクター回帰 ===")
    print(f"{'Strategy':<12} {'α(%/yr)':>10} {'MKT':>8} {'SMB':>8} {'HML':>8} {'Adj.R2':>8}")
    for col in ret_df.columns:
        res = run_factor_regression(ret_df[col], factors3)
        p = res["params"]
        t = res["t_stats"]
        def stars(tv):
            if abs(tv) > 2.576: return "***"
            if abs(tv) > 1.960: return "**"
            if abs(tv) > 1.645: return "*"
            return ""
        alpha_str = f"{res['alpha_pct_yr']:>8.2f}{stars(res['t_alpha'])}"
        print(f"{col:<12} {alpha_str:>12} {p.get('MKT',0):>8.3f} {p.get('SMB',0):>8.3f} {p.get('HML',0):>8.3f} {res['adj_r2']:>8.3f}")
        print(f"{'':12} {'({:.2f})'.format(res['t_alpha']):>12} {'({:.2f})'.format(t.get('MKT',0)):>8} {'({:.2f})'.format(t.get('SMB',0)):>8} {'({:.2f})'.format(t.get('HML',0)):>8}")

    print("\n=== Carhart 4ファクター回帰 ===")
    print(f"{'Strategy':<12} {'α(%/yr)':>10} {'MKT':>8} {'SMB':>8} {'HML':>8} {'WML':>8} {'Adj.R2':>8}")
    for col in ret_df.columns:
        res = run_factor_regression(ret_df[col], factors4)
        p = res["params"]
        t = res["t_stats"]
        def stars(tv):
            if abs(tv) > 2.576: return "***"
            if abs(tv) > 1.960: return "**"
            if abs(tv) > 1.645: return "*"
            return ""
        alpha_str = f"{res['alpha_pct_yr']:>8.2f}{stars(res['t_alpha'])}"
        print(f"{col:<12} {alpha_str:>12} {p.get('MKT',0):>8.3f} {p.get('SMB',0):>8.3f} {p.get('HML',0):>8.3f} {p.get('WML',0):>8.3f} {res['adj_r2']:>8.3f}")
        print(f"{'':12} {'({:.2f})'.format(res['t_alpha']):>12} {'({:.2f})'.format(t.get('MKT',0)):>8} {'({:.2f})'.format(t.get('SMB',0)):>8} {'({:.2f})'.format(t.get('HML',0)):>8} {'({:.2f})'.format(t.get('WML',0)):>8}")
