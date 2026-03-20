"""
部分空間正則化付きPCAによる日米業種リードラグ戦略
論文: Lead-lag strategies for Japanese and U.S. sectors using subspace regularization PCA
"""

import numpy as np
import pandas as pd
from scipy.linalg import eigh


# ===== 定数 =====
US_TICKERS = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY", "XLC", "XLRE"]
JP_TICKERS = [
    "1617.T", "1618.T", "1619.T", "1620.T", "1621.T", "1622.T",
    "1623.T", "1624.T", "1625.T", "1626.T", "1627.T", "1628.T",
    "1629.T", "1630.T", "1631.T", "1632.T", "1633.T",
]

# シクリカル/ディフェンシブラベル（論文 Section 4.1）
US_CYCLICAL   = ["XLB", "XLE", "XLF", "XLRE"]
US_DEFENSIVE  = ["XLK", "XLP", "XLU", "XLV"]
JP_CYCLICAL   = ["1618.T", "1625.T", "1629.T", "1631.T"]
JP_DEFENSIVE  = ["1617.T", "1621.T", "1627.T", "1630.T"]


def gram_schmidt_orthogonalize(v: np.ndarray, basis: list[np.ndarray]) -> np.ndarray:
    """vをbasis中のベクトルに対してGram-Schmidt直交化して正規化する"""
    for b in basis:
        v = v - np.dot(v, b) * b
    norm = np.linalg.norm(v)
    return v / norm


def build_prior_subspace(tickers_all: list[str]) -> np.ndarray:
    """
    事前部分空間 V0 ∈ R^(N×3) を構築する
    v1: グローバルファクター
    v2: 国スプレッドファクター
    v3: シクリカル・ディフェンシブファクター
    """
    N  = len(tickers_all)
    NU = len(US_TICKERS)
    NJ = len(JP_TICKERS)

    # v1: グローバルファクター（全銘柄等ウェイト）
    v1 = np.ones(N) / np.sqrt(N)

    # v2: 国スプレッドファクター（米国+1/√NU, 日本-1/√NJ）
    v2_raw = np.zeros(N)
    v2_raw[:NU] =  1.0 / np.sqrt(NU)
    v2_raw[NU:] = -1.0 / np.sqrt(NJ)
    v2 = gram_schmidt_orthogonalize(v2_raw, [v1])

    # v3: シクリカル・ディフェンシブファクター
    v3_raw = np.zeros(N)
    for i, t in enumerate(tickers_all):
        if t in US_CYCLICAL or t in JP_CYCLICAL:
            v3_raw[i] = +1.0
        elif t in US_DEFENSIVE or t in JP_DEFENSIVE:
            v3_raw[i] = -1.0
    v3 = gram_schmidt_orthogonalize(v3_raw, [v1, v2])

    V0 = np.column_stack([v1, v2, v3])  # (N, 3)
    return V0


def build_target_matrix(cc_returns: pd.DataFrame, V0: np.ndarray) -> np.ndarray:
    """
    ターゲット行列 C0 を構築する（論文式(10)-(12)）
    cc_returns: 推定期間（2010-2014）のClose-to-Closeリターン (T×N)
    V0: 事前部分空間 (N×K0)
    """
    # 標準化リターンから相関行列を推定（NaNは0埋め）
    z = cc_returns.copy()
    mu = z.mean()
    sg = z.std().replace(0, 1.0)
    z = (z - mu) / sg
    z = z.fillna(0.0)  # 上場前期間（XLC, XLRE等）は0埋め
    C_full = (z.values.T @ z.values) / max(len(z), 1)
    C_full = np.array(C_full)

    # D0 = diag(V0^T C_full V0)
    D0 = np.diag(np.diag(V0.T @ C_full @ V0))

    # C0_raw = V0 D0 V0^T
    C0_raw = V0 @ D0 @ V0.T

    # 相関行列に正規化（対角を1に）
    diag_vals = np.diag(C0_raw)
    diag_vals = np.maximum(diag_vals, 1e-10)
    D_inv_sqrt = np.diag(1.0 / np.sqrt(diag_vals))
    C0 = D_inv_sqrt @ C0_raw @ D_inv_sqrt

    return C0


def _safe_corr_matrix(z: np.ndarray) -> np.ndarray:
    """
    標準化済みリターン行列 z (T×N) から相関行列を計算する。
    NaN/Inf を含まないように安全処理する。
    """
    Ct = z.T @ z / len(z)
    # 対角を1に強制（数値誤差対応）
    np.fill_diagonal(Ct, 1.0)
    # NaN/Infをゼロ埋め
    Ct = np.nan_to_num(Ct, nan=0.0, posinf=0.0, neginf=0.0)
    # 対角を再度1に
    np.fill_diagonal(Ct, 1.0)
    return Ct


def compute_pca_sub_signal(
    z_window: np.ndarray,  # (L, N) 標準化リターン（ウィンドウ内）
    z_us_today: np.ndarray,  # (NU,) 米国当日標準化リターン
    C0: np.ndarray,           # (N, N) ターゲット行列
    NU: int,
    K: int = 3,
    lam: float = 0.9,
) -> np.ndarray:
    """
    部分空間正則化PCAシグナル（PCA SUB）を計算する
    Returns: ẑ_J,t+1 ∈ R^(NJ)
    """
    # ウィンドウ内相関行列
    Ct = _safe_corr_matrix(z_window)

    # 正則化相関行列（論文式(13)）
    C_reg = (1 - lam) * Ct + lam * C0
    C_reg = np.nan_to_num(C_reg, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(C_reg, 1.0)

    # 固有分解
    eigvals, eigvecs = eigh(C_reg, check_finite=False)
    # 降順にソート（上位K個）
    idx = np.argsort(eigvals)[::-1]
    VK = eigvecs[:, idx[:K]]  # (N, K)

    # 米国・日本ブロックに分割
    VU = VK[:NU, :]   # (NU, K)
    VJ = VK[NU:, :]   # (NJ, K)

    # ファクタースコア（論文式(18)）
    ft = VU.T @ z_us_today  # (K,)

    # 日本シグナル（論文式(19)）
    signal_j = VJ @ ft  # (NJ,)

    return signal_j


def compute_pca_plain_signal(
    z_window: np.ndarray,
    z_us_today: np.ndarray,
    NU: int,
    K: int = 3,
) -> np.ndarray:
    """
    正則化なしPCAシグナル（PCA PLAIN, λ=0）
    """
    Ct = _safe_corr_matrix(z_window)
    eigvals, eigvecs = eigh(Ct, check_finite=False)
    idx = np.argsort(eigvals)[::-1]
    VK = eigvecs[:, idx[:K]]
    VU = VK[:NU, :]
    VJ = VK[NU:, :]
    ft = VU.T @ z_us_today
    return VJ @ ft


def compute_mom_signal(cc_returns_window: np.ndarray) -> np.ndarray:
    """
    モメンタムシグナル: 日本側のウィンドウ内平均リターン（論文式(31)）
    cc_returns_window: (L, NJ) 日本側Close-to-Closeリターン
    """
    return cc_returns_window.mean(axis=0)


def build_portfolio(signals: np.ndarray, q: float = 0.3) -> np.ndarray:
    """
    シグナルに基づき等ウェイトロングショートポートフォリオのウェイトを計算
    上位q→ロング, 下位q→ショート（論文式(3)-(6)）
    """
    n = len(signals)
    k = max(1, int(np.floor(n * q)))
    weights = np.zeros(n)

    idx_sorted = np.argsort(signals)
    long_idx  = idx_sorted[-k:]   # 上位k銘柄
    short_idx = idx_sorted[:k]    # 下位k銘柄

    weights[long_idx]  = +1.0 / k
    weights[short_idx] = -1.0 / k
    return weights


def run_backtest(
    us_close: pd.DataFrame,
    jp_close: pd.DataFrame,
    jp_open:  pd.DataFrame,
    common_dates: pd.DatetimeIndex,
    L: int = 60,
    K: int = 3,
    lam: float = 0.9,
    q: float = 0.3,
    train_end: str = "2014-12-31",
) -> pd.DataFrame:
    """
    全戦略のバックテストを実行する
    Returns: 各戦略の日次リターン (T×4) DataFrame
    """
    tickers_all = US_TICKERS + JP_TICKERS
    NU = len(US_TICKERS)
    NJ = len(JP_TICKERS)

    # Close-to-Closeリターン（論文式(1)）
    cc_all = (
        pd.concat([us_close[US_TICKERS], jp_close[JP_TICKERS]], axis=1)
        .reindex(common_dates)
        .pct_change()
    )

    # Open-to-Closeリターン（日本側、論文式(2)）
    oc_jp = (jp_close[JP_TICKERS] / jp_open[JP_TICKERS] - 1).reindex(common_dates)

    # 事前部分空間 V0
    V0 = build_prior_subspace(tickers_all)

    # ターゲット行列 C0（2010-2014データで推定）
    # dropna()は使わない（XLC/XLREが訓練期間中は全NaNのため全行削除される）
    train_mask = common_dates <= pd.Timestamp(train_end)
    cc_train = cc_all.loc[train_mask]
    C0 = build_target_matrix(cc_train, V0)

    # バックテストループ
    results = {
        "MOM": [],
        "PCA_PLAIN": [],
        "PCA_SUB": [],
        "DOUBLE": [],
    }
    dates_out = []

    # バックテスト開始インデックス（Lウィンドウ分確保後）
    all_dates = common_dates
    for i in range(L, len(all_dates) - 1):
        t = all_dates[i]
        t1 = all_dates[i + 1]

        # ウィンドウ内データ取得
        win_dates = all_dates[i - L : i]
        cc_window = cc_all.loc[win_dates].values  # (L, N)

        # 欠損が多い場合はスキップ
        if np.isnan(cc_window).sum() > cc_window.size * 0.2:
            continue

        # NaNを0埋め（少数の欠損対応）
        cc_window = np.nan_to_num(cc_window, nan=0.0)

        # 標準化
        mu = cc_window.mean(axis=0)
        sg = cc_window.std(axis=0)
        sg = np.where(sg < 1e-10, 1.0, sg)
        z_window = (cc_window - mu) / sg  # (L, N)

        # 米国当日標準化リターン（時点tのClose-to-Close）
        # NaN（上場前のXLC, XLRE等）は0埋め（シグナル寄与なし）
        cc_us_t = cc_all.loc[t, US_TICKERS].values
        cc_us_t = np.nan_to_num(cc_us_t, nan=0.0)
        z_us_t = (cc_us_t - mu[:NU]) / sg[:NU]

        # 日本Close-to-Close（ウィンドウ内、MOM用）
        cc_jp_window = cc_window[:, NU:]  # (L, NJ)

        # 翌日のOCリターン（評価用）
        oc_t1 = oc_jp.loc[t1].values
        if np.isnan(oc_t1).any():
            continue

        # --- 各シグナル計算 ---
        sig_mom   = compute_mom_signal(cc_jp_window)
        sig_plain = compute_pca_plain_signal(z_window, z_us_t, NU, K)
        sig_sub   = compute_pca_sub_signal(z_window, z_us_t, C0, NU, K, lam)

        # --- ウェイト計算 ---
        w_mom   = build_portfolio(sig_mom, q)
        w_plain = build_portfolio(sig_plain, q)
        w_sub   = build_portfolio(sig_sub, q)

        # DOUBLE: MOMとPCA_SUBのダブルソート（各medianで2分割、High×High→Long, Low×Low→Short）
        med_mom = np.median(sig_mom)
        med_sub = np.median(sig_sub)
        hi_mom  = sig_mom >= med_mom
        hi_sub  = sig_sub >= med_sub
        long_double  = hi_mom & hi_sub
        short_double = (~hi_mom) & (~hi_sub)
        n_long  = long_double.sum()
        n_short = short_double.sum()
        w_double = np.zeros(NJ)
        if n_long > 0:
            w_double[long_double]  = +1.0 / n_long
        if n_short > 0:
            w_double[short_double] = -1.0 / n_short

        # --- リターン計算（論文式(7)）---
        results["MOM"].append(np.dot(w_mom, oc_t1))
        results["PCA_PLAIN"].append(np.dot(w_plain, oc_t1))
        results["PCA_SUB"].append(np.dot(w_sub, oc_t1))
        results["DOUBLE"].append(np.dot(w_double, oc_t1))
        dates_out.append(t1)

    ret_df = pd.DataFrame(results, index=pd.DatetimeIndex(dates_out))
    return ret_df
