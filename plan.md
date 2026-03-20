# 部分空間正則化付きPCAを用いた日米業種リードラグ投資戦略 実装計画

## 論文情報
- タイトル: Lead-lag strategies for Japanese and U.S. sectors using subspace regularization PCA
- 著者: 中川慧, 竹本悠城, 久保健治, 加藤真大
- 出典: 人工知能学会 金融情報学研究会 SIG-FIN-036-13 (2026)

## 仮説
米国市場の終値確定後の業種別リターン（Close-to-Close）が、
日本市場の翌営業日の日中リターン（Open-to-Close）を予測できる。
（取引時間帯の非同期性を利用したリードラグ効果）

---

## Phase 1: 環境構築

```bash
conda create -n sigfin1 python=3.11 -y
conda activate sigfin1
pip install yfinance pandas numpy scipy matplotlib seaborn statsmodels jupyter
```

---

## Phase 2: データ取得（data_download.py）

### 米国ETF（11銘柄）- S&P500 Select Sector SPDR
| Ticker | セクター |
|--------|----------|
| XLB | Materials |
| XLE | Energy |
| XLF | Financials |
| XLI | Industrials |
| XLK | Information Technology |
| XLP | Consumer Staples |
| XLU | Utilities |
| XLV | Health Care |
| XLY | Consumer Discretionary |
| XLC | Communication Services |
| XLRE | Real Estate |

### 日本ETF（17銘柄）- NEXT FUNDS TOPIX-17業種別ETF
| Ticker | セクター |
|--------|----------|
| 1617.T | 食品 |
| 1618.T | エネルギー資源 |
| 1619.T | 建設・資材 |
| 1620.T | 素材・化学 |
| 1621.T | 医薬品 |
| 1622.T | 自動車・輸送機 |
| 1623.T | 鉄鋼・非鉄 |
| 1624.T | 機械 |
| 1625.T | 電機・精密 |
| 1626.T | 情報通信・サービスその他 |
| 1627.T | 電力・ガス |
| 1628.T | 運輸・物流 |
| 1629.T | 商社・卸売 |
| 1630.T | 小売 |
| 1631.T | 銀行 |
| 1632.T | 金融（除く銀行） |
| 1633.T | 不動産 |

### 取得設定
- 期間: 2010年1月〜2025年12月
- 価格: 日次 Open / Close（分割・配当調整済み）
- 日米共通営業日のみ使用

---

## Phase 3: アルゴリズム実装（strategy.py）

### 3.1 事前部分空間 V₀ の構築（K₀=3）

3つの直交ベクトルを構築:

1. **グローバルファクター** v₁: 全N銘柄に等ウェイト（正規化）
2. **国スプレッドファクター** v₂: 米国+1/√NU, 日本-1/√NJ → v₁に直交化（Gram-Schmidt）
3. **シクリカル・ディフェンシブファクター** v₃: シクリカル+, ディフェンシブ- → v₁,v₂に直交化

**シクリカル/ディフェンシブラベル**:
| | シクリカル | ディフェンシブ |
|--|--|--|
| 米国 | XLB, XLE, XLF, XLRE | XLK, XLP, XLU, XLV |
| 日本 | 1618.T, 1625.T, 1629.T, 1631.T | 1617.T, 1621.T, 1627.T, 1630.T |

V₀ = [v₁, v₂, v₃] ∈ R^(N×3)

### 3.2 ターゲット行列 C₀ の構築

- C_full: **2010年1月〜2014年12月**の全データで推定した相関行列
- D₀ = diag(V₀ᵀ C_full V₀) ∈ R^(3×3)
- C₀_raw = V₀ D₀ V₀ᵀ
- C₀ = Δ^(-1/2) C₀_raw Δ^(-1/2)（対角1に正規化）

### 3.3 ローリングウィンドウ シグナル生成

**パラメータ**:
- ウィンドウ長 L = 60営業日
- 上位固有ベクトル数 K = 3
- 正則化強度 λ = 0.9
- 分位数 q = 0.3（上位30%ロング、下位30%ショート）

**各時点tでの処理**:
```
1. ウィンドウ W_t = {t-L, ..., t-1} 内の標準化リターン z を計算
   μ_i = mean(r_cc_{i,τ}), σ_i = std(r_cc_{i,τ}), τ∈W_t
   z_{i,τ} = (r_cc_{i,τ} - μ_i) / σ_i

2. ウィンドウ内相関行列 C_t ∈ R^(N×N) を計算

3. 正則化相関行列:
   C_reg_t = (1-λ) C_t + λ C₀   （λ=0.9）

4. 固有分解: C_reg_t = V_t Λ_t V_tᵀ
   上位K=3個の固有ベクトル V_t^(K) ∈ R^(N×3) を取得

5. 米国・日本ブロックに分割:
   V_U,t^(K) ∈ R^(NU×3), V_J,t^(K) ∈ R^(NJ×3)

6. 米国当日標準化リターン（終値確定後に観測）:
   z_U,t = (r_cc_{u,t} - μ_{u,t}) / σ_{u,t}

7. ファクタースコア（米国ショックを共通モードへ射影）:
   f_t = V_U,t^(K)ᵀ z_U,t ∈ R^3

8. 日本シグナル（翌営業日t+1の予測）:
   ẑ_J,t+1 = V_J,t^(K) f_t ∈ R^(NJ)

9. シグナルに基づき上位q=30%をロング、下位q=30%をショート
```

### 3.4 リターン計算

- **シグナル情報**: 米国市場終値確定時点（t）のClose-to-Closeリターン r_cc
- **評価リターン**: 日本市場翌営業日（t+1）のOpen-to-Closeリターン r_oc
  - r_oc_{j,t+1} = Close_{j,t+1} / Open_{j,t+1} - 1

### 3.5 ポートフォリオ構築

```
L_{t+1} = 上位q={s_j,t}のセット  （ロング）
S_{t+1} = 下位q={s_j,t}のセット  （ショート）

w_{j,t+1} = +1/|L_{t+1}| (j∈L_{t+1})
           = -1/|S_{t+1}| (j∈S_{t+1})
           = 0 (otherwise)

R_{t+1} = Σ_j w_{j,t+1} * r_oc_{j,t+1}
```

---

## Phase 4: ベースライン戦略（backtest.py）

| 戦略 | 説明 |
|------|------|
| MOM | 日本側ウィンドウ内平均リターンをシグナルに使用 |
| PCA PLAIN | λ=0（正則化なし）のPCA |
| PCA SUB | 提案手法（λ=0.9） |
| DOUBLE | MOMとPCA SUBで各銘柄をmedian分割して2×2ダブルソート（High×High→Long, Low×Low→Short） |

---

## Phase 5: 評価・可視化（backtest.py）

### 評価指標
- **AR**: 年率リターン（×12スケール）
- **RISK**: 年率リスク（標準偏差×√12）
- **R/R**: AR / RISK
- **MDD**: 最大ドローダウン

### リスク調整後アルファ
- Fama-French 3ファクター回帰（MKT, SMB, HML）
- Carhart 4ファクター回帰（MKT, SMB, HML, WML）
- Newey-West標準誤差でt値を計算

### 可視化
- 各戦略の累積リターン推移グラフ
- 要約統計テーブル
- ファクター回帰結果テーブル

---

## Phase 6: ファイル構成

```
sinfin1/
├── plan.md                # 本計画書
├── data_download.py       # yfinanceでデータ取得・保存
├── strategy.py            # PCA SUB アルゴリズム本体
├── backtest.py            # バックテスト・評価・可視化
├── main.py                # メインスクリプト（全フロー実行）
└── results/
    ├── prices_us.csv      # 米国ETF価格データ
    ├── prices_jp.csv      # 日本ETF価格データ
    ├── cumulative_returns.png
    └── summary_stats.csv
```

---

## 実行順序

```bash
conda activate sigfin1
python data_download.py   # データ取得
python main.py            # バックテスト実行・結果出力
```

---

## 期待される結果（論文Table 2より）

| Strategy | AR(%) | RISK(%) | R/R | MDD(%) |
|----------|-------|---------|-----|--------|
| MOM | 5.63 | 10.59 | 0.53 | 16.97 |
| PCA PLAIN | 6.24 | 9.94 | 0.62 | 23.65 |
| **PCA SUB** | **23.79** | **10.70** | **2.22** | **9.58** |
| DOUBLE | 18.86 | 11.16 | 1.69 | 12.10 |
