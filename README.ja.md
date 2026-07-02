# backtest-overfitting-check

English version: [README.md](./README.md)

「良く見えるバックテスト」はなぜ当てにならないのか。本リポジトリは、
Bailey・Borwein・López de Prado・Zhu によるバックテスト過学習の 4 手法
（CSCV による PBO、Probabilistic / Deflated Sharpe Ratio、Minimum
Backtest Length、False Strategy 定理)を原論文の式から再実装し、公表値と
シミュレーションで検証したうえで、日足指数データに対する 100 通りの
パラメータ探索に適用します。ノートブックが示すのは実務的な一点です。
パラメータ探索で最良に見えた結果はそれ自体ではほとんど証拠にならず、
どこまでが選択バイアスかはこれらの検定で定量化できます。

![ノイズのみの戦略群（PBO 約 0.5）と真にスキル差のある戦略群（PBO 0.1 未満）の CSCV logit 分布](assets/readme_pbo_logits.png)

## ノートブック一覧

| # | ノートブック | 内容 |
|---|---|---|
| 01 | [最良のバックテストがノイズである理由](notebooks/01_why_backtests_fail.ipynb) | スキルゼロの 1,000 戦略からシャープ 2.7 の「勝者」が生まれる。観測最大値は N = 2〜10,000 で False Strategy 定理と一致 |
| 02 | [CSCV と PBO](notebooks/02_cscv_pbo.ipynb) | CSCV アルゴリズムをステップごとに実装。ノイズ群は PBO ≈ 0.5、スキル差のある群は PBO < 0.1 に分離 |
| 03 | [Deflated Sharpe Ratio と MinBTL](notebooks/03_dsr_minbtl.ipynb) | PSR/DSR を式から偽陽性率の確認まで。MinBTL は論文の「N=45 → 約 5 年」を再現 |
| 04 | [ケーススタディ: 100 戦略のグリッドサーチ](notebooks/04_real_data_case_study.ipynb) | 移動平均クロス＋モメンタムのグリッドを PBO と DSR で判定。2 つの判定が食い違う理由も解説 |

## 手法対応表

| 手法 | 答える問い | 原論文 |
|---|---|---|
| False Strategy 定理 | N 回のノイズ試行で最大シャープはどこまで伸びるか | Bailey et al. (2014), *Notices of the AMS* |
| CSCV / PBO | IS 最良の戦略が OOS で中央値を下回る頻度は | Bailey et al. (2017), *Journal of Computational Finance* |
| PSR | 1 つのシャープ推定値は T・歪度・尖度を踏まえて有意か | Bailey and López de Prado (2012), *Journal of Risk* |
| DSR | N 回試行のベストは割引後も有意か | Bailey and López de Prado (2014), *Journal of Portfolio Management* |
| MinBTL | N 回の探索には何年分のデータが必要か | Bailey et al. (2014), *Notices of the AMS* |

## セットアップ

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

# 任意: 実データ（S&P 500）の取得。無くても NB-04 は合成データで動く
python scripts/download_data.py

jupyter lab
```

テストと lint:

```bash
pytest
ruff check .
```

## リポジトリ構成

```
notebooks/           実行済みノートブック（出力込みでコミット）
notebooks_src/       同内容の jupytext py:percent ソース
src/btoverfit/       指標・CSCV・シミュレーション・戦略・作図
tests/               pytest（公表値との突合を含む）
scripts/download_data.py
requirements.txt     バージョン固定の依存（Python 3.11）
.env.example         DATA_DIR キー（既定は ./data）
.github/workflows/   lint + テスト + ノートブックのヘッドレス実行
```

## データ

ノートブック 04 は [Stooq](https://stooq.com/) の S&P 500 日足終値
（シンボル `^SPX`、2000〜2024 年）を使えます。`scripts/download_data.py`
が `data/raw/`（gitignore 対象）に保存します。Stooq は無料でデータを
提供していますが、再配布可否を利用規約から確認できなかったため、生の
価格データも、そこから復元可能な派生系列（リターン含む）も一切コミット
していません。各自で取得してください。Stooq はプログラムからのアクセスに
ブラウザ検証ページを返すことがあります。スクリプトがその旨を報告した
場合は、ブラウザで CSV を一度ダウンロードして `data/raw/spx_daily.csv`
に置いてください。ファイルが無い場合、ノートブック 04 は合成 GBM 価格に
自動フォールバックし、出力にその旨を表示します（コミット済みの実行結果は
このフォールバック経路です）。ノートブック 01〜03 はシミュレーション
データのみを使います。

## 免責

**Disclaimer.** This repository is for educational purposes only. Nothing
in it is investment advice or a recommendation to buy or sell any
financial instrument. The example strategies are deliberately naive and
ignore transaction costs, slippage and taxes.

（本リポジトリは教育目的です。投資助言や金融商品の売買推奨ではありま
せん。例示した戦略は意図的に単純化してあり、取引コスト・スリッページ・
税金を無視しています。）

## 制約

- 試行間の独立を仮定しています。ノートブック 04 のグリッド戦略は強く
  相関しており、実効試行数の推定は範囲外です。
- 戦略は単一資産・ロング/フラットのみ・取引コストなしの教材用です。
- CSCV の指標はシャープレシオのみ実装しています（`metric` 引数で差し
  替え可能ですが他指標のテストはありません）。

## ライセンス

コードは MIT ライセンスです（[LICENSE](./LICENSE)）。Stooq から取得する
市場データはこのライセンスの対象外で、Stooq の規約に従います。

## References

- Bailey, D. H., Borwein, J. M., López de Prado, M., & Zhu, Q. J. (2014).
  Pseudo-Mathematics and Financial Charlatanism: The Effects of Backtest
  Overfitting on Out-of-Sample Performance. *Notices of the American
  Mathematical Society*, 61(5), 458-471.
- Bailey, D. H., Borwein, J. M., López de Prado, M., & Zhu, Q. J. (2017).
  The Probability of Backtest Overfitting. *Journal of Computational
  Finance*, 20(4), 39-69.
- Bailey, D. H., & López de Prado, M. (2014). The Deflated Sharpe Ratio:
  Correcting for Selection Bias, Backtest Overfitting, and Non-Normality.
  *Journal of Portfolio Management*, 40(5), 94-107.
- Bailey, D. H., & López de Prado, M. (2012). The Sharpe Ratio Efficient
  Frontier. *Journal of Risk*, 15(2), 3-44.
- López de Prado, M. (2018). *Advances in Financial Machine Learning*.
  Wiley.
