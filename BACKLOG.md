- [doing] 2 vCPU の VPS をテストと採点の置き場として試す。11-30 に全体のテストは2分、採点は2つで7分で終わり、メモリも足りた。実際に使ったかを 12-15 より前にユーザーに報告する。更新するか返すかはユーザーが決める。返すことになったら、学習中の機械でテストを走らせない方法を決め直す。
- [done] 200M COUNT n-gram テーブル（`--count-table`）を `hybrid-pairs` `w384-l10` で 4 時間ペア A/B 検証した（`docs/research/experiments/count-table.md`）。全 4 スイートで大幅改善（`qa -3.87%`, `math -2.18%`, `code -6.18%`, `val -3.28%`）。後付け `--in-context-cache` 重ねがけも追加学習・追加 RAM ゼロで `qa -0.78%`, `math -0.30%`, `val -0.30%` を上乗せした。
- [doing] 200M COUNT を新ベースラインとして、実測とプロファイルに基づき汎用手法を順次検証・実装する（勝ったものだけ残す）：
  1. [done] 重み共有ループ層＋トークン別動的深さ（`--exit-layer 6 --exit-share 0.5 --deep-loops 2`）は 4 時間検証で全 4 スイート悪化（`+2.02%`〜`+5.98%`、学習トークン `-8.9%`）のため却下（`docs/research/experiments/loop-depth.md`）。
  2. [doing] 文書内作業メモリの組み込み学習版（`learn.py --count-table ... --in-context-cache`）を 4 vCPU 学習機で 4 時間検証中。
  3. [todo] 訓練ボトルネック実測（非 GEMM 60.8%）を削るネイティブ C/AVX2 カーネル（`GatedState`・`DynamicTanh`・`local_mix`・`HierarchicalHead` 高速化）を実装し、全実験の 1 時間あたりトークン数を底上げする。
  4. [todo] `CountTable` の出力側確率混合（`--count-output`）と `mmap` による大規模テーブル（1B+ トークン）を実装・検証する。
  5. [todo] 疎 FFN（`--mlp-blocks 8`＋`--mlp-blocks 1` 対照）を COUNT ベース上で 4 時間検証する。
- [done] 機械へのコードの配り方を直す。`learn.py` が git HEAD を `COMMIT` より優先して記録するように修正し、4 vCPU 学習機も `data/`・`runs/`・`.venv/` を保ったままクリーンな git チェックアウトへ切り替えた。2 vCPU の VPS も git 管理済み。
