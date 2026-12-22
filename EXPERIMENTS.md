# RTX 3060 12GB での推論実験

Git Bash をこのフォルダで開く。モデルは 1 つずつ起動する。切り替え中はポート 8000 が一時停止し、進行中の推論も止まる。Open WebUI のブラウザ画面は切り替え後に再読み込みする。ホストのポートはループバックだけに公開している。

```bash
# 新しい環境でモデルを取得するときだけ実行（この PC では取得済み）
bash lab.sh fetch

bash lab.sh qwen
bash lab.sh bench
bash lab.sh prefix

bash lab.sh plamo
printf '今日の天気は晴れです。\n金曜日に会いましょう。\n' | bash lab.sh translate
printf 'Please save the file.\n' | bash lab.sh translate --src en
bash lab.sh bench

# 比較実験。plamo も同様に eager を指定可能
bash lab.sh qwen eager
bash lab.sh bench
bash lab.sh qwen

# Qwen2.5 へ戻す場合のみ
bash lab.sh original
```

通常の停止は `docker compose stop`。再開は使いたいモデルの lab.sh コマンドを選ぶ。切り替え時には vLLM の設定だけが変わる。元の Compose 定義、重みと UI ボリュームは残る。

- [Intel Qwen3.5-4B AutoRound INT4](https://huggingface.co/Intel/Qwen3.5-4B-int4-AutoRound) はテキスト用。Open WebUI の既存設定を継承するため API 名は qwen-lab のまま。通常チャットは思考出力を無効化。必要なら API で `chat_template_kwargs={"enable_thinking":true}` を指定する。
- [PFN PLaMo 3 Translate 2B](https://huggingface.co/pfnet/plamo-3-translate-2b) は BF16。翻訳専用で API 名は plamo-translate。公式リポジトリの Python コードを固定リビジョンから読み込むため、PLaMo のみ trust-remote-code を使用。両モデルとも起動中は HF Hub をオフラインにする。取得リビジョンの更新時は lab/fetch.py と対応する YAML を合わせて変更する。
- どちらも最大 8192 トークン、ステップ当たり 2048 トークン、GPU メモリ目標 72%。CUDA Graphs は Decode のみ。Qwen は最大 24 系列で torch.compile 有効。PLaMo は最大 8 系列で torch.compile 無効。翻訳 CLI は各行を独立に扱い、既定で 4 件ずつ処理。まとめて翻訳するときは --jobs 8 も選べる。

## Qwen3.5 の追加実験と現在の設定

モデル・精度・コンテキスト上限は固定。設定を切り替えるたびにサーバーが再起動するため、実行中のリクエストがない時に行う。

```bash
bash lab.sh qwen baseline   # 以前の8系列、グラフサイズは自動
bash lab.sh load
bash lab.sh qwen graph      # 24系列、グラフサイズを指定
bash lab.sh load
bash lab.sh qwen            # 24系列に torch.compile を追加（現在の既定）
bash lab.sh load
bash lab.sh verify
bash lab.sh bench
bash lab.sh prefix
```

load は入力 64、出力 128 トークンで各クライアントが 2 件を順次送信。予熱後 3 セットの中央値。毎回異なる salt を使い、同じシードで各設定を比較した。各セルは同時クライアント数 1 / 8 / 24 の順。時間はリクエストごとの値から各セットの中央値を取り、さらにその中央値を記載した。

| 設定 | 合計 tokens/s | 最初の文字 ms | 完了 ms |
|---|---|---|---|
| baseline | 64.94 / 405.51 / 399.21 | 127 / 296 / 5299 | 1971 / 2525 / 7614 |
| graph | 65.79 / 410.16 / 713.83 | 92 / 260 / 684 | 1946 / 2488 / 4288 |
| 既定 | 70.20 / 443.72 / 737.04 | 69 / 240 / 699 | 1823 / 2307 / 4167 |

24 クライアントでは待ち行列が短くなる一方、最初の文字以降の平均間隔の推定値（残り時間 ÷ 127）は 18.47 → 27.79 ms に増加。最終設定の合計速度は 707.5 / 742.9 / 737.0 tokens/s。24 系列と記録サイズの効果は個別には測定していない。初回コンパイルには追加時間がかかる。実測 KV キャッシュ容量は 96,814 トークンで、24 件すべてが最大長のときは同時に収まらない。

従来の bench（256 入力・64 出力、1 / 4 / 8 並列）で直前の baseline は 53.64 / 170.55 / 255.43、既定は 62.69 / 182.53 / 276.26 tokens/s。prefix は共有なし 846.4 ms、共有あり 60.2 ms、14,784 トークン再利用。verify は同時送信した 24 個の識別番号の一致と長文からの 3 問の抽出を確認する。一般的な精度評価は含まない。

### 短文を大量に処理する場合（上限 48）

```bash
bash lab.sh qwen throughput
bash lab.sh load 1 8 24 48
bash lab.sh verify 48
# 通常の 24 系列へ戻す
bash lab.sh qwen
```

64 入力・128 出力の load 試験。既定の graph 記録サイズに 32、40、48 を追加。各セルはクライアント数 1 / 8 / 24 / 48 の順。

| 上限 | 合計 tokens/s | 最初の文字 ms | 完了 ms |
|---|---|---|---|
| 24 | 70.20 / 443.72 / 737.04 / 747.35 | 69 / 240 / 699 / 4625 | 1823 / 2307 / 4167 / 8175 |
| 48 | 73.32 / 441.75 / 779.01 / 927.81 | 57 / 237 / 605 / 879 | 1746 / 2310 / 3930 / 6619 |

48 クライアントでの 3 セットの速度は上限 24 で 731.4、764.9、747.4、上限 48 で 927.8、954.6、914.2。最初の文字以降の平均間隔の推定値は 27.77 → 44.38 ms。短い入力を一括処理する場合に向く。KV キャッシュ容量は約 96,069 トークン。長文 48 件ではキャッシュの再計算が発生しうる。今回の試験では preemption は 0 件。検証では 48 件の識別番号と長文 3 問の答えが一致した。

## 初回の速度試験（8 系列、torch.compile 無効）

vLLM 0.24.0 のコンテナ内からストリーミング API を呼ぶ。各並列数で 1 バッチ予熱後、5 バッチの中央値を採用。入力は同一シードの疑似乱数 ID 256 個、出力は EOS を無視して 64 トークン。毎回 cache_salt を変える。速度はバッチ全体の合算、時間はリクエストのバッチ内中央値の中央値。最初の文字は空でないテキストの初回到着時点。モデル間では語彙が異なる。実翻訳の速度・品質や単一カーネルの実行時間には換算できない。

| モデル | 設定 | 合計 tokens/s（1 / 4 / 8 並列） | 最初の文字 ms（1 / 4 / 8） |
|---|---|---|---|
| PLaMo | Eager | 47.23 / 145.08 / 250.64 | 70.57 / 271.11 / 496.25 |
| PLaMo | Graph | 47.21 / 153.15 / 251.03 | 74.48 / 254.94 / 522.01 |
| Qwen | Eager、Prefix Cache 無効 | 21.03 / 74.19 / 125.51 | 138.47 / 465.38 / 885.95 |
| Qwen | Graph、Prefix Cache 無効 | 59.29 / 171.71 / 258.58 | 122.92 / 475.47 / 856.37 |
| Qwen | Graph、Prefix Cache align（採用） | 61.99 / 172.33 / 252.00 | 122.17 / 459.03 / 881.47 |

Qwen の初回比較では Prefix Cache が既定で無効。採用版は `--enable-prefix-caching --mamba-cache-mode align` を明示。旧条件はこの 2 引数の行を除いた YAML のコピーで再現可能。8 並列の合計速度は無効時より約 2.5% 低かった。

### 同じ資料から異なる質問に答える場合

Git Bash で `bash lab.sh prefix`。先頭 2112 トークンを固定し、末尾 16 トークンを毎回変更。応答は 8 トークン。各条件の予熱後 7 回の最初の文字到着時間の中央値。キャッシュ指標はサーバー全体の合計なので、他の利用を止めて測定する。

| サーバー設定 | salt を毎回変更 | salt を共有 | 共有時のヒット総数 |
|---|---:|---:|---:|
| 無効 | 935.8 ms | 901.7 ms | 0 |
| align | 916.1 ms | 76.5 ms | 14784 |

別途、長文の先頭に記載した識別番号、都市、月を問う 3 問で、再利用あり・なしとも 7285、Osaka、April と一致。日英翻訳は両モデルとも各設定で同一文を返した。品質全般を保証する評価ではない。
