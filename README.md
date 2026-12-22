# RTX 3060 で試す vLLM と Open WebUI

RTX 3060 12 GB で、Qwen3.5-4B INT4 の同時処理数と待ち時間、PLaMo 3 Translate 2B の翻訳、Triton カーネルの実行時間を調べる。速度測定はコンテナ内から vLLM に直接送信する。Open WebUI は手動の会話確認用。

**[長時間の再測定と生データ](REPEAT.md)** を最初に読む。96 接続で待ち時間を安定させるなら 48 系列、先読みは CSV のように原文と結果を照合できる場合に絞る。以下の短時間の実験は設定の探索用。

## まず Qwen3.5 を動かす

Windows 11、Git Bash、GPU 対応 Docker Desktop（Linux コンテナ）で検証。認証を無効にしているので個人用 PC のローカル環境に限る。初回は両モデルを取得する。重み・会話履歴は Docker ボリュームに保存する。

```bash
git clone https://github.com/warabinbin/vllm-rtx3060-lab.git
cd vllm-rtx3060-lab
bash lab.sh fetch
bash lab.sh qwen throughput
bash lab.sh verify 48
bash lab.sh load 1 8 24 48  # 短時間の動作確認
```

- [高負荷時の比較](BULK.md) で独立した短い入力をまとめて処理する。
- [1 接続の投機的デコード](DECODE.md) で、一覧の転記と自由記述の速度・出力を比べる。
- [実験手順と測定結果](EXPERIMENTS.md) で CUDA Graph、torch.compile、Prefix Cache を切り替える。翻訳専用の PLaMo は固定した PFN のモデルコードを実行する。
- [RMSNorm の比較](lab/RMSNorm-results.md) で自作 Triton と vLLM の CUDA 実装を測る。自作カーネルは配信サーバーには組み込んでいない。
- [残差加算と RMSNorm の融合](lab/RESIDUAL.md) で、幅 2560 の BF16 テンソルを使って演算をまとめる効果を測る。

## 旧 Qwen2.5-1.5B の実験

以下の単独の `docker compose up` は Qwen2.5 に切り替わる。

Docker Desktop の Linux コンテナと NVIDIA GPU を使用。以下は Git Bash 用。

```bash
docker compose up -d --wait
docker compose ps
curl http://127.0.0.1:8000/v1/models
```

[Open WebUI](http://127.0.0.1:3000) で `qwen-lab` を選ぶ。初回は約 3 GB の重みを取得する。待ち時間は別ターミナルで `docker compose logs -f vllm` を確認。OpenAI 互換 API のベース URL は `http://127.0.0.1:8000/v1`。クライアントがキーを要求する場合は `local` を指定。

**個人用の認証なし構成**。両ポートは IPv4 ループバック限定。同じ PC の他ユーザーも利用できるため、共有 PC や外部公開には使わない。WebUI はオフラインモードで、外部モデルの自動取得を抑えている。

停止は `docker compose stop`。GPU メモリが解放され、モデル・コンパイルキャッシュ・会話履歴は Docker ボリュームに残る。再開は上の起動コマンドを使う。

## 1. 同時実行数と待ち時間

```bash
docker compose exec -T vllm python3 /lab/bench.py
```

ウォームアップ後、同時実行数 1、4、8 で各 24 件を送信する。入力は毎回異なるランダムな 256 トークン、出力は EOS を無視して 128 トークンに固定。文章品質は評価しない。測定中はチャットを止め、別ターミナルで `nvidia-smi -l 1` や `curl -s http://127.0.0.1:8000/metrics | grep -E '^vllm:(num_requests|kv_cache_usage)' ` を見る。

- first_text_ms はリクエスト開始から空でない文字列を最初に受け取るまでの中央値。サーバー内部の最初のトークン生成時刻とはずれる場合がある。
- total_ms は各リクエストの送信からストリーム完了までの中央値。クライアント側で送信枠を待つ時間は含まない。
- output_tok/s は全出力トークン数を 24 件の経過秒数で割った値。1 人あたりの速度は total_ms と合わせて読む。

次にサーバーが一度に処理できる系列数を 2 に絞る。並列 8 のとき、待ち行列と total_ms がどう変わるかを調べる。

```bash
MAX_SEQS=2 docker compose up -d --wait vllm
docker compose exec -T vllm python3 /lab/bench.py
docker compose up -d --wait vllm
```

初期設定は vLLM 0.24.0、Qwen2.5-1.5B-Instruct、FP16、最大長 32768、GPU メモリ利用目標 65%、最大 16 系列、1 ステップ最大 2048 トークン。torch.compile は無効で、生成時のみ CUDA Graphs を使用する。追加実験では `EXEC_MODE='' docker compose up -d --wait vllm` で vLLM 既定の最適化を試せる。初回コンパイルには時間とメモリが必要。複数の最適化が同時に変わるので、速度差を CUDA Graphs 単独の効果とはみなせない。通常の起動コマンドで初期設定に戻る。

### Eager との比較

Git Bash で下記を実行する。切り替え時は推論が一時停止する。

```bash
EXEC_MODE=--enforce-eager docker compose up -d --wait vllm
docker compose exec -T vllm python3 /lab/bench.py
docker compose up -d --wait vllm
docker compose exec -T vllm python3 /lab/bench.py
```

最大長 32768、各条件 24 件での単回測定。入力は毎回異なる。時間は中央値、速度は全体の出力 tokens/s。

| 並列 | モード | 最初の文字 (ms) | 完了 (ms) | 速度 |
|---:|---|---:|---:|---:|
| 1 | Eager | 45.0 | 1961.1 | 63.8 |
| 1 | CUDA Graphs | 45.5 | 1596.7 | 80.2 |
| 4 | Eager | 149.3 | 2206.3 | 227.4 |
| 4 | CUDA Graphs | 144.8 | 1746.2 | 290.8 |
| 8 | Eager | 276.9 | 2131.9 | 479.4 |
| 8 | CUDA Graphs | 293.3 | 1967.3 | 517.7 |

Open WebUI の qwen-lab で組み込みツールを無効化した。設定は ui ボリュームに保存され、新規ボリュームには引き継がれない。再有効化はワークスペースのモデル編集で「組み込みツール」（Built-in Tools）をオンにする。vLLM API の明示的なツール指定には引き続き Hermes を使用できる。

ホスト側で Python と requests を使い、`python lab/webui_ttft.py` で現在の設定を測定できる。チャット履歴なしで「こんにちは」を Open WebUI のストリーミング API に送信し、最初の空でない文字列までを測る。ブラウザの描画時間は含まない。他のリクエストは止めておく。cold は毎回異なる cache_salt、warm は同一の値で事前に 1 回送信。モデルはどちらも読み込み済み。

| 組み込みツール | 入力トークン | cold 中央値（7回） | warm 中央値（7回） |
|---|---:|---:|---:|
| 有効 | 9815 | 1711.1 ms | 79.2 ms |
| 無効 | 30 | 49.3 ms | 47.1 ms |

## 2. RMSNorm のカーネル融合

```bash
docker compose exec -T vllm python3 /lab/rmsnorm.py
```

隠れ次元 1536 の行ごとに `x * rsqrt(mean(x²) + 1e-6) * weight` を計算する。PyTorch の演算列と、1 行を 1 プログラムで処理する Triton 実装を比較。FP32 で集計し、FP16 出力の一致を許容誤差内で確認してから時間を測る。

Triton 版では中間テンソルの読み書きとカーネル起動回数を減らせる。2048 列分のブロックのうち末尾 512 列をマスクする理由と、平均の分母に 1536 を使う理由をコードで確認してみよう。8 行と 2048 行でワープ数を変え、同じ設定が両方で最速になるかを比較する。

これは独立した演習。vLLM は既に専用の RMSNorm カーネルを使っており、このスクリプトは推論サーバーの実装を差し替えない。

## 初回の測定記録

RTX 3060 12 GB、最大長 4096（変更前）、FlashAttention 2 での単回測定。GPU の負荷やクロックによって変動する。

| 同時実行数 | 最初の文字までの中央値 (ms) | 完了までの中央値 (ms) | 全体の出力 (tokens/s) |
|---:|---:|---:|---:|
| 1 | 44.3 | 1913.2 | 66.2 |
| 4 | 147.2 | 2139.9 | 242.1 |
| 8 | 288.4 | 2278.7 | 455.7 |

RMSNorm 単体の中央値（µs）。こちらはモデルのダウンロード中に測定した参考値。

| 行数 | PyTorch Eager | Triton 2 ワープ | 4 ワープ | 8 ワープ |
|---:|---:|---:|---:|---:|
| 8 | 30.72 | 5.12 | 4.10 | 5.12 |
| 2048 | 416.77 | 41.98 | 41.98 | 43.01 |

## 3. Triton と CUDA Graphs の併用

```bash
docker compose exec -T -e TORCHINDUCTOR_COMPILE_THREADS=1 vllm python3 -u /lab/graph_bench.py
```

RTX 3060、PyTorch 2.11.0+cu130、Triton 3.6.0。各セルは独立した 2 回の実行結果（1 回目 / 2 回目、単位 µs）。複合処理は 8 行で RMSNorm → 1536 × 1536 の重みとの行列積 → 残差加算を 4 回繰り返す。Triton で置き換えた部分は RMSNorm のみ。Attention は含まない。

| 方式 | RMSNorm 8 行 | RMSNorm 2048 行 | 複合処理 |
|---|---:|---:|---:|
| PyTorch Eager | 85.09 / 82.90 | 451.08 / 453.14 | 483.73 / 450.27 |
| PyTorch + Graph | 15.51 / 14.54 | 444.50 / 444.34 | 140.02 / 141.00 |
| Triton | 18.02 / 17.42 | 41.89 / 41.76 | 189.84 / 188.21 |
| Triton + Graph | 6.01 / 6.35 | 41.19 / 42.54 | 85.74 / 88.05 |
| torch.compile（Graph 無効） | 44.74 / 47.97 | 49.44 / 49.99 | 209.98 / 213.64 |

各方式をウォームアップ後、測定順を入れ替えながら 11 セット測定。各セットで連続実行の前後に同期し、経過時間を反復数で割った値の中央値を示す。Python の起動処理を含み、コンパイル、グラフ記録、入力コピーは含まない。前節の GPU イベントによる測定とは直接比較できない。Graph では固定バッファを再利用。入力を 2 回更新して Eager に対する相対 L2 誤差が 0.002 未満であることを確認する。
