#!/usr/bin/env bash
# Use "bash lab.sh ..." in Git Bash. Do not translate Linux container paths.
set -eu
cd "$(dirname "$0")"
export MSYS_NO_PATHCONV=1
unset EXEC_MODE QWEN_SEQS QWEN_CAPTURE QWEN_CACHE QWEN_MEMORY QWEN_BUDGET
case "${1:-}" in
  fetch) docker compose run --rm --no-deps -T --entrypoint python3 vllm /lab/fetch.py ;;
  qwen|plamo|original)
    files=(-f compose.yaml)
    if [[ "$1" != original ]]; then files+=(-f "$1.yaml"); fi
    case "${2:-default}" in
      eager) export EXEC_MODE=--enforce-eager QWEN_CAPTURE="" ;;
      bulk)
        [[ "$1" == qwen ]] || { echo "bulk is Qwen-only" >&2; exit 2; }
        export QWEN_SEQS=96 QWEN_CAPTURE="--cudagraph-capture-sizes 1 2 4 8 16 24 32 40 48 56 64 72 80 88 96"
        export QWEN_CACHE="--no-enable-prefix-caching" ;;
      stream4|chunk1024)
        [[ "$1" == qwen ]] || { echo "stream4 is Qwen-only" >&2; exit 2; }
        export QWEN_SEQS=64 QWEN_MEMORY=0.78
        if [[ "$2" == chunk1024 ]]; then export QWEN_BUDGET=1024; fi
        export QWEN_CAPTURE="--cudagraph-capture-sizes 1 2 3 4 5 6 7 8 12 16 20 24 32 40 48 56 64"
        export QWEN_CACHE="--enable-prefix-caching --mamba-cache-mode align --stream-interval 4" ;;
      throughput|ngram|ngram7)
        [[ "$1" == qwen ]] || { echo "Qwen-only mode" >&2; exit 2; }
        export QWEN_SEQS=48 QWEN_CAPTURE="--cudagraph-capture-sizes 1 2 3 4 5 6 7 8 12 16 20 24 32 40 48"
        if [[ "$2" != throughput ]]; then
          draft=3
          if [[ "$2" == ngram7 ]]; then draft=7; fi
          export QWEN_CACHE="--enable-prefix-caching --mamba-cache-mode align --speculative-config '{\"method\":\"ngram\",\"num_speculative_tokens\":$draft,\"prompt_lookup_min\":3,\"prompt_lookup_max\":8}'"
        fi ;;
      baseline|graph)
        export EXEC_MODE="-cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY"
        if [[ "$2" == baseline ]]; then export QWEN_SEQS=8 QWEN_CAPTURE=""; fi ;;
      default) ;;
      *) echo "mode: default | baseline | graph | eager | throughput | bulk | stream4 | chunk1024 | ngram | ngram7" >&2; exit 2 ;;
    esac
    docker compose "${files[@]}" up -d --wait
    ;;
  bench) docker compose exec -T vllm python3 -u /lab/sweep.py ;;
  decode) docker compose exec -T vllm python3 -u /lab/decode.py ;;
  load) shift; docker compose exec -T vllm python3 -u /lab/load.py "$@" ;;
  verify) shift; docker compose exec -T vllm python3 -u /lab/verify.py "$@" ;;
  prefix) docker compose exec -T vllm python3 -u /lab/prefix.py ;;
  translate) shift; docker compose exec -T vllm python3 /lab/translate.py "$@" ;;
  *) echo "bash lab.sh fetch | qwen [baseline|graph|eager|throughput|bulk|stream4|chunk1024|ngram|ngram7] | plamo [graph|eager] | original | bench | decode | load | verify | prefix | translate" >&2; exit 2 ;;
esac
