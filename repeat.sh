#!/usr/bin/env bash
# Run from Git Bash, on an idle lab instance. Results never replace older runs.
set -euo pipefail
cd "$(dirname "$0")"
export MSYS_NO_PATHCONV=1
out=${RESULT_DIR:-measurements}
mkdir -p "$out"

measure() {
    local name=$1 script=$2
    shift 2
    local file="$out/$name.jsonl"
    if [[ -e $file ]]; then
        echo "Already exists: $file. Choose a new RESULT_DIR." >&2
        return 1
    fi
    echo "Starting $name at $(date -u)"
    if [[ $script != kernel_time ]]; then set -- "$name" "$@"; fi
    (set -C; docker compose exec -T vllm python3 -u "/lab/$script.py" "$@" > "$file")
    echo "Finished $name at $(date -u)"
}

for stage in "${@:-all}"; do
    case $stage in
        all)
            bash repeat.sh a1 b1 b2 a2 chat1 chat7 chat2 kernel ;;
        a1)
            bash lab.sh qwen throughput
            measure a1 sustain ;;
        b1)
            bash lab.sh qwen stream4
            measure b1 sustain ;;
        b2)
            bash lab.sh qwen stream4
            measure b2 sustain --seed 200000 ;;
        c1|c2)
            bash lab.sh qwen chunk1024
            if [[ "$stage" == c1 ]]; then
                measure c1 sustain
            else
                measure c2 sustain --seed 200000
            fi ;;
        a2)
            bash lab.sh qwen throughput
            measure a2 sustain --seed 200000 ;;
        chat1|chat2)
            bash lab.sh qwen throughput
            measure "$stage" tasks ;;
        chat7)
            bash lab.sh qwen ngram7
            measure chat7 tasks ;;
        kernel)
            measure kernel kernel_time ;;
        *) echo "Unknown stage: $stage" >&2; exit 2 ;;
    esac
done
