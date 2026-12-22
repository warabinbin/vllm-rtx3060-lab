"""Sample vLLM metrics during a separate load run. Single-engine setup only."""
import re
import sys
import time
from urllib.request import urlopen


def sample():
    with urlopen('http://127.0.0.1:8000/metrics', timeout=5) as r:
        metrics = r.read().decode().splitlines()

    def find(name):
        matches = [line for line in metrics if line.startswith('vllm:' + name + '{')]
        if len(matches) != 1:
            raise ValueError(f'Expected one series for {name}, got {len(matches)}')
        return matches[0]

    config = dict(re.findall(r'(\w+)="([^"]*)"', find('cache_config_info')))
    values = [float(find(key).split()[-1]) for key in (
        'num_requests_running', 'num_requests_waiting', 'kv_cache_usage_perc',
        'num_preemptions_total')]
    return config, values


if __name__ == '__main__':
    print('elapsed_s,running,waiting,kv_used_pct,preemptions_total')
    start = time.monotonic()
    for i in range(int(sys.argv[1]) if len(sys.argv) > 1 else 60):
        if i:
            time.sleep(1)
        cfg, (running, waiting, usage, preemptions) = sample()
        if not i:
            print({k: cfg[k] for k in ('num_gpu_blocks', 'block_size', 'mamba_cache_mode',
                                      'gpu_memory_utilization')}, file=sys.stderr)
        print(f'{time.monotonic()-start:.2f},{running:g},{waiting:g},{usage*100:.2f},{preemptions:g}',
              flush=True)
