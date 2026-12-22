"""Populate the existing Docker HF volume, without starting an inference engine."""
import os
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "120"
from huggingface_hub import snapshot_download

for repo, rev in [
    ("Intel/Qwen3.5-4B-int4-AutoRound", "0a857215cab37e8caa857a053005a73cf98ff2c4"),
    ("pfnet/plamo-3-translate-2b", "e0a6fc1aa46e5ce72de7ec670a418b189deacd38"),
]:
    print(snapshot_download(repo, revision=rev, max_workers=2,
                            ignore_patterns=["figures/*"]))
