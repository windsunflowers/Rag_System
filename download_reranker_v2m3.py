import os

# 用国内镜像 + 临时允许联网下载
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_OFFLINE"] = "0"
os.environ["TRANSFORMERS_OFFLINE"] = "0"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

from huggingface_hub import snapshot_download

model = "BAAI/bge-reranker-v2-m3"
print(f"Downloading {model} from mirror ...")
path = snapshot_download(repo_id=model)
print("DOWNLOADED TO:", path)
