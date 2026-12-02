"""Modal server for the Qwen answer-model run. Deploy from the repo root:

modal deploy runs/qwen/scripts/modal_vllm.py
"""

import modal

MODEL_NAME = "Qwen/Qwen3.8-27B"
MODEL_REVISION = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
VLLM_PORT = 8000
MINUTES = 60

app = modal.App("recrag-qwen-vllm")

vllm_image = (
    modal.Image.from_registry("vllm/vllm-openai:v0.34.0")
    .entrypoint([])
    .run_commands("ln -sf $(which python3) /usr/local/bin/python")
    .env(
        {
            "HF_HUB_CACHE": "/root/.cache/huggingface",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "VLLM_LOG_STATS_INTERVAL": "10",
        }
    )
)

hf_cache_vol = modal.Volume.from_name("recrag-qwen-hf-cache", create_if_missing=True)
vllm_cache_vol = modal.Volume.from_name("recrag-qwen-vllm-cache", create_if_missing=True)


@app.server(
    image=vllm_image,
    gpu="H100:1",
    cpu=8,
    memory=96 * 1024,
    max_containers=1,
    scaledown_window=5 * MINUTES,
    startup_timeout=30 * MINUTES,
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
        "/root/.cache/vllm": vllm_cache_vol,
    },
    port=VLLM_PORT,
    routing_region="us-east",
    target_concurrency=128,
    unauthenticated=True,
)
class Server:
    @modal.enter()
    def start(self):
        import subprocess

        cmd = [
            "vllm",
            "serve",
            MODEL_NAME,
            "--revision",
            MODEL_REVISION,
            "--served-model-name",
            MODEL_NAME,
            "--host",
            "0.0.0.0",
            "--port",
            str(VLLM_PORT),
            "--uvicorn-log-level",
            "info",
            "--async-scheduling",
            "--tensor-parallel-size",
            "1",
            "--language-model-only",
            "--reasoning-parser",
            "qwen3",
            "--max-model-len",
            "32768",
            "--max-num-seqs",
            "128",
            "--gpu-memory-utilization",
            "0.92",
            "--enable-prefix-caching",
        ]
        print(" ".join(cmd), flush=True)
        self.process = subprocess.Popen(cmd)

    @modal.exit()
    def stop(self):
        self.process.terminate()
