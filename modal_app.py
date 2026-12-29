"""GPU functions, deployed once and called from jobs.py: MODAL_PROFILE=tachyeoncodes uv run modal deploy modal_app.py

Weights are cached in the Modal volume "rlvr-hf-cache", so each checkpoint downloads once.
"""

import modal

VLLM_VERSION = "0.35.0"

app = modal.App("rlvr-side-effects")
cache = modal.Volume.from_name("rlvr-hf-cache", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(f"vllm=={VLLM_VERSION}", "hf_transfer")
    .env({"HF_HUB_CACHE": "/cache", "HF_HUB_ENABLE_HF_TRANSFER": "1"})
)


@app.function(image=image, volumes={"/cache": cache}, timeout=60 * 60)
def download(model, revision):
    """Fetch weights on a CPU container so GPUs are not billed while downloading."""
    from huggingface_hub import snapshot_download

    snapshot_download(model, revision=revision,
                      allow_patterns=["*.json", "*.jinja", "*.safetensors", "*.txt", "*.model"],
                      ignore_patterns=["original/*", "metal/*"])
    cache.commit()


@app.function(image=image, gpu="A100-80GB", volumes={"/cache": cache}, timeout=2 * 60 * 60)
def chat(model, revision, conversations, sampling, max_model_len, n_gpus=1, template_kwargs=None):
    """Run conversations through one model. Returns one list of samples per conversation, in order.

    Ask for more GPUs with chat.with_options(gpu="A100-80GB:2").spawn(..., n_gpus=2).
    """
    from vllm import LLM, SamplingParams

    llm = LLM(model=model, revision=revision, tensor_parallel_size=n_gpus, max_model_len=max_model_len,
              gpu_memory_utilization=0.92, seed=sampling.get("seed", 0))
    outs = llm.chat(conversations, SamplingParams(**sampling), chat_template_kwargs=template_kwargs)
    return [[{"text": c.text, "n_tokens": len(c.token_ids), "finish_reason": c.finish_reason}
             for c in o.outputs] for o in outs]
