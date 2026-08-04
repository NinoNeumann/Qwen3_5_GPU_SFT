"""Minimal WAM dataloader setup for Qwen3.5 full SFT."""

from transformers import AutoProcessor

from loongforge.data import (
    WAMQwen35DataConfig,
    WAMQwen35Dataset,
    build_wam_qwen35_dataloader,
)


MODEL_PATH = "/cache/models/Qwen3.5-27B"
DATA_PATH = "/cache/s30079714/data/test_v4_8k_full_images_4frame/v1.0.2-min-8k-clips.jsonl"
IMAGE_CACHE_DIR = "/cache/s30079714/obs-cache"


processor = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True)
dataset = WAMQwen35Dataset(
    WAMQwen35DataConfig(
        jsonl_path=DATA_PATH,
        image_cache_dir=IMAGE_CACHE_DIR,
        # Set this after inspecting one BEVLITE parquet file if auto-detection
        # does not find image/image_bytes/bytes/data/value/jpeg/jpg/png.
        parquet_image_column=None,
    )
)
dataloader = build_wam_qwen35_dataloader(
    dataset,
    processor,
    batch_size=1,
    num_workers=8,
)

# The resulting batch contains input_ids, attention_mask, labels and Qwen3.5
# vision tensors. System/user/prefix labels are -100; only trajectory response
# tokens contribute to the standard causal-LM SFT loss.
batch = next(iter(dataloader))
print({key: tuple(value.shape) for key, value in batch.items() if hasattr(value, "shape")})
