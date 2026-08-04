import base64
import json

import numpy as np
import torch
from PIL import Image

from loongforge.data.wam_qwen35_dataloader import (
    WAMQwen35Collator,
    WAMQwen35DataConfig,
    WAMQwen35Dataset,
    decode_ego_status,
    parse_rendered_prompt,
    serialize_trajectory,
)


class _CharacterTokenizer:
    padding_side = "right"

    def __call__(self, text, add_special_tokens=False):
        del add_special_tokens
        return {"input_ids": [ord(character) + 1 for character in text]}


class _FakeProcessor:
    def __init__(self):
        self.tokenizer = _CharacterTokenizer()

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        assert not tokenize
        text = ""
        for message in messages:
            content = message["content"]
            if isinstance(content, list):
                content = "".join(
                    "<image>" if part["type"] == "image" else part["text"]
                    for part in content
                )
            text += f"<|im_start|>{message['role']}\n{content}<|im_end|>\n"
        if add_generation_prompt:
            text += "<|im_start|>assistant\n"
        return text

    def __call__(
        self,
        text,
        images,
        padding,
        pad_to_multiple_of,
        return_tensors,
    ):
        assert images and padding and return_tensors == "pt"
        rows = [self.tokenizer(value)["input_ids"] for value in text]
        width = max(len(row) for row in rows)
        if pad_to_multiple_of:
            width = ((width + pad_to_multiple_of - 1) // pad_to_multiple_of) * pad_to_multiple_of
        input_ids = torch.zeros((len(rows), width), dtype=torch.long)
        attention_mask = torch.zeros_like(input_ids)
        for index, row in enumerate(rows):
            input_ids[index, : len(row)] = torch.tensor(row)
            attention_mask[index, : len(row)] = 1
        return {"input_ids": input_ids, "attention_mask": attention_mask}


def _prompt():
    return (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        "<|im_start|>user\n<image>\nPlan the future trajectory.<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def _record():
    ego = np.arange(21, dtype=np.float32).reshape(1, 21)
    trajectory = np.arange(250, dtype=np.float32).reshape(50, 5).tolist()
    return {
        "sample_key": "1_token",
        "timestamp": "1",
        "sample_token": "token",
        "index": 0,
        "images": [
            {
                "frame_idx": index,
                "is_current": index == 3,
                "obs_path": f"obs://bucket/frame-{index}.jpg",
            }
            for index in range(4)
        ],
        "image_format": "jpg",
        "condition": {
            "prompt_text": _prompt(),
            "ego_status_e2e": {
                "base64": base64.b64encode(ego.tobytes()).decode(),
                "shape": [1, 21],
                "dtype": "float32",
                "compressed": "none",
            },
        },
        "gt_traj": trajectory,
    }


def test_dataset_decodes_and_composes_sample(tmp_path):
    cache = tmp_path / "cache"
    bucket = cache / "bucket"
    bucket.mkdir(parents=True)
    for index in range(4):
        Image.new("RGB", (8, 6), color=(index * 40, 0, 0)).save(
            bucket / f"frame-{index}.jpg"
        )
    jsonl = tmp_path / "data.jsonl"
    jsonl.write_text(json.dumps(_record()) + "\n", encoding="utf-8")

    dataset = WAMQwen35Dataset(
        WAMQwen35DataConfig(jsonl_path=jsonl, image_cache_dir=cache)
    )
    sample = dataset[0]

    assert len(dataset) == 1
    assert sample["sample_key"] == "1_token"
    assert sample["images"][0].size == (16, 12)
    assert sample["ego_status"].shape == (1, 21)
    assert sample["gt_traj"].shape == (50, 5)
    assert sample["messages"][-1]["role"] == "assistant"
    assert sample["messages"][-1]["content"].startswith('{"trajectory":')


def test_collator_masks_everything_before_assistant_response(tmp_path):
    cache = tmp_path / "cache"
    bucket = cache / "bucket"
    bucket.mkdir(parents=True)
    for index in range(4):
        Image.new("RGB", (4, 4)).save(bucket / f"frame-{index}.jpg")
    jsonl = tmp_path / "data.jsonl"
    jsonl.write_text(json.dumps(_record()) + "\n", encoding="utf-8")
    sample = WAMQwen35Dataset(
        WAMQwen35DataConfig(jsonl_path=jsonl, image_cache_dir=cache)
    )[0]

    batch = WAMQwen35Collator(
        _FakeProcessor(), include_auxiliary_tensors=True
    )([sample])
    trained = batch["labels"][0] != -100

    assert trained.any()
    assert not trained[0]
    assert torch.equal(
        batch["labels"][0, trained], batch["input_ids"][0, trained]
    )
    assert batch["wam_gt_traj"].shape == (1, 50, 5)
    assert batch["wam_ego_status"].shape == (1, 1, 21)


def test_format_helpers_validate_shapes_and_chatml():
    trajectory = np.zeros((50, 5), dtype=np.float32)
    response = serialize_trajectory(trajectory)
    messages = parse_rendered_prompt(_prompt(), response)
    ego = decode_ego_status(_record()["condition"]["ego_status_e2e"])

    assert json.loads(response)["trajectory"] == trajectory.tolist()
    assert [message["role"] for message in messages] == [
        "system",
        "user",
        "assistant",
    ]
    assert ego.dtype == torch.float32
