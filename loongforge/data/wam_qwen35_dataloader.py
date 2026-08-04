# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Dataloader for the WAM Qwen3.5 trajectory-SFT JSONL format.

The loader implements the text-SFT path described in ``DATA_FORMAT_SPEC.md``:

* the four chronological frames are decoded and combined into one 2x2 image,
  matching the single ``<image>`` placeholder in ``prompt_text``;
* the 50x5 trajectory is serialized as compact JSON in the assistant response;
* loss is masked over system/user/assistant-prefix tokens;
* the compressed 1x21 ego state and raw trajectory remain available for an
  optional future regression head.

Parquet image payloads are intentionally schema-configurable because the source
document does not define their internal schema. Byte-encoded images and HWC
arrays are supported; unsupported schemas fail with an actionable error.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset, DistributedSampler


PathLike = Union[str, os.PathLike[str]]
ImageResolver = Callable[[str], PathLike]
_CHATML_MESSAGE_RE = re.compile(
    r"<\|im_start\|>(system|user)\n(.*?)<\|im_end\|>\s*",
    flags=re.DOTALL,
)
_ASSISTANT_PREFIX = "<|im_start|>assistant\n"
_PARQUET_IMAGE_COLUMNS = ("image", "image_bytes", "bytes", "data", "value", "jpeg", "jpg", "png")


def serialize_trajectory(trajectory: Sequence[Sequence[float]], precision: int = 6) -> str:
    """Serialize a 50x5 trajectory as stable, compact JSON text."""
    array = np.asarray(trajectory, dtype=np.float32)
    if array.shape != (50, 5):
        raise ValueError(f"gt_traj must have shape (50, 5), got {array.shape}")
    rounded = np.round(array.astype(np.float64), decimals=precision).tolist()
    return json.dumps({"trajectory": rounded}, ensure_ascii=False, separators=(",", ":"))


def decode_ego_status(payload: Mapping[str, Any]) -> torch.Tensor:
    """Decode the base64 (+ optional zstd) ego-state tensor."""
    required = {"base64", "shape", "dtype", "compressed"}
    missing = required.difference(payload)
    if missing:
        raise ValueError(f"ego_status_e2e is missing fields: {sorted(missing)}")

    raw = base64.b64decode(payload["base64"], validate=True)
    compression = str(payload["compressed"]).lower()
    if compression == "zstd":
        try:
            import zstandard
        except ImportError as exc:
            raise ImportError(
                "Decoding ego_status_e2e requires `zstandard`; install it with "
                "`pip install zstandard`."
            ) from exc
        raw = zstandard.ZstdDecompressor().decompress(raw)
    elif compression not in ("", "none", "null"):
        raise ValueError(f"Unsupported ego_status_e2e compression: {compression}")

    dtype = np.dtype(payload["dtype"])
    if dtype != np.dtype("float32"):
        raise ValueError(f"ego_status_e2e dtype must be float32, got {dtype}")
    shape = tuple(int(value) for value in payload["shape"])
    if shape != (1, 21):
        raise ValueError(f"ego_status_e2e shape must be (1, 21), got {shape}")

    expected_bytes = int(np.prod(shape)) * dtype.itemsize
    if len(raw) != expected_bytes:
        raise ValueError(
            f"ego_status_e2e contains {len(raw)} decoded bytes; expected {expected_bytes}"
        )
    return torch.from_numpy(np.frombuffer(raw, dtype=dtype).copy().reshape(shape))


def parse_rendered_prompt(prompt_text: str, assistant_response: str) -> List[Dict[str, str]]:
    """Convert the already-rendered ChatML prompt back to role/content messages."""
    if not isinstance(prompt_text, str) or not prompt_text:
        raise ValueError("condition.prompt_text must be a non-empty string")

    assistant_pos = prompt_text.rfind(_ASSISTANT_PREFIX)
    if assistant_pos < 0 or prompt_text[assistant_pos + len(_ASSISTANT_PREFIX) :].strip():
        raise ValueError(
            "condition.prompt_text must end with '<|im_start|>assistant\\n' and no response"
        )

    prefix = prompt_text[:assistant_pos]
    messages: List[Dict[str, str]] = []
    cursor = 0
    for match in _CHATML_MESSAGE_RE.finditer(prefix):
        if prefix[cursor : match.start()].strip():
            raise ValueError("condition.prompt_text contains unsupported ChatML content")
        messages.append({"role": match.group(1), "content": match.group(2)})
        cursor = match.end()

    if prefix[cursor:].strip() or not messages or messages[-1]["role"] != "user":
        raise ValueError("condition.prompt_text must contain system/user ChatML messages")
    image_count = sum(message["content"].count("<image>") for message in messages)
    if image_count != 1:
        raise ValueError(f"condition.prompt_text must contain exactly one <image>, got {image_count}")

    messages.append({"role": "assistant", "content": assistant_response})
    return messages


@dataclass(frozen=True)
class WAMQwen35DataConfig:
    """Configuration for :class:`WAMQwen35Dataset`."""

    jsonl_path: PathLike
    image_cache_dir: Optional[PathLike] = None
    parquet_image_column: Optional[str] = None
    trajectory_precision: int = 6
    load_images: bool = True
    decode_ego: bool = True
    strict: bool = True


class WAMQwen35Dataset(Dataset):
    """Random-access, worker-safe reader for the 1.9GB WAM JSONL file."""

    def __init__(
        self,
        config: WAMQwen35DataConfig,
        image_resolver: Optional[ImageResolver] = None,
    ) -> None:
        self.config = config
        self.jsonl_path = Path(config.jsonl_path)
        if not self.jsonl_path.is_file():
            raise FileNotFoundError(f"WAM JSONL file not found: {self.jsonl_path}")
        if config.image_cache_dir is None and image_resolver is None and config.load_images:
            raise ValueError(
                "image_cache_dir or image_resolver is required; training-time OBS reads are "
                "intentionally not performed by this dataloader"
            )

        self.image_cache_dir = (
            Path(config.image_cache_dir) if config.image_cache_dir is not None else None
        )
        self.image_resolver = image_resolver
        self._offsets = self._build_offset_index()
        self._file: Optional[io.BufferedReader] = None
        self._file_pid: Optional[int] = None

    def _build_offset_index(self) -> List[int]:
        offsets: List[int] = []
        with self.jsonl_path.open("rb") as handle:
            while True:
                offset = handle.tell()
                line = handle.readline()
                if not line:
                    break
                if line.strip():
                    offsets.append(offset)
        if not offsets:
            raise ValueError(f"WAM JSONL file is empty: {self.jsonl_path}")
        return offsets

    def __len__(self) -> int:
        return len(self._offsets)

    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        state["_file"] = None
        state["_file_pid"] = None
        return state

    def _get_file(self) -> io.BufferedReader:
        pid = os.getpid()
        if self._file is None or self._file.closed or self._file_pid != pid:
            if self._file is not None and not self._file.closed:
                self._file.close()
            self._file = self.jsonl_path.open("rb")
            self._file_pid = pid
        return self._file

    def _read_record(self, index: int) -> Dict[str, Any]:
        handle = self._get_file()
        handle.seek(self._offsets[index])
        line = handle.readline()
        try:
            record = json.loads(line)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid JSONL record at index {index}") from exc
        if not isinstance(record, dict):
            raise ValueError(f"JSONL record {index} must be an object")
        return record

    def _resolve_image(self, obs_path: str) -> Path:
        if self.image_resolver is not None:
            resolved = Path(self.image_resolver(obs_path))
        elif obs_path.startswith("obs://"):
            relative = obs_path[len("obs://") :].lstrip("/")
            resolved = self.image_cache_dir / Path(relative)
        else:
            path = Path(obs_path)
            resolved = path if path.is_absolute() else self.image_cache_dir / path
        if not resolved.is_file():
            raise FileNotFoundError(f"Cached frame not found for {obs_path}: {resolved}")
        return resolved

    def _load_parquet_image(self, path: Path) -> Image.Image:
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise ImportError(
                "Reading parquet frames requires pyarrow; install it with `pip install pyarrow`."
            ) from exc

        table = pq.read_table(path)
        column_name = self.config.parquet_image_column
        if column_name is None:
            column_name = next((name for name in _PARQUET_IMAGE_COLUMNS if name in table.column_names), None)
        if column_name is None or column_name not in table.column_names:
            raise ValueError(
                f"Cannot find an image payload in {path}. Columns: {table.column_names}. "
                "Set parquet_image_column after inspecting the BEVLITE schema."
            )
        if table.num_rows == 0:
            raise ValueError(f"Parquet frame has no rows: {path}")
        payload = table[column_name].combine_chunks()[0].as_py()
        return self._payload_to_image(payload, path)

    @staticmethod
    def _payload_to_image(payload: Any, path: Path) -> Image.Image:
        if isinstance(payload, Mapping):
            payload = next(
                (payload[key] for key in ("bytes", "data", "image") if key in payload),
                payload,
            )
        if isinstance(payload, (bytes, bytearray, memoryview)):
            with Image.open(io.BytesIO(bytes(payload))) as image:
                return image.convert("RGB")

        array = np.asarray(payload)
        if array.ndim == 3 and array.shape[-1] in (1, 3, 4):
            if array.dtype != np.uint8:
                if np.issubdtype(array.dtype, np.floating) and array.max(initial=0) <= 1:
                    array = array * 255
                array = np.clip(array, 0, 255).astype(np.uint8)
            if array.shape[-1] == 1:
                array = array[..., 0]
            return Image.fromarray(array).convert("RGB")
        raise ValueError(
            f"Unsupported parquet payload in {path}: type={type(payload).__name__}, "
            f"shape={getattr(array, 'shape', None)}. Configure a decoder for the actual "
            "BEVLITE schema."
        )

    def _load_frame(self, obs_path: str, image_format: str) -> Image.Image:
        path = self._resolve_image(obs_path)
        if image_format == "jpg":
            with Image.open(path) as image:
                return image.convert("RGB")
        if image_format == "parquet":
            return self._load_parquet_image(path)
        raise ValueError(f"Unsupported image_format: {image_format}")

    @staticmethod
    def _compose_frames(frames: Sequence[Image.Image]) -> Image.Image:
        """Combine four old-to-new frames into a single 2x2 RGB observation."""
        if len(frames) != 4:
            raise ValueError(f"Expected four frames, got {len(frames)}")
        width = max(frame.width for frame in frames)
        height = max(frame.height for frame in frames)
        canvas = Image.new("RGB", (width * 2, height * 2))
        for index, frame in enumerate(frames):
            fitted = ImageOps.pad(frame.convert("RGB"), (width, height), color=(0, 0, 0))
            canvas.paste(fitted, ((index % 2) * width, (index // 2) * height))
        return canvas

    def _validate_record(self, record: Mapping[str, Any], index: int) -> None:
        required = {"sample_key", "images", "image_format", "condition", "gt_traj"}
        missing = required.difference(record)
        if missing:
            raise ValueError(f"Record {index} is missing fields: {sorted(missing)}")
        images = record["images"]
        if not isinstance(images, list) or len(images) != 4:
            raise ValueError(f"Record {index} must contain exactly four images")
        frame_indices = [frame.get("frame_idx") for frame in images]
        current_flags = [frame.get("is_current") for frame in images]
        if frame_indices != [0, 1, 2, 3] or current_flags != [False, False, False, True]:
            raise ValueError(
                f"Record {index} has invalid frame order/current flags: "
                f"{frame_indices}/{current_flags}"
            )
        if record["image_format"] not in ("jpg", "parquet"):
            raise ValueError(f"Record {index} has unsupported image_format")

    def __getitem__(self, index: int) -> Dict[str, Any]:
        record = self._read_record(index)
        if self.config.strict:
            self._validate_record(record, index)

        trajectory = torch.as_tensor(record["gt_traj"], dtype=torch.float32)
        if tuple(trajectory.shape) != (50, 5):
            raise ValueError(f"Record {index} gt_traj must have shape (50, 5)")
        response = serialize_trajectory(
            record["gt_traj"], precision=self.config.trajectory_precision
        )
        condition = record["condition"]
        messages = parse_rendered_prompt(condition["prompt_text"], response)

        images: List[Image.Image] = []
        if self.config.load_images:
            ordered_frames = sorted(record["images"], key=lambda frame: frame["frame_idx"])
            frames = [
                self._load_frame(frame["obs_path"], record["image_format"])
                for frame in ordered_frames
            ]
            images = [self._compose_frames(frames)]

        ego_status = None
        if self.config.decode_ego:
            ego_status = decode_ego_status(condition["ego_status_e2e"])

        return {
            "sample_key": record["sample_key"],
            "messages": messages,
            "images": images,
            "ego_status": ego_status,
            "gt_traj": trajectory,
        }


class WAMQwen35Collator:
    """Tokenize WAM samples with a Qwen3.5 processor and mask prompt loss."""

    def __init__(
        self,
        processor: Any,
        ignore_index: int = -100,
        include_auxiliary_tensors: bool = False,
        pad_to_multiple_of: Optional[int] = None,
    ) -> None:
        self.processor = processor
        self.tokenizer = getattr(processor, "tokenizer", processor)
        self.ignore_index = ignore_index
        self.include_auxiliary_tensors = include_auxiliary_tensors
        self.pad_to_multiple_of = pad_to_multiple_of
        marker = self.tokenizer(_ASSISTANT_PREFIX, add_special_tokens=False)
        self._assistant_marker_ids = list(marker["input_ids"])
        if not self._assistant_marker_ids:
            raise ValueError("Tokenizer produced no IDs for the assistant prefix")

    @staticmethod
    def _to_multimodal_messages(sample: Mapping[str, Any]) -> List[Dict[str, Any]]:
        messages: List[Dict[str, Any]] = []
        images = sample.get("images") or []
        if len(images) != 1:
            raise ValueError("Each WAM sample must contain one composed image")
        for message in sample["messages"]:
            content = message["content"]
            if message["role"] == "user" and "<image>" in content:
                before, after = content.split("<image>", 1)
                parts: List[Dict[str, Any]] = []
                if before:
                    parts.append({"type": "text", "text": before})
                parts.append({"type": "image", "image": images[0]})
                if after:
                    parts.append({"type": "text", "text": after})
                messages.append({"role": "user", "content": parts})
            else:
                messages.append(dict(message))
        return messages

    @staticmethod
    def _find_last_subsequence(sequence: Sequence[int], subsequence: Sequence[int]) -> int:
        for start in range(len(sequence) - len(subsequence), -1, -1):
            if list(sequence[start : start + len(subsequence)]) == list(subsequence):
                return start
        return -1

    def __call__(self, samples: Sequence[Mapping[str, Any]]) -> Dict[str, torch.Tensor]:
        if not samples:
            raise ValueError("Cannot collate an empty batch")
        conversations = [self._to_multimodal_messages(sample) for sample in samples]
        texts = [
            self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
            for messages in conversations
        ]
        images = [sample["images"][0] for sample in samples]
        batch = self.processor(
            text=texts,
            images=images,
            padding=True,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt",
        )

        input_ids = batch["input_ids"]
        attention_mask = batch.get("attention_mask", torch.ones_like(input_ids))
        labels = torch.full_like(input_ids, self.ignore_index)
        for row in range(input_ids.shape[0]):
            valid_positions = attention_mask[row].nonzero(as_tuple=False).flatten()
            valid_ids = input_ids[row, valid_positions].tolist()
            marker_start = self._find_last_subsequence(valid_ids, self._assistant_marker_ids)
            if marker_start < 0:
                raise ValueError(
                    f"Assistant prefix tokens not found for sample {samples[row]['sample_key']}"
                )
            target_offset = marker_start + len(self._assistant_marker_ids)
            target_positions = valid_positions[target_offset:]
            labels[row, target_positions] = input_ids[row, target_positions]
        batch["labels"] = labels

        if self.include_auxiliary_tensors:
            batch["wam_gt_traj"] = torch.stack([sample["gt_traj"] for sample in samples])
            ego_states = [sample.get("ego_status") for sample in samples]
            if all(state is not None for state in ego_states):
                batch["wam_ego_status"] = torch.stack(ego_states)
        return batch


def build_wam_qwen35_dataloader(
    dataset: WAMQwen35Dataset,
    processor: Any,
    batch_size: int = 1,
    num_workers: int = 4,
    shuffle: bool = True,
    drop_last: bool = True,
    pin_memory: bool = True,
    include_auxiliary_tensors: bool = False,
    **dataloader_kwargs: Any,
) -> DataLoader:
    """Build a PyTorch DataLoader suitable for full-parameter Qwen3.5 SFT."""
    sampler = None
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        sampler = DistributedSampler(dataset, shuffle=shuffle)
        shuffle = False
    collator = WAMQwen35Collator(
        processor=processor,
        include_auxiliary_tensors=include_auxiliary_tensors,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        collate_fn=collator,
        drop_last=drop_last,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
        **dataloader_kwargs,
    )
