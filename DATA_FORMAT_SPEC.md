# WAM-Qwen3.5 SFT 数据格式规格 (Dataloader 规划用)

> 数据文件：`/cache/s30079714/data/test_v4_8k_full_images_4frame/v1.0.2-min-8k-clips.jsonl`
> 训练框架：LoongForge (`Qwen3_5_GPU_SFT-master`)，目标模型 Qwen3.5，全量微调 (full SFT)
> 总样本数：**233,711** 行，文件大小 ~1.9 GB（不含外置图像）

本文档逐字段说明 JSONL 每条样本的数据结构、与 LoongForge SFT 管线的对应关系，以及写 Dataloader 时需要处理的全部细节。**不要凭此文件直接写代码，先读完再规划。**

---

## 1. 总体结构

JSONL 每行一条样本（一条自动驾驶轨迹预测样本），顶层字段：

| 字段 | 类型 | 说明 |
|---|---|---|
| `sample_key` | str | 全局唯一样本 ID，格式 `"<timestamp>_<sample_token>"` |
| `timestamp` | str | 时间戳字符串，如 `"1730258458.783425"` |
| `sample_token` | str | 32 位十六进制哈希，与 timestamp 共同组成 sample_key |
| `index` | int | 该样本在所属 clip 内的帧序号 |
| `images` | list[dict] | **4 帧** BEV/相机图像引用，见 §3 |
| `image_format` | str | 图像存储格式：`"parquet"` 或 `"jpg"`（**两种混合存在**，见 §3.4） |
| `condition` | dict | 条件输入：导航、车速、车道、红灯、prompt、ego 状态张量，见 §4 |
| `gt_traj` | list[list[float]] | **监督标签**：未来轨迹，shape **50 × 5**，见 §5 |

跨行一致性（采样 2000 行验证）：
- `images` 每条恒为 4 帧，`frame_idx` = `[0,1,2,3]`，`is_current` = `[F,F,F,T]`（最后一帧为当前帧）
- `gt_traj` 恒为 50 个点，每点 5 维
- `condition` 的 key 集合在所有行一致
- `prompt_text` 中 **只有 1 个 `<image>` 占位符**，但 `images` 有 4 帧 —— 4 帧是时序堆叠观测，对应单个视觉 token 序列（见 §6）

---

## 2. 样本语义

每条样本表示：给定**当前帧 + 前 3 帧历史**的 BEV/相机观测（4 帧），加上导航指令、自车状态等条件，让模型预测未来 **50 个时间步、每步 5 维** 的轨迹。

这是一个 **VLM/世界-动作模型 (WAM)** 风格的端到端轨迹预测任务，输入是图像序列 + 文本指令，输出是结构化的轨迹序列（而非自由文本）。

---

## 3. `images` 字段（4 帧时序观测）

### 3.1 单帧结构

```json
{
  "frame_idx": 3,
  "is_current": true,
  "obs_path": "obs://yw-ads-training-gy1/data/god/.../image.0.0.0.BEVLITE/.../<token>.parquet"
}
```

| 子字段 | 类型 | 说明 |
|---|---|---|
| `frame_idx` | int | 帧序号 `0..3`，0 最旧、3 最新 |
| `is_current` | bool | 是否为当前预测帧（仅 `frame_idx==3` 为 true） |
| `obs_path` | str | OBS (华为对象存储) 路径，`obs://bucket/...` |

### 3.2 帧顺序约定

4 帧严格按时间从旧到新排列：`frame_idx=0`(最旧) → `1` → `2` → `3`(当前)。时序堆叠喂给视觉编码器（多帧观测）。

### 3.3 `obs_path` 访问要求

- 协议 `obs://`，需配置 S3/OBS 凭据：
  - `S3_ENDPOINT=https://obs.cn-southwest-2.myhuaweicloud.com`
  - `S3_USE_HTTPS=0` / `ACCESS_KEY_ID` / `SECRET_ACCESS_KEY`（见 LOCAL_INFERENCE_GUIDE §1.4）
- **强烈建议** Dataloader 提供**本地缓存/预下载**层：233k 样本 × 4 帧 ≈ 93 万次 OBS 读，训练时同步拉取会成为严重瓶颈。应离线批量预下载到本地盘（如 `/cache/...`），运行时只读本地。

### 3.4 两种 `image_format` 混合（关键）

同一文件内 **parquet 与 jpg 混合**（采样统计：parquet 行 : jpg 行 ≈ 5 : 1）：

| `image_format` | `obs_path` 后缀 | 路径特征 | 说明 |
|---|---|---|---|
| `"parquet"` | `.parquet` | 含 `image.0.0.0.BEVLITE/<timestamp>/<token>.parquet` | BEVLITE 编码的 BEV 特征/图像，需 parquet reader 解析（见 §3.5） |
| `"jpg"` | `.jpg` | 含 `cam_1/` 路径段，如 `.../BEVLITE/<ts>/cam_1/<token>.jpg` | 普通相机 JPEG 图像 |

⚠️ **Dataloader 必须按 `image_format` 分支解码**：
- `jpg` → 直接 `PIL.Image.open` / `cv2.imread`，得到 H×W×3
- `parquet` → `pyarrow`/`pandas` 读 parquet，内部列结构需进一步确认（推测为 BEVLITE 序列化的 BEV 视觉 token 或压缩特征张量，见 §3.5）

建议：先随机抽 1 个 parquet 路径实际下载并 `parquet-tools`/`pandas` 查 schema，把列名、dtype、shape 写进本文档再开始写代码。

### 3.5 parquet 内容（待确认）

BEVLITE parquet 的内部 schema 在本 JSONL 中**不可见**（只给了 obs_path）。规划时需安排一个前置探查步骤：

```bash
# 下载一个 parquet 后查看 schema
python -c "import pyarrow.parquet as pq; t=pq.read_table('xxx.parquet'); print(t.schema); print(t.to_pandas().head())"
```

可能的内容形态（择一，需实测确认）：
1. 编码后的 BEV 视觉 embedding 张量（需对应 ViT/视觉前处理）
2. 多通道 BEV 栅格图（H×W×C 张量，dtype uint8/float16，可能 zstd 压缩）
3. 图像字节 + 元数据（实际还是图像，只是打包进 parquet）

> 注意 `condition.ego_status_e2e` 用了 zstd 压缩 + base64（见 §4.5），parquet 内部可能同样使用压缩，Dataloader 解码时需考虑 `compressed` 字段。

---

## 4. `condition` 字段（条件输入）

| 子字段 | 类型 | 说明 |
|---|---|---|
| `ego_speed` | float | 自车当前速度 (m/s)，如 `15.18` |
| `speed_limit` | float | 当前道路限速 (m/s)，如 `17.22` |
| `red_light_info` | str | 红灯距离描述，如 `"The red light is more than (200) meters away..."` |
| `tbt_text_v2` | dict | 简化版导航 TBT 文本（中英），见 §4.1 |
| `navi_nn_tbt_text` | dict | 详细版导航 + 车道动作文本（中英），见 §4.2 |
| `ego_status_e2e` | dict | 自车状态张量（zstd+base64 压缩），见 §4.5 |
| `prompt_text` | str | **已组装好的完整对话 prompt**，见 §4.3 / §6 |

### 4.1 `tbt_text_v2`（简化导航）

```json
{
  "current_cn": "在前方18.00米处，自车应该保持直行。",
  "current_en": "At 18.00 meters ahead, the vehicle should continue.",
  "future_cn":  "在前方34.62米处，自车应该保持直行。",
  "future_en":  "At 34.62 meters ahead, the vehicle should continue."
}
```

### 4.2 `navi_nn_tbt_text`（导航 + 车道动作，最详细）

8 个 key：`current_cn / current_en / future_cn / future_en`（导航指令）+ `current_lane_action_cn / current_lane_action_en / future_lane_action_cn / future_lane_action_en`（车道类型与可选车道）。

车道动作示例：
```
"The road ahead consists of 4 lanes. From left to right, the lane types are: [left,ahead,ahead,right].The ego vehicle can choose to drive in lane: [4]."
```

### 4.3 `prompt_text`（⚠️ 最重要）

这是一段**已用 Qwen ChatML 模板渲染好的完整文本**，直接就是模型的文本输入。结构：

```
<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
<image>
Current navigation command: At 727.10 meters ahead, the vehicle should continue.
At 743.24 meters ahead, the vehicle should turn_right.
<Ego_States>object_vel:(15.18)</Ego_States>
<Lane_Info>Lane info:...4 lanes...lane: [4].</Lane_Info>
<Speed_Limit>Current road speed limit:(17.22)m/s.</Speed_Limit>
<Red_Light_Info>Red_Light info:The red light is more than (200) meters away...</Red_Light_Info>
Could you please help me outline a plan for my future trajectory?
<|im_end|>
<|im_start|>assistant
```

关键点：
- 使用 **Qwen ChatML** 格式（`<|im_start|>` / `<|im_end|>`），对应 LoongForge 的 `--chat-template qwen2-vl`（见 examples/qwen3.5/finetuning 脚本）
- **只有 1 个 `<image>` 占位符**，但实际有 4 帧图像 → 4 帧需在视觉侧合并为该占位符的视觉输入（多帧堆叠，而非 4 个独立 `<image>`）
- `<image>` 的位置在 user 消息最前面（视觉先于文本）
- 文本内的 XML 风格标签 `<Ego_States>`/`<Lane_Info>`/`<Speed_Limit>`/`<Red_Light_Info>` 是任务专属条件注入，保留原样
- prompt 以 `<|im_start|>assistant\n` 结尾 —— **assistant 的回复内容尚未给出**，监督信号在 `gt_traj`（见 §5/§6）

### 4.4 `prompt_text` 与其它 condition 子字段的关系

`prompt_text` 是 `navi_nn_tbt_text`/`ego_speed`/`speed_limit`/`red_light_info` 的**渲染产物**（英文版本组装而成）。因此：
- **可直接用 `prompt_text` 作为文本输入**，无需重新组装
- 若要做条件增强/反事实实验，可改 `navi_nn_tbt_text` 等源头字段后重新渲染 `prompt_text`

### 4.5 `ego_status_e2e`（压缩张量）

```json
{
  "base64": "KLUv/SBUxQAAcAAAhfByQQAAoEAAAABAAwAAE/A8kgyw",
  "shape": [1, 21],
  "dtype": "float32",
  "compressed": "zstd"
}
```

- 21 维自车状态向量（shape `[1, 21]`），float32
- zstd 压缩后 base64 编码
- 解码：`base64.b64decode` → `zstandard.decompress` → `np.frombuffer(dtype=float32).reshape(1,21)`
- ⚠️ `base64` 串很短（几十字节）说明 21 维向量本身很小；该张量**未出现在 `prompt_text` 中**，说明它是**额外的结构化条件**（可能作为模型旁路输入，或拼到轨迹 head）。Dataloader 需保留并按下游模型设计决定如何注入。

---

## 5. `gt_traj` 字段（监督标签）

- shape：**50 × 5**（50 个未来时间步，每步 5 维）
- 5 维含义（从 LOCAL_INFERENCE_GUIDE 指标 `plan_L2_*` 及轨迹规划惯例推断，**需与模型 owner 确认**）：
  - 推测 `[x, y, heading?, vel, yaw_rate?]` 或 `[x, y, dx, speed, curvature]`
  - 从样本数值看：第 0 点 `[2.965, -0.0006, 0.0004, 15.185, 0.0021]`，最后一帧 `[157.16, 4.53, 0.006, 16.59, -0.0039]` —— 第 1 列单调增（纵向位移 x，0→157m），第 4 列 ≈ 速度（≈15→16.6 m/s，与 `ego_speed` 一致）
- **`gt_traj` 不在 `prompt_text` 里** —— 它是 assistant 回复的内容，但当前是**数值张量**而非文本。
- ⚠️ 这是 WAM SFT 的核心设计决策点（见 §6）：gt_traj 如何喂给 Qwen3.5？数值序列化成文本 token，还是作为独立的回归 head 输出？

---

## 6. Dataloader 规划要点

把以上结构映射到 LoongForge SFT 管线时的关键决策：

### 6.1 样本 → 模型输入的映射

| JSONL 字段 | 模型输入 | 处理方式 |
|---|---|---|
| `images` (4 帧) | 视觉输入 | 解码 4 帧（parquet/jpg 分支）→ 堆叠 → 视觉编码器；对应 prompt 中**单个** `<image>` 占位符 |
| `condition.prompt_text` | 文本输入 | 已是 ChatML 渲染好的 prompt，可直接 tokenize；用 `--chat-template qwen2-vl` |
| `condition.ego_status_e2e` | 结构化条件（旁路） | zstd+base64 解码 → `[1,21]` float32 张量；注入方式待模型设计定 |
| `gt_traj` (50×5) | 监督标签 | **见 §6.2**，需决定序列化方式 |

### 6.2 `gt_traj` 的监督方式（核心决策点）

Qwen3.5 是 LLM/VLM，输出离散 token；`gt_traj` 是连续浮点。两种方案，需与模型设计者确认：

- **方案 A（纯文本 SFT）**：把 50×5 数值序列化为文本（如 `"x:2.97,y:-0.0006,...,"`），作为 `<|im_start|>assistant\n` 后的回复内容，loss 只算 assistant 部分。简单、贴合 LoongForge 现有 SFT 管线（`sft_supervised_utils.py` 的 sharegpt/multimodal 流程），但数值精度损失。
- **方案 B（回归 head）**：Qwen3.5 作 backbone 出 hidden state，接一个轨迹回归 head 输出 50×5，用 MSE/L1 loss。更像原 WAM 推理时的 `traj_head`（见 LOCAL_INFERENCE_GUIDE §4.2），但需自定义 trainer，超出标准 SFT 管线。

> 当前数据里 `prompt_text` 以 `assistant\n` 结尾、无回复内容、`gt_traj` 单独存在 —— 这种布局**两种方案都兼容**。先确认目标方案再写 collator。

### 6.3 图像加载（性能关键）

- 233,711 × 4 ≈ **93.5 万次 OBS 读**。训练时同步拉取会成瓶颈 → 必须做本地预下载/缓存。
- 两种格式分支：`jpg` 走 PIL/cv2；`parquet` 走 pyarrow，需先探查 BEVLITE schema（§3.5）。
- 多 worker DataLoader + OBS 客户端复用；建议 worker 内缓存已下载帧（LRU）。
- 若图像实为 BEV 特征张量（非原图），可能需匹配训练时视觉编码器的输入约定（参考 LoongForge `mm_plugin.py` 的 `image_grid_thw`）。

### 6.4 与 LoongForge 现有 SFT 管线的对接

LoongForge 标准 SFT 数据格式（`configs/data/sft_dataset_config.yaml`）支持 `multimodal` / `multimodal_sharegpt`：

```yaml
multimodal:
  format: sharegpt
  columns:
    messages: messages
    images: images
  tags:
    role_tag: role
    content_tag: content
    user_tag: user
    assistant_tag: assistant
```

即标准格式是 **sharegpt messages + images 列表**。本 JSONL **不是**这个格式（是 WAM 专属结构），因此：

- **要么写一个 adapter**，把每条 JSONL 转成 `{messages:[...], images:[...]}` 的 sharegpt 形式（适合方案 A：gt_traj 序列化进 assistant message），复用 `loongforge/data/sft_supervised_utils.py`
- **要么写自定义 Dataset**（继承/参考 `loongforge/embodied/data/datasets/` 下的 fastwam/pi05 模式），直接读本 JSONL，旁路标准 SFT 管线（适合方案 B：回归 head）

> ⚠️ 现有 `loongforge/embodied/data/datasets/fastwam/` 是基于 **LeRobot 数据集格式**（视频 + action chunk），与本 JSONL 格式完全不同，**不能直接复用**，只能借鉴其「多帧观测 + action horizon」的几何思路。

### 6.5 OBS 凭据与环境

训练脚本需 export（与 LOCAL_INFERENCE_GUIDE 一致）：
```bash
export S3_ENDPOINT=https://obs.cn-southwest-2.myhuaweicloud.com
export S3_USE_HTTPS=0
export ACCESS_KEY_ID=...
export SECRET_ACCESS_KEY=...
```

### 6.6 数据切分

文件 233,711 行无显式 train/val 划分。可按 `sample_key`/`timestamp` 哈希或按 `index` 分桶切分。LoongForge 用 `--split 100,0,0` 类参数控制。

---

## 7. 写 Dataloader 前的待确认清单

写代码前必须先回答这些问题（本文件无法从数据本身确定）：

1. **[ ] gt_traj 监督方式**：方案 A（文本序列化）还是方案 B（回归 head）？—— 决定走标准 SFT 管线还是自定义 trainer
2. **[ ] gt_traj 5 维语义**：每维确切含义（用于归一化/反归一化与 loss 设计）
3. **[ ] parquet 内部 schema**：BEVLITE parquet 里到底存了什么（图像？特征张量？shape/dtype？）—— 需下载一个实测
4. **[ ] 4 帧 → 1 个 `<image>` 的合并方式**：视觉编码器期望多帧堆叠成什么 shape？是否走 Qwen3.5 VL 的 video/多图接口？
5. **[ ] `ego_status_e2e` 是否参与训练**：作为旁路输入，还是仅 prompt 里的 `ego_speed` 已够？
6. **[ ] 图像预下载**：93 万次 OBS 读是否已预下载到本地？本地缓存路径约定？
7. **[ ] tokenizer / chat template**：确认 `--chat-template qwen2-vl` + Qwen3.5 tokenizer，`<image>` token 的 expand 规则（`mm_plugin.py` 的 `image_grid_thw`）
8. **[ ] 是否需要归一化**：gt_traj 数值范围大（x 到 157m），是否按数据集统计做 mean/std 归一化（参考 `compute_stats.py`）

---

## 附：单条样本精简示例（脱敏）

```json
{
  "sample_key": "1730258458.783425_3980603394f65965b3cc20ec961b109d",
  "timestamp": "1730258458.783425",
  "sample_token": "3980603394f65965b3cc20ec961b109d",
  "index": 7,
  "images": [
    {"frame_idx": 0, "is_current": false, "obs_path": "obs://.../...parquet"},
    {"frame_idx": 1, "is_current": false, "obs_path": "obs://.../...parquet"},
    {"frame_idx": 2, "is_current": false, "obs_path": "obs://.../...parquet"},
    {"frame_idx": 3, "is_current": true,  "obs_path": "obs://.../...parquet"}
  ],
  "image_format": "parquet",
  "condition": {
    "ego_speed": 15.183720588684082,
    "speed_limit": 17.22222137451172,
    "red_light_info": "The red light is more than (200) meters away from the ego vehicle.",
    "tbt_text_v2": {"current_en": "At 18.00 meters ahead, the vehicle should continue.", "...": "..."},
    "navi_nn_tbt_text": {"current_en": "At 727.10 meters ahead, the vehicle should continue.", "future_en": "At 743.24 meters ahead, the vehicle should turn_right.", "current_lane_action_en": "...4 lanes...lane: [4].", "...": "..."},
    "ego_status_e2e": {"base64": "KLUv/...", "shape": [1, 21], "dtype": "float32", "compressed": "zstd"},
    "prompt_text": "<|im_start|>system\nYou are a helpful assistant.<|im_end|><|im_start|>user\n<image>\nCurrent navigation command: ...\n<Ego_States>object_vel:(15.18)</Ego_States>\n<Lane_Info>...</Lane_Info>\n<Speed_Limit>...</Speed_Limit>\n<Red_Light_Info>...</Red_Light_Info>\nCould you please help me outline a plan for my future trajectory?\n<|im_end|><|im_start|>assistant\n"
  },
  "gt_traj": [[2.965, -0.0006, 0.0004, 15.185, 0.0021], [5.545, ...], ... /* 共 50 点 */]
}
```
