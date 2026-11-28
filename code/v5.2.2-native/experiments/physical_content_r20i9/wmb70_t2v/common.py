"""WMB70 text-to-video evaluation shared inputs.

The 70-case WorldModelBench subset is the same fixed subset used by the
physGen cross-benchmark. T2V prompts follow the official WMB rule:
``text_first_frame + " " + text_instruction``.  The R20IT9-B branch generates
its physical reasoning online with the frozen local Qwen3-VL at evaluation
time; no pre-generated WMB reasoning cache is read.
"""
from __future__ import annotations

import gc
import json
import re
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
MAIN = HERE.parent                      # .../experiments/physical_content_r20i9
V522 = HERE.parents[2]                  # .../code/v5.2.2-native
EXPERIMENTS = V522 / "experiments"
SNAPSHOT = MAIN / "snapshots" / "eval_B_amp48_20261126T153654Z"
CHECKPOINT = MAIN / "runs" / "fresh400_B_1600_blk96_20261126T112333Z" / "step0400.pt"
WMB_PROTOCOL = EXPERIMENTS / "physical_content_v7" / "cross_benchmark_70_60" / "protocol.json"
BENCH = Path("/home/liuzhirui/benchmark")
WAN_DIR = Path("/home/liuzhirui/model/Wan2.2")
WAN_CKPT = WAN_DIR / "Wan2.2-TI2V-5B"
QWEN_CKPT = Path("/home/liuzhirui/model/Qwen3-VL/Qwen3-VL-8B-Instruct")
VILA_PY = BENCH / ".venv-vila/bin/python"
JUDGE = BENCH / "WorldModelBench/vila-ewm-qwen2-1.5b"
OFFICIAL_EVAL = BENCH / "WorldModelBench/evaluation.py"

for _path in (str(SNAPSHOT), str(WAN_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

NUM_FRAMES = 81
WIDTH = 832
HEIGHT = 480
FPS = 24
STEPS = 50
SHIFT = 5.0
CFG = 5.0
NOISE_SEED = 42

REASONING_TASK = (
    "Give one to four numbered causal statements needed for the exact requested action. "
    "Explain relevant contact, applied forces, material response or resulting motion. "
    "Use at most 24 words per statement. Do not add a different tool, scene or action. "
    "Return the statements only."
)


def load_wmb_cases() -> list[dict]:
    data = json.loads(WMB_PROTOCOL.read_text())
    cases = [c for c in data["cases"] if c["benchmark"] == "worldmodelbench70"]
    if len(cases) != 70:
        raise ValueError(f"expected 70 WMB70 cases, found {len(cases)}")
    out = []
    for index, case in enumerate(cases):
        record = case["official_record"]
        prompt = " ".join([record["text_first_frame"].strip(),
                           record["text_instruction"].strip()])
        out.append({
            "id": case["official_id"],
            "domain": case["domain"],
            "subdomain": case["subdomain"],
            "text_first_frame": record["text_first_frame"],
            "text_instruction": record["text_instruction"],
            "prompt": prompt,
            "output_filename": case["output_filename"],
            "official_record": record,
            "index": index,
        })
    return out


def reasoning_prompt(case: dict) -> str:
    return REASONING_TASK + "\nRequested action:\n" + case["text_instruction"]


def clean_relations(text: str) -> list[str]:
    relations = []
    for line in text.splitlines():
        line = re.sub(r"^\s*(?:\d+[.)]\s*|[-*]\s*)", "", line).strip()
        if line:
            relations.append(line)
    if not relations:
        raise ValueError("Qwen returned no reasoning statements")
    return relations


def load_qwen_lm():
    from transformers import AutoTokenizer, Qwen3VLForConditionalGeneration
    tokenizer = AutoTokenizer.from_pretrained(str(QWEN_CKPT), local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(QWEN_CKPT), torch_dtype=torch.bfloat16, device_map={"": "cuda:0"},
        attn_implementation="sdpa", local_files_only=True)
    return tokenizer, model.eval().requires_grad_(False)


def generate_text(model, tokenizer, body: str, limit: int = 256) -> str:
    rendered = tokenizer.apply_chat_template(
        [dict(role="user", content=body)], tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(rendered, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.inference_mode():
        generated = model.generate(
            **inputs, max_new_tokens=limit, do_sample=False, top_k=None, top_p=None,
            temperature=None, use_cache=True, pad_token_id=tokenizer.eos_token_id)
    response = generated[0, inputs["input_ids"].shape[1]:]
    text = tokenizer.decode(response, skip_special_tokens=True).strip()
    endings = model.generation_config.eos_token_id
    endings = {endings} if isinstance(endings, int) else set(endings or [])
    if not text or (len(response) == limit and int(response[-1]) not in endings):
        raise ValueError("Qwen reasoning is empty or unfinished")
    return text


class _T5Encoder:
    def __init__(self, model, tokenizer, text_len=512):
        self.model, self.tokenizer, self.text_len = model, tokenizer, text_len


def load_t5(cfg: dict):
    """Load umt5-xxl on CPU first, then move bf16 weights to the GPU.

    The upstream T5EncoderModel constructs the model directly on CUDA in
    fp32 (~21GB) before converting to bf16, which does not fit a 24GB card.
    """
    from wan.modules.t5 import umt5_xxl, HuggingfaceTokenizer
    root = Path(cfg["paths"]["wan_checkpoint"])
    model = umt5_xxl(encoder_only=True, return_tokenizer=False,
                     dtype=torch.bfloat16, device="cpu").eval().requires_grad_(False)
    state = torch.load(root / "models_t5_umt5-xxl-enc-bf16.pth", map_location="cpu")
    model.load_state_dict(state)
    del state
    model = model.to(dtype=torch.bfloat16, device="cuda")
    tokenizer = HuggingfaceTokenizer(name=str(root / "google/umt5-xxl"),
                                     seq_len=512, clean="whitespace")
    return _T5Encoder(model, tokenizer)


def load_text_mlp(cfg: dict):
    from safetensors import safe_open
    import torch.nn.functional as F
    root = Path(cfg["paths"]["wan_checkpoint"])
    mapping = json.loads(
        (root / "diffusion_pytorch_model.safetensors.index.json").read_text())["weight_map"]
    keys = {k: mapping[k] for k in mapping if k.startswith("text_embedding.")}
    tensors = {}
    for key, shard in keys.items():
        with safe_open(str(root / shard), framework="pt", device="cpu") as reader:
            tensors[key] = reader.get_tensor(key).float().cuda()

    def mlp(x):
        x = F.linear(x, tensors["text_embedding.0.weight"], tensors["text_embedding.0.bias"])
        x = F.gelu(x, approximate="tanh")
        return F.linear(x, tensors["text_embedding.2.weight"], tensors["text_embedding.2.bias"])

    return mlp


def encode_prompt(encoder, prompt: str) -> torch.Tensor:
    tokens = encoder.tokenizer.tokenizer(
        encoder.tokenizer._clean(prompt), return_tensors="pt",
        add_special_tokens=True, truncation=False)
    if tokens["input_ids"].shape[1] > 512:
        raise ValueError("WMB T2V prompt exceeds the native text capacity")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        features = encoder.model(tokens["input_ids"].cuda(), tokens["attention_mask"].cuda())
    return features.float().cpu()


def encode_relations(encoder, mlp, relations: list[str]) -> torch.Tensor:
    values = []
    for relation in relations:
        tokens = encoder.tokenizer.tokenizer(
            encoder.tokenizer._clean(relation), return_tensors="pt",
            add_special_tokens=True, return_offsets_mapping=True, truncation=False)
        offsets = tokens.pop("offset_mapping")[0]
        if tokens["input_ids"].shape[1] > 512:
            raise ValueError("A reasoning statement exceeds the native text capacity")
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            features = encoder.model(tokens["input_ids"].cuda(), tokens["attention_mask"].cuda())
        native = mlp(features.float())[0]
        for word in re.finditer(r"\S+", relation):
            selected = ((offsets[:, 1] > word.start()) & (offsets[:, 0] < word.end())).nonzero().flatten()
            if selected.numel() == 0:
                raise ValueError(f"reasoning word lost its native alignment: {word.group()!r}")
            values.append(native[selected].mean(0))
    if not values:
        raise ValueError("empty reasoning has no native condition")
    return torch.stack(values).to(torch.bfloat16)


def load_null_text(cfg: dict) -> torch.Tensor:
    cached = torch.load(cfg["paths"]["unconditional_text_cache"],
                        map_location="cpu", weights_only=True)
    null = cached["null_text"].float()
    if null.ndim == 2:
        null = null[None]
    return null


def prepare_inputs(cases: list[dict], cfg: dict, *, want_reasoning: bool) -> dict:
    """Generate reasoning online, then encode native T5 values in the same job.

    Qwen and T5 are loaded sequentially and freed before the video model is
    loaded, keeping the 48GB evaluation budget.  No WMB reasoning cache is read
    or written; the per-run reasoning text is stored only in the video metadata.
    """
    started = time.time()
    relations = {}
    if want_reasoning:
        tokenizer, model = load_qwen_lm()
        for position, case in enumerate(cases, 1):
            text = generate_text(model, tokenizer, reasoning_prompt(case), 256)
            relations[case["id"]] = clean_relations(text)
            print(f"[prep] reasoning {position}/{len(cases)} {case['id']}", flush=True)
        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()
    else:
        relations = {case["id"]: [] for case in cases}

    encoder = load_t5(cfg)
    mlp = load_text_mlp(cfg)
    null = load_null_text(cfg)
    prepared = {}
    for position, case in enumerate(cases, 1):
        text = encode_prompt(encoder, case["prompt"])
        native = (encode_relations(encoder, mlp, relations[case["id"]])
                  if want_reasoning else None)
        prepared[case["id"]] = dict(
            relations=relations[case["id"]], text=text, null_text=null.clone(),
            native_condition=native)
        print(f"[prep] text {position}/{len(cases)} {case['id']}", flush=True)
    del encoder, mlp
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[prep] complete in {time.time() - started:.1f}s", flush=True)
    return prepared


def build_evidence(prepared_case: dict) -> dict:
    relations = prepared_case["relations"]
    evidence = {"relations": relations,
                "word_strings": " ".join(relations).split()}
    if prepared_case.get("native_condition") is not None:
        evidence["native_condition"] = prepared_case["native_condition"]
    return evidence


def make_noise(case: dict, seed: int = NOISE_SEED) -> torch.Tensor:
    actual = (int(seed) + int(case["index"])) % (2 ** 63 - 1)
    return torch.randn((1, 48, 21, 30, 52), dtype=torch.float32,
                       generator=torch.Generator(device="cpu").manual_seed(actual))


def video_times(device="cuda") -> torch.Tensor:
    return torch.arange(0, NUM_FRAMES, 4, device=device, dtype=torch.float32)[None] / FPS


def sampling_policy() -> dict:
    return dict(steps=STEPS, shift=SHIFT, cfg=CFG, num_frames=NUM_FRAMES,
                width=WIDTH, height=HEIGHT, fps=FPS, sampler="shifted_euler",
                clamp_first=False, best_of_n=1)
