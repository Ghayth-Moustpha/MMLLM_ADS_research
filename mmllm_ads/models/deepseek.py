"""DeepSeek-VL-1.3B wrapper used by every experiment.

Thesis settings (Ch.4-7):
  * model: deepseek-ai/deepseek-vl-1.3b-chat (SigLIP-L 384px vision encoder + 1.3B LLaMA-style LM)
  * vision encoder + projector ("aligner") frozen, kept in fp16 (not quantised)
  * QLoRA on the language model only: r=8, alpha=16, dropout=0.05,
    targets q/k/v/o/gate/up/down_proj  -> 7,569,408 trainable params (0.63%)
  * 8-bit loading for GTSRB and BDD-X, 4-bit for DriveLM (6 GB budget)
  * greedy decoding
"""

from __future__ import annotations

import collections
import collections.abc
from dataclasses import dataclass

# --- attrdict (dependency of deepseek_vl) breaks on Python >= 3.10; shim before import.
for _n in ("Mapping", "MutableMapping", "Sequence"):
    if not hasattr(collections, _n):
        setattr(collections, _n, getattr(collections.abc, _n))

import torch  # noqa: E402

MODEL_ID = "deepseek-ai/deepseek-vl-1.3b-chat"
IMAGE_TAG = "<image_placeholder>"
EOS_TEXT = "<｜end▁of▁sentence｜>"
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
EXPECTED_TRAINABLE = 7_569_408  # reported in the thesis (Sec. 5.3.1)


@dataclass
class VLM:
    model: torch.nn.Module  # MultiModalityCausalLM or PeftModel wrapping it
    processor: object  # deepseek_vl VLChatProcessor
    tokenizer: object

    @property
    def core(self):
        m = self.model
        return m.get_base_model() if hasattr(m, "get_base_model") else m

    @property
    def device(self):
        return next(self.core.language_model.parameters()).device


def load(bits: int = 8, adapter: str | None = None, model_id: str = MODEL_ID,
         gradient_checkpointing: bool = False) -> VLM:
    from deepseek_vl.models import MultiModalityCausalLM, VLChatProcessor  # noqa: F401 (registers classes)
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    import os

    cap = os.environ.get("MMLLM_ADS_VRAM_GB")  # emulate the thesis' 6 GB card on a bigger GPU
    if cap and torch.cuda.is_available():
        total = torch.cuda.get_device_properties(0).total_memory / 1024**3
        torch.cuda.set_per_process_memory_fraction(min(1.0, float(cap) / total))

    processor = VLChatProcessor.from_pretrained(model_id)
    skip =["vision_model", "aligner", "lm_head"]
    if bits == 8:
        qcfg = BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=skip)
    elif bits == 4:
        qcfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                  bnb_4bit_use_double_quant=True,
                                  bnb_4bit_compute_dtype=torch.float16,
                                  llm_int8_skip_modules=skip)
    else:
        qcfg = None
    model = AutoModelForCausalLM.from_pretrained(
        model_id, trust_remote_code=True, torch_dtype=torch.float16,
        quantization_config=qcfg, device_map={"": 0} if torch.cuda.is_available() else None,
    )
    if qcfg is None and torch.cuda.is_available():
        model = model.cuda()
    for p in model.parameters():
        p.requires_grad_(False)
    if gradient_checkpointing:
        model.language_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
        model.language_model.config.use_cache = False
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return VLM(model, processor, processor.tokenizer)


def add_lora(vlm: VLM, r: int = 8, alpha: int = 16, dropout: float = 0.05) -> VLM:
    from peft import LoraConfig, get_peft_model

    cfg = LoraConfig(
        r=r, lora_alpha=alpha, lora_dropout=dropout, bias="none",
        # regex: only the language model's projections, never the SigLIP encoder
        target_modules=r".*language_model.*\.(" + "|".join(LORA_TARGETS) + ")",
    )
    vlm.model = get_peft_model(vlm.model, cfg)
    trainable = sum(p.numel() for p in vlm.model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in vlm.model.parameters())
    print(f"[lora] trainable={trainable:,} / {total:,} ({100 * trainable / total:.2f}%)"
          f"  (thesis: {EXPECTED_TRAINABLE:,})")
    return vlm


# --------------------------------------------------------------------------- prompts / inputs
def chat_prompt(content: str) -> str:
    """deepseek sft template with empty system prompt: 'User: ...\\n\\nAssistant:'."""
    return f"User: {content.strip()}\n\nAssistant:"


def _process(vlm: VLM, text: str, images):
    out = vlm.processor(prompt=text, images=list(images), force_batchify=True)
    return out.to(vlm.device, dtype=torch.float16)


def build_train_inputs(vlm: VLM, content: str, images, answer: str, add_eos: bool = True):
    """Returns processor outputs + labels with loss restricted to the answer tokens.

    add_eos=False reproduces the BDD-X-MCQ objective (loss on the answer letter only).
    """
    prompt = chat_prompt(content)
    full = f"{prompt} {answer}" + (EOS_TEXT if add_eos else "")
    batch = _process(vlm, full, images)
    n_prefix = len(_process(vlm, prompt, images).input_ids[0])
    ids = batch.input_ids
    labels = ids.clone()
    labels[:, :n_prefix] = -100
    labels[ids == vlm.processor.image_id] = -100
    return batch, labels


@torch.no_grad()
def generate(vlm: VLM, content: str, images, max_new_tokens: int = 32) -> str:
    batch = _process(vlm, chat_prompt(content), images)
    core = vlm.core
    emb = core.prepare_inputs_embeds(**batch)
    tok = vlm.tokenizer
    out = core.language_model.generate(
        inputs_embeds=emb, attention_mask=batch.attention_mask,
        pad_token_id=tok.eos_token_id, bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id,
        max_new_tokens=max_new_tokens, do_sample=False, use_cache=True,
    )
    return tok.decode(out[0].cpu().tolist(), skip_special_tokens=True).strip()


def image_placeholders(n: int, sep: str = "") -> str:
    return sep.join([IMAGE_TAG] * n)
