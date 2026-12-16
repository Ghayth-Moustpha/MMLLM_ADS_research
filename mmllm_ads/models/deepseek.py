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
    _shrink_causal_mask(model.language_model.model)
    if gradient_checkpointing:
        model.language_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
        model.language_model.config.use_cache = False
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return VLM(model, processor, processor.tokenizer)


def _ensure_causal_mask(llama_model, needed: int) -> None:
    """Grow the (shrunk) mask if prompt + new tokens would exceed it (decode-time safety).
    Rounded up to a multiple of 512, not a power of two: transformers 4.38 expands the whole
    mask to fp16 on every forward, so 6 DriveLM views + 512 new tokens (~4.2k) would otherwise
    jump to 8192^2 (128 MiB per step) instead of 4608^2 (40 MiB)."""
    cm = getattr(llama_model, "causal_mask", None)
    if cm is not None and cm.shape[-1] < needed:
        size = -(-needed // 512) * 512
        llama_model.register_buffer(
            "causal_mask", torch.triu(torch.ones(size, size, dtype=torch.bool, device=cm.device), diagonal=1),
            persistent=False)


def _shrink_causal_mask(llama_model, size: int = 4096) -> None:
    """transformers 4.38 registers a bool causal-mask buffer of max_position_embeddings^2
    (16384^2 = 256 MiB for DeepSeek-VL) and expands it to fp16 on every forward (~1 GB
    transient). A 4096 mask covers every sequence here (<= 6 images x 576 + text) and the
    library grows it automatically if a longer sequence ever appears."""
    cm = getattr(llama_model, "causal_mask", None)
    if cm is None or cm.shape[-1] <= size:
        return
    new = torch.triu(torch.ones(size, size, dtype=torch.bool, device=cm.device), diagonal=1)
    llama_model.register_buffer("causal_mask", new, persistent=False)
    del cm
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _patch_input_embeddings(model) -> None:
    """MultiModalityCausalLM defines no get_input_embeddings (base_model_prefix 'multi_modality'
    names no submodule), so PreTrainedModel's default raises NotImplementedError. PEFT calls it
    via enable_input_require_grads() for a non-quantised model with gradient checkpointing on
    (--bits 16 training); delegate to the language model so any such call resolves. Note that
    add_lora() stops PEFT from installing the input-grad hook itself: that hook makes the
    (frozen) embedding output a leaf requiring grad, and DeepSeek-VL's prepare_inputs_embeds
    then splices image features into it in place, which autograd rejects."""
    try:
        model.get_input_embeddings()
    except NotImplementedError:
        lm = getattr(model, "language_model", None)
        if lm is not None:
            model.get_input_embeddings = lm.get_input_embeddings


def add_lora(vlm: VLM, r: int = 8, alpha: int = 16, dropout: float = 0.05) -> VLM:
    from peft import LoraConfig, get_peft_model

    cfg = LoraConfig(
        r=r, lora_alpha=alpha, lora_dropout=dropout, bias="none",
        # regex: only the language model's projections, never the SigLIP encoder
        target_modules=r".*language_model.*\.(" + "|".join(LORA_TARGETS) + ")",
    )
    _patch_input_embeddings(vlm.model)
    core = vlm.model
    # PEFT 0.10 calls core.enable_input_require_grads() for a non-quantised model with gradient
    # checkpointing on (--bits 16). Its forward hook (output.requires_grad_(True) on embed_tokens)
    # turns the frozen embedding output into a leaf requiring grad, and DeepSeek-VL's
    # `inputs_embeds[images_seq_mask] = ...` then raises "a leaf Variable that requires grad is
    # being used in an in-place operation". use_reentrant=False checkpointing does not need the
    # hook (LoRA weights inside checkpointed layers still get gradients), so make it a no-op.
    core.enable_input_require_grads = lambda: None
    try:
        vlm.model = get_peft_model(core, cfg)
    finally:
        del core.enable_input_require_grads  # restore the class method
    hook = getattr(core, "_require_grads_hook", None)
    if hook is not None:  # defensive: never train with the input-grad hook active
        hook.remove()
        del core._require_grads_hook
    for p in vlm.model.parameters():  # fp32 master weights for the adapters (GradScaler needs them)
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float()
    trainable = sum(p.numel() for p in vlm.model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in vlm.model.parameters())
    vlm.lora_info = {"r": r, "alpha": alpha, "dropout": dropout, "targets": list(LORA_TARGETS),
                     "trainable": trainable, "total": total, "trainable_pct": 100 * trainable / total,
                     "expected_trainable": EXPECTED_TRAINABLE}
    print(f"[lora] trainable={trainable:,} / {total:,} ({100 * trainable / total:.2f}%)"
          f"  (thesis: {EXPECTED_TRAINABLE:,})")
    return vlm


# --------------------------------------------------------------------------- prompts / inputs
# DeepSeek-VL's official chat path (VLChatProcessor.__call__(conversations=...)) prepends this
# system prompt; set MMLLM_ADS_NO_SYSTEM_PROMPT=1 to use the bare template instead.
SYSTEM_PROMPT = (
    "You are a helpful language and vision assistant. "
    "You are able to understand the visual content that the user provides, "
    "and assist the user with a variety of tasks using natural language."
)


def chat_prompt(content: str, history=()) -> str:
    """deepseek sft template: '<system>\\n\\nUser: ...\\n\\nAssistant:'.

    history: earlier (user, assistant) turns, rendered as upstream SeparatorStyle.DeepSeek does:
    'User: q1\\n\\nAssistant: a1<eos>User: q2\\n\\nAssistant:'.
    """
    import os

    sys_p = "" if os.environ.get("MMLLM_ADS_NO_SYSTEM_PROMPT") else SYSTEM_PROMPT + "\n\n"
    prev = "".join(f"User: {u.strip()}\n\nAssistant: {a.strip()}{EOS_TEXT}" for u, a in history)
    return f"{sys_p}{prev}User: {content.strip()}\n\nAssistant:"


def _process(vlm: VLM, text: str, images):
    out = vlm.processor(prompt=text, images=list(images), force_batchify=True)
    return out.to(vlm.device, dtype=torch.float16)


def build_train_inputs(vlm: VLM, content: str, images, answer: str, add_eos: bool = True, history=()):
    """Returns processor outputs + labels with loss restricted to the answer tokens.

    add_eos=False reproduces the BDD-X-MCQ objective (loss on the answer letter only).
    """
    prompt = chat_prompt(content, history)
    full = f"{prompt} {answer}" + (EOS_TEXT if add_eos else "")
    batch = _process(vlm, full, images)
    ids = batch.input_ids
    # Text-level prefix (no second image pass): longest common prefix of the token ids,
    # robust to BPE merging across the prompt/answer boundary.
    tok = vlm.tokenizer
    p_ids, f_ids = tok.encode(prompt), tok.encode(full)
    lcp = 0
    while lcp < min(len(p_ids), len(f_ids)) and p_ids[lcp] == f_ids[lcp]:
        lcp += 1
    # every <image_placeholder> token is expanded to num_image_tokens image tokens
    n_img = sum(1 for t in p_ids[:lcp] if t == vlm.processor.image_id)
    n_prefix = lcp + n_img * (vlm.processor.num_image_tokens - 1)
    assert ids.shape[1] == len(f_ids) + len(images) * (vlm.processor.num_image_tokens - 1), \
        "unexpected image-token expansion"
    if n_prefix >= ids.shape[1]:
        raise ValueError(f"empty answer after tokenisation: {answer!r}")
    labels = ids.clone()
    labels[:, :n_prefix] = -100
    labels[ids == vlm.processor.image_id] = -100
    return batch, labels


@torch.no_grad()
def generate(vlm: VLM, content: str, images, max_new_tokens: int = 32, history=()) -> str:
    batch = _process(vlm, chat_prompt(content, history), images)
    core = vlm.core
    _ensure_causal_mask(core.language_model.model, batch.input_ids.shape[1] + max_new_tokens)
    emb = core.prepare_inputs_embeds(**batch)
    tok = vlm.tokenizer
    # Manual greedy decoding, identical to language_model.generate(do_sample=False) for batch 1
    # without padding (position ids = cache positions). LlamaForCausalLM.forward in 4.38 would
    # project *every* prefill position through lm_head and copy it to fp32 (~2.2 GB transient
    # for a 6-view DriveLM prompt); here only the last position is projected, as in answer_loss.
    lm = core.language_model
    am = batch.attention_mask
    out = lm.model(inputs_embeds=emb, attention_mask=am, use_cache=True)
    del emb
    past = out.past_key_values
    next_id = lm.lm_head(out[0][:, -1:]).float().argmax(-1)  # (1, 1)
    ids = []
    for _ in range(max_new_tokens):
        t = next_id.item()
        if t == tok.eos_token_id:
            break
        ids.append(t)
        if len(ids) == max_new_tokens:
            break
        am = torch.cat([am, am.new_ones((am.shape[0], 1))], dim=1)
        out = lm.model(input_ids=next_id, attention_mask=am, past_key_values=past, use_cache=True)
        past = out.past_key_values
        next_id = lm.lm_head(out[0][:, -1:]).float().argmax(-1)
    return tok.decode(ids, skip_special_tokens=True).strip()


def image_placeholders(n: int, sep: str = "") -> str:
    return sep.join([IMAGE_TAG] * n)
