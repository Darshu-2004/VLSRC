"""Base LM wrapper: loads HF causal LM, provides encode / generate / extract hooks.

Designed for bf16/fp16 on a single GPU or multi-GPU via device_map='auto'.
Supports:
    - standard CoT generation (via model.generate)
    - prefix encoding that returns (last_hidden_state, past_key_values)
    - continuing generation from a given past_key_values + inputs_embeds
    - per-step hidden state extraction on a labelled CoT (for PRM training)
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger("vlrsc.models")


_DTYPE_MAP = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "float16": torch.float16,
    "fp16": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
}


@dataclass
class EncodedPrefix:
    """Result of encoding a prompt: KV cache + last-position hidden state."""
    h_last: torch.Tensor          # (1, 1, H) last layer, last token
    past_key_values: object       # HF Cache or tuple-of-tuples
    attention_mask: torch.Tensor  # (1, P)
    prompt_len: int


class LM:
    """Minimal HF causal LM wrapper.

    Args:
        name: HF model id
        dtype: "bf16" (default), "fp16", or "fp32"
        device_map: "auto" for multi-GPU; "cuda" for single
    """

    def __init__(
        self,
        name: str = "Qwen/Qwen2.5-1.5B-Instruct",
        dtype: str = "bfloat16",
        device_map: str = "auto",
    ):
        self.name = name
        self.dtype = _DTYPE_MAP.get(dtype, torch.bfloat16)

        logger.info(f"Loading tokenizer: {name}")
        self.tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        logger.info(f"Loading model: {name} ({dtype}, device_map={device_map})")
        self.model = AutoModelForCausalLM.from_pretrained(
            name,
            torch_dtype=self.dtype,
            device_map=device_map if torch.cuda.is_available() else None,
            trust_remote_code=True,
        )
        self.model.eval()
        self.config = self.model.config
        self.hidden_size = self.config.hidden_size
        # Device of first param — fine for single-device or sharded inference.
        self.device = next(self.model.parameters()).device

        logger.info(
            f"LM ready: H={self.hidden_size}, L={self.config.num_hidden_layers}, "
            f"device={self.device}, dtype={self.dtype}"
        )

    # ── Tokenization ──────────────────────────────────────────────────────

    def encode(self, text: str, to_device: bool = True) -> Dict[str, torch.Tensor]:
        out = self.tokenizer(text, return_tensors="pt", add_special_tokens=True)
        if to_device:
            out = {k: v.to(self.device) for k, v in out.items()}
        return out

    # ── Prefix encoding ───────────────────────────────────────────────────

    @torch.no_grad()
    def encode_prefix(self, prompt: str) -> EncodedPrefix:
        """Forward the prompt once; return KV + last hidden state.

        The returned `h_last` is last-layer, last-position (shape [1,1,H]).
        """
        inputs = self.encode(prompt)
        out = self.model(
            **inputs,
            use_cache=True,
            output_hidden_states=True,
            return_dict=True,
        )
        h_last = out.hidden_states[-1][:, -1:, :].detach()  # (1, 1, H) in model dtype
        return EncodedPrefix(
            h_last=h_last,
            past_key_values=out.past_key_values,
            attention_mask=inputs["attention_mask"],
            prompt_len=int(inputs["input_ids"].shape[1]),
        )

    # ── Plain generation ──────────────────────────────────────────────────

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.95,
        do_sample: bool = True,
        num_return_sequences: int = 1,
        stop_strings: Optional[List[str]] = None,
    ) -> List[str]:
        """Batched sampling. Returns list of decoded completions (no prompt)."""
        inputs = self.encode(prompt)
        input_ids = inputs["input_ids"]
        attn = inputs["attention_mask"]
        gen_kwargs = dict(
            attention_mask=attn,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=max(temperature, 1e-5) if do_sample else 1.0,
            top_p=top_p,
            num_return_sequences=num_return_sequences,
            pad_token_id=self.tokenizer.eos_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        out_ids = self.model.generate(input_ids, **gen_kwargs)
        # Strip prompt tokens
        plen = input_ids.shape[1]
        completions = []
        for seq in out_ids:
            new = seq[plen:]
            text = self.tokenizer.decode(new, skip_special_tokens=True)
            if stop_strings:
                for s in stop_strings:
                    idx = text.find(s)
                    if idx >= 0:
                        text = text[:idx]
            completions.append(text)
        return completions

    # ── Continue from a custom hidden state (Coconut-style thought injection) ──

    @torch.no_grad()
    def continue_from_thought(
        self,
        prefix: EncodedPrefix,
        thought_embed: torch.Tensor,   # (1, T_thought, H) fed as inputs_embeds
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.95,
        do_sample: bool = True,
        stop_strings: Optional[List[str]] = None,
    ) -> Tuple[str, int]:
        """Continue generation starting from a custom thought embedding.

        Injects `thought_embed` at position prompt_len, then autoregressively
        samples up to `max_new_tokens` more tokens, consuming past KV.

        Returns (decoded_text, num_new_tokens).
        """
        thought_embed = thought_embed.to(self.device, dtype=self.dtype)
        T_thought = thought_embed.shape[1]

        # Step 1: feed thought_embed through the model with past_key_values
        attn = torch.cat(
            [prefix.attention_mask,
             torch.ones(1, T_thought, dtype=prefix.attention_mask.dtype,
                        device=prefix.attention_mask.device)],
            dim=1,
        )
        out = self.model(
            inputs_embeds=thought_embed,
            past_key_values=prefix.past_key_values,
            attention_mask=attn,
            use_cache=True,
            return_dict=True,
        )
        past = out.past_key_values
        logits = out.logits[:, -1, :]   # (1, V)

        # Step 2: sample tokens one at a time
        generated_ids: List[int] = []
        for _ in range(max_new_tokens):
            if do_sample:
                probs = F.softmax(logits / max(temperature, 1e-5), dim=-1)
                if top_p < 1.0:
                    probs = _top_p_filter(probs, top_p)
                next_id = torch.multinomial(probs, 1)
            else:
                next_id = logits.argmax(dim=-1, keepdim=True)
            tok = int(next_id.item())
            if tok == self.tokenizer.eos_token_id:
                break
            generated_ids.append(tok)

            attn = torch.cat([attn, torch.ones_like(attn[:, :1])], dim=1)
            out = self.model(
                input_ids=next_id,
                past_key_values=past,
                attention_mask=attn,
                use_cache=True,
                return_dict=True,
            )
            past = out.past_key_values
            logits = out.logits[:, -1, :]

        text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        if stop_strings:
            for s in stop_strings:
                idx = text.find(s)
                if idx >= 0:
                    text = text[:idx]
        return text, len(generated_ids)

    # ── Score a full solution by extracting step-level hidden states ──────

    @torch.no_grad()
    def extract_step_hidden_states(
        self,
        prompt: str,
        solution: str,
        layer_index: int = -1,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass on (prompt + solution) and extract step hidden states.

        Step boundaries = solution tokens whose decoding contains '\\n'.
        Always includes the final token position.
        """
        prompt_ids = self.tokenizer(prompt, return_tensors="pt",
                                    add_special_tokens=True).input_ids
        full_ids = self.tokenizer(prompt + solution, return_tensors="pt",
                                  add_special_tokens=True).input_ids
        prompt_len = int(prompt_ids.shape[1])
        full_ids = full_ids.to(self.device)

        out = self.model(full_ids, output_hidden_states=True, return_dict=True)
        hs = out.hidden_states[layer_index].squeeze(0)  # (T, H)
        solution_hs = hs[prompt_len:]                   # (S, H)
        S = int(solution_hs.shape[0])

        if S == 0:
            return {
                "step_states": torch.empty(0, self.hidden_size, dtype=torch.float32),
                "mean_state": hs[-1].detach().cpu().float(),
                "final_state": hs[-1].detach().cpu().float(),
                "boundary_positions": [],
            }

        solution_token_ids = full_ids[0, prompt_len:].tolist()
        boundaries: List[int] = []
        for i, tid in enumerate(solution_token_ids):
            tok = self.tokenizer.decode([tid])
            if "\n" in tok:
                boundaries.append(i)
        if not boundaries:
            boundaries = list(range(49, S, 50))
        if (S - 1) not in boundaries:
            boundaries.append(S - 1)
        boundaries = sorted(set(boundaries))

        step_states = solution_hs[boundaries].detach().cpu().float()     # (K, H)
        mean_state = solution_hs.mean(dim=0).detach().cpu().float()      # (H,)
        final_state = solution_hs[-1].detach().cpu().float()             # (H,)
        return {
            "step_states": step_states,
            "mean_state": mean_state,
            "final_state": final_state,
            "boundary_positions": boundaries,
        }


# ═══════════════════════════════════════════════════════════════════════════
# Sampling helpers
# ═══════════════════════════════════════════════════════════════════════════

def _top_p_filter(probs: torch.Tensor, top_p: float) -> torch.Tensor:
    """Nucleus filter on a probability tensor of shape (..., V)."""
    sorted_probs, sorted_idx = torch.sort(probs, dim=-1, descending=True)
    cum = torch.cumsum(sorted_probs, dim=-1)
    mask = cum - sorted_probs > top_p
    sorted_probs = sorted_probs.masked_fill(mask, 0.0)
    sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    out = torch.zeros_like(probs)
    out.scatter_(-1, sorted_idx, sorted_probs)
    return out
