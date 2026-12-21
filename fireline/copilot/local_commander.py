"""Lazy local Transformers + PEFT fallback for the incident commander."""
from __future__ import annotations

import json
import os
from pathlib import Path
from threading import Lock
from typing import Any


DEFAULT_BASE_MODEL = "Qwen/Qwen3.5-2B"


class LocalCommander:
    """Load the configured base model and optional Adaption LoRA on first use."""

    def __init__(self, base_model: str | None = None,
                 lora_dir: str | Path | None = None):
        root = Path(__file__).resolve().parents[2]
        local_base = Path(__file__).resolve().parent / "base_model"
        configured_base = base_model or os.environ.get("FIRELINE_COMMANDER_BASE_MODEL")
        self.base_model = (configured_base or
                           (str(local_base) if (local_base / "config.json").is_file()
                            else DEFAULT_BASE_MODEL))
        configured_lora = lora_dir or os.environ.get("FIRELINE_COMMANDER_LORA_DIR")
        self.lora_dir = Path(configured_lora) if configured_lora else root / "runs" / "commander_lora"
        self._model: Any = None
        self._tokenizer: Any = None
        self._device: str | None = None
        self._dtype: Any = None
        self._attempted = False
        self._lock = Lock()

    def _load(self) -> bool:
        if self._model is not None:
            return True
        if self._attempted:
            return False
        with self._lock:
            if self._model is not None:
                return True
            if self._attempted:
                return False
            self._attempted = True
            try:
                import torch
                import transformers
                from transformers import AutoTokenizer

                self._device = "cuda" if torch.cuda.is_available() else "cpu"
                if self._device == "cuda":
                    supports_bfloat16 = getattr(torch.cuda, "is_bf16_supported", lambda: False)
                    dtype = torch.bfloat16 if supports_bfloat16() else torch.float16
                else:
                    dtype = torch.float32
                self._dtype = dtype
                self._tokenizer = AutoTokenizer.from_pretrained(
                    self.base_model, local_files_only=True)
                model_class = transformers.AutoModelForCausalLM
                model_config = Path(self.base_model) / "config.json"
                if model_config.is_file():
                    config = json.loads(model_config.read_text(encoding="utf-8"))
                    architectures = config.get("architectures", [])
                    if any(name.endswith("ForConditionalGeneration")
                           for name in architectures):
                        model_class = transformers.AutoModelForImageTextToText
                model = model_class.from_pretrained(
                    self.base_model, local_files_only=True, dtype=dtype)
                model.to(self._device)
                if self.lora_dir.is_dir():
                    from peft import PeftModel
                    model = PeftModel.from_pretrained(model, str(self.lora_dir),
                                                       is_trainable=False)
                model.eval()
                self._model = model
                return True
            except Exception:
                self._model = None
                self._tokenizer = None
                self._device = None
                self._dtype = None
                return False

    def generate(self, prompt: str, instructions: str,
                 max_new_tokens: int = 384) -> str | None:
        """Return local text when model files and runtime dependencies are available."""
        _raw, usable = self.generate_with_diagnostics(prompt, instructions, max_new_tokens)
        return usable

    def generate_with_diagnostics(self, prompt: str, instructions: str,
                                  max_new_tokens: int = 384) -> tuple[str | None, str | None]:
        """Return decoded output and its validated form for local offline evaluation."""
        if not self._load():
            return None, None
        try:
            import torch

            messages = [{"role": "system", "content": instructions},
                        {"role": "user", "content": prompt}]
            if getattr(self._tokenizer, "chat_template", None):
                rendered = self._tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True)
            else:
                rendered = f"System:\n{instructions}\n\nIncident:\n{prompt}\n\nResponse:"
            inputs = self._tokenizer(rendered, return_tensors="pt")
            inputs = {name: value.to(self._device) for name, value in inputs.items()}
            with torch.inference_mode():
                output = self._model.generate(**inputs, max_new_tokens=max_new_tokens,
                                              do_sample=False)
            input_length = inputs["input_ids"].shape[-1]
            generated = output[0][input_length:]
            text = self._tokenizer.decode(generated, skip_special_tokens=True).strip()
            return text, self._usable_output(text, prompt)
        except Exception:
            return None, None

    @staticmethod
    def _usable_output(text: str, prompt: str) -> str | None:
        candidate = text.strip()
        if candidate.startswith("```json") and candidate.endswith("```"):
            candidate = candidate[7:-3].strip()
        elif candidate.startswith("```") and candidate.endswith("```"):
            candidate = candidate[3:-3].strip()
        if len(candidate) < 8 or candidate == prompt.strip():
            return None
        if candidate.startswith(("{", "[")):
            try:
                parsed = json.loads(candidate)
            except json.JSONDecodeError:
                return None
            if not isinstance(parsed, dict) or not isinstance(parsed.get("assignments"), list):
                return None
            situation = None
            try:
                situation = json.loads(prompt)
            except json.JSONDecodeError:
                pass
            known_units = {item.get("id") for item in situation.get("units", [])
                           if isinstance(item, dict)} if isinstance(situation, dict) else set()
            for assignment in parsed["assignments"]:
                if not isinstance(assignment, dict):
                    return None
                # r2 schema: target_xy + reason; r3 strict schema: target_cell, no prose.
                target = assignment.get("target_xy", assignment.get("target_cell"))
                reason = assignment.get("reason")
                if (not isinstance(assignment.get("unit"), str)
                        or not isinstance(assignment.get("action"), str)
                        or (reason is not None and not isinstance(reason, str))
                        or ("target_xy" in assignment and reason is None)
                        or not isinstance(target, list) or len(target) != 2
                        or not all(isinstance(value, (int, float)) for value in target)
                        or (known_units and assignment["unit"] not in known_units)):
                    return None
        return candidate


def main() -> None:
    commander = LocalCommander()
    print(f"Local commander configured for {commander.base_model}; model loads lazily.")


if __name__ == "__main__":
    main()
