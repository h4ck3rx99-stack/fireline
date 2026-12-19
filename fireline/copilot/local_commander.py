"""Lazy local Transformers + PEFT fallback for the incident commander."""
from __future__ import annotations

import os
from pathlib import Path
from threading import Lock
from typing import Any


DEFAULT_BASE_MODEL = "Qwen/Qwen3.5-0.8B"


class LocalCommander:
    """Load the configured base model and optional Adaption LoRA on first use."""

    def __init__(self, base_model: str | None = None,
                 lora_dir: str | Path | None = None):
        root = Path(__file__).resolve().parents[2]
        self.base_model = base_model or os.environ.get(
            "FIRELINE_COMMANDER_BASE_MODEL", DEFAULT_BASE_MODEL)
        configured_lora = lora_dir or os.environ.get("FIRELINE_COMMANDER_LORA_DIR")
        self.lora_dir = Path(configured_lora) if configured_lora else root / "runs" / "adaption_lora"
        self._model: Any = None
        self._tokenizer: Any = None
        self._device: str | None = None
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
                from transformers import AutoModelForCausalLM, AutoTokenizer

                self._device = "cuda" if torch.cuda.is_available() else "cpu"
                dtype = torch.float16 if self._device == "cuda" else torch.float32
                self._tokenizer = AutoTokenizer.from_pretrained(
                    self.base_model, local_files_only=True)
                model = AutoModelForCausalLM.from_pretrained(
                    self.base_model, local_files_only=True, torch_dtype=dtype)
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
                return False

    def generate(self, prompt: str, instructions: str,
                 max_new_tokens: int = 384) -> str | None:
        """Return local text when model files and runtime dependencies are available."""
        if not self._load():
            return None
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
            return text or None
        except Exception:
            return None


def main() -> None:
    commander = LocalCommander()
    print(f"Local commander configured for {commander.base_model}; model loads lazily.")


if __name__ == "__main__":
    main()
