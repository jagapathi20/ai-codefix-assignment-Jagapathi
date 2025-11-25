from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional, Dict, Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from app.config import settings

logger = logging.getLogger(__name__)


@dataclass
class GenerationResult:
    output_text: str
    input_tokens: int
    output_tokens: int


class LLMService:
    """
    Wrapper around a local Qwen2.5 coder model using HuggingFace transformers.

    - Loads from a local directory.
    - Provides a `generate` method.
    - Returns token counts for prompt and completion.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        device: Optional[str] = None,
        torch_dtype: Optional[torch.dtype] = None,
        max_new_tokens_default: Optional[int] = None,
        temperature_default: Optional[float] = None,
        top_p_default: Optional[float] = None,
    ) -> None:
        # Model path: local directory containing config.json, tokenizer, model.safetensors, etc.
        self.model_path = str(model_path or settings.MODEL_PATH)

        # Defaults from config if not provided
        self.max_new_tokens_default = (
            max_new_tokens_default
            if max_new_tokens_default is not None
            else settings.MAX_NEW_TOKENS_DEFAULT
        )
        self.temperature_default = (
            temperature_default
            if temperature_default is not None
            else settings.TEMPERATURE_DEFAULT
        )
        self.top_p_default = (
            top_p_default
            if top_p_default is not None
            else settings.TOP_P_DEFAULT
        )

        # Device selection
        if device is not None:
            self.device = device
        else:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # Dtype selection
        if torch_dtype is not None:
            self.torch_dtype = torch_dtype
        else:
            if self.device == "cuda":
                # safer default on GPU; change to float16 if you prefer
                self.torch_dtype = torch.bfloat16
            else:
                self.torch_dtype = torch.float32

        self.tokenizer = None
        self.model = None

        self._load_model()

    def _load_model(self) -> None:
        """
        Load tokenizer and model from local directory into memory.
        """
        logger.info(f"Loading tokenizer from local path: {self.model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            local_files_only=True,  # important: no network
        )

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        logger.info(
            f"Loading model from local path: {self.model_path} "
            f"on device={self.device}, dtype={self.torch_dtype}"
        )

        # Use dtype instead of torch_dtype to avoid deprecation warnings
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            local_files_only=True,  # important: no network
            dtype=self.torch_dtype,
            device_map="auto" if self.device == "cuda" else None,
            low_cpu_mem_usage=True,
        )

        if self.device != "cuda":
            self.model.to(self.device)

        self.model.eval()
        logger.info("Local model loaded and ready for inference.")

    def _encode(self, text: str) -> Dict[str, torch.Tensor]:
        """
        Tokenize input text and move tensors to the model's device.
        """
        assert self.tokenizer is not None, "Tokenizer not loaded."
        encoded = self.tokenizer(
            text,
            return_tensors="pt",
            padding=False,
            truncation=False,
        )
        encoded = {k: v.to(self.model.device) for k, v in encoded.items()}
        return encoded

    def _decode(self, token_ids: torch.Tensor) -> str:
        """
        Decode token IDs into a string.
        """
        assert self.tokenizer is not None, "Tokenizer not loaded."
        return self.tokenizer.decode(token_ids, skip_special_tokens=True)

    def generate(
        self,
        prompt: str,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        extra_generate_kwargs: Optional[Dict[str, Any]] = None,
    ) -> GenerationResult:
        """
        Generate text from the given prompt and return:
        - output text (completion only, excluding prompt),
        - input token count,
        - output token count.
        """
        if max_new_tokens is None:
            max_new_tokens = self.max_new_tokens_default
        if temperature is None:
            temperature = self.temperature_default
        if top_p is None:
            top_p = self.top_p_default
        if extra_generate_kwargs is None:
            extra_generate_kwargs = {}

        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Model or tokenizer not loaded.")

        # Tokenize prompt
        inputs = self._encode(prompt)
        input_ids = inputs["input_ids"]
        input_token_count = input_ids.shape[-1]

        # Generate completion
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True if temperature > 0 else False,
                temperature=temperature,
                top_p=top_p,
                pad_token_id=self.tokenizer.pad_token_id,
                **extra_generate_kwargs,
            )

        # HF generate returns [batch, seq_len]; we have batch size 1
        generated_ids = output_ids[0]

        # Slice completion tokens (everything after the prompt)
        completion_ids = generated_ids[input_token_count:]
        completion_text = self._decode(completion_ids)
        output_token_count = completion_ids.shape[-1]

        return GenerationResult(
            output_text=completion_text.strip(),
            input_tokens=input_token_count,
            output_tokens=output_token_count,
        )


# Singleton instance to import and reuse across the app
llm_service = LLMService()


if __name__ == "__main__":
    """
    Manual test:
    From project root, run:
        python -m app.models.llm_service
    """
    logging.basicConfig(level=logging.INFO)

    test_prompt = (
        "You are a code assistant. Fix the following Python code and explain briefly:\n\n"
        "def add(a,b):\n"
        "print(a + b)\n"
    )

    result = llm_service.generate(test_prompt, max_new_tokens=64)
    print("=== Input tokens:", result.input_tokens)
    print("=== Output tokens:", result.output_tokens)
    print("=== Output text ===")
    print(result.output_text)
