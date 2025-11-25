# tests/test_model_loading.py

from __future__ import annotations

from app.models.llm_service import llm_service, GenerationResult


def test_llm_service_loaded() -> None:
    """
    Ensure the global llm_service is initialized and model/tokenizer exist.
    """
    assert llm_service is not None
    assert llm_service.model is not None
    assert llm_service.tokenizer is not None
    assert llm_service.model_name or llm_service.model_path


def test_llm_service_generate_basic() -> None:
    """
    Ensure generate() works on a tiny prompt and returns sensible data.
    """
    prompt = "Say hello in one short sentence."
    result: GenerationResult = llm_service.generate(prompt, max_new_tokens=16)

    assert isinstance(result, GenerationResult)
    assert isinstance(result.output_text, str)
    assert len(result.output_text) > 0

    assert isinstance(result.input_tokens, int)
    assert isinstance(result.output_tokens, int)
    assert result.input_tokens > 0
    assert result.output_tokens > 0
