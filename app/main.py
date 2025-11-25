# app/main.py

from __future__ import annotations

import logging
import time
from typing import Any, Dict, Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.schemas import LocalFixRequest, LocalFixResponse, TokenUsage
from app.models.llm_service import llm_service
from app.config import settings
from app.rag.retriever import recipe_retriever
from app.utils import compute_unified_diff, metrics_logger, MetricsRecord

logger = logging.getLogger(__name__)

# Basic logging configuration (console)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)

app = FastAPI(
    title="Local AI Code-Fix Microservice",
    description=(
        "A local FastAPI service that uses a local Qwen coder model and a "
        "minimal RAG retriever to analyze and remediate vulnerable code snippets."
    ),
    version="0.4.0",
)

# Optional: CORS for frontends
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", tags=["meta"])
def health_check() -> Dict[str, Any]:
    """
    Simple health check endpoint.
    """
    return {"status": "ok"}


@app.post("/local_fix", response_model=LocalFixResponse, tags=["code-fix"])
def local_fix(request: LocalFixRequest) -> LocalFixResponse:
    """
    Implementation of the /local_fix endpoint with RAG context, real diff,
    and metrics logging.

    Behavior:
    - Uses RecipeRetriever to fetch the most relevant remediation guideline (top-1).
    - Builds a prompt that includes:
        - language, CWE, code,
        - retrieved recipe text (if any),
      and asks the model to:
        - rewrite the code securely,
        - provide an explanation.
    - Parses the model response into:
        - fixed_code
        - explanation
    - Computes a unified diff between original and fixed code.
    - Logs metrics (token usage + latency) to console and CSV file.
    """
    logger.info(
        f"Received /local_fix request: language={request.language}, cwe={request.cwe}"
    )

    start_time = time.perf_counter()

    # --- RAG: retrieve top-1 recipe document (if available) ---
    recipe_text: Optional[str] = None
    recipe_name: Optional[str] = None

    retrieved = recipe_retriever.retrieve_top1(request)
    if retrieved is not None:
        doc, score = retrieved
        recipe_text = doc.content
        recipe_name = doc.name
        logger.info(
            f"Using recipe '{recipe_name}' as context for this request "
            f"(similarity={score:.4f})"
        )
    else:
        logger.info("No recipe context available; proceeding without RAG context.")

    # --- Build prompt including recipe context ---
    context_section = ""
    if recipe_text:
        context_section = (
            "Here are security remediation guidelines that may be relevant:\n"
            "----- BEGIN GUIDELINES -----\n"
            f"{recipe_text}\n"
            "----- END GUIDELINES -----\n\n"
        )

    prompt = (
        "You are a secure code remediation assistant.\n"
        "Your task is to:\n"
        "1) Analyze the given code snippet and its CWE classification.\n"
        "2) Using the provided security guidelines (if any), rewrite the code in a more secure way.\n"
        "3) Explain briefly what was insecure and how your changes fix it.\n\n"
        f"Language: {request.language}\n"
        f"CWE: {request.cwe}\n\n"
        f"{context_section}"
        "Vulnerable code:\n"
        f"```{request.language}\n{request.code}\n```\n\n"
        "Respond in two clearly separated sections:\n"
        "----- FIXED CODE -----\n"
        "<your secure rewritten code>\n"
        "----- EXPLANATION -----\n"
        "<your explanation>\n"
    )

    # --- Call the local model ---
    try:
        result = llm_service.generate(prompt, max_new_tokens=512)
        raw_output = result.output_text
        input_tokens = result.input_tokens
        output_tokens = result.output_tokens
    except Exception:
        logger.exception("Error during model generation")
        raw_output = (
            "An internal error occurred while generating the fix. "
            "Please try again later."
        )
        input_tokens = 0
        output_tokens = 0

    # --- Parse model output into fixed_code and explanation ---
    fixed_code, explanation = _parse_fixed_code_and_explanation(raw_output)

    # Fallbacks if parsing failed or model didn't follow format
    if not fixed_code:
        logger.warning("Failed to parse FIXED CODE from model output; using original code.")
        fixed_code = request.code
    if not explanation:
        logger.warning("Failed to parse EXPLANATION from model output; using raw output.")
        explanation = raw_output

    # --- Compute unified diff between original and fixed code ---
    diff_text = compute_unified_diff(
        original=request.code,
        modified=fixed_code,
        fromfile="original",
        tofile="fixed",
    )

    end_time = time.perf_counter()
    latency_ms = (end_time - start_time) * 1000.0

    # --- Log metrics to console ---
    logger.info(
        "Handled /local_fix request: "
        f"recipe={recipe_name}, input_tokens={input_tokens}, "
        f"output_tokens={output_tokens}, latency_ms={latency_ms:.2f}"
    )

    # --- Log metrics to CSV ---
    record = MetricsRecord(
        language=request.language,
        cwe=request.cwe,
        model_used=str(settings.MODEL_PATH),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency_ms=latency_ms,
        recipe_name=recipe_name,
    )
    metrics_logger.log_metrics(record)

    response = LocalFixResponse(
        fixed_code=fixed_code,
        diff=diff_text,
        explanation=explanation,
        model_used=str(settings.MODEL_PATH),
        token_usage=TokenUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        ),
        latency_ms=latency_ms,
    )

    return response


def _parse_fixed_code_and_explanation(raw_output: str) -> tuple[Optional[str], Optional[str]]:
    """
    Parse the model output into (fixed_code, explanation) based on the
    delimiter sections we asked for in the prompt.

    Expected format:

    ----- FIXED CODE -----
    <code here>
    ----- EXPLANATION -----
    <explanation here>
    """
    fixed_code: Optional[str] = None
    explanation: Optional[str] = None

    marker_code = "----- FIXED CODE -----"
    marker_expl = "----- EXPLANATION -----"

    if marker_code in raw_output and marker_expl in raw_output:
        try:
            after_code = raw_output.split(marker_code, 1)[1]
            code_part, expl_part = after_code.split(marker_expl, 1)
            fixed_code = code_part.strip()
            explanation = expl_part.strip()
        except Exception:
            fixed_code = None
            explanation = None
    else:
        fixed_code = None
        explanation = None

    return fixed_code, explanation
