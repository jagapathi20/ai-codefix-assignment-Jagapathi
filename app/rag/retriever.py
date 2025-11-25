from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import torch
from sentence_transformers import SentenceTransformer
from torch import Tensor

from app.config import settings
from app.schemas import LocalFixRequest

logger = logging.getLogger(__name__)


@dataclass
class RecipeDocument:
    """
    Represents a single remediation 'recipe' loaded from a text file.
    """
    name: str
    path: Path
    content: str
    embedding: Tensor


class RecipeRetriever:
    """
    Minimal RAG-style retriever using SentenceTransformers.

    - Loads all .txt files under settings.RECIPES_DIR at startup.
    - Embeds each file.
    - On query, embeds the query text and returns the top-1 closest recipe.
    """

    def __init__(self) -> None:
        logger.info("Initializing RecipeRetriever...")

        self.recipes_dir: Path = settings.RECIPES_DIR
        self.embedding_model_name: str = settings.EMBEDDING_MODEL_NAME

        # Load embedding model
        logger.info(f"Loading SentenceTransformer model: {self.embedding_model_name}")
        self.embedder: SentenceTransformer = SentenceTransformer(
            self.embedding_model_name
        )

        # Storage for recipe docs
        self.documents: List[RecipeDocument] = []

        # Pre-load and embed all recipes
        self._load_and_embed_recipes()
        logger.info(
            f"RecipeRetriever initialized with {len(self.documents)} recipe documents."
        )

    def _load_and_embed_recipes(self) -> None:
        """
        Load all .txt files from recipes directory and compute embeddings.
        """
        if not self.recipes_dir.exists():
            logger.warning(
                f"Recipes directory {self.recipes_dir} does not exist. "
                f"No remediation recipes will be available."
            )
            return

        txt_files = sorted(self.recipes_dir.glob("*.txt"))
        if not txt_files:
            logger.warning(
                f"No .txt recipe files found in {self.recipes_dir}. "
                f"RAG context will be empty."
            )
            return

        contents: List[str] = []
        paths: List[Path] = []

        for path in txt_files:
            try:
                text = path.read_text(encoding="utf-8")
                contents.append(text)
                paths.append(path)
            except Exception as e:
                logger.exception(f"Failed to read recipe file: {path}: {e}")

        if not contents:
            logger.warning("No recipe contents loaded; skipping embedding.")
            return

        logger.info(f"Embedding {len(contents)} recipe documents...")
        with torch.no_grad():
            embeddings = self.embedder.encode(
                contents,
                convert_to_tensor=True,
                show_progress_bar=False,
            )

        # Store as RecipeDocument objects
        for path, content, emb in zip(paths, contents, embeddings):
            doc = RecipeDocument(
                name=path.stem,
                path=path,
                content=content,
                embedding=emb,
            )
            self.documents.append(doc)

        logger.info("Finished embedding recipe documents.")

    def _build_query_text(self, request: LocalFixRequest) -> str:
        """
        Build a query string from the request that the embedder will use.
        """
        return (
            f"Language: {request.language}\n"
            f"CWE: {request.cwe}\n"
            "Code:\n"
            f"{request.code}\n"
        )

    def retrieve_top1(self, request: LocalFixRequest) -> Optional[Tuple[RecipeDocument, float]]:
        """
        Retrieve the top-1 most similar recipe document for this request.

        Returns:
            (RecipeDocument, similarity_score) or None if no recipes loaded.
        """
        if not self.documents:
            logger.warning("No recipe documents available in retriever.")
            return None

        query_text = self._build_query_text(request)
        logger.info("Embedding query for recipe retrieval...")

        with torch.no_grad():
            query_emb = self.embedder.encode(
                query_text,
                convert_to_tensor=True,
                show_progress_bar=False,
            )

        # Compute cosine similarity with each recipe embedding
        doc_embeddings = torch.stack([doc.embedding for doc in self.documents], dim=0)
        # (num_docs,)
        similarities = torch.nn.functional.cosine_similarity(
            query_emb.unsqueeze(0), doc_embeddings, dim=1
        )

        # Get index of top-1
        top_idx = int(torch.argmax(similarities).item())
        top_score = float(similarities[top_idx].item())
        top_doc = self.documents[top_idx]

        logger.info(
            f"Top-1 retrieved recipe: {top_doc.name} "
            f"(similarity={top_score:.4f})"
        )

        return top_doc, top_score


# Singleton retriever instance to be reused across the app
logger.info("Creating global recipe_retriever instance...")
recipe_retriever = RecipeRetriever()
logger.info("Global recipe_retriever instance created.")
