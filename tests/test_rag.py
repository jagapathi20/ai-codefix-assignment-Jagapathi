# tests/test_rag.py

from __future__ import annotations

from app.rag.retriever import recipe_retriever
from app.schemas import LocalFixRequest


def test_recipes_loaded() -> None:
    """
    Ensure that the retriever has loaded at least one recipe document.
    """
    assert recipe_retriever is not None
    assert len(recipe_retriever.documents) > 0


def test_sql_injection_retrieval() -> None:
    """
    Given a SQL injection-like Java snippet with CWE-89, the retriever should
    pick the SQL injection recipe as top-1 (assuming sql_injection.txt exists).
    """
    request = LocalFixRequest(
        language="java",
        cwe="CWE-89",
        code=(
            'String userId = request.getParameter("userId");\n'
            'String query = "SELECT * FROM users WHERE id = " + userId;\n'
            "Statement stmt = connection.createStatement();\n"
            "ResultSet rs = stmt.executeQuery(query);\n"
        ),
    )

    result = recipe_retriever.retrieve_top1(request)
    assert result is not None, "No recipe retrieved for SQL injection test."

    doc, score = result
    # We expect the sql_injection recipe to be the most relevant
    assert "sql_injection" in doc.name.lower()
    assert isinstance(score, float)
