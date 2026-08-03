"""Retrieval node — fetch the invoice chunks most relevant to the query.

For an invoice chatbot we (almost) always want to retrieve, so there is no
need to spend an extra LLM round-trip asking the model to "decide" whether to
call a retrieval tool. We just run the vector similarity search directly.

Contract (unchanged): reads state["query"] + state["db"], writes state["content"].
"""


def retrieval_node(state):
    """Semantic-search the vector store for the top-k relevant chunks.

    Args:
        state: RAG subgraph state (needs "query" and "db").

    Returns:
        state, with "content" set to the retrieved text (or a no-match note).
    """
    query = state["query"]
    db = state["db"]

    docs = db.similarity_search(query, k=5)

    if docs:
        # Include metadata (vendor / file name) so generation can cite sources.
        content = "\n\n".join(
            f"{doc.metadata}\n{doc.page_content}" for doc in docs
        )
    else:
        content = "No relevant invoices found."

    state["content"] = content
    return state
