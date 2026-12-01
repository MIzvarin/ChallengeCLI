"""Ranking shared by chat retrieval and the documentation benchmark."""

import heapq


def top_chunks(rows, vector):
    # Embeddings are normalized before scoring or storage.
    return heapq.nlargest(
        3, rows, key=lambda row: sum(left * right for left, right in zip(row["vector"], vector))
    )
