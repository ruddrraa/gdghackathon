import arxiv
import time
from schemas import ContextChunk

RATE_LIMIT_DELAY = 3.5  # arXiv asks for polite usage: about 1 request per 3 seconds


def fetch_papers(query: str, top_k: int = 3) -> list[ContextChunk]:
    """
    Fetches top_k arXiv paper abstracts for a query.
    Returns empty list if no results found.
    Raises RuntimeError on persistent failure.
    """
    for attempt in range(3):
        try:
            client = arxiv.Client(
                page_size=top_k,
                delay_seconds=RATE_LIMIT_DELAY,
                num_retries=2,
            )
            search = arxiv.Search(
                query=query,
                max_results=top_k,
                sort_by=arxiv.SortCriterion.Relevance,
            )
            results = list(client.results(search))
            return [
                ContextChunk(
                    text=(r.summary or "").strip(),
                    source_title=(r.title or "").replace("\n", " ").strip(),
                    source_url=r.entry_id or "",
                    authors=", ".join(a.name for a in (r.authors or [])) or "Unknown",
                    relevance_score=None,
                    page_number=None,
                )
                for r in results
            ]
        except Exception as e:
            if attempt == 2:
                raise RuntimeError(f"ARXIV_TIMEOUT: arXiv API failed after 3 attempts: {str(e)}")
            time.sleep(2 ** attempt)
    return []
