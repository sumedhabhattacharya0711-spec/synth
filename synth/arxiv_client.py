"""
arxiv_client.py — one shared, rate-limited arXiv API client.

arXiv asks API users to make at most one request every 3 seconds. The
arxiv library enforces delay_seconds only between requests made through
the SAME Client object, so every arXiv search in synth goes through the
single client below (the orchestrator and the librarian used to create
their own, which let requests burst and triggered HTTP 429s).

Rate limits (429), server errors (5xx) and network failures are retried
with a growing wait; other HTTP errors are raised immediately.
"""

import time

import arxiv
import requests

ARXIV_MIN_INTERVAL = 3.0       # seconds between requests (arXiv API terms)
ARXIV_RETRY_WAITS = (5, 10)    # extra waits before each retry
ARXIV_PAGE_SIZE = 10           # we never need more than a handful of results

_client = arxiv.Client(page_size=ARXIV_PAGE_SIZE,
                       delay_seconds=ARXIV_MIN_INTERVAL,
                       num_retries=0)          # retries handled below


def _retryable(exc):
    if isinstance(exc, arxiv.HTTPError):
        return exc.status == 429 or exc.status >= 500
    return isinstance(exc, (arxiv.UnexpectedEmptyPageError,
                            requests.RequestException))


def arxiv_results(query, max_results=5, sort_by=arxiv.SortCriterion.Relevance):
    """Run one arXiv search through the shared client and return a list of
    arxiv.Result. Raises the last error if every attempt fails."""
    search = arxiv.Search(query=query, max_results=max_results, sort_by=sort_by)
    for attempt in range(len(ARXIV_RETRY_WAITS) + 1):
        try:
            return list(_client.results(search))
        except Exception as e:
            if attempt == len(ARXIV_RETRY_WAITS) or not _retryable(e):
                raise
            wait = ARXIV_RETRY_WAITS[attempt]
            print(f"    arXiv {getattr(e, 'status', type(e).__name__)}, "
                  f"retrying in {wait}s...")
            time.sleep(wait)
