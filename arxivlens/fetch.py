"""Step 1 — fetch papers from arXiv.

Uses the free arXiv API (no key required). We keep the title, abstract,
authors and a link so we can cite sources later.
"""

from dataclasses import dataclass

import arxiv


@dataclass
class Paper:
    """A single arXiv paper with the fields we care about."""

    arxiv_id: str
    title: str
    abstract: str
    authors: str
    url: str
    published: str

    @property
    def text(self) -> str:
        """The text we will index: title + abstract.

        We start with abstracts (fast, clean). Full-text PDF parsing can be
        added later, but abstracts already give strong retrieval quality.
        """
        return f"{self.title}\n\n{self.abstract}"


def search(query: str, max_results: int = 20) -> list[Paper]:
    """Search arXiv and return a list of Paper objects.

    Args:
        query: free-text search, e.g. "diffusion models".
        max_results: how many papers to fetch.
    """
    client = arxiv.Client()
    search_req = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance,
    )

    papers: list[Paper] = []
    for result in client.results(search_req):
        papers.append(
            Paper(
                arxiv_id=result.get_short_id(),
                title=result.title.strip().replace("\n", " "),
                abstract=result.summary.strip().replace("\n", " "),
                authors=", ".join(a.name for a in result.authors[:5]),
                url=result.entry_id,
                published=result.published.strftime("%Y-%m-%d"),
            )
        )
    return papers
