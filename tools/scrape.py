import trafilatura


def scrape(url: str, timeout: int = 10) -> str | None:
    """Scrape and extract clean text from a URL. Returns None on failure."""
    try:
        downloaded = trafilatura.fetch_url(url)
        if downloaded is None:
            return None
        text = trafilatura.extract(downloaded, include_comments=False, include_tables=True)
        return text
    except Exception:
        return None
