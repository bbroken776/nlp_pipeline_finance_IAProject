import csv
import os
import time
from difflib import SequenceMatcher
from typing import Dict, List, Optional

import requests
import trafilatura
from bs4 import BeautifulSoup
from logger_utils import log_banner, log_error, log_info, log_section_header, log_warning
from text_utils import clean_eco_article_text

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0 Safari/537.36"
    )
}

MINIMUM_WORDS_PER_ARTICLE = 1000
MAX_ARTICLES_TO_DOWNLOAD = 10
MAX_LINKS_PER_SOURCE = 60

OUTPUT_ARTICLE_DIRECTORY = "noticias_financas"
os.makedirs(OUTPUT_ARTICLE_DIRECTORY, exist_ok=True)
ARTICLE_METADATA_CSV = os.path.join(OUTPUT_ARTICLE_DIRECTORY, "metadata.csv")

NEWS_SOURCES = [
    {
        "name": "ECO_Financas",
        "type": "html",
        "base": "https://eco.sapo.pt/topico/financas/",
        "domain": "https://eco.sapo.pt",
    },
]


def fetch_article_links_from_source(source: Dict) -> List[str]:
    links: List[str] = []
    try:
        response = requests.get(source["base"], timeout=10, headers=HEADERS)
        response.raise_for_status()
    except Exception as error:
        log_error(f"Error fetching base page {source['base']}: {error}")
        return []

    soup = BeautifulSoup(response.text, "html.parser")
    for anchor in soup.find_all("a", href=True):
        href = anchor["href"]
        if href.startswith("/"):
            href = source["domain"] + href

        if (
            "eco.sapo.pt" in href
            and "/20" in href
            and "/topico/" not in href
            and not any(part in href for part in ("/podcast", "/video", "/programa"))
        ):
            links.append(href)

    return list(dict.fromkeys(links))


def http_get_with_retries(
    url: str, max_retries: int = 3, backoff_seconds: float = 2.0
) -> Optional[requests.Response]:
    for attempt in range(1, max_retries + 1):
        try:
            response = requests.get(url, timeout=15, headers=HEADERS)
            response.raise_for_status()
            return response
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as error:
            log_warning(
                f"Attempt {attempt}/{max_retries} failed (timeout/connection) for {url}: {error}"
            )
        except requests.exceptions.HTTPError as error:
            status = getattr(error.response, "status_code", None)
            if status in (429, 500, 502, 503, 504):
                log_warning(
                    f"Attempt {attempt}/{max_retries} failed (HTTP {status}) for {url}: {error}"
                )
            else:
                log_error(f"Non-recoverable HTTP error for {url}: {error}")
                return None
        except Exception as error:
            log_error(f"Unexpected error fetching {url}: {error}")
            return None

        if attempt < max_retries:
            sleep_time = backoff_seconds * attempt
            log_info(f"Sleeping {sleep_time:.1f}s before retrying...")
            time.sleep(sleep_time)

    log_error(f"Failed to fetch {url} after {max_retries} attempts; skipping.")
    return None


def extract_structured_article_from_eco(url: str) -> Optional[Dict[str, str]]:
    response = http_get_with_retries(url)
    if response is None:
        return None

    soup = BeautifulSoup(response.text, "html.parser")

    content_trimmer = soup.find("div", class_="content-trimmer")
    if not content_trimmer:
        log_warning(
            "content-trimmer not found, falling back to old extraction (article/trafilatura)."
        )
        article_element = soup.find("article")
        if not article_element:
            downloaded_html = trafilatura.fetch_url(url)
            if not downloaded_html:
                return None
            extracted_text = trafilatura.extract(
                downloaded_html, include_comments=False, include_tables=False
            )
            if not extracted_text:
                return None
            cleaned_text = clean_eco_article_text(extracted_text)
            if not cleaned_text:
                return None
            return {
                "title": "",
                "published_date": "",
                "topic": "",
                "cleaned_text": cleaned_text,
            }

        paragraphs: List[str] = []
        for element in article_element.find_all(["p", "div"]):
            paragraph_text = element.get_text(" ", strip=True)
            if paragraph_text and len(paragraph_text.split()) > 3:
                paragraphs.append(paragraph_text)

        raw_article_text = "\n".join(paragraphs).strip()
        if not raw_article_text:
            return None

        cleaned_text = clean_eco_article_text(raw_article_text)
        if not cleaned_text:
            return None

        return {
            "title": "",
            "published_date": "",
            "topic": "",
            "cleaned_text": cleaned_text,
        }

    header = content_trimmer.find("header", class_="entry__header")
    title_text = ""
    published_date_text = ""
    topic_text = ""

    if header:
        title_el = header.find("h1", class_="title")
        if title_el:
            title_text = title_el.get_text(strip=True)

        main_tag = header.select_one(".tags .tag--main-topic")
        if main_tag:
            topic_text = main_tag.get_text(strip=True)

        time_li = header.select_one(".meta__time")
        if time_li:
            published_date_text = time_li.get_text(strip=True)

    content_div = content_trimmer.find("div", class_="entry__content")
    if not content_div:
        log_warning("entry__content not found inside content-trimmer; cannot extract body.")
        return None

    for tag in content_div.find_all(
        ["script", "style", "iframe", "noscript", "aside", "div"],
        class_=lambda v: v
        and any(
            x in v.lower()
            for x in (
                "sapopub",
                "pub",
                "eco-pub",
                "info-card",
                "infobox",
                "subscription",
                "share",
                "social",
            )
        ),
    ):
        tag.decompose()

    paragraphs: List[str] = []
    for element in content_div.find_all(["p", "h3"]):
        text = element.get_text(" ", strip=True)
        if text and len(text.split()) > 3:
            paragraphs.append(text)

    raw_article_text = "\n".join(paragraphs).strip()
    if not raw_article_text:
        return None

    cleaned_text = clean_eco_article_text(raw_article_text)
    if not cleaned_text:
        return None

    return {
        "title": title_text,
        "published_date": published_date_text,
        "topic": topic_text,
        "cleaned_text": cleaned_text,
    }


def ensure_article_metadata_csv_exists() -> None:
    if os.path.exists(ARTICLE_METADATA_CSV):
        return

    with open(ARTICLE_METADATA_CSV, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            ["filename", "source_name", "url", "title", "published_date", "topic", "num_words"]
        )


def append_article_metadata_row(
    filename: str, source_name: str, article_metadata: Dict[str, object]
) -> None:
    with open(ARTICLE_METADATA_CSV, "a", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            [
                filename,
                source_name,
                article_metadata.get("url", ""),
                article_metadata.get("title", ""),
                article_metadata.get("published_date", ""),
                article_metadata.get("topic", ""),
                article_metadata.get("num_words", 0),
            ]
        )


def load_all_known_article_urls() -> List[str]:
    if not os.path.exists(ARTICLE_METADATA_CSV):
        return []

    urls: List[str] = []
    with open(ARTICLE_METADATA_CSV, encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            url = (row.get("url") or "").strip()
            if url:
                urls.append(url)

    return urls


def is_url_similar_to_known_urls(
    new_url: str, existing_urls: List[str], similarity_threshold: float = 0.9
) -> bool:
    return any(
        SequenceMatcher(None, new_url, known_url).ratio() >= similarity_threshold
        for known_url in existing_urls
    )


def scrape_eco_finance_articles() -> None:
    from datetime import datetime

    scraping_start_time = time.time()
    log_banner("START SCRAPING NEWS (ECONOMY PT-PT)")
    log_info(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log_info(
        f"Config -> MINIMUM_WORDS_PER_ARTICLE={MINIMUM_WORDS_PER_ARTICLE}, "
        f"MAX_ARTICLES_TO_DOWNLOAD={MAX_ARTICLES_TO_DOWNLOAD}, "
        f"MAX_LINKS_PER_SOURCE={MAX_LINKS_PER_SOURCE}"
    )
    log_info(f"Output directory for articles: {OUTPUT_ARTICLE_DIRECTORY}")

    downloaded_article_count = 0
    ensure_article_metadata_csv_exists()
    known_urls = load_all_known_article_urls()
    log_info(f"URLs already present in metadata.csv: {len(known_urls)}")

    for source in NEWS_SOURCES:
        log_section_header(f"SOURCE: {source['name']}  (type={source['type']})")
        source_start_time = time.time()
        analyzed_links_count = 0

        try:
            candidate_links = fetch_article_links_from_source(source)
        except Exception as error:
            log_error(f"Error fetching links from source {source['name']}: {error}")
            continue

        log_info(f"Links found on base page: {len(candidate_links)}")

        source_stats = {
            "links_analyzed": 0,
            "articles_below_minimum_words": 0,
            "articles_with_errors_or_empty": 0,
            "articles_saved": 0,
            "links_skipped_as_similar": 0,
        }

        for url in candidate_links:
            if downloaded_article_count >= MAX_ARTICLES_TO_DOWNLOAD:
                break
            if analyzed_links_count >= MAX_LINKS_PER_SOURCE:
                break

            analyzed_links_count += 1
            source_stats["links_analyzed"] += 1

            if is_url_similar_to_known_urls(url, known_urls, similarity_threshold=0.9):
                log_warning(f"[{analyzed_links_count}] URL very similar to existing one; skipping.")
                source_stats["links_skipped_as_similar"] += 1
                print()
                continue

            log_info(f"[{analyzed_links_count}] URL: {url}")

            article_data = extract_structured_article_from_eco(url)
            if not article_data or not article_data.get("cleaned_text"):
                log_warning("Empty or unavailable article text (hard paywall or error); skipping.")
                source_stats["articles_with_errors_or_empty"] += 1
                print()
                continue

            article_text = article_data["cleaned_text"]
            word_count = len(article_text.split())
            log_info(f"Words extracted after cleanup: {word_count}")

            if MINIMUM_WORDS_PER_ARTICLE > 0 and word_count < MINIMUM_WORDS_PER_ARTICLE:
                log_warning(f"Article ignored (below {MINIMUM_WORDS_PER_ARTICLE} words).")
                source_stats["articles_below_minimum_words"] += 1
                print()
                continue

            downloaded_article_count += 1
            article_filename = f"noticia_{downloaded_article_count}.txt"
            article_path = os.path.join(OUTPUT_ARTICLE_DIRECTORY, article_filename)

            with open(article_path, "w", encoding="utf-8") as article_file:
                article_file.write(article_text)

            metadata_row = {
                "url": url,
                "title": article_data.get("title", ""),
                "published_date": article_data.get("published_date", ""),
                "topic": article_data.get("topic", ""),
                "num_words": word_count,
            }

            append_article_metadata_row(article_filename, source["name"], metadata_row)
            known_urls.append(url)
            source_stats["articles_saved"] += 1

            log_info(f"Title: {article_data.get('title', '')}")
            log_info(f"Date: {article_data.get('published_date', '')}")
            log_info(f"Article saved as {article_filename}")
            log_info(f"Total saved so far: {downloaded_article_count}/{MAX_ARTICLES_TO_DOWNLOAD}")
            print()
            time.sleep(1)

        elapsed_source_time = time.time() - source_start_time
        log_section_header(f"SOURCE SUMMARY: {source['name']}")
        log_info(f"Links analyzed:                       {source_stats['links_analyzed']}")
        log_info(f"Saved (>= {MINIMUM_WORDS_PER_ARTICLE} words): {source_stats['articles_saved']}")
        log_info(f"Below minimum word count:             {source_stats['articles_below_minimum_words']}")
        log_info(f"Empty/error articles:                 {source_stats['articles_with_errors_or_empty']}")
        log_info(f"URLs skipped as very similar (>=90%): {source_stats['links_skipped_as_similar']}")
        log_info(f"Elapsed time for this source:         {elapsed_source_time:.1f} s")

    total_elapsed_time = time.time() - scraping_start_time
    log_banner("END SCRAPING")
    log_info(f"Total articles saved in this run: {downloaded_article_count}")
    log_info(f"Total scraping time: {total_elapsed_time:.1f} s")

    if downloaded_article_count < MAX_ARTICLES_TO_DOWNLOAD:
        log_warning(
            f"Could not reach target of {MAX_ARTICLES_TO_DOWNLOAD} articles with this source."
        )
