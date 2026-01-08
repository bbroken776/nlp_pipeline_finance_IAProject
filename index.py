import os

import nlp_pipeline
import scraping
from logger_utils import log_banner, log_info, log_warning


def main(run_scraping_step: bool = True) -> None:
    log_banner("FULL PIPELINE: SCRAPING + NLP")

    if run_scraping_step:
        log_info("Step 1: SCRAPING (fetching news articles)")
        scraping.scrape_eco_finance_articles()

    if not os.path.isdir("noticias_financas") or not any(
        f.endswith(".txt") for f in os.listdir("noticias_financas")
    ):
        log_warning("No articles found after scraping; skipping NLP step.")
        return

    log_info("Step 2: NLP (analysing articles)")
    nlp_pipeline.process_all()


if __name__ == "__main__":
    articles_dir = "noticias_financas"
    txt_files_exist = os.path.isdir(articles_dir) and any(
        f.endswith(".txt") for f in os.listdir(articles_dir)
    )

    main(run_scraping_step=not txt_files_exist)
