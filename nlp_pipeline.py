import json
import math
import os
import time
from collections import Counter
from typing import Dict, List, Any, Tuple

import nltk
import spacy
from nltk.corpus import stopwords

from logger_utils import log_banner, log_error, log_info, log_section_header, log_warning
from visualization import launch_visual_menu


def _ensure_nltk_resource(resource_path: str, download_name: str) -> None:
    try:
        nltk.data.find(resource_path)
    except LookupError:
        nltk.download(download_name, quiet=True)


_ensure_nltk_resource("corpora/stopwords", "stopwords")
_ensure_nltk_resource("tokenizers/punkt", "punkt")

try:
    nlp = spacy.load("pt_core_news_lg")
except OSError as e:
    log_error("spaCy model 'pt_core_news_lg' not found. Install it: python -m spacy download pt_core_news_lg")
    raise e

STOPWORDS = set(stopwords.words("portuguese"))
STOPWORDS.update(["em o", "de o", "a o", "para o", "do", "no", "na", "da", "ao", "à", "às"])
print(f"DEBUG: Loaded {len(STOPWORDS)} stopwords, including custom additions.")

INPUT_ARTICLE_DIRECTORY = "noticias_financas"
OUTPUT_JSON = os.path.join(INPUT_ARTICLE_DIRECTORY, "corpus_data.json")

THEME_KEYWORDS = {
    "tourism_casinos": {"turismo", "casino", "casinos", "hotel", "algarve"},
    "banking_finance": {"banco", "banca", "juros", "spread", "crédito", "finanças"},
    "budget_tax": {"orçamento", "imposto", "irs", "iva", "défice", "despesa"},
    "labour_market": {"emprego", "desemprego", "trabalhador", "salário"},
}

POLARITY_POS = {"crescimento", "aumentar", "ganho", "lucro", "recorde", "subida", "positivo"}
POLARITY_NEG = {"queda", "crise", "quebra", "dívida", "perda", "descida", "negativo", "risco"}


def classify_theme(lemmas_lower: List[str]) -> str:
    scores = {theme: 0 for theme in THEME_KEYWORDS}
    for lemma in lemmas_lower:
        for theme, keywords in THEME_KEYWORDS.items():
            if lemma in keywords:
                scores[theme] += 1
    best_theme, best_score = max(scores.items(), key=lambda x: x[1])
    return best_theme if best_score > 0 else "undefined"


def calculate_polarity(tokens: List[str]) -> int:
    score = 0
    for t in tokens:
        if t in POLARITY_POS:
            score += 1
        elif t in POLARITY_NEG:
            score -= 1
    return score


def compute_cosine_similarity(vec1: Dict[str, float], vec2: Dict[str, float]) -> float:
    intersection = set(vec1.keys()) & set(vec2.keys())
    numerator = sum(vec1[x] * vec2[x] for x in intersection)
    
    sum1 = sum(vec1[x]**2 for x in vec1.keys())
    sum2 = sum(vec2[x]**2 for x in vec2.keys())
    denominator = math.sqrt(sum1) * math.sqrt(sum2)
    
    if not denominator:
        return 0.0
    return numerator / denominator


def process_file(path: str, filename: str) -> Dict[str, Any]:
    log_section_header(f"NLP PROCESSING: {filename}")
    
    with open(path, encoding="utf-8") as f:
        text = f.read()
    
    doc = nlp(text)
    
    tokens_all = [t.text for t in doc if t.is_alpha or t.like_num]
    lemmas_all = [t.lemma_.lower().strip() for t in doc if t.is_alpha]
    print(f"DEBUG: lemmas_all before stopwords removal: {lemmas_all[:10]}...")

    unmatched_stopwords = [L for L in lemmas_all if L in STOPWORDS]
    print(f"DEBUG: Tokens matching stopwords: {unmatched_stopwords[:10]}...")

    lemmas_clean = [L for L in lemmas_all if L not in STOPWORDS]
    print(f"DEBUG: lemmas_clean after stopwords removal: {lemmas_clean[:10]}...")
    
    num_tokens = len(tokens_all)
    vocab_size = len(set(t.lower() for t in tokens_all))
    ttr = vocab_size / num_tokens if num_tokens > 0 else 0
    
    sentiment_evolution = []
    sentences = list(doc.sents)
    for sent in sentences:
        sent_lemmas = [t.lemma_.lower() for t in sent if t.is_alpha]
        score = calculate_polarity(sent_lemmas)
        sentiment_evolution.append(score)
        
    overall_polarity = sum(sentiment_evolution)
    
    lemma_freq = Counter(lemmas_clean)
    pos_dist = Counter(t.pos_ for t in doc if t.is_alpha)
    
    ner_map = {}
    for ent in doc.ents:
        if ent.label_ not in ner_map:
            ner_map[ent.label_] = []
        ner_map[ent.label_].append(ent.text)
    
    ner_summary = {k: Counter(v).most_common(10) for k, v in ner_map.items()}

    log_info(f"Tokens: {num_tokens} | Polarity: {overall_polarity} | Theme: {classify_theme(lemmas_clean)}")

    return {
        "filename": filename,
        "text_content_lemmas": lemmas_clean,
        "metrics": {
            "num_tokens": num_tokens,
            "ttr": ttr,
            "avg_sentence_len": num_tokens / len(sentences) if sentences else 0,
            "polarity_total": overall_polarity,
            "theme": classify_theme(lemmas_clean)
        },
        "deep_analysis": {
            "sentiment_timeline": sentiment_evolution,
            "pos_distribution": dict(pos_dist),
            "ner_data": ner_summary,
            "top_frequency_lemmas": lemma_freq.most_common(10)
        }
    }


def process_all() -> None:
    log_banner("STARTING DEEP NLP PIPELINE")
    
    if not os.path.exists(INPUT_ARTICLE_DIRECTORY):
        log_error(f"Directory {INPUT_ARTICLE_DIRECTORY} not found.")
        return

    files = sorted([f for f in os.listdir(INPUT_ARTICLE_DIRECTORY) if f.endswith(".txt")])
    if not files:
        log_warning("No txt files found.")
        return

    corpus_data = []
    for f in files:
        try:
            data = process_file(os.path.join(INPUT_ARTICLE_DIRECTORY, f), f)
            corpus_data.append(data)
        except Exception as e:
            log_error(f"Failed to process {f}: {e}")

    if not corpus_data:
        return

    log_section_header("RUNNING GLOBAL CORPUS MATH (TF-IDF & SIMILARITY)")
    
    total_docs = len(corpus_data)
    doc_freq = Counter()
    for doc_data in corpus_data:
        unique_lemmas = set(doc_data["text_content_lemmas"])
        doc_freq.update(unique_lemmas)
    
    tfidf_vectors = [] 
    
    for doc_data in corpus_data:
        lemmas = doc_data["text_content_lemmas"]
        doc_len = len(lemmas)
        tf_counts = Counter(lemmas)
        
        vector = {}
        for lemma, count in tf_counts.items():
            tf = count / doc_len 
            df_val = doc_freq[lemma]
            idf = math.log(total_docs / (1 + df_val)) 
            vector[lemma] = tf * idf
        
        tfidf_vectors.append(vector)
        
        top_tfidf = sorted(vector.items(), key=lambda x: x[1], reverse=True)[:10]
        doc_data["deep_analysis"]["top_tfidf_keywords"] = top_tfidf
        
        del doc_data["text_content_lemmas"]

    similarity_matrix = []
    for i in range(total_docs):
        row = []
        for j in range(total_docs):
            if i == j:
                row.append(1.0)
            else:
                sim = compute_cosine_similarity(tfidf_vectors[i], tfidf_vectors[j])
                row.append(round(sim, 3))
        similarity_matrix.append(row)
        
        others = [(idx, score) for idx, score in enumerate(row) if idx != i]
        if others:
            best_match_idx, best_score = max(others, key=lambda x: x[1])
            doc_data = corpus_data[i]
            doc_data["deep_analysis"]["most_similar_article"] = {
                "filename": corpus_data[best_match_idx]["filename"],
                "score": best_score
            }

    corpus_meta = {
        "filename": "CORPUS_META",
        "total_docs": total_docs,
        "similarity_matrix": similarity_matrix,
        "filenames_order": [d["filename"] for d in corpus_data]
    }
    corpus_data.append(corpus_meta)

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(corpus_data, f, indent=2, ensure_ascii=False)
        
    log_info(f"Analysis complete. Data saved to {OUTPUT_JSON}")
    launch_visual_menu()

if __name__ == "__main__":
    process_all()
