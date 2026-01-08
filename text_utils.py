def remove_repeated_paragraphs(text: str) -> str:
    paragraphs = []
    current_paragraph_lines = []

    for raw_line in text.splitlines():
        if raw_line.strip():
            current_paragraph_lines.append(raw_line)
        else:
            if current_paragraph_lines:
                paragraphs.append("\n".join(current_paragraph_lines))
                current_paragraph_lines = []
            paragraphs.append("")

    if current_paragraph_lines:
        paragraphs.append("\n".join(current_paragraph_lines))

    seen_normalized_paragraphs = set()
    unique_paragraphs = []

    for para in paragraphs:
        if not para.strip():
            unique_paragraphs.append(para)
            continue

        normalized = " ".join(para.split()).lower()
        if normalized in seen_normalized_paragraphs:
            continue

        seen_normalized_paragraphs.add(normalized)
        unique_paragraphs.append(para)

    cleaned = []
    last_was_blank = False

    for para in unique_paragraphs:
        if not para.strip():
            if not last_was_blank:
                cleaned.append("")
            last_was_blank = True
        else:
            cleaned.append(para)
            last_was_blank = False

    return "\n".join(cleaned).strip()


def remove_repeated_sentences(text: str) -> str:
    sentences = []
    current = []

    for ch in text:
        current.append(ch)
        if ch in ".!?":
            sentence = "".join(current).strip()
            if sentence:
                sentences.append(sentence)
            current = []

    if current:
        sentence = "".join(current).strip()
        if sentence:
            sentences.append(sentence)

    seen = set()
    unique_sentences = []

    for s in sentences:
        normalized = " ".join(s.split()).lower()
        if normalized in seen:
            continue
        seen.add(normalized)
        unique_sentences.append(s)

    return " ".join(unique_sentences).strip()


def clean_eco_article_text(raw_text: str) -> str:
    text = remove_repeated_paragraphs(raw_text)

    promo_substrings = [
        "ler mais",
        "eco premium",
        "assine o eco premium",
        "assine já",
        "veja todos os planos",
        "apoie o jornalismo independente",
        "a nossa contrapartida é o jornalismo independente",
        "subscreva",
        "subscription",
    ]

    cleaned_lines = []
    for raw_line in text.splitlines():
        stripped_line = raw_line.strip()
        if not stripped_line:
            cleaned_lines.append(raw_line)
            continue

        lower_line = stripped_line.lower()
        if any(s in lower_line for s in promo_substrings):
            continue

        cleaned_lines.append(raw_line)

    text = "\n".join(cleaned_lines).strip()
    if not text:
        return ""

    text = remove_repeated_sentences(text)
    return text.strip()
