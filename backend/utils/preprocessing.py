"""
TopicLens Preprocessing
Text cleaning and normalization pipeline.
"""

import re
import string
from typing import List, Optional
import logging

logger = logging.getLogger(__name__)

# Common English stopwords (extended)
STOPWORDS = {
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your",
    "yours", "yourself", "yourselves", "he", "him", "his", "himself", "she",
    "her", "hers", "herself", "it", "its", "itself", "they", "them", "their",
    "theirs", "themselves", "what", "which", "who", "whom", "this", "that",
    "these", "those", "am", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "having", "do", "does", "did", "doing", "a", "an",
    "the", "and", "but", "if", "or", "because", "as", "until", "while", "of",
    "at", "by", "for", "with", "about", "against", "between", "into", "through",
    "during", "before", "after", "above", "below", "to", "from", "up", "down",
    "in", "out", "on", "off", "over", "under", "again", "further", "then",
    "once", "here", "there", "when", "where", "why", "how", "all", "both",
    "each", "few", "more", "most", "other", "some", "such", "no", "nor", "not",
    "only", "own", "same", "so", "than", "too", "very", "s", "t", "can", "will",
    "just", "don", "should", "now", "d", "ll", "m", "o", "re", "ve", "y",
    "ain", "aren", "couldn", "didn", "doesn", "hadn", "hasn", "haven", "isn",
    "ma", "mightn", "mustn", "needn", "shan", "shouldn", "wasn", "weren",
    "won", "wouldn", "also", "would", "could", "said", "one", "two", "like",
    "get", "got", "go", "going", "say", "says", "make", "made", "know", "think"
}


class TextPreprocessor:
    """
    Configurable text preprocessing pipeline.
    """

    def __init__(
        self,
        lowercase: bool = True,
        remove_punctuation: bool = True,
        remove_numbers: bool = False,
        remove_urls: bool = True,
        remove_emails: bool = True,
        remove_html: bool = True,
        remove_extra_whitespace: bool = True,
        min_length: int = 10,
        custom_stopwords: Optional[List[str]] = None,
    ):
        self.lowercase = lowercase
        self.remove_punctuation = remove_punctuation
        self.remove_numbers = remove_numbers
        self.remove_urls = remove_urls
        self.remove_emails = remove_emails
        self.remove_html = remove_html
        self.remove_extra_whitespace = remove_extra_whitespace
        self.min_length = min_length
        self.stopwords = STOPWORDS.copy()
        if custom_stopwords:
            self.stopwords.update(custom_stopwords)

    def clean(self, text: str) -> str:
        """Clean a single document."""
        if not isinstance(text, str):
            return ""

        if self.remove_html:
            text = re.sub(r"<[^>]+>", " ", text)

        if self.remove_urls:
            text = re.sub(r"http\S+|www\S+|https\S+", " ", text, flags=re.MULTILINE)

        if self.remove_emails:
            text = re.sub(r"\S+@\S+", " ", text)

        if self.lowercase:
            text = text.lower()

        if self.remove_numbers:
            text = re.sub(r"\d+", " ", text)

        if self.remove_punctuation:
            text = text.translate(str.maketrans(string.punctuation, " " * len(string.punctuation)))

        if self.remove_extra_whitespace:
            text = re.sub(r"\s+", " ", text).strip()

        return text

    def process(self, documents: List[str]) -> List[str]:
        """
        Process a list of documents.
        Returns cleaned docs and filters out docs that are too short.
        """
        cleaned = []
        skipped = 0
        for doc in documents:
            c = self.clean(doc)
            if len(c) >= self.min_length:
                cleaned.append(c)
            else:
                cleaned.append(c if c else "[empty]")
                skipped += 1

        if skipped > 0:
            logger.warning(f"Preprocessor: {skipped} documents were very short after cleaning.")

        logger.info(f"Preprocessed {len(cleaned)} documents.")
        return cleaned

    def deduplicate(self, documents: List[str]) -> List[str]:
        """Remove exact duplicate documents."""
        seen = set()
        unique = []
        for doc in documents:
            if doc not in seen:
                seen.add(doc)
                unique.append(doc)
        logger.info(f"Deduplication: {len(documents)} → {len(unique)} documents.")
        return unique
