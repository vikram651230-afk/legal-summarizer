"""
Legal summarizer engine — a direct port of Legal_Summarization_BART.ipynb.

Pipeline: preprocess -> tokenize -> (chunk if > 1024 tokens) -> BART encoder-decoder
generate (beam search) -> map-reduce -> faithfulness check.
"""
import re
import torch
import nltk
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# ---- Config (same values as the notebook) ----------------------------------
MODEL_NAME = "facebook/bart-large-cnn"
MAX_INPUT_TOKENS = 1024
OVERLAP_SENTENCES = 1
DEFAULT_COMPRESSION = 0.30
MIN_SUMMARY_TOKENS = 40
MAX_SUMMARY_TOKENS = 220
NUM_BEAMS = 4
NO_REPEAT_NGRAM = 3
LENGTH_PENALTY = 2.0


def preprocess(text: str) -> str:
    """Light, faithfulness-preserving cleanup (no lowercasing / stemming)."""
    text = text.replace("\f", " ")
    text = re.sub(r"Page\s+\d+(\s+of\s+\d+)?", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"(?<=[a-z,;])\n(?=[a-z])", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_facts(text: str) -> set:
    money = re.findall(r"(?:\$|USD|Rs\.?|INR|EUR|\u00a3)\s?\d[\d,]*(?:\.\d+)?", text)
    dates = re.findall(
        r"\b(?:\d{1,2}\s+)?(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?"
        r"\s+\d{0,2},?\s*\d{4}\b|\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b", text)
    entities = re.findall(r"\b(?:[A-Z][a-zA-Z]+)(?:\s+[A-Z][a-zA-Z]+)+\b", text)
    return set(x.strip() for x in money + dates + entities)


def faithfulness_report(source: str, summary: str) -> dict:
    src = source.lower()
    grounded, ungrounded = [], []
    for fact in sorted(extract_facts(summary)):
        (grounded if fact.lower() in src else ungrounded).append(fact)
    total = len(grounded) + len(ungrounded)
    return {
        "precision": (len(grounded) / total) if total else 1.0,
        "grounded": grounded,
        "ungrounded": ungrounded,
    }


class LegalSummarizer:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        for pkg in ("punkt", "punkt_tab"):
            try:
                nltk.download(pkg, quiet=True)
            except Exception:
                pass
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(self.device)
        self.model.eval()

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer(text, add_special_tokens=True)["input_ids"])

    @staticmethod
    def split_sentences(text: str):
        try:
            return nltk.sent_tokenize(text)
        except Exception:
            return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]

    def chunk(self, text: str):
        sentences = self.split_sentences(text)
        chunks, current = [], []
        for sent in sentences:
            trial = " ".join(current + [sent])
            if current and self.count_tokens(trial) > MAX_INPUT_TOKENS - 10:
                chunks.append(" ".join(current))
                current = current[-OVERLAP_SENTENCES:] + [sent] if OVERLAP_SENTENCES else [sent]
            else:
                current.append(sent)
        if current:
            chunks.append(" ".join(current))
        return chunks

    def _summarize_chunk(self, text: str, compression: float) -> str:
        n_tokens = self.count_tokens(text)
        max_len = int(min(MAX_SUMMARY_TOKENS, max(MIN_SUMMARY_TOKENS, n_tokens * compression)))
        min_len = int(min(MIN_SUMMARY_TOKENS, max_len - 1))
        inputs = self.tokenizer(text, max_length=MAX_INPUT_TOKENS, truncation=True,
                                return_tensors="pt").to(self.device)
        with torch.no_grad():
            ids = self.model.generate(
                **inputs,
                num_beams=NUM_BEAMS,
                no_repeat_ngram_size=NO_REPEAT_NGRAM,
                length_penalty=LENGTH_PENALTY,
                min_length=min_len,
                max_length=max_len,
                early_stopping=True,
            )
        return self.tokenizer.decode(ids[0], skip_special_tokens=True).strip()

    def summarize(self, raw_text: str, compression: float = DEFAULT_COMPRESSION) -> dict:
        trace = {}
        text = preprocess(raw_text)
        n_tokens = self.count_tokens(text)
        ids = self.tokenizer(text, truncation=True, max_length=MAX_INPUT_TOKENS)["input_ids"][:24]
        trace["raw_chars"] = len(raw_text)
        trace["clean_chars"] = len(text)
        trace["input_tokens"] = n_tokens
        trace["sample_tokens"] = self.tokenizer.convert_ids_to_tokens(ids)
        trace["chunked"] = n_tokens > MAX_INPUT_TOKENS

        if not trace["chunked"]:
            summary = self._summarize_chunk(text, compression)
            trace["num_chunks"] = 1
            trace["chunk_summaries"] = []
        else:
            chunks = self.chunk(text)
            partials = [self._summarize_chunk(c, compression) for c in chunks]
            trace["num_chunks"] = len(chunks)
            trace["chunk_summaries"] = partials
            combined = " ".join(partials)
            if self.count_tokens(combined) > MAX_INPUT_TOKENS:
                combined = self.summarize(combined, compression)["summary"]
            else:
                combined = self._summarize_chunk(combined, compression)
            summary = combined

        out_tokens = self.count_tokens(summary)
        return {
            "summary": summary,
            "input_tokens": n_tokens,
            "summary_tokens": out_tokens,
            "compression_achieved": out_tokens / max(n_tokens, 1),
            "faithfulness": faithfulness_report(text, summary),
            "trace": trace,
        }
