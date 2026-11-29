"""
Task 1: text cleaning, tokenization, stopword removal, lemmatization,
vocabulary construction, and exploratory data analysis (EDA).
"""
import json, re, os
from collections import Counter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

for pkg in ["stopwords", "wordnet", "omw-1.4"]:
    nltk.download(pkg, quiet=True)

STOP = set(stopwords.words("english"))
LEMMA = WordNetLemmatizer()


def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)      # remove URLs
    text = re.sub(r"[^a-z0-9%.\s]", " ", text)          # keep letters, digits, %, .
    text = re.sub(r"\.(?!\d)", " ", text)                # drop sentence dots, keep decimals
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text):
    tokens = clean_text(text).split()
    tokens = [t for t in tokens if t not in STOP and len(t) > 1]
    return [LEMMA.lemmatize(t) for t in tokens]


def load_docs(path="data/raw/documents.jsonl"):
    with open(path) as f:
        return [json.loads(line) for line in f]


def run_eda(tokenized, docs, out_dir="outputs"):
    os.makedirs(out_dir, exist_ok=True)
    lengths = [len(t) for t in tokenized]
    vocab = Counter(w for doc in tokenized for w in doc)
    stats = {
        "num_documents": len(docs),
        "avg_tokens_per_doc": round(sum(lengths) / len(lengths), 2),
        "min_tokens": min(lengths), "max_tokens": max(lengths),
        "vocabulary_size": len(vocab),
        "total_tokens": sum(lengths),
    }
    print(json.dumps(stats, indent=2))
    with open(f"{out_dir}/eda_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    top = vocab.most_common(20)
    print("Top 20 words:", top)

    plt.figure(figsize=(10, 5))
    words, counts = zip(*top)
    plt.bar(words, counts)
    plt.xticks(rotation=60)
    plt.title("Top 20 word frequencies")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/top20_word_freq.png")

    ranked = sorted(vocab.values(), reverse=True)
    plt.figure(figsize=(6, 4))
    plt.loglog(range(1, len(ranked) + 1), ranked)
    plt.title("Zipf's law check (log-log)")
    plt.xlabel("rank"); plt.ylabel("frequency")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/zipf_plot.png")
    return vocab


if __name__ == "__main__":
    docs = load_docs()
    tokenized = [tokenize(d["text"]) for d in docs]
    with open("data/processed/tokenized_corpus.json", "w") as f:
        json.dump(tokenized, f)
    run_eda(tokenized, docs)
    print("Preprocessing complete.")
