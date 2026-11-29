"""
Task 2: train Word2Vec (Skip-gram) from scratch with Gensim, evaluate similarity,
and visualize embeddings with PCA.
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from gensim.models import Word2Vec
from sklearn.decomposition import PCA

tokenized = json.load(open("data/processed/tokenized_corpus.json"))

model = Word2Vec(
    sentences=tokenized,
    vector_size=100,   # embedding dimension
    window=5,
    min_count=2,
    sg=1,              # 1 = Skip-gram, 0 = CBOW
    negative=10,
    epochs=50,
    workers=4,
    seed=42,
)
model.save("outputs/word2vec.model")
print("Vocabulary size:", len(model.wv))

# ----- Semantic similarity evaluation -----
probe_words = ["student", "exam", "fee", "library", "hostel"]
for w in probe_words:
    if w in model.wv:
        sims = model.wv.most_similar(w, topn=5)
        print(f"\nMost similar to '{w}':")
        for word, score in sims:
            print(f"  {word:15s} {score:.3f}")

pairs = [("student", "course"), ("fee", "payment"), ("exam", "grade")]
for a, b in pairs:
    if a in model.wv and b in model.wv:
        print(f"similarity({a}, {b}) = {model.wv.similarity(a, b):.3f}")

# ----- PCA visualization of the top 100 words -----
words = model.wv.index_to_key[:100]
vectors = np.array([model.wv[w] for w in words])
coords = PCA(n_components=2, random_state=42).fit_transform(vectors)

plt.figure(figsize=(12, 9))
plt.scatter(coords[:, 0], coords[:, 1], s=15)
for (x, y), w in zip(coords, words):
    plt.annotate(w, (x, y), fontsize=8)
plt.title("PCA projection of Word2Vec embeddings (top 100 words)")
plt.tight_layout()
plt.savefig("outputs/word2vec_pca.png", dpi=150)
print("Saved outputs/word2vec_pca.png")
