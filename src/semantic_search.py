"""
Task 3: semantic search.
  (a) Custom engine: average Word2Vec vectors per document, cosine similarity, top-5.
  (b) Top2Vec engine: library-based document embedding and retrieval.
"""
import json, sys
import numpy as np
from gensim.models import Word2Vec
from top2vec import Top2Vec
from preprocess import tokenize, load_docs


class Word2VecSearch:
    def __init__(self, model_path="outputs/word2vec.model", docs=None):
        self.wv = Word2Vec.load(model_path).wv
        self.docs = docs or load_docs()
        self.doc_vectors = np.array([self.embed(d["text"]) for d in self.docs])
        norms = np.linalg.norm(self.doc_vectors, axis=1, keepdims=True)
        self.doc_vectors = self.doc_vectors / np.clip(norms, 1e-10, None)

    def embed(self, text):
        vecs = [self.wv[t] for t in tokenize(text) if t in self.wv]
        return np.mean(vecs, axis=0) if vecs else np.zeros(self.wv.vector_size)

    def search(self, query, k=5):
        q = self.embed(query)
        q = q / (np.linalg.norm(q) + 1e-10)
        scores = self.doc_vectors @ q                    # cosine similarity
        top = np.argsort(-scores)[:k]
        return [(self.docs[i], float(scores[i])) for i in top]


class Top2VecSearch:
    def __init__(self, docs=None):
        self.docs = docs or load_docs()
        texts = [d["text"] for d in self.docs]
        self.model = Top2Vec(documents=texts, speed="learn", workers=4)

    def search(self, query, k=5):
        texts, scores, ids = self.model.query_documents(query, num_docs=k)
        return [(self.docs[int(i)], float(s)) for i, s in zip(ids, scores)]


def show(results, title):
    print(f"\n=== {title} ===")
    for rank, (doc, score) in enumerate(results, 1):
        print(f"{rank}. [{doc['policy']}] score={score:.3f}")
        print(f"   {doc['text'][:160]}...")


if __name__ == "__main__":
    query = " ".join(sys.argv[1:]) or "how many days to submit a medical certificate"
    w2v = Word2VecSearch()
    show(w2v.search(query, k=5), "Word2Vec + cosine similarity")
    t2v = Top2VecSearch()
    show(t2v.search(query, k=5), "Top2Vec")
