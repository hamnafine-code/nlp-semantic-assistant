# Intelligent Semantic Search and LLM Assistant (University Policies)

An end-to-end NLP application that answers university policy questions. It covers
text preprocessing, Word2Vec training from scratch (Gensim), semantic search
(cosine similarity and Top2Vec), and LoRA fine-tuning of a 1B LLM with Unsloth.

## Repository structure

```
├── data/
│   ├── generate_dataset.py      # builds 500 documents + 300 instruction pairs
│   ├── raw/documents.jsonl      # generated after running the script
│   └── processed/               # train/test splits, tokenized corpus
├── src/
│   ├── preprocess.py            # Task 1: cleaning, lemmatization, EDA
│   ├── train_word2vec.py        # Task 2: Word2Vec + PCA visualization
│   ├── semantic_search.py       # Task 3: cosine search and Top2Vec
│   ├── finetune_unsloth.py      # Task 4: LoRA/QLoRA fine-tuning
│   └── evaluate_llm.py          # Task 4: base vs fine-tuned evaluation
├── outputs/                     # models, plots, metrics
├── app.py                       # end-to-end RAG assistant
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Unsloth needs a CUDA GPU. If you do not have one locally, run the fine-tuning and
evaluation steps in Google Colab (T4 GPU) and install the packages there.

## How to run (in order)

```bash
python data/generate_dataset.py       # Task 1: create dataset
python src/preprocess.py              # Task 1: preprocessing and EDA
python src/train_word2vec.py          # Task 2: train embeddings
python src/semantic_search.py "how many days to submit a medical certificate"   # Task 3
python src/finetune_unsloth.py        # Task 4: fine-tune (GPU)
python src/evaluate_llm.py            # Task 4: evaluate (GPU)
python app.py "What GPA do I need for a merit scholarship?"                     # Assistant
```

## Model weights

The LoRA adapter is saved to `outputs/lora_adapter/`. It is excluded from git by
default because of its size. Upload it to Hugging Face Hub and paste the link here:
**Adapter link:** _add your link_

## Results

| Model | Avg token F1 | Exact match |
|---|---|---|
| Base (Llama-3.2-1B-Instruct) | _fill in_ | _fill in_ |
| Fine-tuned (LoRA) | _fill in_ | _fill in_ |

## Limitations

- The corpus is generated from templates, so the vocabulary is small and repetitive.
  Word2Vec with a small corpus gives noisy neighbours. Use real policy documents for better results.
- Averaged word vectors ignore word order and treat "not" and "is" the same way.
- Token F1 rewards word overlap, not factual correctness. Human review is needed for quality.
- The 1B model can hallucinate when the retrieved context does not contain the answer.
