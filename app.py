"""
End-to-end assistant: retrieve the top-5 policy documents with semantic search,
then generate an answer with the fine-tuned LLM using those documents as context.
Usage: python app.py "how many days to submit a medical certificate"
"""
import sys
from unsloth import FastLanguageModel
from unsloth.chat_templates import get_chat_template
from src.semantic_search import Word2VecSearch

SYSTEM = "You are a university policy assistant. Answer only from the context. If the answer is not there, say so."

search = Word2VecSearch()
model, tokenizer = FastLanguageModel.from_pretrained("outputs/lora_adapter", max_seq_length=2048, load_in_4bit=True)
tokenizer = get_chat_template(tokenizer, chat_template="llama-3.1")
FastLanguageModel.for_inference(model)


def answer(question):
    hits = search.search(question, k=5)
    context = "\n".join(f"[{i+1}] {doc['text']}" for i, (doc, _) in enumerate(hits))
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    out = model.generate(**inputs, max_new_tokens=200, do_sample=False)
    reply = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return reply.strip(), hits


if __name__ == "__main__":
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
        reply, hits = answer(question)
        print("\nAnswer:", reply)
        print("\nSources:")
        for doc, score in hits:
            print(f"  - {doc['title']} ({doc['department']}) score={score:.3f}")
    else:
        while True:
            q = input("\nAsk a policy question (or 'quit'): ").strip()
            if q.lower() in {"quit", "exit"}:
                break
            reply, _ = answer(q)
            print("Answer:", reply)
