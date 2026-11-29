"""
Task 4 evaluation: compare the base model and the fine-tuned model on unseen
questions (data/processed/test.jsonl) using token-level F1 and exact match.
"""
import json, re
from collections import Counter
from unsloth import FastLanguageModel
from unsloth.chat_templates import get_chat_template

BASE_MODEL = "unsloth/Llama-3.2-1B-Instruct"
ADAPTER = "outputs/lora_adapter"
SYSTEM = "You are a helpful university policy assistant. Answer using official policy facts."


def normalize(text):
    return re.findall(r"[a-z0-9.%]+", text.lower())


def token_f1(pred, ref):
    p, r = normalize(pred), normalize(ref)
    common = Counter(p) & Counter(r)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision, recall = overlap / len(p), overlap / len(r)
    return 2 * precision * recall / (precision + recall)


def generate(model, tokenizer, question, max_new_tokens=128):
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": question}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def evaluate(model, tokenizer, test_set):
    FastLanguageModel.for_inference(model)
    f1s, exact = [], 0
    for ex in test_set:
        pred = generate(model, tokenizer, ex["instruction"])
        f1s.append(token_f1(pred, ex["response"]))
        exact += int(normalize(pred) == normalize(ex["response"]))
    return {"avg_token_f1": round(sum(f1s) / len(f1s), 4),
            "exact_match": round(exact / len(test_set), 4)}


if __name__ == "__main__":
    test_set = [json.loads(l) for l in open("data/processed/test.jsonl")]

    base, base_tok = FastLanguageModel.from_pretrained(BASE_MODEL, max_seq_length=1024, load_in_4bit=True)
    base_tok = get_chat_template(base_tok, chat_template="llama-3.1")
    base_scores = evaluate(base, base_tok, test_set)

    tuned, tuned_tok = FastLanguageModel.from_pretrained(ADAPTER, max_seq_length=1024, load_in_4bit=True)
    tuned_tok = get_chat_template(tuned_tok, chat_template="llama-3.1")
    tuned_scores = evaluate(tuned, tuned_tok, test_set)

    results = {"base_model": base_scores, "fine_tuned_model": tuned_scores}
    print(json.dumps(results, indent=2))
    json.dump(results, open("outputs/evaluation_results.json", "w"), indent=2)
