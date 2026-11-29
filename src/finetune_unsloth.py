"""
Task 4: LoRA fine-tuning of a 1B-parameter open-weight model with Unsloth.
Run on a GPU (Google Colab T4 or Kaggle works).
"""
from unsloth import FastLanguageModel
from unsloth.chat_templates import get_chat_template
from datasets import load_dataset
from trl import SFTTrainer, SFTConfig

BASE_MODEL = "unsloth/Llama-3.2-1B-Instruct"
SYSTEM = "You are a helpful university policy assistant. Answer using official policy facts."
MAX_SEQ = 1024

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=BASE_MODEL,
    max_seq_length=MAX_SEQ,
    load_in_4bit=True,
)

model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    lora_alpha=16,
    lora_dropout=0,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    use_gradient_checkpointing="unsloth",
    random_state=42,
)

tokenizer = get_chat_template(tokenizer, chat_template="llama-3.1")


def to_text(example):
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": example["instruction"]},
        {"role": "assistant", "content": example["response"]},
    ]
    return {"text": tokenizer.apply_chat_template(messages, tokenize=False)}


dataset = load_dataset("json", data_files="data/processed/train.jsonl", split="train")
dataset = dataset.map(to_text)

trainer = SFTTrainer(
    model=model,
    processing_class=tokenizer,
    train_dataset=dataset,
    args=SFTConfig(
        dataset_text_field="text",
        max_seq_length=MAX_SEQ,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        warmup_steps=5,
        num_train_epochs=3,
        learning_rate=2e-4,
        logging_steps=10,
        optim="adamw_8bit",
        seed=42,
        output_dir="outputs/checkpoints",
        report_to="none",
    ),
)
trainer.train()

model.save_pretrained("outputs/lora_adapter")
tokenizer.save_pretrained("outputs/lora_adapter")
print("Saved LoRA adapter to outputs/lora_adapter")
