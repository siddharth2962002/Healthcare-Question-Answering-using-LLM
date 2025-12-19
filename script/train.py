# train.py
import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments
from datasets import load_dataset

# -------------------------------
# 1️⃣ Hugging Face Token & Model
# -------------------------------
HF_TOKEN = "#" 
MODEL_NAME = "meta-llama/Llama-3.1-8B"           

print("🚀 Loading tokenizer and model...")

# Tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_auth_token=HF_TOKEN)
tokenizer.pad_token = tokenizer.eos_token

# Model with memory optimization
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    device_map="auto",             
    torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    offload_folder="offload",      
    use_auth_token=HF_TOKEN
)

# Enable gradient checkpointing
model.gradient_checkpointing_enable()
model.config.use_cache = False  

# -------------------------------
# 2️⃣ Load Dataset
# -------------------------------
data_files = {
    'train': '/content/drive/MyDrive/capstone/data/processed/train.csv',
    'validation': '/content/drive/MyDrive/capstone/data/processed/val.csv'
}
dataset = load_dataset('csv', data_files=data_files)

# Tokenization + add labels
def tokenize(batch):
    combined = [q + " " + a for q, a in zip(batch['question'], batch['answer'])]
    tokenized = tokenizer(combined, padding='max_length', truncation=True, max_length=512)
    tokenized["labels"] = tokenized["input_ids"].copy()
    return tokenized

tokenized_datasets = dataset.map(
    tokenize,
    batched=True,
    remove_columns=dataset['train'].column_names
)

# -------------------------------
# 3️⃣ Training Arguments
# -------------------------------
training_args = TrainingArguments(
    output_dir="./results",
    per_device_train_batch_size=1,   
    per_device_eval_batch_size=1,
    num_train_epochs=1,
    save_strategy="epoch",
    logging_strategy="steps",
    logging_steps=10,
    eval_steps=50,
    save_total_limit=2,
    bf16=torch.cuda.is_bf16_supported(), 
    gradient_accumulation_steps=4,
    report_to="none",
)

# -------------------------------
# 4️⃣ Trainer
# -------------------------------
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets['train'],
    eval_dataset=tokenized_datasets['validation'],
    tokenizer=tokenizer
)

# -------------------------------
# 5️⃣ Train
# -------------------------------
if __name__ == "__main__":
    trainer.train()