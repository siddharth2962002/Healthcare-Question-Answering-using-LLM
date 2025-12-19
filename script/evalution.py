# -------------------------------
# evaluate_final.py
# -------------------------------
import os, time, torch, numpy as np, matplotlib.pyplot as plt, seaborn as sns
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from datasets import load_dataset
from sentence_transformers import SentenceTransformer, util

# -------------------------------
# Config
# -------------------------------
MODEL_PATH = "/kaggle/working/"
TEST_CSV_PATH = "/kaggle/input/medquad1/test.csv"
SAVE_PLOTS_DIR = "/kaggle/working/plots"
os.makedirs(SAVE_PLOTS_DIR, exist_ok=True)

BATCH_SIZE = 8
MAX_NEW_TOKENS = 300
NUM_BEAMS = 4
USE_MIXED_PRECISION = True
SBERT_BATCH_SIZE = 32

sns.set(style="whitegrid")

# -------------------------------
# Helpers
# -------------------------------
def clean_text(t: str) -> str:
    if t is None: return ""
    t = str(t).lower().strip().replace("\n", " ")
    return " ".join(t.split())

# -------------------------------
# Load model & tokenizer
# -------------------------------
print("Loading tokenizer and 8-bit model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"

bnb_config = BitsAndBytesConfig(load_in_8bit=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    quantization_config=bnb_config,
    device_map="auto"
)
model.eval()
device = next(model.parameters()).device
print("Model loaded on:", device)

# -------------------------------
# Load dataset
# -------------------------------
dataset = load_dataset("csv", data_files={"test": TEST_CSV_PATH})["test"]
questions = [clean_text(q) for q in dataset["question"]]
answers = [clean_text(a) for a in dataset["answer"]]
prompts = [f"Answer the following question: {q}" for q in questions]

# -------------------------------
# Generate predictions
# -------------------------------
def generate_batch(prompts):
    preds = []
    use_amp = USE_MIXED_PRECISION and torch.cuda.is_available()
    total = (len(prompts) + BATCH_SIZE - 1) // BATCH_SIZE

    for i in range(total):
        batch_prompts = prompts[i*BATCH_SIZE:(i+1)*BATCH_SIZE]
        inputs = tokenizer(batch_prompts, return_tensors="pt", padding=True, truncation=True, max_length=512)
        inputs = {k: v.to(device) for k,v in inputs.items()}

        with torch.no_grad():
            if use_amp:
                with torch.amp.autocast("cuda"):
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=MAX_NEW_TOKENS,
                        num_beams=NUM_BEAMS,
                        do_sample=False,
                        repetition_penalty=1.3,
                        eos_token_id=tokenizer.eos_token_id,
                        pad_token_id=tokenizer.pad_token_id
                    )
            else:
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=MAX_NEW_TOKENS,
                    num_beams=NUM_BEAMS,
                    do_sample=False,
                    repetition_penalty=1.3,
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id
                )

        for o, prompt in zip(outputs, batch_prompts):
            text = tokenizer.decode(o, skip_special_tokens=True)
            if text.lower().startswith(prompt.lower()): text = text[len(prompt):]
            preds.append(clean_text(text))
        
        print(f"\rGenerated {min((i+1)*BATCH_SIZE, len(prompts))}/{len(prompts)}", end="")
    print()
    return preds

print("Generating predictions...")
start = time.time()
preds = generate_batch(prompts)
print(f"✅ Done in {(time.time()-start)/60:.2f} min")

# -------------------------------
# SBERT-based Accuracy
# -------------------------------
print("Computing SBERT embeddings...")
sbert = SentenceTransformer("all-mpnet-base-v2")
emb_true = sbert.encode(answers, batch_size=SBERT_BATCH_SIZE, convert_to_tensor=True)
emb_pred = sbert.encode(preds, batch_size=SBERT_BATCH_SIZE, convert_to_tensor=True)

cos_scores = util.cos_sim(emb_true, emb_pred)
sim_scores = cos_scores.diagonal().cpu().numpy()
accuracy = float(np.mean(sim_scores))
print(f"\n✅ SBERT-based accuracy: {accuracy:.4f}")

# -------------------------------
# Visualizations
# -------------------------------
plt.figure(figsize=(10, 6))
sns.histplot(sim_scores, bins=30, kde=True, color="skyblue")
plt.title("Distribution of SBERT-based Accuracy Scores")
plt.xlabel("Cosine Similarity (Accuracy)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig(os.path.join(SAVE_PLOTS_DIR, "accuracy_histogram.png"))
plt.show()
plt.close()

plt.figure(figsize=(8, 3))
sns.boxplot(x=sim_scores, color="lightgreen")
plt.title("Boxplot of SBERT-based Accuracy Scores")
plt.xlabel("Cosine Similarity (Accuracy)")
plt.tight_layout()
plt.savefig(os.path.join(SAVE_PLOTS_DIR, "accuracy_boxplot.png"))
plt.show()
plt.close()

true_lengths = np.array([len(a.split()) for a in answers])
plt.figure(figsize=(10, 6))
sns.scatterplot(x=true_lengths, y=sim_scores, alpha=0.6, s=30, color="coral")
plt.title("SBERT Accuracy vs True Answer Length")
plt.xlabel("True Answer Length (words)")
plt.ylabel("Cosine Similarity (Accuracy)")
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(SAVE_PLOTS_DIR, "accuracy_vs_length.png"))
plt.show()
plt.close()

print(f"✅ Plots saved in: {SAVE_PLOTS_DIR}")
