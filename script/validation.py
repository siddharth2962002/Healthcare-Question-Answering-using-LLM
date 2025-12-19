 # -------------------------------
# validation.py  — Check validation accuracy
# -------------------------------
import os, time, torch, numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from datasets import load_dataset
from sentence_transformers import SentenceTransformer, util
from tqdm.auto import tqdm
import transformers
transformers.logging.set_verbosity_error()  

# -------------------------------
# Config
# -------------------------------
MODEL_PATH = "/kaggle/working/"  
VAL_CSV_PATH = "/kaggle/input/medquad3/val.csv"

BATCH_SIZE = 8
MAX_NEW_TOKENS = 300
NUM_BEAMS = 3
USE_8BIT = True
USE_MIXED_PRECISION = True  
SBERT_BATCH = 32

# -------------------------------
# Helper: Clean text
# -------------------------------
def clean(text):
    if text is None:
        return ""
    text = str(text).lower().replace("\n", " ").strip()
    return " ".join(text.split())

# -------------------------------
# Load model + tokenizer
# -------------------------------
print("Loading model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"

bnb_config = BitsAndBytesConfig(load_in_8bit=USE_8BIT)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    quantization_config=bnb_config,
    device_map="auto"
)
model.eval()

device = next(model.parameters()).device
print("Model loaded on:", device)

# -------------------------------
# Load validation dataset
# -------------------------------
dataset = load_dataset("csv", data_files={"val": VAL_CSV_PATH})["val"]
questions = [clean(q) for q in dataset["question"]]
answers   = [clean(a) for a in dataset["answer"]]

prompts = [f"Answer the following question: {q}" for q in questions]

# -------------------------------
# Generate answers
# -------------------------------

def generate_batch(prompts):
    preds = []
    total = (len(prompts) + BATCH_SIZE - 1) // BATCH_SIZE
    use_amp = USE_MIXED_PRECISION and torch.cuda.is_available()

    progress = tqdm(range(total), desc="Generating", ncols=100)

    for step in progress:
        batch = prompts[step*BATCH_SIZE:(step+1)*BATCH_SIZE]
        inputs = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            if use_amp:
                with torch.amp.autocast("cuda"):
                    out = model.generate(
                        **inputs,
                        max_new_tokens=MAX_NEW_TOKENS,
                        num_beams=NUM_BEAMS,
                        do_sample=False,          # no sampling
                        repetition_penalty=1.3
                    )
            else:
                out = model.generate(
                    **inputs,
                    max_new_tokens=MAX_NEW_TOKENS,
                    num_beams=NUM_BEAMS,
                    do_sample=False,
                    repetition_penalty=1.3
                )

        # decode
        for o, p in zip(out, batch):
            txt = tokenizer.decode(o, skip_special_tokens=True)
            if txt.lower().startswith(p.lower()):
                txt = txt[len(p):]
            preds.append(clean(txt))

    return preds


print("Generating predictions on validation set...")
preds = generate_batch(prompts)

# -------------------------------
# SBERT Similarity Score
# -------------------------------
print("Calculating SBERT-based accuracy...")
sbert = SentenceTransformer("all-mpnet-base-v2")

emb_true = sbert.encode(answers,   batch_size=SBERT_BATCH, convert_to_tensor=True)
emb_pred = sbert.encode(preds,     batch_size=SBERT_BATCH, convert_to_tensor=True)

cos = util.cos_sim(emb_true, emb_pred)
scores = cos.diagonal().cpu().numpy()

accuracy = float(np.mean(scores))

print("\n==============================")
print(f"✅ Validation SBERT Accuracy: {accuracy:.4f}")
print("==============================")

# -------------------------------
# Visualization of SBERT Scores
# -------------------------------
import matplotlib.pyplot as plt

plt.figure(figsize=(12, 5))

# Histogram
plt.subplot(1, 2, 1)
plt.hist(scores, bins=30)
plt.title("SBERT Similarity Score Distribution")
plt.xlabel("Similarity Score")
plt.ylabel("Frequency")

# Boxplot
plt.subplot(1, 2, 2)
plt.boxplot(scores, vert=True)
plt.title("SBERT Score Boxplot")
plt.ylabel("Similarity")

plt.tight_layout()
plt.show()
