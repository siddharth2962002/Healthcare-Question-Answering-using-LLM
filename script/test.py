
import time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from sentence_transformers import SentenceTransformer, util

# -------------------------------
# Config
# -------------------------------
MODEL_PATH = "/kaggle/working/"
USE_8BIT = True
MAX_NEW_TOKENS = 70            # ⬅️ reduced from 100
NUM_BEAMS = 1
USE_MIXED_PRECISION = True
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------------------
# Load Model & Tokenizer
# -------------------------------
print("Loading tokenizer and model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"

bnb_config = BitsAndBytesConfig(load_in_8bit=USE_8BIT)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    quantization_config=bnb_config,
    device_map="auto" if torch.cuda.is_available() else None
)

model.eval()
device = next(model.parameters()).device
print("Model loaded on:", device)


USE_SBERT = True   # ⬅️ turn OFF for max speed
if USE_SBERT:
    sbert = SentenceTransformer("all-mpnet-base-v2")

# -------------------------------
# Helpers
# -------------------------------
def clean_text(t: str) -> str:
    if not t:
        return ""
    return " ".join(t.lower().replace("\n", " ").split())

# -------------------------------
# Generate Answer (FAST)
# -------------------------------
def generate_answer(question, true_answer=None):
    prompt = f"Answer briefly: {question}"

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=256      # ⬅️ reduced context
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    start = time.time()

    with torch.inference_mode():
        if USE_MIXED_PRECISION and device.type == "cuda":
            with torch.autocast("cuda"):
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=MAX_NEW_TOKENS,
                    num_beams=NUM_BEAMS,
                    do_sample=False,      # ⬅️ FAST
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id
                )
        else:
            outputs = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                num_beams=NUM_BEAMS,
                do_sample=False,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id
            )

    runtime = time.time() - start

    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
    if answer.lower().startswith(prompt.lower()):
        answer = answer[len(prompt):]

    answer = clean_text(answer)

    # -----------------------
    # SBERT similarity (optional)
    # -----------------------
    accuracy = None
    if USE_SBERT and true_answer:
        emb_true = sbert.encode(clean_text(true_answer), convert_to_tensor=True)
        emb_pred = sbert.encode(answer, convert_to_tensor=True)
        accuracy = float(util.cos_sim(emb_true, emb_pred).item())

    return answer, runtime, accuracy

# -------------------------------
# Interactive Testing
# -------------------------------
print("\n🔥 Model Ready! Ask a question.\n")

while True:
    q = input("Question (or 'exit'): ")
    if q.lower() == "exit":
        break

    gt = input("Ground truth: ").strip() or None

    ans, t, acc = generate_answer(q, gt)

    print("\n=============================")
    print("🧠 Answer:", ans)
    print(f"⏱ Runtime: {t:.2f} sec")
    if acc is not None:
        print(f"🎯 SBERT similarity: {acc:.4f}")
    print("=============================\n")