🏥 Healthcare Question Answering System using LLMs

This project implements a Healthcare Question Answering (QA) system using a fine-tuned Llama-3.1-8B. The system answers medical questions in natural language and evaluates predictions using semantic similarity metrics rather than strict accuracy.

🚀 Features

Fine-tuned LLaMA-based language model for healthcare QA

Optimized fast inference (CPU-compatible)

SBERT-based semantic evaluation (cosine similarity)

Interactive CLI testing

Efficient generation with reduced latency


✅ Why SBERT Similarity is Used

We use Sentence-BERT (SBERT) to compute semantic similarity between:

Ground truth answer

Model-generated answer

This measures meaning similarity, not exact wording.


🧠 Why “Model Accuracy” is Not Directly Calculated

Traditional accuracy assumes:

One correct label per input

Exact string matching

❌ This does not work for generative models like LLaMA because:

Answers can be correct but phrased differently

Multiple valid answers exist for the same question

Exact match accuracy becomes misleading (often near 0)