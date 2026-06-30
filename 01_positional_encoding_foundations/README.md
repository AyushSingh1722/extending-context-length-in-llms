# Positional Encoding Foundations

Transformers have no built-in sense of order — without positional information, the word "dog bites man" and "man bites dog" look identical. Positional encodings solve this by injecting position information into token representations before they enter the attention mechanism.

This folder covers sinusoidal positional encoding, the original scheme introduced in "Attention Is All You Need" and still the conceptual foundation for everything that follows, including RoPE.

---

## Why This Matters for Context Length Extension

Understanding sinusoidal PE is the prerequisite for understanding why it fails at long contexts and why RoPE was developed as a replacement. Sinusoidal PE assigns fixed, absolute positions to tokens. This works well within the training length but degrades when sequences exceed it — the model has never seen those position values during training. RoPE, covered in folder 02, solves this by encoding relative positions instead.

---

## Notebooks

| File | Description |
|---|---|
| 01_sinusoidal_pe_from_scratch.ipynb | Implements sinusoidal PE from scratch in NumPy and PyTorch. Derives the sine and cosine formula, visualizes the encoding matrix, and shows how position embeddings are added to token embeddings. |
| 02_sinusoidal_pe_keras.ipynb | Implements sinusoidal PE as a Keras layer. Shows how to integrate it into a Transformer model built in TensorFlow/Keras. |
| 03_sinusoidal_pe_in_bert_keras.ipynb | Extracts and examines the sinusoidal positional encoding used inside BERT. Compares it to the from-scratch implementation and shows how BERT injects position information at the embedding stage. |
