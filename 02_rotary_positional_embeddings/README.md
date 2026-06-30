# Rotary Positional Embeddings (RoPE)

RoPE is the positional encoding scheme used in LLaMA, Mistral, Falcon, and most modern open-source LLMs. Unlike sinusoidal PE which adds position information to token embeddings, RoPE encodes position by rotating the query and key vectors in the attention mechanism by an angle proportional to their position.

The key property that makes RoPE attractive for context extension is that it encodes relative position, not absolute position. The dot product between a query at position m and a key at position n depends only on their relative distance (m - n), not on their absolute positions. This means the model is not fundamentally limited by the positions it saw during training in the same way sinusoidal PE is.

---

## Why RoPE Still Needs Extension

Despite encoding relative positions, RoPE does not extrapolate freely. The rotation angles are defined by a set of frequency components (theta values), and when sequences grow much longer than the training length, the high-frequency components start producing rotation angles the model has never encountered. This causes attention patterns to degrade.

The techniques in folders 05, 07, and 08 all address this problem in different ways — by scaling the frequencies (Linear/NTK interpolation), by selectively interpolating different frequency bands (YaRN), or by increasing the base theta value so all frequencies are better suited to longer sequences (our LoRANET approach).

---

## Notebooks

| File | Description |
|---|---|
| 01_rope_gpt_neox_pytorch.ipynb | RoPE implementation from the GPT-NeoX codebase in PyTorch. Shows the Rotary class, the rotate_half helper, and the apply_rotary_pos_emb function with worked examples. |
| 02_rope_bert_keras.ipynb | RoPE applied to a BERT-style encoder in Keras. Implements apply_rotary_position_embeddings and shows how cosine and sine components are extracted and applied to query and key tensors. |
| 03_rope_pytorch.ipynb | Standalone PyTorch RoPE implementation with detailed annotations. Walks through the rotation matrix construction and the block-diagonal structure that makes it computationally efficient. |
| 04_training_transformer_with_rope.ipynb | End-to-end experiment training a small Transformer with RoPE on the Tiny Shakespeare dataset using the LabML framework. Demonstrates replacing standard positional embeddings with RoPE in a full training loop. |
| 05_rope_labml_pytorch.ipynb | LabML annotated implementation of RoPE including the RotaryPositionalEmbeddings module and RotaryPEMultiHeadAttention. Shows how RoPE integrates into multi-head attention at the query and key projection level. |
