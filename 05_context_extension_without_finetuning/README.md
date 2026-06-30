# Context Length Extension Without Fine-Tuning

Before fine-tuning any models, it is worth asking: can context length be extended at inference time with no training at all? The answer is yes — partially. Linear RoPE scaling and NTK-aware scaling are two techniques that modify the RoPE frequency computation at inference time, requiring no weight updates.

---

## Linear RoPE Scaling

Linear scaling compresses all position indices proportionally. If a model was trained on 4K tokens and we want to run inference on 8K tokens, we divide all position indices by 2 — effectively squeezing 8K positions into the 4K range the model knows. This is simple and works to some degree, but it uniformly compresses all RoPE frequency dimensions, which damages the high-frequency components that the model relies on to distinguish closely positioned tokens.

## NTK-Aware Scaling

NTK-aware scaling applies a smarter compression: it scales low-frequency dimensions more and high-frequency dimensions less. This preserves the fine-grained local positional information while still extending the effective range. In practice it outperforms linear scaling at moderate extension ratios (up to ~4x) without any fine-tuning.

Both methods have a hard limit: without fine-tuning, the model has never actually learned to use the extended positions, so performance degrades significantly beyond 2-4x extension. Fine-tuning, as done in folder 08, is necessary for reliable extension beyond that.

---

## Experiment

In this experiment, a 6,200-token research paper transcript was fed into LLaMA 2 7B (4K context limit) using both Linear and NTK-aware RoPE scaling. The model was then asked factual questions about the paper. Without any scaling, the model fails entirely — the input exceeds its maximum length. With NTK-aware scaling, the model produces correct answers on most questions. Linear scaling performs slightly worse, giving an incorrect answer on one of five questions where NTK-aware scaling succeeded.

---

## Notebooks

| File | Description |
|---|---|
| 01_ntk_aware_rope_scaling_llama2_7b.ipynb | Loads LLaMA 2 7B with Linear and NTK-aware RoPE scaling via HuggingFace rope_scaling arguments. Extends context from 4K to 8K (2x) without fine-tuning. Evaluates on a 6,200-token research paper with 5 factual QA tasks and compares outputs between the two scaling methods. |
