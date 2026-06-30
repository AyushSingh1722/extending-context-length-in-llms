# Benchmarking and Evaluation — The Perplexity Misconception

A recurring assumption in long-context LLM evaluation is that perplexity is a reliable proxy for how well a model uses its context window. This folder contains an experiment that directly challenges that assumption.

---

## The Experiment

LLaMA 2 7B was given a 6,200-token research paper as input (with NTK-aware RoPE scaling to handle the length) and asked a factual question whose answer appears deep in the document. The model answered correctly, with a perplexity score of 10.08.

The same prompt was then truncated to 1,838 tokens — removing the portion of the document that contained the answer. The model answered incorrectly. The perplexity score rose to 11.70.

The difference in perplexity between a correct and an incorrect answer was 1.62 points — completely invisible if you are only watching the metric.

---

## Why This Matters

Perplexity measures how confidently a model predicts the next token. It is a measure of fluency and coherence, not of information retrieval or reasoning. A model can produce grammatically fluent, contextually plausible text while completely ignoring the relevant information in a long context — and perplexity will not catch this.

This finding motivated the use of the BABILong benchmark as the primary evaluation method in this project. BABILong requires the model to find specific facts embedded in up to 128K tokens of irrelevant text and answer questions that require reasoning across the context — tasks where ignoring the context produces wrong answers, not just slightly higher perplexity.

---

## Notebooks

| File | Description |
|---|---|
| 01_perplexity_misconception.ipynb | Demonstrates the limitation of perplexity as a long-context evaluation metric. Runs LLaMA 2 7B on a full 6,200-token paper and a truncated 1,838-token version, compares factual QA accuracy and perplexity scores, and shows that perplexity fails to distinguish between the two scenarios despite a decisive difference in answer correctness. |
