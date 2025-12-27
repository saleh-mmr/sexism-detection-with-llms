# Prompt-based Sexism Detection with Large Language Models

This repository contains the implementation and experiments for **fine-grained sexism detection** using **prompt-based inference with large language models (LLMs)**. The project evaluates the effectiveness and robustness of several open-source, instruction-tuned LLMs in **zero-shot** and **few-shot** settings, without any model fine-tuning.

---

## Project Overview

Sexism detection is addressed as a **multi-class text classification task**, where each input text is classified as either *not-sexist* or assigned to one of four categories of sexist language:

* threats
* derogation
* animosity
* prejudiced discussion

Instead of training task-specific classifiers, this project relies on **prompt-based inference**, leveraging the instruction-following capabilities of modern LLMs. The goal is to analyze how well different models can perform structured classification and follow strict output constraints using only natural language prompts.

---

## Models Used

The following open-source, instruction-tuned LLMs were evaluated:

* **Mistral-7B-Instruct-v0.3**
  [https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3)

* **DeepSeek-R1-Distill-Qwen-7B**
  [https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B)

* **Qwen2.5-Instruct**
  [https://huggingface.co/Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B)

All models were used in an **inference-only** setting and loaded with **8-bit quantization** to support execution on limited GPU hardware.

---

## Dataset

The experiments were conducted on data derived from the **EDOS sexism detection benchmark**, provided as part of the NLP course materials:

* **Test set (300 samples)**
  [https://raw.githubusercontent.com/nlp-unibo/nlp-course-material/main/2025-2026/Assignment%202/data/a2_test.csv](https://raw.githubusercontent.com/nlp-unibo/nlp-course-material/main/2025-2026/Assignment%202/data/a2_test.csv)

* **Demonstration set (1,000 samples)**
  [https://raw.githubusercontent.com/nlp-unibo/nlp-course-material/main/2025-2026/Assignment%202/data/demonstrations.csv](https://raw.githubusercontent.com/nlp-unibo/nlp-course-material/main/2025-2026/Assignment%202/data/demonstrations.csv)

The test set is balanced across the five target classes. The demonstration set is used **only** for few-shot prompting and is not included in evaluation.

No text pre-processing is applied; all inputs are passed to the models in their original form.

---

## Pipeline Description

The system is implemented as a modular **prompt-based inference pipeline** with the following components:

1. **Prompt Preparation**

   * Zero-shot and few-shot prompt templates are defined.
   * Few-shot prompts include 2 or 3 labeled examples per class.
   * Input texts are injected into the prompt templates dynamically.

2. **Model Inference**

   * Prompts are tokenized and passed to the LLMs.
   * Text generation is performed using deterministic decoding (greedy decoding).
   * A fixed maximum number of generated tokens is used.

3. **Response Processing**

   * Generated outputs are parsed and mapped to numeric labels.
   * Invalid or unrecognized outputs are marked as failures.

4. **Evaluation**

   * **Macro F1-score** is computed on valid predictions.
   * **Fail-ratio** is computed to quantify invalid outputs.
   * Confusion matrices are used for error analysis.

---

## Prompting Strategies

Three prompting configurations are evaluated for each model:

* **Zero-shot prompting**
* **Few-shot prompting with 2 examples per class**
* **Few-shot prompting with 3 examples per class**

This allows analysis of how the number of demonstrations affects both performance and output validity.

---

## Evaluation Metrics

Two metrics are used:

* **Macro F1-score**
  Measures balanced classification performance across all five classes.

* **Fail-ratio**
  Measures the proportion of model outputs that cannot be mapped to a valid label.

Failed outputs are excluded from F1 computation and analyzed separately.

---

## Main Findings

* **Mistral-7B-Instruct** achieves the best and most stable performance, with zero failed outputs across all settings.
* **Qwen2.5-Instruct** benefits from few-shot prompting and maintains a very low fail-ratio.
* **DeepSeek-R1-Distill-Qwen** frequently produces invalid outputs, especially under few-shot prompting, limiting its effectiveness.
* Few-shot prompting does **not** consistently improve performance across all models.
* In some cases, fewer demonstrations yield better results than more examples.

---

## Requirements

Key dependencies include:

* `transformers`
* `torch`
* `bitsandbytes`
* `sentencepiece`
* `pandas`
* `scikit-learn`
* `seaborn`
* `matplotlib`

Make sure `sentencepiece` is installed before loading Mistral-based models.

---

## Notes

* No model fine-tuning is performed.
* All experiments are reproducible using deterministic decoding.
* The implementation follows the structure and requirements of the NLP course assignment.
