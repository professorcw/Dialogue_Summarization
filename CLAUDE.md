# CLAUDE.md -- Dialogue Summarization Capstone

## Project Overview

Dialogue summarization for Acme Communications using SAMSum dataset.
Two approaches: (1) BERT encoder-decoder (fine-tuned), (2) ChatGPT auto-regressive (API).
Evaluate with ROUGE-1/2/L. Business context: reducing info overload in group chats.

## Project Structure

```
Dialogue_Summarization/
├── data/                          # Cached dataset (gitignored)
├── models/                        # Saved model checkpoints (gitignored)
├── figures/                       # Saved plots
├── DS_Capstone_Summarization.ipynb  # MAIN DELIVERABLE
├── CLAUDE.md                      # This file
├── .gitignore
└── README.md
```

## Environment

- Python 3.10+
- Key packages: transformers, datasets, evaluate, rouge-score, torch, openai
- GPU recommended for BERT training (Colab T4 or local)
- pip install: transformers datasets evaluate rouge-score torch accelerate sentencepiece openai

## Dataset

SAMSum (Samsung R&D Institute Poland, Gliwa et al. 2019):
- 16,369 messenger-style dialogues with human-written summaries
- Train: 14,732 / Val: 818 / Test: 819
- Dialogues: 3-30 utterances, informal style, emoticons, typos
- Summaries: 1-3 sentences, third person, abstractive
- Load: `from datasets import load_dataset; ds = load_dataset("samsum")`

## Notebook Conventions

- ASCII only -- no em dashes, curly quotes, or special Unicode
- Every code cell producing a visualization MUST be followed by a markdown interpretation cell
- Use COLORS dict for consistent styling
- Save all figures to ./figures/
- Interpretation cells must report ACTUAL results with numbers, not expectations
- CRISP-DM structure throughout

## Key Technical Decisions

### BERT Encoder-Decoder (Approach A)
- Use `EncoderDecoderModel.from_encoder_decoder_pretrained("bert-base-uncased", "bert-base-uncased")`
  OR use a pre-trained summarization model like `google/bert2bert_L-24_wmt_de_en` as starting point
- Alternative if BERT2BERT underperforms: pivot to `t5-small` or `facebook/bart-base`
  (these are still encoder-decoder architectures and satisfy the assignment)
- Tokenizer: BertTokenizer for BERT-based, AutoTokenizer for alternatives
- Max input length: 512 tokens (BERT limit)
- Max output length: 128 tokens
- Training: 3-5 epochs, batch size 4-8 (GPU dependent), gradient accumulation if needed
- Optimizer: AdamW, lr=5e-5, linear warmup
- Early stopping on validation ROUGE-L

### ChatGPT Auto-Regressive (Approach B)
- Use OpenAI API (gpt-3.5-turbo or gpt-4o-mini for cost efficiency)
- Alternative if no API key: use a local auto-regressive model from HuggingFace
  (e.g., `facebook/opt-1.3b` or `microsoft/phi-2` with summarization prompt)
- System prompt: instruct the model to summarize dialogue in 1-3 sentences, third person
- Evaluate on test subset (200-300 samples to manage API costs)
- Compare zero-shot vs few-shot (2-3 examples in prompt)

### Evaluation
- Primary: ROUGE-1, ROUGE-2, ROUGE-L (via `evaluate` library)
- Secondary: qualitative analysis of 20-30 samples
- Error categories: hallucination, omission, redundancy, speaker confusion
- Both approaches evaluated on the SAME test samples for fair comparison

## ROUGE Score Benchmarks (SAMSum)

Published baselines for context:
- Original paper (Gliwa 2019): ROUGE-L ~36
- Fine-tuned BART-large: ROUGE-1 ~53, ROUGE-2 ~28, ROUGE-L ~49
- Fine-tuned T5-small: ROUGE-1 ~47, ROUGE-2 ~23, ROUGE-L ~43
- Our target (proof-of-concept): ROUGE-1 > 40, ROUGE-L > 35

## Gotchas

1. BERT has a 512 token limit -- some dialogues will be truncated. Document this.
2. EncoderDecoderModel needs explicit decoder_start_token_id and pad_token_id config
3. ROUGE computation needs `evaluate` library, not the deprecated `datasets.load_metric`
4. ChatGPT API costs ~$0.01-0.05 per summary -- budget for 200-300 test samples
5. Training BERT2BERT from scratch on SAMSum may produce poor results -- 
   consider starting from a pre-trained seq2seq checkpoint
6. If using Colab, save checkpoints to Google Drive to avoid losing progress on disconnect
