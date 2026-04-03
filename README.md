# Dialogue Summarization for Acme Communications

Automated group chat summarization using transformer models. Built as a data science capstone project demonstrating two approaches to dialogue summarization on the SAMSum dataset.

## Key Results

| Metric | BERT Encoder-Decoder | ChatGPT (gpt-4o-mini) | Published BART-large |
|--------|---------------------|----------------------|---------------------|
| ROUGE-1 | 35.26 | 36.62 | 53.0 |
| ROUGE-2 | 10.95 | 12.88 | 28.0 |
| ROUGE-L | 27.58 | 27.42 | 49.0 |

Both approaches achieved near-identical ROUGE scores despite a massive qualitative gap: ChatGPT produced factually accurate summaries with correct speaker attribution, while BERT hallucinated in 10/10 test samples. This confirms that ROUGE is a misleading metric for dialogue summarization (Gliwa et al., 2019).

## Project Structure

```
Dialogue_Summarization/
├── DS_Capstone_Summarization.ipynb   # Main notebook (77 cells, fully executed)
├── figures/                          # 5 saved visualizations
│   ├── dataset_distributions.png
│   ├── token_distributions.png
│   ├── training_history.png
│   ├── approach_comparison.png
│   └── per_example_comparison.png
├── CLAUDE.md                         # Project configuration and conventions
├── README.md
└── .gitignore
```

## Approaches

**1. BERT Encoder-Decoder (fine-tuned)**
- Architecture: BERT-base encoder + BERT-base decoder via HuggingFace EncoderDecoderModel (247M params)
- Trained on SAMSum training set (14,731 dialogues) for 3 epochs in 14.9 minutes on RTX 5090
- Cross-attention layers learned from scratch -- primary bottleneck for quality

**2. ChatGPT Auto-Regressive (zero-shot)**
- Model: gpt-4o-mini via OpenAI API with structured system prompt
- No fine-tuning -- relies on prompt engineering for task specification
- Evaluated on 300 test examples (1.49s per sample, ~$0.01 per summary)

## Dataset

[SAMSum Corpus](https://huggingface.co/datasets/samsum) (Samsung R&D Institute Poland, Gliwa et al., 2019):
- 16,369 messenger-style dialogues with human-written abstractive summaries
- Train: 14,732 / Validation: 818 / Test: 819
- Dialogues range from 3-30 utterances with informal language, emoticons, and typos

## How to Reproduce

```bash
# Clone
git clone https://github.com/professorcw/Dialogue_Summarization.git
cd Dialogue_Summarization

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate  # Windows

# Install dependencies
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install transformers datasets evaluate rouge-score accelerate sentencepiece openai numpy pandas matplotlib seaborn

# Run the notebook
jupyter notebook DS_Capstone_Summarization.ipynb
```

**Requirements:**
- Python 3.10+
- NVIDIA GPU recommended for BERT training (16+ GB VRAM)
- OpenAI API key for ChatGPT evaluation (set `OPENAI_API_KEY` environment variable)
- Without a GPU or API key, the notebook includes fallback paths

## Methodology

Follows CRISP-DM (Cross-Industry Standard Process for Data Mining):
1. **Data Understanding** -- Dataset profiling, distribution analysis, sample inspection
2. **Data Preparation** -- Tokenization with BERT WordPiece, train/val/test splits
3. **Modeling (BERT)** -- EncoderDecoderModel fine-tuning with Seq2SeqTrainer
4. **Evaluation (BERT)** -- ROUGE scores, sample outputs, error analysis
5. **Modeling (ChatGPT)** -- API-based summarization with prompt engineering
6. **Comparison** -- Head-to-head ROUGE, per-example scatter, qualitative analysis
7. **Documentation** -- Results summary, deployment recommendation, limitations

## Business Context

Acme Communications wants to reduce information overload in group chats. The proof-of-concept demonstrates that ChatGPT can produce deployment-quality summaries today at ~$0.01/summary, while a fine-tuned encoder-decoder model needs further investment (BART/T5 architecture) before it is production-ready for on-device summarization.

## References

1. Gliwa, B., Mochol, I., Biesek, M., and Wawer, A. (2019). "SAMSum Corpus: A Human-annotated Dialogue Dataset for Abstractive Summarization." ACL Workshop.
2. Vaswani, A. et al. (2017). "Attention Is All You Need." NeurIPS.
3. Devlin, J. et al. (2019). "BERT: Pre-training of Deep Bidirectional Transformers." NAACL.
4. Lin, C.Y. (2004). "ROUGE: A Package for Automatic Evaluation of Summaries." ACL.