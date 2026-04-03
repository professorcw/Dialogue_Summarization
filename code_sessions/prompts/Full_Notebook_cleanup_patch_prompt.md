You are patching DS_Capstone_Summarization.ipynb to fix three issues found in review.
Do NOT modify any code cells. Only modify the markdown cells listed below.

CONVENTIONS: ASCII only. Use -- for dashes. Past tense with actual numbers.

The ACTUAL BERT test scores from cell 38 output are:
  ROUGE-1: 35.26, ROUGE-2: 10.95, ROUGE-L: 27.58
Use these numbers everywhere. The old values (35.01, 10.57, 27.45) are stale.

---

CELL 0 -- Add BLUF and remove "Session 2" language:
Replace with:
"""
# Dialogue Summarization for Acme Communications

**Automated Group Chat Summarization Using Transformer Models**

This notebook implements two approaches to dialogue summarization:
1. **Encoder-Decoder (BERT-based):** Fine-tuned transformer model for on-device deployment
2. **Auto-Regressive (ChatGPT):** API-based approach leveraging gpt-4o-mini for cloud deployment

**Dataset:** SAMSum Corpus -- 16,369 messenger-like conversations with human-written summaries
**Evaluation:** ROUGE-1, ROUGE-2, ROUGE-L
**Business Context:** Acme Communications wants to reduce information overload in group chats by auto-generating conversation summaries

**Methodology:** CRISP-DM (Cross-Industry Standard Process for Data Mining)

---

### Key Findings

**BERT Encoder-Decoder:** ROUGE-1 35.26, ROUGE-2 10.95, ROUGE-L 27.58 (trained in 14.9 min on RTX 5090)
**ChatGPT (gpt-4o-mini):** ROUGE-1 36.62, ROUGE-2 12.88, ROUGE-L 27.42 (zero-shot, 300 test samples)

Both approaches achieved near-identical ROUGE scores despite a massive qualitative gap: ChatGPT produced factually accurate summaries with correct speaker attribution, while BERT hallucinated in 10/10 samples. This confirms Gliwa et al.'s (2019) finding that ROUGE is a misleading metric for dialogue summarization -- shorter, stylistically similar outputs score well even when factually wrong.

**Recommendation:** Deploy ChatGPT for Acme's MVP summarization feature (~$0.01/summary). Invest in fine-tuning a larger encoder-decoder (BART/T5) for privacy-sensitive on-device summarization.
"""

CELL 39 -- Fix stale BERT scores:
Replace with:
"""
**Interpretation:** The BERT encoder-decoder achieved the following test-set ROUGE scores:
- ROUGE-1: 35.26 (target: > 40) -- **NOT MET**
- ROUGE-2: 10.95
- ROUGE-L: 27.58 (target: > 35) -- **NOT MET**

Neither ROUGE target was met. For context, fine-tuned T5-small achieves ROUGE-1 ~47 and ROUGE-L ~43 on SAMSum, while fine-tuned BART-large reaches ROUGE-1 ~53 and ROUGE-L ~49. Our BERT2BERT model underperforms these baselines because it learns cross-attention from scratch rather than starting from a pre-trained seq2seq architecture. Despite missing the targets, the model demonstrates meaningful learning -- ROUGE-1 of 35 is well above random and shows the encoder-decoder is capturing some dialogue-to-summary mapping. The ChatGPT auto-regressive approach provides a higher-quality comparison point.
"""

CELL 46 -- Fix stale scores and remove "Session 2" language:
Replace with:
"""
### BERT Encoder-Decoder Summary

**Architecture:** EncoderDecoderModel (BERT-base encoder + BERT-base decoder), 247M parameters
**Training:** 3 epochs, 2,763 steps, 14.9 minutes on NVIDIA RTX 5090 Laptop GPU (25.7 GB VRAM)

**Test-Set ROUGE Scores:**
- ROUGE-1: 35.26 (target: > 40) -- NOT MET
- ROUGE-2: 10.95
- ROUGE-L: 27.58 (target: > 35) -- NOT MET

**Key Observations:**
- The model learns meaningful dialogue-to-summary mappings (ROUGE-1 of 35 is well above random) but falls short of targets due to randomly initialized cross-attention layers
- Hallucination is the dominant error mode (10/10 samples), with the model generating plausible but factually incorrect summaries
- Speaker confusion affects 5/10 samples, indicating difficulty mapping names to utterances
- Performance is stronger on short, simple dialogues (ROUGE-L up to 0.52) than long, complex ones (ROUGE-L as low as 0.16)
- Purpose-built seq2seq models (T5, BART) would likely outperform this architecture significantly, as they benefit from pre-trained cross-attention
"""

CELL 47 -- Add CRISP-DM label to Phase 5 header:
Replace with:
"""
---

## Phase 5: Auto-Regressive Approach -- ChatGPT (CRISP-DM -- Modeling)

The second approach uses a large auto-regressive language model via API to generate summaries through prompt engineering rather than fine-tuning. This tests whether a general-purpose LLM can match a task-specific fine-tuned model -- a question with direct deployment cost implications.

**Approach:** Use OpenAI's gpt-4o-mini with a carefully crafted system prompt instructing it to summarize dialogues. A local fallback (google/flan-t5-base) is included for environments without API access.
**Evaluation:** Same ROUGE metrics on the same test examples for fair comparison with the BERT encoder-decoder.
"""

CELL 53 -- Fix stale BERT reference:
Replace with:
"""
**Interpretation:** The gpt-4o-mini model achieved ROUGE-1: 36.62, ROUGE-2: 12.88, and ROUGE-L: 27.42 on 300 test examples, taking 447 seconds (1.49s per sample). These scores are surprisingly close to the fine-tuned BERT encoder-decoder (ROUGE-1: 35.26, ROUGE-L: 27.58 on 819 examples). Neither approach met the ROUGE-1 > 40 or ROUGE-L > 35 targets. Both remain well below the published BART-large benchmark (ROUGE-1: 53.0, ROUGE-L: 49.0). The modest ChatGPT ROUGE scores are partly explained by summary verbosity -- ChatGPT generates longer, more detailed summaries that capture more information but diverge from the reference's concise style, which penalizes n-gram overlap metrics like ROUGE. No API errors or rate limiting issues were encountered.
"""

---

Do NOT modify any code cells or any cells not listed above.

Verify notebook is valid JSON after patching:
python3 -c "import json; json.load(open('DS_Capstone_Summarization.ipynb'))"