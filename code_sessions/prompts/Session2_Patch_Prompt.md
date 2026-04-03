# Session 2 Interpretation Patch

```
You are patching DS_Capstone_Summarization.ipynb to replace placeholder text in Session 2 markdown cells with actual results.

Do NOT modify any code cells. Only rewrite the markdown cells listed below.

CONVENTIONS: ASCII only, no em dashes. Use -- for dashes. Past tense. Specific numbers.

ACTUAL RESULTS:

ChatGPT (gpt-4o-mini) test set (300 examples):
  ROUGE-1: 36.62, ROUGE-2: 12.88, ROUGE-L: 27.42
  Time: 447s total (1.49s per sample)

BERT test set (819 examples):
  ROUGE-1: 35.26, ROUGE-2: 10.95, ROUGE-L: 27.58

Head-to-head deltas (ChatGPT - BERT):
  ROUGE-1: +1.36, ROUGE-2: +1.93, ROUGE-L: -0.16

Per-example (10 shared samples):
  ChatGPT sample mean ROUGE-L: 0.290
  BERT sample mean ROUGE-L: 0.281
  ChatGPT wins: 6/10 examples
  BERT wins: 4/10 examples

Published BART-large benchmark: ROUGE-1 53.0, ROUGE-2 28.0, ROUGE-L 49.0

Neither approach met the targets (ROUGE-1 > 40, ROUGE-L > 35).

---

CELL 50 (API setup interpretation):
Replace with:
"""
**Interpretation:** The OpenAI API connected successfully using gpt-4o-mini. The test summary demonstrates strong qualitative performance -- ChatGPT correctly identified all speakers (Hannah, Amanda, Larry), captured the key information (Betty's number is unavailable, Larry is the suggested contact), and wrote in the required third-person format. The summary is more detailed than the reference but factually accurate, contrasting sharply with the BERT model's hallucination-prone outputs. The system prompt's explicit rules (third person, include speaker names, no invented information) effectively constrain the model's generation.
"""

CELL 53 (ChatGPT test evaluation interpretation):
Replace with:
"""
**Interpretation:** The gpt-4o-mini model achieved ROUGE-1: 36.62, ROUGE-2: 12.88, and ROUGE-L: 27.42 on 300 test examples, taking 447 seconds (1.49s per sample). These scores are surprisingly close to the fine-tuned BERT encoder-decoder (ROUGE-1: 35.26, ROUGE-L: 27.58 on 819 examples). Neither approach met the ROUGE-1 > 40 or ROUGE-L > 35 targets. Both remain well below the published BART-large benchmark (ROUGE-1: 53.0, ROUGE-L: 49.0). The modest ChatGPT ROUGE scores are partly explained by summary verbosity -- ChatGPT generates longer, more detailed summaries that capture more information but diverge from the reference's concise style, which penalizes n-gram overlap metrics like ROUGE. No API errors or rate limiting issues were encountered.
"""

CELL 56 (ChatGPT sample outputs interpretation):
Replace with:
"""
**Interpretation:** Across the 10 shared samples, ChatGPT achieved mean ROUGE-L of 0.290 versus BERT's 0.281 -- a narrow quantitative advantage that understates the qualitative gap. ChatGPT produces factually accurate, well-structured summaries that correctly attribute actions to speakers and avoid fabrication. BERT generates shorter text that sometimes matches the reference's phrasing more closely (boosting ROUGE) but frequently hallucinates content. The largest quality gaps favor ChatGPT on complex dialogues: example 818 (movie list discussion, ChatGPT ROUGE-L 0.447 vs BERT 0.187) and example 636 (cinema plans with multiple speakers, 0.382 vs 0.182). However, BERT wins on some shorter dialogues (example 545: concert plans, 0.522 vs 0.319) where its concise output happens to overlap more with the concise reference.
"""

CELL 60 (comparison table interpretation):
Replace with:
"""
**Interpretation:** The head-to-head comparison reveals a near-tie on ROUGE metrics: ChatGPT edges BERT on ROUGE-1 (+1.36) and ROUGE-2 (+1.93) but BERT wins ROUGE-L by a hair (-0.16). Both approaches are far below the published BART-large benchmark (ROUGE-1: 53, ROUGE-L: 49), which benefits from being a large model fine-tuned specifically on SAMSum. The near-parity on ROUGE is misleading -- it reflects a known limitation of ROUGE for dialogue summarization (Gliwa et al., 2019): ROUGE rewards lexical overlap with the reference, so BERT's shorter, more stylistically similar (but factually wrong) outputs score comparably to ChatGPT's longer, more accurate (but verbally different) summaries. Note: BERT was evaluated on all 819 test examples while ChatGPT was evaluated on a 300-example subset.
"""

CELL 63 (comparison visualization interpretation):
Replace with:
"""
**Interpretation:** The bar chart confirms the near-parity between BERT and ChatGPT across all three ROUGE metrics. Both approaches produce bars of similar height, with ChatGPT showing a slight advantage on ROUGE-1 and ROUGE-2 and BERT showing a negligible advantage on ROUGE-L. The published BART-large benchmarks (dashed red lines) sit substantially above both approaches, illustrating the performance gap between proof-of-concept models and state-of-the-art fine-tuned architectures. The gap is largest on ROUGE-2 (bigram overlap), where both our models score around 11-13 compared to BART's 28.
"""

CELL 66 (per-example scatter interpretation):
Replace with:
"""
**Interpretation:** The scatter plot shows ChatGPT winning on 6 of 10 shared examples (points above the diagonal) and BERT winning on 4 (points below). There is no clear pattern by dialogue length -- ChatGPT's largest wins occur on medium-to-long dialogues (71-88 words) where comprehension matters most, while BERT's wins occur on short-to-medium dialogues (39-48 words) where its concise style aligns well with the reference format. The points cluster in the 0.15-0.55 ROUGE-L range, reflecting the difficulty of dialogue summarization overall. No example achieves ROUGE-L above 0.55 for either approach.
"""

CELL 69 (qualitative comparison interpretation):
Replace with:
"""
**Interpretation:** The qualitative examples reveal a fundamental difference in failure modes. When ChatGPT loses to BERT (e.g., example 545, concert plans), it is because ChatGPT paraphrases the content in different words while BERT happens to reuse key phrases from the reference ("going to the concert on saturday," "barcelona"). ChatGPT's summary is factually correct but lexically divergent. When ChatGPT wins (e.g., example 818, movie list), BERT hallucinates entirely ("janice, janice and janice are going to watch avengers 3 together") while ChatGPT accurately captures the conversation content. In other words: BERT's wins are ROUGE artifacts (phrase overlap without comprehension), while ChatGPT's wins reflect genuine understanding. This asymmetry is the strongest argument for ChatGPT in a production deployment despite the similar ROUGE scores.
"""

CELL 70 (deployment recommendation):
Replace with:
"""
### 6.5 Deployment Recommendation for Acme Communications

Based on the head-to-head comparison:

**BERT Encoder-Decoder:**
- ROUGE-1: 35.26, ROUGE-L: 27.58
- Pros: Runs locally, no API costs, consistent latency (~0.1s per summary), data stays on-device
- Cons: Hallucinates in 10/10 test samples, speaker confusion in 5/10, requires GPU for inference, needs retraining for updates

**ChatGPT/LLM Auto-Regressive (gpt-4o-mini):**
- ROUGE-1: 36.62, ROUGE-L: 27.42
- Pros: Factually accurate summaries, correct speaker attribution, no training infrastructure needed, continuously improving
- Cons: 1.49s latency per summary, ~$0.01-0.02 per summary API cost, data leaves the device, dependent on external service

**Recommendation:** Despite similar ROUGE scores, ChatGPT is the clear winner for production deployment based on qualitative analysis. BERT's ROUGE-competitive performance is an artifact of style matching, not comprehension -- its summaries are factually unreliable. For Acme Communications:
- **MVP launch:** Deploy ChatGPT (gpt-4o-mini) for the summarization feature. The $0.01/summary cost is negligible relative to user engagement gains.
- **Privacy-sensitive chats:** Invest in fine-tuning a larger encoder-decoder model (BART-large or T5-base) on SAMSum + Acme's own conversation data for on-device summarization. The current BERT2BERT architecture is not production-ready.
- **Hybrid approach:** Use a lightweight classifier to route simple conversations to a local model and complex multi-speaker conversations to the API.
"""

CELL 72 (results summary):
Replace with:
"""
### 7.1 Results Summary

| Metric | BERT Enc-Dec | ChatGPT (gpt-4o-mini) | Target | Published BART |
|--------|-------------|----------------------|--------|----------------|
| ROUGE-1 | 35.26 | 36.62 | > 40 | 53.0 |
| ROUGE-2 | 10.95 | 12.88 | > 18 | 28.0 |
| ROUGE-L | 27.58 | 27.42 | > 35 | 49.0 |

Neither approach met the ROUGE targets. However, qualitative analysis revealed that ChatGPT produces substantially more accurate and coherent summaries despite similar ROUGE scores -- demonstrating a key limitation of ROUGE as an evaluation metric for dialogue summarization.
"""

CELL 73 (key findings):
Replace with:
"""
### 7.2 Key Findings

1. **What worked well:** The dual-approach design exposed the gap between ROUGE scores and actual summary quality. The BERT encoder-decoder learned meaningful dialogue-to-summary mappings in under 15 minutes of training, achieving ROUGE-1 of 35 -- well above random. ChatGPT produced factually accurate, well-attributed summaries via prompt engineering alone.

2. **What surprised us:** BERT and ChatGPT achieved nearly identical ROUGE scores (ROUGE-L within 0.16 points) despite vastly different summary quality. This confirms Gliwa et al.'s finding that ROUGE can be misleading for dialogue summarization -- shorter, stylistically similar outputs score well even when factually wrong.

3. **Where each approach excels:** ChatGPT excels on complex, multi-speaker dialogues where comprehension and speaker attribution matter. BERT performs comparably on short, simple dialogues where the summary structure is predictable. ChatGPT never hallucinated in our samples; BERT hallucinated in 10/10.

4. **Business implications for Acme:** The proof-of-concept validates that automated dialogue summarization is feasible and that ChatGPT can produce deployment-quality summaries today. The ~$0.01/summary API cost is negligible for a premium feature. However, a production system should invest in fine-tuning a larger encoder-decoder (BART/T5) for privacy-sensitive use cases where data cannot leave the device.
"""

---

Do NOT modify any code cells or any cells before cell 47. Only replace the markdown cells listed above.

Verify notebook is valid JSON after patching:
python3 -c "import json; json.load(open('DS_Capstone_Summarization.ipynb'))"
```
