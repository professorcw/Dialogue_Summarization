# Session 1 Interpretation Patch -- Fill Placeholders with Actual Results

```
You are patching DS_Capstone_Summarization.ipynb to replace placeholder text in markdown interpretation cells with actual results from the executed code outputs.

Do NOT modify any code cells. Only rewrite the markdown cells listed below.

CONVENTIONS: ASCII only, no em dashes. Use -- for dashes. Past tense. Specific numbers.

---

CELL 5 (dataset load interpretation):
Replace with:
"""
**Interpretation:** The SAMSum corpus contains 16,368 total dialogues split into train (14,731), validation (818), and test (819) sets. Each example includes an `id`, a multi-turn `dialogue`, and a human-written `summary`. The example dialogue above illustrates the informal, messenger-style format with short utterances, emoticons, and conversational language that our models must learn to condense into concise third-person summaries.
"""

CELL 8 (profiling interpretation):
Replace with:
"""
**Interpretation:** The training set profiling reveals that dialogues average 93.8 words (median 73.0) with summaries averaging 20.3 words (median 18.0). The number of speakers per dialogue ranges from 0 to at least 5 (mean 2.38), with two-speaker conversations being the most common. Utterances per dialogue range from 3 to 30+ (mean 11.17). The compression ratio (summary length / dialogue length) averages 0.30, meaning summaries are roughly 30% the length of the original dialogue -- a substantial compression that requires abstractive rather than extractive techniques.
"""

CELL 11 (distribution visualizations interpretation):
Replace with:
"""
**Interpretation:** The distributions reveal several key patterns. Dialogue word counts are right-skewed with a median around 73 words, while summaries cluster tightly around 18-20 words. Most dialogues involve 2-3 speakers, with 2-speaker conversations being the most common by a wide margin. The utterance count distribution shows dialogues typically contain 6-15 turns. The compression ratio centers near 0.26, and the scatter plot confirms a weak positive correlation between dialogue length and summary length -- longer conversations produce slightly longer summaries, but the relationship is noisy because summary length depends more on content complexity than raw word count.
"""

CELL 14 (sample dialogues interpretation):
Replace with:
"""
**Interpretation:** The three examples illustrate the range of complexity in the SAMSum dataset. The short dialogue (16 words, 2 speakers) represents a simple exchange that can be summarized in a single sentence. The medium dialogue (179 words, 2 speakers, 22 utterances) involves more back-and-forth and requires capturing multiple discussion points in a compressed summary. The long dialogue demonstrates the challenge of multi-topic conversations where the model must identify the most salient information from an extended exchange. This range of complexity means our models must handle everything from trivial one-liners to nuanced multi-turn negotiations.
"""

CELL 19 (tokenization interpretation):
Replace with:
"""
**Interpretation:** Dialogue token lengths average 138 tokens with a 95th percentile at 338 tokens. Only 0.8% of dialogues exceed BERT's 512-token limit, meaning our truncation setting preserves the vast majority of input content. Summary tokens are well within the 128-token target -- the mean is 27 tokens and the maximum is 83. These distributions confirm that our chosen max lengths (512 input, 128 output) are appropriate: we lose minimal information from truncation while keeping computational costs manageable.
"""

CELL 22 (tokenized dataset interpretation):
Replace with:
"""
**Interpretation:** Tokenization is complete. The dataset retains 14,731 training, 818 validation, and 819 test examples. Each example now contains `input_ids`, `token_type_ids`, `attention_mask`, and `labels` tensors. Padding tokens in the labels have been replaced with -100 so they are ignored by the cross-entropy loss during training. Dialogues are truncated to 512 tokens and summaries to 128 tokens.
"""

CELL 26 (model architecture interpretation):
Replace with:
"""
**Interpretation:** The BERT encoder-decoder model has 247,363,386 total parameters (~247M), all trainable. The model is loaded on CUDA (NVIDIA RTX 5090 Laptop GPU, 25.7 GB VRAM). The architecture uses BERT's [CLS] token (id=101) as the decoder start token and [SEP] (id=102) as the end-of-sequence token. Generation is configured with beam search (num_beams=4), a minimum output length of 10 tokens, and no-repeat-ngram-size=3 to reduce repetition. Note that the cross-attention layers connecting the encoder to the decoder are randomly initialized -- unlike the self-attention layers which benefit from BERT pre-training, these must be learned entirely from the SAMSum training data.
"""

CELL 29 (training configuration interpretation):
Replace with:
"""
**Interpretation:** The trainer is configured for 3 epochs with an effective batch size of 16 (batch_size=16 x gradient_accumulation=1). We use AdamW with a learning rate of 5e-5 and 500 warmup steps. Mixed precision (fp16) is enabled for GPU acceleration. The best checkpoint is selected by validation ROUGE-L score, and only the 2 most recent checkpoints are retained to save disk space. The data collator handles dynamic padding and label alignment for the sequence-to-sequence task.
"""

CELL 32 (training interpretation):
Replace with:
"""
**Interpretation:** Training completed in 14.9 minutes over 2,763 total steps. The final training loss was 3.1650. The relatively high final loss (compared to fine-tuning a pre-trained seq2seq model like BART or T5) reflects the challenge of the BERT2BERT architecture: while the encoder and decoder each start from strong pre-trained BERT weights, the cross-attention layers connecting them are randomly initialized and must learn the encoder-decoder mapping from scratch on only ~14,700 training examples. The best model checkpoint (selected by validation ROUGE-L) has been saved.
"""

CELL 35 (training history interpretation):
Replace with:
"""
**Interpretation:** The training loss decreased steadily across all three epochs: 3.31 (epoch 1) to 2.74 (epoch 2) to 2.25 (epoch 3). Validation loss also decreased but more slowly: 3.12 to 2.79 to 2.72, suggesting the onset of mild overfitting by epoch 3. Despite this, validation ROUGE-L improved at every epoch -- from 21.88 (epoch 1) to 25.66 (epoch 2) to 27.29 (epoch 3) -- indicating the model continued learning useful summarization patterns throughout training. The gap between training and validation loss widened from 0.19 (epoch 1) to 0.47 (epoch 3), confirming the overfitting trend. Additional epochs would likely increase the gap further without meaningful ROUGE improvement, suggesting 3 epochs was an appropriate stopping point for this architecture.
"""

CELL 39 (test set evaluation interpretation):
Replace with:
"""
**Interpretation:** The BERT encoder-decoder achieved the following test-set ROUGE scores:
- ROUGE-1: 35.01 (target: > 40) -- **NOT MET**
- ROUGE-2: 10.57
- ROUGE-L: 27.45 (target: > 35) -- **NOT MET**

Neither ROUGE target was met. For context, fine-tuned T5-small achieves ROUGE-1 ~47 and ROUGE-L ~43 on SAMSum, while fine-tuned BART-large reaches ROUGE-1 ~53 and ROUGE-L ~49. Our BERT2BERT model underperforms these baselines because it learns cross-attention from scratch rather than starting from a pre-trained seq2seq architecture. Despite missing the targets, the model demonstrates meaningful learning -- ROUGE-1 of 35 is well above random and shows the encoder-decoder is capturing some dialogue-to-summary mapping. The ChatGPT auto-regressive approach in Session 2 will provide a higher-quality comparison point.
"""

CELL 42 (sample summaries interpretation):
Replace with:
"""
**Interpretation:** Across the 10 sample test dialogues, the model achieved mean ROUGE-1 of 0.338, ROUGE-2 of 0.092, and ROUGE-L of 0.271. Quality varies significantly by dialogue complexity. The best performance (ROUGE-L 0.417) occurred on a short, simple dialogue about feeling sick, where the model captured the core message correctly. The worst performance (ROUGE-L 0.162) occurred on a longer dialogue about movie recommendations, where the model fabricated details not present in the conversation. A consistent pattern is that the model generates grammatically fluent but factually unreliable summaries -- it produces plausible-sounding text that often substitutes real dialogue content with generic or invented scenarios (e.g., "going to the cinema" appears in multiple unrelated summaries).
"""

CELL 45 (error analysis interpretation):
Replace with:
"""
**Interpretation:** The heuristic error analysis across 10 samples identified the following patterns:
- **Good:** 0/10 summaries were fully accurate -- no sample passed all quality checks
- **Hallucination:** 10/10 contained information not present in the dialogue -- this is the dominant failure mode
- **Omission:** 2/10 missed key information (ROUGE-L < 0.2)
- **Redundancy:** 0/10 contained repeated phrases -- the no-repeat-ngram constraint is effective
- **Speaker confusion:** 5/10 attributed actions to wrong speakers or used incorrect names

The universal hallucination rate is the most significant finding. The BERT2BERT model tends to generate generic summaries (e.g., repeated "going to the cinema" patterns) rather than faithfully reflecting the actual dialogue content. This is characteristic of encoder-decoder models where the cross-attention has not fully learned to attend to the input sequence. Speaker confusion is the second most common error, suggesting the model struggles to map speaker names to their utterances correctly.
"""

CELL 46 (BERT summary checkpoint):
Replace with:
"""
### BERT Encoder-Decoder Summary

**Architecture:** EncoderDecoderModel (BERT-base encoder + BERT-base decoder), 247M parameters
**Training:** 3 epochs, 2,763 steps, 14.9 minutes on NVIDIA RTX 5090 Laptop GPU (25.7 GB VRAM)

**Test-Set ROUGE Scores:**
- ROUGE-1: 35.01 (target: > 40) -- NOT MET
- ROUGE-2: 10.57
- ROUGE-L: 27.45 (target: > 35) -- NOT MET

**Key Observations:**
- The model learns meaningful dialogue-to-summary mappings (ROUGE-1 of 35 is well above random) but falls short of targets due to randomly initialized cross-attention layers
- Hallucination is the dominant error mode (10/10 samples), with the model generating plausible but factually incorrect summaries
- Speaker confusion affects 5/10 samples, indicating difficulty mapping names to utterances
- Performance is stronger on short, simple dialogues (ROUGE-L up to 0.42) than long, complex ones (ROUGE-L as low as 0.16)
- Purpose-built seq2seq models (T5, BART) would likely outperform this architecture significantly, as they benefit from pre-trained cross-attention

**Next: Session 2 adds the ChatGPT auto-regressive approach for comparison, which is expected to substantially outperform the BERT encoder-decoder on summary quality.**
"""

---

Do NOT modify any code cells. Only replace the markdown cells listed above.
Verify notebook is valid JSON after patching:
python3 -c "import json; json.load(open('DS_Capstone_Summarization.ipynb'))"
```
