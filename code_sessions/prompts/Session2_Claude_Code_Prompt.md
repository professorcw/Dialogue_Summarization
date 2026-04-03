# Session 2: ChatGPT Approach, Comparison, and Final Documentation

Single session. Extends the existing notebook (from Session 1) with the ChatGPT auto-regressive approach, head-to-head comparison, and final documentation.

```
You are extending a Jupyter notebook for a dialogue summarization capstone project. The notebook is `DS_Capstone_Summarization.ipynb`. It already contains:
- Setup and environment configuration
- Phase 1: Data Understanding (SAMSum loading, profiling, visualizations)
- Phase 2: Data Preparation (tokenization, dataset creation)
- Phase 3: BERT Encoder-Decoder model (architecture, training, sample outputs)
- Phase 4: BERT Evaluation (test-set ROUGE, sample summaries, error analysis)

Your job is to add the ChatGPT auto-regressive approach, head-to-head comparison, and final documentation. Append new cells after the existing content. Do NOT modify any existing cells.

Read CLAUDE.md before starting.

CRITICAL CONVENTIONS:
- Every code cell producing a visualization MUST be followed by a markdown interpretation cell with ACTUAL results
- ASCII only -- no em dashes, curly quotes, or special Unicode
- Interpretation cells must report what DID happen with specific numbers
- Save all figures to ./figures/

CRITICAL STATE FROM SESSION 1 (these variables should exist):
- `dataset` -- the SAMSum dataset dict (train/validation/test splits)
- `tokenizer` -- the tokenizer from the BERT model (or T5/BART if pivoted)
- `model` -- the trained BERT encoder-decoder model
- `rouge` -- the evaluate ROUGE metric object
- `device` -- torch device (cuda or cpu)
- `COLORS` -- color palette dict
- `test_results` -- dict of BERT test set ROUGE scores
- `sample_results` -- list of dicts with per-example BERT sample outputs

---

## Phase 5: Modeling -- ChatGPT Auto-Regressive (CRISP-DM)

### 5.1 ChatGPT Approach Overview

Markdown cell:
```markdown
---

## Phase 5: Auto-Regressive Approach (ChatGPT)

The second approach uses a large auto-regressive language model via API to generate summaries through prompt engineering rather than fine-tuning. This tests whether a general-purpose LLM can match a task-specific fine-tuned model -- a question with direct deployment cost implications.

**Approach:** Use OpenAI's GPT model (or a free alternative) with a carefully crafted system prompt instructing it to summarize dialogues.
**Evaluation:** Same ROUGE metrics on the same test examples for fair comparison with the BERT encoder-decoder.
```

### 5.2 API Setup and Prompt Design

IMPORTANT: Provide TWO implementation paths. The user may or may not have an OpenAI API key.

**Path A (OpenAI API):**
```python
import openai
import os

# Set API key (from environment variable or direct input)
# Option 1: Environment variable
# os.environ["OPENAI_API_KEY"] = "your-key-here"

# Option 2: Direct (for Colab)
# openai.api_key = "your-key-here"

USE_OPENAI = True  # Set to False to use the local alternative

if USE_OPENAI:
    try:
        from openai import OpenAI
        client = OpenAI()
        # Test with a simple call
        test = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "Say 'API working'"}],
            max_tokens=10,
        )
        print(f"OpenAI API connected: {test.choices[0].message.content}")
        LLM_MODEL = "gpt-4o-mini"
    except Exception as e:
        print(f"OpenAI API not available: {e}")
        print("Falling back to local model...")
        USE_OPENAI = False
```

**Path B (Local alternative -- always implement this as fallback):**
```python
if not USE_OPENAI:
    from transformers import pipeline
    
    # Use a small but capable auto-regressive model
    # Options: "facebook/opt-1.3b", "google/flan-t5-base", "philschmid/bart-large-cnn-samsum"
    # flan-t5-base is a good balance of quality and speed for zero-shot
    LOCAL_MODEL = "google/flan-t5-base"
    
    summarizer = pipeline(
        "summarization",
        model=LOCAL_MODEL,
        device=0 if torch.cuda.is_available() else -1,
    )
    
    print(f"Local model loaded: {LOCAL_MODEL}")
    LLM_MODEL = LOCAL_MODEL
```

Then design the prompt:
```python
SYSTEM_PROMPT = """You are a conversation summarizer for a messaging platform. 
Given a group chat dialogue, produce a concise summary in 1-3 sentences.
Rules:
- Write in third person
- Include speaker names
- Capture key decisions, plans, or information exchanged
- Be concise -- no more than 3 sentences
- Do not add information not present in the dialogue"""

def summarize_with_llm(dialogue, use_openai=USE_OPENAI):
    """Generate a summary using the auto-regressive approach."""
    if use_openai:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Summarize this conversation:\n\n{dialogue}"}
            ],
            max_tokens=150,
            temperature=0.3,
        )
        return response.choices[0].message.content.strip()
    else:
        # Local model approach
        prompt = f"Summarize the following dialogue:\n\n{dialogue}\n\nSummary:"
        result = summarizer(
            prompt,
            max_length=128,
            min_length=10,
            do_sample=False,
        )
        return result[0]['summary_text'].strip()

# Test with one example
test_dialogue = dataset['test'][0]['dialogue']
test_summary = summarize_with_llm(test_dialogue)
print(f"Test dialogue ({len(test_dialogue.split())} words):")
print(test_dialogue[:200] + "...")
print(f"\nGenerated summary:")
print(test_summary)
print(f"\nReference summary:")
print(dataset['test'][0]['summary'])
```

Markdown interpretation cell.

### 5.3 Evaluate ChatGPT on Test Set

Code cell that:
- Uses the SAME test sample indices as the BERT evaluation (for fair comparison)
- If using OpenAI API, evaluate on 200-300 test examples (or all 819 if budget allows)
- If using local model, evaluate on all 819 test examples
- Computes ROUGE-1/2/L for each example
- Tracks wall-clock time and cost (if API)
- Handles rate limiting with retries and delays

```python
import time

# Evaluate on test set
# Use same sample indices as BERT if evaluating a subset
n_eval = min(len(dataset['test']), 300 if USE_OPENAI else len(dataset['test']))
eval_indices = range(n_eval)

print(f"Evaluating {LLM_MODEL} on {n_eval} test examples...")
print("=" * 50)

llm_predictions = []
llm_references = []
start_time = time.time()

for i, idx in enumerate(eval_indices):
    example = dataset['test'][int(idx)]
    
    try:
        generated = summarize_with_llm(example['dialogue'])
    except Exception as e:
        print(f"  Error on example {idx}: {e}")
        generated = ""
        if USE_OPENAI:
            time.sleep(5)  # Rate limit backoff
            continue
    
    llm_predictions.append(generated)
    llm_references.append(example['summary'])
    
    if (i + 1) % 50 == 0:
        elapsed = time.time() - start_time
        print(f"  {i+1}/{n_eval} completed ({elapsed:.0f}s)")

elapsed = time.time() - start_time

# Compute ROUGE
llm_rouge = rouge.compute(
    predictions=llm_predictions,
    references=llm_references,
    use_stemmer=True
)

print(f"\n{'='*50}")
print(f"CHATGPT/LLM AUTO-REGRESSIVE -- TEST SET RESULTS")
print(f"{'='*50}")
print(f"  Model: {LLM_MODEL}")
print(f"  Samples evaluated: {len(llm_predictions)}")
print(f"  Time: {elapsed:.0f}s ({elapsed/len(llm_predictions):.2f}s per sample)")
for key, value in sorted(llm_rouge.items()):
    print(f"  {key}: {value*100:.2f}")
```

Markdown interpretation cell with actual results.

### 5.4 ChatGPT Sample Outputs

Code cell that:
- Generates and displays summaries for the SAME 10 sample dialogues used in the BERT evaluation
- Shows dialogue, reference, BERT output, and ChatGPT output side by side
- Computes per-example ROUGE for the ChatGPT outputs

Markdown interpretation cell comparing quality qualitatively.

---

## Phase 6: Head-to-Head Comparison (CRISP-DM -- Evaluation)

### 6.1 ROUGE Score Comparison Table

Code cell that:
- Creates a comparison table: BERT vs ChatGPT on ROUGE-1, ROUGE-2, ROUGE-L
- If ChatGPT was only evaluated on a subset, note this
- Include published benchmarks for context (BART-large ~53/28/49)

```python
print("HEAD-TO-HEAD COMPARISON")
print("=" * 60)
print(f"{'Metric':<12} {'BERT Enc-Dec':>14} {'ChatGPT/LLM':>14} {'Delta':>10} {'Published BART':>16}")
print("-" * 60)

# Get BERT scores from test_results (keys may vary based on Session 1 implementation)
bert_scores = {
    'rouge1': test_results.get('eval_rouge1', test_results.get('rouge1', 0)),
    'rouge2': test_results.get('eval_rouge2', test_results.get('rouge2', 0)),
    'rougeL': test_results.get('eval_rougeL', test_results.get('rougeL', 0)),
}

# Published BART-large-cnn-samsum benchmarks
published = {'rouge1': 53.0, 'rouge2': 28.0, 'rougeL': 49.0}

for metric in ['rouge1', 'rouge2', 'rougeL']:
    bert_val = bert_scores[metric]
    llm_val = llm_rouge[metric] * 100  # Convert from 0-1 to 0-100 if needed
    # Handle case where values might already be in 0-100 scale
    if bert_val < 1:
        bert_val *= 100
    if llm_val < 1:
        llm_val *= 100
    delta = llm_val - bert_val
    pub = published[metric]
    winner = ">" if llm_val > bert_val else "<"
    print(f"  {metric:<10} {bert_val:>13.2f} {llm_val:>13.2f} {delta:>+9.2f} {pub:>15.1f}")

print("-" * 60)
```

Markdown interpretation cell.

### 6.2 Comparison Visualization

Code cell that creates a grouped bar chart (figsize 12x6):
- Three groups (ROUGE-1, ROUGE-2, ROUGE-L)
- Two bars per group (BERT encoder-decoder, ChatGPT/LLM)
- Add horizontal lines for published BART benchmarks
- Color: BERT=steel, ChatGPT=orange, benchmark=dashed red
- Save to ./figures/approach_comparison.png

Markdown interpretation cell.

### 6.3 Per-Example Comparison

Code cell that:
- For the 10 sample dialogues, computes which approach scored higher on each
- Creates a scatter plot: BERT ROUGE-L (x) vs ChatGPT ROUGE-L (y) for each example
- Points above the diagonal = ChatGPT better, below = BERT better
- Save to ./figures/per_example_comparison.png

Markdown interpretation cell.

### 6.4 Qualitative Comparison

Code cell that:
- Selects 3 examples where BERT was better and 3 where ChatGPT was better
- Prints the dialogue, reference, both outputs, and ROUGE scores
- Discusses what each approach handles well vs poorly

Markdown interpretation cell with analysis.

### 6.5 Deployment Recommendation

Markdown cell (no code):
```markdown
### 6.5 Deployment Recommendation for Acme Communications

Based on the head-to-head comparison:

**BERT Encoder-Decoder:**
- [Actual ROUGE scores]
- Pros: Runs locally, no API costs, consistent latency, data stays on-device
- Cons: Requires GPU for inference, lower quality on complex dialogues, needs retraining for updates

**ChatGPT/LLM Auto-Regressive:**
- [Actual ROUGE scores]
- Pros: Higher quality (especially on complex dialogues), no training infrastructure needed, continuously improving
- Cons: Per-query API cost (~$X per summary), latency dependent on API, data leaves the device

**Recommendation:** [Fill based on actual results]
- For privacy-sensitive conversations: BERT encoder-decoder
- For premium "AI Summary" feature: ChatGPT API
- Hybrid: Use BERT for real-time summaries, ChatGPT for user-requested "detailed summary"
```

Fill in with actual numbers and findings.

---

## Phase 7: Documentation and Conclusion (CRISP-DM -- Deployment)

### 7.1 Results Summary

Markdown cell with a final results table:
```markdown
### Results Summary

| Metric | BERT Enc-Dec | ChatGPT/LLM | Target | Published BART |
|--------|-------------|-------------|--------|----------------|
| ROUGE-1 | X.XX | X.XX | > 40 | 53.0 |
| ROUGE-2 | X.XX | X.XX | > 18 | 28.0 |
| ROUGE-L | X.XX | X.XX | > 35 | 49.0 |
```

### 7.2 Key Findings

Markdown cell summarizing:
1. What worked well
2. What surprised you
3. Where each approach excels
4. Business implications for Acme

### 7.3 Limitations and Future Work

Markdown cell:
```markdown
### Limitations
- SAMSum dialogues are synthetic (created by linguists), not real user conversations
- BERT's 512 token limit truncates ~X% of longer dialogues
- ChatGPT evaluation on a subset (N examples) may not capture tail performance
- No human evaluation conducted -- ROUGE alone can be misleading for dialogue summarization (Gliwa et al., 2019)

### Future Work
- Fine-tune a larger model (BART-large or T5-base) for production quality
- Implement human evaluation with Acme's QA team
- Add extractive pre-filtering for long dialogues that exceed 512 tokens
- Test on real Acme conversation data (with appropriate privacy controls)
- Explore few-shot prompting strategies with ChatGPT for further quality gains
- Implement streaming generation for real-time UX
```

### 7.4 References

Markdown cell:
```markdown
### References

1. Gliwa, B., Mochol, I., Biesek, M., and Wawer, A. (2019). "SAMSum Corpus: A Human-annotated Dialogue Dataset for Abstractive Summarization." ACL Workshop.
2. Vaswani, A. et al. (2017). "Attention Is All You Need." NeurIPS.
3. Devlin, J. et al. (2019). "BERT: Pre-training of Deep Bidirectional Transformers." NAACL.
4. Rothe, S., Narayan, S., and Severyn, A. (2020). "Leveraging Pre-trained Checkpoints for Sequence Generation Tasks." TACL.
5. Lin, C.Y. (2004). "ROUGE: A Package for Automatic Evaluation of Summaries." ACL.
```

### 7.5 Final Notebook Statistics

Code cell:
```python
# Final notebook statistics
print("=" * 50)
print("NOTEBOOK COMPLETE")
print("=" * 50)
print(f"  Dataset: SAMSum ({len(dataset['train'])+len(dataset['validation'])+len(dataset['test']):,} dialogues)")
print(f"  Approach 1: BERT Encoder-Decoder (fine-tuned)")
print(f"  Approach 2: {LLM_MODEL} (auto-regressive)")
print(f"  Evaluation: ROUGE-1/2/L on {len(dataset['test'])} test dialogues")
print(f"  Figures saved: {len(os.listdir('./figures'))} files")
print(f"")
print(f"  BERT ROUGE-L: {bert_scores['rougeL']:.2f}")
print(f"  LLM ROUGE-L:  {llm_rouge['rougeL']*100:.2f}")
```

---

IMPORTANT NOTES:
- The ChatGPT approach MUST have a working fallback for users without an API key. The local model fallback (flan-t5-base or bart-large-cnn-samsum) satisfies the "auto-regressive" requirement.
- If using philschmid/bart-large-cnn-samsum as the local fallback, note in the markdown that this is a BART model fine-tuned on SAMSum -- it will score very high because it was specifically trained for this task. Discuss the fairness of this comparison.
- The comparison must use the SAME test examples for both approaches. If ChatGPT only evaluates a subset, clearly note this.
- All interpretation cells must cite actual numbers from outputs.
- The deployment recommendation must be grounded in the actual results, not generic advice.
- Handle the ROUGE score format carefully -- evaluate library returns 0-1, but published benchmarks are 0-100. Normalize before comparing.

When done, verify the notebook is valid JSON:
python3 -c "import json; json.load(open('DS_Capstone_Summarization.ipynb'))"
```
