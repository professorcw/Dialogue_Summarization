# Plan: Session 2 -- ChatGPT Approach, Comparison, and Final Documentation

## Context

Session 1 is complete (47 cells, all interpretations patched). The notebook covers Phases 1-4 (data understanding, preparation, BERT modeling, BERT evaluation). Session 2 appends Phases 5-7: ChatGPT auto-regressive approach, head-to-head comparison, and final documentation. No existing cells are modified.

**Environment confirmed:**
- `openai` 2.30.0 installed, `OPENAI_API_KEY` is set
- `test_results` keys: `test_rouge1`, `test_rouge2`, `test_rougeL`, `test_rougeLsum` (0-100 scale)
- `sample_results`: list of dicts with keys `idx`, `dialogue_words`, `reference`, `generated`, `rouge1`, `rouge2`, `rougeL` (0-1 scale)
- `sample_indices = np.linspace(0, len(dataset['test'])-1, 10, dtype=int)` -- 10 evenly spaced indices

## Implementation Approach

Same as Session 1: Python builder script that appends cells to the existing notebook JSON. Use `ensure_ascii=True`. Interpretation cells use `[X.XX]` placeholders (patched after running, or filled immediately if prompt provides exact text).

Since the user has a working OpenAI API key, `USE_OPENAI = True` path will execute. The local fallback code is still included but won't run.

## Cell Manifest (appended after cell 46)

### Phase 5: ChatGPT Auto-Regressive

| New # | Type | Section | Source |
|-------|------|---------|--------|
| 47 | md | Phase 5 header + overview | From prompt (5.1) |
| 48 | md | 5.2 header | Write |
| 49 | code | API setup: OpenAI client + local fallback + SYSTEM_PROMPT + summarize_with_llm() + test call | From prompt (5.2), combine Path A + B + prompt design |
| 50 | md | 5.2 interpretation | Template |
| 51 | md | 5.3 header | Write |
| 52 | code | Evaluate ChatGPT on test set (300 if OpenAI, all 819 if local), ROUGE scores, timing | From prompt (5.3) |
| 53 | md | 5.3 interpretation | Template |
| 54 | md | 5.4 header | Write |
| 55 | code | ChatGPT summaries for same 10 samples as BERT, side-by-side display, per-example ROUGE | Write from scratch |
| 56 | md | 5.4 interpretation | Template |

### Phase 6: Head-to-Head Comparison

| New # | Type | Section | Source |
|-------|------|---------|--------|
| 57 | md | Phase 6 header | Write |
| 58 | md | 6.1 header | Write |
| 59 | code | Comparison table: BERT vs ChatGPT vs published BART | From prompt (6.1), fix key names for test_results |
| 60 | md | 6.1 interpretation | Template |
| 61 | md | 6.2 header | Write |
| 62 | code | Grouped bar chart (ROUGE-1/2/L, BERT vs ChatGPT), BART benchmark lines, save approach_comparison.png | Write from scratch |
| 63 | md | 6.2 interpretation | Template |
| 64 | md | 6.3 header | Write |
| 65 | code | Scatter plot: BERT ROUGE-L vs ChatGPT ROUGE-L per example, diagonal line, save per_example_comparison.png | Write from scratch |
| 66 | md | 6.3 interpretation | Template |
| 67 | md | 6.4 header | Write |
| 68 | code | Select 3 examples where BERT better + 3 where ChatGPT better, print side-by-side | Write from scratch |
| 69 | md | 6.4 interpretation | Template |
| 70 | md | 6.5 Deployment Recommendation | From prompt (6.5), placeholders for actual numbers |

### Phase 7: Documentation and Conclusion

| New # | Type | Section | Source |
|-------|------|---------|--------|
| 71 | md | Phase 7 header | Write |
| 72 | md | 7.1 Results Summary table | From prompt (7.1), placeholders |
| 73 | md | 7.2 Key Findings | From prompt (7.2), placeholders |
| 74 | md | 7.3 Limitations and Future Work | From prompt (7.3) |
| 75 | md | 7.4 References | From prompt (7.4) |
| 76 | code | 7.5 Final notebook statistics | From prompt (7.5) |

**Total new cells: 30** (cells 47-76). New total: 77 cells.
**Code cells: 8** (49, 52, 55, 59, 62, 65, 68, 76)
**Markdown cells: 22**

## Key Implementation Details

### test_results key format
Session 1 `test_results` uses `test_` prefix keys (from `trainer.predict()`):
```python
bert_scores = {
    'rouge1': test_results.get('test_rouge1', 0),
    'rouge2': test_results.get('test_rouge2', 0),
    'rougeL': test_results.get('test_rougeL', 0),
}
```
These are already on the 0-100 scale. The prompt template uses `eval_rouge1` which is wrong for our setup.

### ROUGE scale normalization
- BERT scores (from trainer): 0-100 scale
- ChatGPT scores (from `rouge.compute()`): 0-1 scale
- Published benchmarks: 0-100 scale
- Must multiply ChatGPT scores by 100 before comparing

### Sample indices reuse
Cell 41 creates `sample_indices = np.linspace(0, 818, 10, dtype=int)`. Cell 55 (ChatGPT samples) must use the same `sample_indices` variable to ensure fair comparison.

### ChatGPT evaluation scope
With `USE_OPENAI = True`: evaluate 300 test examples (cost-conscious).
The comparison table must note this difference (BERT evaluated on all 819 vs ChatGPT on 300).

### Cells to write from scratch (4 code cells)

**Cell 55 -- ChatGPT sample outputs:**
- Loop over `sample_indices` (same 10 as BERT)
- For each: generate with `summarize_with_llm()`, compute per-example ROUGE
- Store in `llm_sample_results` list of dicts (matching `sample_results` structure)
- Print side-by-side: dialogue snippet, reference, BERT generated, ChatGPT generated, both ROUGE scores

**Cell 62 -- Comparison bar chart:**
- `fig, ax = plt.subplots(figsize=(12, 6))`
- 3 groups (ROUGE-1, ROUGE-2, ROUGE-L), 2 bars each (BERT=steel, ChatGPT=orange)
- Horizontal dashed lines for published BART benchmarks (red)
- Value labels on bars
- Save to `./figures/approach_comparison.png`

**Cell 65 -- Per-example scatter plot:**
- Extract ROUGE-L from `sample_results` (BERT) and `llm_sample_results` (ChatGPT)
- Scatter plot with diagonal y=x line
- Points above diagonal = ChatGPT better
- Annotate with example indices
- Save to `./figures/per_example_comparison.png`

**Cell 68 -- Qualitative comparison:**
- Compare `sample_results` and `llm_sample_results` by ROUGE-L delta
- Pick top 3 where ChatGPT wins and top 3 where BERT wins
- Print full dialogue, reference, both outputs, both scores

## Execution Steps

1. Write `_build_session2.py` -- appends 30 cells to existing notebook
2. Run builder script
3. Validate (JSON, cell count = 77, ASCII, no code cell modifications to cells 0-46)
4. Delete builder script

## Verification

```bash
python -c "import json; json.load(open('DS_Capstone_Summarization.ipynb')); print('JSON: VALID')"
python -c "import json; nb=json.load(open('DS_Capstone_Summarization.ipynb')); print(f'Cells: {len(nb[\"cells\"])}')"
python -c "d=open('DS_Capstone_Summarization.ipynb').read(); print(f'Non-ASCII: {sum(1 for c in d if ord(c)>127)}')"
```
