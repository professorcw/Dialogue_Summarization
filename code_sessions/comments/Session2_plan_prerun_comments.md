The plan is clean. It correctly identified the three tricky details from the Session 2 prompt
1. key name format (test_rouge1 not eval_rouge1)
2. ROUGE scale mismatch (0-100 vs 0-1)
3. sample index reuse. 

---------------------------------------------------------------------------

## What to Watch
**The ROUGE scale normalization is the most likely bug source.** BERT scores from the trainer are 0-100 (e.g., 35.01). ChatGPT scores from rouge.compute() are 0-1 (e.g., 0.35). The plan calls this out and says "must multiply ChatGPT scores by 100 before comparing." But this has to happen in three separate places -- the comparison table (cell 59), the bar chart (cell 62), and the scatter plot (cell 65). If any one of those forgets to normalize, the chart will show ChatGPT at 0.4 next to BERT at 35. Watch the first output from cell 59. If the numbers look absurdly different (one column in the 30s, the other below 1), that's the scale bug.

**The 300 vs 819 evaluation sample size is worth thinking about.** The plan evaluates ChatGPT on 300 test examples but BERT was evaluated on all 819. The comparison table notes this difference, which is good. But the ROUGE scores may not be directly comparable if the 300-sample subset happens to skew easier or harder than the full 819. This is a minor statistical concern, not a blocker -- just worth mentioning in the interpretation cells. For a perfectly fair comparison, I could filter the BERT results down to the same 300 indices. But for a proof-of-concept pitch, the 300 vs 819 footnote is sufficient and can be addressed during peer review. For the final run, consider matching the full 819 or run with Path B.

**ChatGPT API cost estimate:** 300 test examples at ~150 output tokens each, using gpt-4o-mini, should cost roughly $1.50 total. Plus the 10 sample outputs in cell 55. Also note the OpenAI key is being read from system os and is stored directly in the notebook or .env.

**Path B option:** included an option USE_OPENAI = True/False so the user can choose to use their own OpenAI key or fallback to a local model (google/flan-t5-base).

## Not mentioned in the plan:
The sample_results list from cell 41 has ROUGE scores on the 0-1 scale (e.g., rouge1: 0.333), while the test_results dict has them on the 0-100 scale (e.g., test_rouge1: 35.01). Cell 55 will create llm_sample_results with 0-1 scale ROUGE (from rouge.compute()). So the per-example scatter plot (cell 65) comparing sample_results vs llm_sample_results should be fine -- both on 0-1 scale. But cell 59 (the aggregate comparison table) mixes the two scales. Confirm that the normalization is applied consistently in that cell.

**The 77-cell final count is clean.** 47 existing + 30 new. 8 new code cells, 22 new markdown cells. The structure matches the Session 2 prompt exactly.
The main thing to examine after execution: does the comparison table in cell 59 show numbers on the same scale?