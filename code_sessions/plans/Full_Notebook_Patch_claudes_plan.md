# Plan: Notebook Markdown Cell Cleanup Patch

## Context

The notebook `DS_Capstone_Summarization.ipynb` has three issues found in review:
1. **Stale ROUGE scores** -- Cells 39 and 46 reference old BERT scores (35.01 / 10.57 / 27.45) instead of actual scores from cell 38 output (35.26 / 10.95 / 27.58)
2. **"Session 2" language** -- Cells 0, 39, and 46 contain references to "Session 2" that should be removed (notebook should read as a single cohesive deliverable)
3. **Missing BLUF and labels** -- Cell 0 lacks a Key Findings summary; Cell 47 is missing the CRISP-DM label

Only markdown cells are modified. No code cells are touched.

## File to Modify

- [DS_Capstone_Summarization.ipynb](DS_Capstone_Summarization.ipynb)

## Cell-by-Cell Changes

### Cell 0 (id=`e6af8086`) -- Title/Intro

**Changes:**
- Remove `(Session 2)` from auto-regressive bullet
- Add `leveraging gpt-4o-mini` to auto-regressive bullet
- Add `---` separator and **Key Findings** section with BERT and ChatGPT ROUGE scores
- Add analysis paragraph about ROUGE being misleading for dialogue summarization
- Add **Recommendation** for Acme's MVP

**Tool:** `NotebookEdit` with cell_id `e6af8086`

### Cell 39 (id=`99842ca0`) -- BERT Test Scores Interpretation

**Changes:**
- Update ROUGE-1: 35.01 -> 35.26
- Update ROUGE-2: 10.57 -> 10.95
- Update ROUGE-L: 27.45 -> 27.58
- Replace final sentence `"The ChatGPT auto-regressive approach in Session 2 will provide..."` with `"The ChatGPT auto-regressive approach provides..."`

**Tool:** `NotebookEdit` with cell_id `99842ca0`

### Cell 46 (id=`ee4b8477`) -- BERT Encoder-Decoder Summary

**Changes:**
- Update ROUGE-1: 35.01 -> 35.26
- Update ROUGE-2: 10.57 -> 10.95
- Update ROUGE-L: 27.45 -> 27.58
- Update ROUGE-L range: "up to 0.42" -> "up to 0.52"
- Remove trailing "Session 2" paragraph: `**Next: Session 2 adds the ChatGPT...`

**Tool:** `NotebookEdit` with cell_id `ee4b8477`

### Cell 47 (no id -- index 47) -- Phase 5 Header

**Changes:**
- Add CRISP-DM label to header: `## Phase 5: Auto-Regressive Approach -- ChatGPT (CRISP-DM -- Modeling)`
- Change `(ChatGPT)` to `-- ChatGPT` in header
- Minor wording: `GPT model (gpt-4o-mini)` -> `gpt-4o-mini`, `users without an API key` -> `environments without API access`

**Tool:** Python JSON edit (cell has no `id` field, so `NotebookEdit` may not work)

### Cell 53 (no id -- index 53) -- ChatGPT ROUGE Interpretation

**Current content already matches the patch target.** The BERT scores referenced here (35.26, 27.58) are already correct. **No changes needed** -- this cell was likely updated in a prior session.

**Tool:** None (skip)

## Implementation Strategy

1. **Cells with IDs (0, 39, 46):** Use `NotebookEdit` with `cell_id` -- 3 parallel calls
2. **Cell without ID (47):** Use Python to edit notebook JSON directly, targeting index 47
3. **Cell 53:** Already correct, skip

## Verification

After all edits:
```bash
python -c "import json; json.load(open('DS_Capstone_Summarization.ipynb'))"
```
Then spot-check the 4 modified cells to confirm content matches the patch prompt.
