# Notebook Review – Final QA Summary

## Overall Stats
- Total Cells: **77**  
  - Markdown: **54**  
  - Code: **23**  
- Execution: **All cells executed successfully**  
- Figures: **5 rendered**  
- Non-ASCII Issues: **0**  
- Placeholders Remaining: **0**  
- Assignment Requirements: **26 / 26 passed**

---

## Issues to Fix

### Issue 1: Inconsistent BERT ROUGE Scores

There are conflicting ROUGE values referenced across the notebook.

#### Correct Values (from Cell 38 output)
- ROUGE-1: **35.26**  
- ROUGE-2: **10.95**  
- ROUGE-L: **27.58**

#### Problem
- Cells **39** and **46** still reference outdated values:
  - ROUGE-1: 35.01  
  - ROUGE-2: 10.57  
  - ROUGE-L: 27.45  

- Cells **70** and **72** correctly use updated values

---

### Issue 2: "Session" Language Leakage

Internal development terminology ("Session 1", "Session 2") appears in the notebook and should be removed.

#### Affected Cells

- **Cell 0**
  - `"API-based approach for cloud deployment (Session 2)"`

- **Cell 46**
  - `"Next: Session 2 adds the ChatGPT auto-regressive approach"`

- **Cell 53**
  - `"BERT results (ROUGE-1: 35.01, ROUGE-L: 27.45)"`  
  - Also contains **stale metrics**

#### Problem
- This language reflects **implementation scaffolding**, not final deliverable content
- Breaks immersion and signals incomplete polishing

#### Fix
- Remove all references to **"Session 1" / "Session 2"**
- Rewrite transitions to be **standalone and professional**
- Update Cell 53 metrics to correct values

---

### Issue 3: Missing BLUF (Bottom Line Up Front) in Cell 0

#### Problem
- The notebook opens with a **generic overview**
- Does **not communicate results or findings upfront**
- A grader reading only Cell 0 learns nothing about outcomes

#### Fix
Add a **Key Findings** section to Cell 0, similar to Project 2.

