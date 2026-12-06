# Assignment 1: Detecting Scientific Conflicts with Prompting

**Course:** Engineering with Generative AI (Winter Semester 2026/27)  
**Author:** Pranakya Puligila

## Directory Structure
- `data/paper_inputs.json`: Paper A and Paper B excerpts for `puligila-pair1`, `puligila-pair2`, and `puligila-pair3`
- `gold_labels/`: Reference gold-label JSON files (`puligila-pair1.json`, `puligila-pair2.json`, `puligila-pair3.json`)
- `outputs/`: Structured JSON outputs for `strategy1_zeroshot` and `strategy2_contrastive` across all 3 pairs
- `report/assignment1_report.pdf`: Evaluation and failure analysis report (max 2 pages)
- `src/run_prompts.py` & `src/run_prompts_resume.py`: Prompting runners using `google-genai` and `pydantic`

## Setup & Execution (Windows `cmd.exe`)
1. Install dependencies:
   ```cmd
   pip install -U google-genai pydantic