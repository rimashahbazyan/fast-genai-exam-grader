# FAST GenAI Exam Grader

Browser-based grading tool for Jupyter notebook exams. Displays student and solution cells side-by-side with per-subtask rubrics, saves grades as JSON drafts, and exports results to `.xlsx`.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
python grader.py --students /path/to/student/notebooks --solutions /path/to/exam/folder
```

| Flag | Description | Default |
|------|-------------|---------|
| `--students` | Folder containing student `.ipynb` files (named `Name_Surname_<original>.ipynb`) | *required* |
| `--solutions` | Exam folder with solution notebooks under `v*/for_teacher_only/` | `Exam-12-12.03.2026` |
| `--port` | Port to serve on | `5003` |
| `--out` | Output `.xlsx` path | `<students>/grades.xlsx` |

Open `http://localhost:5003` in your browser, select a student, grade each subtask, then click **Export XLSX**.
