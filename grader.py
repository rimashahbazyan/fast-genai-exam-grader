#!/usr/bin/env python3
"""
Exam Grader — grade student notebooks in the browser, export results to xlsx.

Usage:
    source .venv/bin/activate
    python grader/grader.py --students /path/to/students --solutions Exam-12-12.03.2026

    # Specify output xlsx explicitly:
    python grader/grader.py --students ./students --out ./results/grades.xlsx

Options:
    --students   Folder with student notebooks (name_surname_<original>.ipynb)
    --solutions  Base folder mirroring Exam-12-12.03.2026/ structure  [default: Exam-12-12.03.2026]
    --port       Port to serve on                                       [default: 5003]
    --out        Output xlsx path                                       [default: <students>/grades.xlsx]
"""

import json
import re
import argparse
import io
from pathlib import Path

from flask import Flask, jsonify, request, send_file

# ── Rubric & subtask definitions ───────────────────────────────────────────────

SUBTASKS = [
    {"id": "A",    "label": "Part A — Theory",                  "max": 10},
    {"id": "1.1",  "label": "Task 1.1 — normalize_and_tokenize","max": 12},
    {"id": "1.2",  "label": "Task 1.2 — Word frequency",        "max": 8},
    {"id": "2.1",  "label": "Task 2.1 — Data distribution",     "max": 5},
    {"id": "2.2a", "label": "Task 2.2a — RNNClassifier.forward","max": 4},
    {"id": "2.2b", "label": "Task 2.2b — build_vocab",          "max": 2},
    {"id": "2.2c", "label": "Task 2.2c — encode_messages",      "max": 3},
    {"id": "2.2d", "label": "Task 2.2d — make_dataloaders",     "max": 2},
    {"id": "2.2e", "label": "Task 2.2e — train_binary_model",   "max": 2},
    {"id": "2.2f", "label": "Task 2.2f — Optimizer + run",      "max": 2},
    {"id": "2.3",  "label": "Task 2.3 — TransformerClassifier", "max": 20},
    {"id": "3.1",  "label": "Task 3.1 — parse_llm_output",      "max": 10},
    # {"id": "3.2",  "label": "Task 3.2 — Topic selection",       "max": 0},
    {"id": "3.3a", "label": "Task 3.3a — system_prompt_gen",    "max": 6},
    {"id": "3.3b", "label": "Task 3.3b — user_prompt_gen",      "max": 6},
    {"id": "3.3c", "label": "Task 3.3c — Temperature",          "max": 6},
    {"id": "3.4",  "label": "Task 3.4 — Comparison comment",    "max": 2},
]

SUBTASK_INDEX = {s["id"]: s for s in SUBTASKS}

# Rubric snippets shown in the UI per subtask
RUBRIC = {
    "A": (
        "5 MCQs, 2 pts each. Correct answers: 1-B, 2-C, 3-A, 4-B, 5-B.\n"
        "Wrong / blank answer: −2 pts each."
    ),
    "1.1": (
        "normalize_and_tokenize: lowercase, remove non-alpha, filter STOPWORDS + len≤3, apply to festival_messages, print 3 examples.\n"
        "−2 no lowercase | −3 no non-alpha removal | −3 missing STOPWORDS | −1 wrong len filter | −2 missing len filter | "
        "−2 not applied | −1 no sample output | −6 crashes."
    ),
    "1.2": (
        "Top-15 overall words + top-5 positive + top-5 negative.\n"
        "−3 uses raw text instead of tokenized | −3 top-15 missing | −3 top-5 per sentiment missing | "
        "−2 only one sentiment | −2 wrong label."
    ),
    "2.1": (
        "Print stats (class counts, ratio, etc.) + identify one plausible issue + explain effect.\n"
        "−2 no stats | −2 effect missing/vague | −2 unsupported claim | −3 wrong/irrelevant | −5 blank."
    ),
    "2.2a": (
        "RNNClassifier.forward: emb=self.emb(x), last_hidden=h_n.squeeze(0), logits=self.fc(last_hidden).squeeze(-1).\n"
        "−2 missing squeeze | −2 wrong embedding | −4 assert (4,) fails."
    ),
    "2.2b": (
        "build_vocab: vocab[w]=len(vocab) for unseen words; <PAD>=0, <UNK>=1 preset.\n"
        "−1 no duplicate check | −1 fixed ID | −2 test fails."
    ),
    "2.2c": (
        "encode_messages: <UNK> for unknowns, infer max_len, truncate, pad with zeros.\n"
        "−1 no <UNK> | −1 hardcoded max_len | −1 no truncation | −1 wrong pad | −3 test fails."
    ),
    "2.2d": (
        "make_dataloaders: (tr_dl, te_dl) — training shuffle=True, TensorDataset.\n"
        "−1 no shuffle | −1 no TensorDataset | −2 only one loader."
    ),
    "2.2e": (
        "train_binary_model: zero_grad → forward → BCEWithLogitsLoss → backward → step.\n"
        "−1 missing zero_grad | −1 missing backward | −1 missing step | −1 double squeeze."
    ),
    "2.2f": (
        "opt = torch.optim.Adam(model.parameters(), lr=...) + call build_and_train_model.\n"
        "−2 no optimizer | −1 params not passed | −1 not called."
    ),
    "2.3": (
        "TransformerClassifier: __init__ with Embedding, MultiheadAttention, LayerNorm, ff Linear, fc Linear.\n"
        "forward: embed → self-attn (Q=K=V) → residual+LayerNorm → mean pool → ReLU+ff → fc → squeeze.\n"
        "−5 no MHA | −3 no residual | −2 no LayerNorm | −2 wrong pooling | −1 no ReLU | "
        "−3 shape error | −3 per missing layer (max −10) | −4 not called | −3 runtime crash | −20 blank."
    ),
    "3.1": (
        "parse_llm_output: case-insensitive POSITIVE:/NEGATIVE: prefix, ≥3 words, int labels, no exceptions.\n"
        "−2 case-sensitive | −2 string labels | −2 no min-word filter | −2 raises exception | "
        "−1 prefix in text | −10 empty | −5 verify_parser FAIL."
    ),
    "3.2": (
        "Choose 3–5 content words from top-15 as TOPICS (no separate pts; deductions from Task 3 total).\n"
        "−2 fewer than 3 | −2 includes stopwords."
    ),
    "3.3a": (
        "system_prompt_gen: (1) define task, (2) specify POSITIVE:/NEGATIVE: format, (3) no extra text.\n"
        "−4 format not specified | −2 allows numbering | −4 wrong format prefix | −6 blank."
    ),
    "3.3b": (
        "user_prompt_gen: must contain {topic} placeholder + count/length guidance.\n"
        "−4 no {topic} | −1 no count | −2 contradicts system prompt | −6 blank."
    ),
    "3.3c": (
        "GEN_TEMPERATURE ~0.7–1.2 + written justification (higher = more diverse).\n"
        "−3 ≤0.3 | −3 ≥1.5 | −2 no justification | −3 wrong justification | −6 not set."
    ),
    "3.4": (
        "Compare acc_baseline vs acc_augmented + written explanation of whether synthetic data helped.\n"
        "−2 blank | −1 no reason | −1 factually wrong vs printed numbers."
    ),
}

# Patterns to find the start of each section.
# These are matched ONLY against markdown cells to avoid false positives in code/import cells.
SECTION_PATTERNS = {
    "A":    r"\bA\s*[—–-]|[Tt]heor|MCQ|multiple.choice|\bA\b.*10\s*[мМ]",
    "1.1":  r"1[\.\s]1\s*[—–]|1[\.\s]1\b",
    "1.2":  r"1[\.\s]2\s*[—–]|1[\.\s]2\b",
    "2.1":  r"2[\.\s]1\s*[—–]|\*\*2\.1\*\*",
    "2.2a": r"2[\.\s]2\s*\*?\s*a\b|\*\*2\.2a\*\*",
    "2.2b": r"2[\.\s]2\s*\*?\s*b\b|\*\*2\.2b\*\*",
    "2.2c": r"2[\.\s]2\s*\*?\s*c\b|\*\*2\.2c\*\*",
    "2.2d": r"2[\.\s]2\s*\*?\s*d\b|\*\*2\.2d\*\*",
    "2.2e": r"2[\.\s]2\s*\*?\s*e\b|\*\*2\.2e\*\*",
    "2.2f": r"2[\.\s]2\s*\*?\s*f\b|\*\*2\.2f\*\*",
    "2.3":  r"2[\.\s]3\s*[—–]|TransformerClassifier",
    "3.1":  r"3[\.\s]1\s*[—–]|3[\.\s]1\b",
    "3.2":  r"3[\.\s]2\s*[—–]|3[\.\s]2\b",
    "3.3a": r"3[\.\s]3\s*a\b",
    "3.3b": r"3[\.\s]3\s*b\b",
    "3.3c": r"3[\.\s]3\s*c\b|temperature.*ընtrut|temperature.*justif|3\.3c",
    "3.4":  r"3[\.\s]4\s*[—–]|3[\.\s]4\b",
}

# Known original filenames (without student prefix)
KNOWN_ORIGINALS = [
    "Grade12_AI_Final_Exam_2026_v1_tensorflow.ipynb",
    "Grade12_AI_Final_Exam_2026_v1_torch.ipynb",
    "Grade12_AI_Final_Exam_2026_v2_tensorflow.ipynb",
    "Grade12_AI_Final_Exam_2026_v2_torch.ipynb",
]

# Solution notebook paths relative to solutions base dir
SOLUTION_MAP = {
    ("v1", "tensorflow"): "v1/for_teacher_only/Grade12_AI_Final_Exam_2026_v1_tensorflow_SOLVED.ipynb",
    ("v1", "torch"):      "v1/for_teacher_only/Grade12_AI_Final_Exam_2026_v1_torch_SOLVED.ipynb",
    ("v2", "tensorflow"): "v2/for_teacher_only/Grade12_AI_Final_Exam_2026_v2_tensorflow_SOLVED.ipynb",
    ("v2", "torch"):      "v2/for_teacher_only/Grade12_AI_Final_Exam_2026_v2_torch_SOLVED.ipynb",
}

# ── Args ───────────────────────────────────────────────────────────────────────

REPO_ROOT = Path(__file__).parent.parent

parser = argparse.ArgumentParser(description="Exam Grader")
parser.add_argument("--students",  required=True, type=Path, help="Folder with student notebooks")
parser.add_argument("--solutions", default=None, type=Path, help="Solutions base dir [default: Exam-12-12.03.2026]")
parser.add_argument("--port",      type=int, default=5003)
parser.add_argument("--out",       type=Path, default=None, help="Output xlsx path")
args = parser.parse_args()

STUDENTS_DIR  = args.students.resolve()
SOLUTIONS_DIR = (args.solutions or REPO_ROOT / "Exam-12-12.03.2026").resolve()
PORT          = args.port
OUT_XLSX      = args.out or STUDENTS_DIR / "grades.xlsx"
DRAFT_JSON    = STUDENTS_DIR / "grades_draft.json"

# ── In-memory grade store ──────────────────────────────────────────────────────
# { student_key: { task_id: {"score": int|None, "comment": str} } }
grades: dict = {}


def _load_draft():
    if DRAFT_JSON.exists():
        try:
            with open(DRAFT_JSON, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def _save_draft():
    with open(DRAFT_JSON, "w", encoding="utf-8") as f:
        json.dump(grades, f, ensure_ascii=False, indent=2)


# ── Notebook helpers ───────────────────────────────────────────────────────────

def load_cells(path: Path):
    """Return list of {index, type, source} or None if file missing."""
    if not path or not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        nb = json.load(f)
    out = []
    for i, cell in enumerate(nb["cells"]):
        src = cell["source"]
        if isinstance(src, list):
            src = "".join(src)
        out.append({"index": i, "type": cell["cell_type"], "source": src})
    return out


def cells_for_task(cells, task_id: str, window: int = 10):
    """Return cells belonging to a given task section."""
    if not cells:
        return []
    pat = re.compile(SECTION_PATTERNS.get(task_id, task_id), re.IGNORECASE)

    # Find the first MARKDOWN cell matching the pattern (never code cells, to avoid false positives)
    start = None
    for i, c in enumerate(cells):
        if c["type"] == "markdown" and pat.search(c["source"]):
            start = i
            break

    if start is None:
        return []

    # Find the next section boundary (any other task pattern)
    other_pats = [
        re.compile(v, re.IGNORECASE)
        for k, v in SECTION_PATTERNS.items()
        if k != task_id
    ]

    end = min(start + window, len(cells))
    for i in range(start + 1, len(cells)):
        if i >= start + window:
            break
        if cells[i]["type"] == "markdown" and any(p.search(cells[i]["source"]) for p in other_pats):
            end = i
            break

    return cells[start:end]


# ── Student discovery ──────────────────────────────────────────────────────────

def _detect_variant(filename: str):
    """Return (version, framework) tuple from filename, e.g. ('v1', 'tensorflow')."""
    fname = filename.lower()
    version   = "v2" if "v2" in fname else "v1"
    framework = "torch" if "torch" in fname else "tensorflow"
    return version, framework


def discover_students():
    """
    Scan STUDENTS_DIR for *.ipynb files.
    Expect naming: name_surname_<original>.ipynb
    Returns list of student dicts.
    """
    students = {}
    for nb_path in sorted(STUDENTS_DIR.glob("*.ipynb")):
        fname = nb_path.stem  # without .ipynb
        # Try to match against known originals (with prefix stripped)
        original = None
        name_key = None
        for orig in KNOWN_ORIGINALS:
            orig_stem = orig.replace(".ipynb", "")
            if fname.endswith(orig_stem):
                prefix = fname[: len(fname) - len(orig_stem)].rstrip("_")
                original = orig
                name_key = prefix
                break
        # Fallback: split on first two underscores
        if name_key is None:
            parts = fname.split("_", 2)
            if len(parts) >= 2:
                name_key = f"{parts[0]}_{parts[1]}"
                original = (parts[2] + ".ipynb") if len(parts) > 2 else fname + ".ipynb"
            else:
                name_key = fname
                original = nb_path.name

        display_name = name_key.replace("_", " ").title()
        version, framework = _detect_variant(nb_path.name)
        sol_rel = SOLUTION_MAP.get((version, framework))
        sol_path = (SOLUTIONS_DIR / sol_rel) if sol_rel else None

        entry = {
            "key":       name_key,
            "name":      display_name,
            "nb_path":   str(nb_path),
            "variant":   f"{version} {framework}",
            "sol_path":  str(sol_path) if sol_path else None,
        }
        # Multiple notebooks for same student → keep the first found
        if name_key not in students:
            students[name_key] = entry

    return list(students.values())


# ── Grade helpers ──────────────────────────────────────────────────────────────

def student_total(key: str):
    g = grades.get(key, {})
    scored = [v["score"] for v in g.values() if v.get("score") is not None]
    return sum(scored) if scored else None


def graded_count(key: str):
    g = grades.get(key, {})
    return sum(1 for v in g.values() if v.get("score") is not None)


# ── Flask app ──────────────────────────────────────────────────────────────────

app = Flask(__name__)


@app.route("/")
def index():
    return HTML_PAGE


@app.route("/api/students")
def api_students():
    result = []
    for s in discover_students():
        key = s["key"]
        total = student_total(key)
        done  = graded_count(key)
        result.append({
            **s,
            "total":   total,
            "graded":  done,
            "of":      len(SUBTASKS),
        })
    return jsonify(result)


@app.route("/api/cells")
def api_cells():
    student_key = request.args.get("student", "")
    task_id     = request.args.get("task", "")

    students = {s["key"]: s for s in discover_students()}
    s = students.get(student_key)
    if not s:
        return jsonify({"error": "student not found"}), 404

    student_cells = load_cells(Path(s["nb_path"]))
    solution_cells = load_cells(Path(s["sol_path"])) if s.get("sol_path") else None

    stu_section = cells_for_task(student_cells, task_id)
    sol_section = cells_for_task(solution_cells, task_id)

    grade_entry = grades.get(student_key, {}).get(task_id, {"score": None, "comment": ""})

    return jsonify({
        "student":  stu_section,
        "solution": sol_section,
        "grade":    grade_entry,
        "subtask":  SUBTASK_INDEX.get(task_id, {}),
        "rubric":   RUBRIC.get(task_id, ""),
    })


@app.route("/api/grade", methods=["POST"])
def api_grade():
    data        = request.json
    student_key = data.get("student", "")
    task_id     = data.get("task", "")
    score       = data.get("score")        # int or None
    comment     = data.get("comment", "")

    if student_key not in grades:
        grades[student_key] = {}

    grades[student_key][task_id] = {"score": score, "comment": comment}
    _save_draft()

    return jsonify({"ok": True, "total": student_total(student_key)})


@app.route("/api/export")
def api_export():
    try:
        import openpyxl
        from openpyxl.styles import PatternFill, Font, Alignment, Border, Side
        from openpyxl.utils import get_column_letter
    except ImportError:
        return "openpyxl not installed. Run: pip install openpyxl", 500

    wb = openpyxl.Workbook()

    # ── Grades sheet ──────────────────────────────────────────────────────────
    ws = wb.active
    ws.title = "Grades"

    header_fill  = PatternFill("solid", fgColor="1E1E2E")
    header_font  = Font(bold=True, color="CDD6F4")
    ungraded_fill = PatternFill("solid", fgColor="FFF8E1")
    green_fill   = PatternFill("solid", fgColor="C8F7C5")
    yellow_fill  = PatternFill("solid", fgColor="FFF3CD")
    red_fill     = PatternFill("solid", fgColor="FADBD8")
    center       = Alignment(horizontal="center")
    thin         = Side(style="thin", color="AAAAAA")
    border       = Border(left=thin, right=thin, top=thin, bottom=thin)

    # Headers
    headers = ["Student", "Variant"] + [f"{s['label']} /{s['max']}" for s in SUBTASKS] + ["Total /100", "Notes"]
    for col, h in enumerate(headers, 1):
        cell = ws.cell(row=1, column=col, value=h)
        cell.fill  = header_fill
        cell.font  = header_font
        cell.alignment = Alignment(horizontal="center", wrap_text=True)
        cell.border = border

    # Freeze header row
    ws.freeze_panes = "A2"

    students = discover_students()
    totals_for_avg = []

    for row_idx, s in enumerate(students, start=2):
        key = s["key"]
        g   = grades.get(key, {})

        ws.cell(row=row_idx, column=1, value=s["name"]).border = border
        ws.cell(row=row_idx, column=2, value=s["variant"]).border = border

        row_scores = []
        for col_off, sub in enumerate(SUBTASKS, start=3):
            entry = g.get(sub["id"])
            cell  = ws.cell(row=row_idx, column=col_off)
            cell.border    = border
            cell.alignment = center
            if entry and entry.get("score") is not None:
                cell.value = entry["score"]
                row_scores.append(entry["score"])
            else:
                cell.fill = ungraded_fill

        # Total formula (columns C to C+len(SUBTASKS)-1)
        first_score_col = get_column_letter(3)
        last_score_col  = get_column_letter(2 + len(SUBTASKS))
        total_col       = 3 + len(SUBTASKS)
        total_cell      = ws.cell(row=row_idx, column=total_col)
        total_cell.value = f"=SUM({first_score_col}{row_idx}:{last_score_col}{row_idx})"
        total_cell.border = border
        total_cell.alignment = center
        total_cell.font = Font(bold=True)

        if row_scores:
            t = sum(row_scores)
            totals_for_avg.append(t)
            if t >= 80:
                total_cell.fill = green_fill
            elif t >= 60:
                total_cell.fill = yellow_fill
            else:
                total_cell.fill = red_fill

        # Notes (empty placeholder)
        ws.cell(row=row_idx, column=total_col + 1, value="").border = border

    # Average row
    avg_row = len(students) + 2
    avg_cell = ws.cell(row=avg_row, column=1, value="Class Average")
    avg_cell.font = Font(bold=True)
    if totals_for_avg:
        ws.cell(row=avg_row, column=3 + len(SUBTASKS),
                value=f"=AVERAGE({get_column_letter(3 + len(SUBTASKS))}2:{get_column_letter(3 + len(SUBTASKS))}{len(students) + 1})"
                ).font = Font(bold=True)

    # Column widths
    ws.column_dimensions["A"].width = 20
    ws.column_dimensions["B"].width = 14
    for col in range(3, 3 + len(SUBTASKS) + 2):
        ws.column_dimensions[get_column_letter(col)].width = 14
    ws.row_dimensions[1].height = 40

    # ── Comments sheet ────────────────────────────────────────────────────────
    wc = wb.create_sheet("Comments")
    com_headers = ["Student", "Task", "Score", "Comment"]
    for col, h in enumerate(com_headers, 1):
        cell = wc.cell(row=1, column=col, value=h)
        cell.fill   = header_fill
        cell.font   = header_font
        cell.border = border

    com_row = 2
    for s in students:
        key = s["key"]
        g   = grades.get(key, {})
        for sub in SUBTASKS:
            entry = g.get(sub["id"])
            if entry and (entry.get("score") is not None or entry.get("comment")):
                wc.cell(row=com_row, column=1, value=s["name"]).border = border
                wc.cell(row=com_row, column=2, value=sub["label"]).border = border
                wc.cell(row=com_row, column=3, value=entry.get("score")).border = border
                wc.cell(row=com_row, column=4, value=entry.get("comment", "")).border = border
                com_row += 1

    wc.column_dimensions["A"].width = 20
    wc.column_dimensions["B"].width = 36
    wc.column_dimensions["C"].width = 8
    wc.column_dimensions["D"].width = 60

    # ── Send file ─────────────────────────────────────────────────────────────
    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)

    # Also save to disk
    OUT_XLSX.parent.mkdir(parents=True, exist_ok=True)
    wb.save(OUT_XLSX)

    return send_file(
        buf,
        as_attachment=True,
        download_name=OUT_XLSX.name,
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


@app.route("/api/rubric")
def api_rubric():
    task_id = request.args.get("task", "")
    return jsonify({
        "rubric":  RUBRIC.get(task_id, "No rubric available."),
        "subtask": SUBTASK_INDEX.get(task_id, {}),
    })


# ── HTML / JS page ─────────────────────────────────────────────────────────────

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Exam Grader</title>
<style>
* { box-sizing: border-box; margin: 0; padding: 0; }
body { font-family: system-ui, sans-serif; font-size: 13px; background: #f0f2f5; height: 100vh; display: flex; flex-direction: column; }

/* ── Header ── */
header {
  background: #1e1e2e; color: #cdd6f4;
  display: flex; align-items: center; gap: 10px;
  padding: 8px 16px; flex-shrink: 0;
  box-shadow: 0 2px 8px rgba(0,0,0,.5);
}
header h1 { font-size: 15px; font-weight: 700; margin-right: auto; }
#exportBtn {
  padding: 5px 14px; border-radius: 4px; border: none;
  background: #a6e3a1; color: #1e1e2e; font-weight: 700; cursor: pointer; font-size: 12px;
}
#exportBtn:hover { background: #8ed08a; }
#status { font-size: 12px; color: #89dceb; min-width: 180px; text-align: right; }

/* ── Layout ── */
.main-wrap { display: flex; flex: 1; overflow: hidden; }

/* ── Student sidebar ── */
#sidebar {
  width: 200px; flex-shrink: 0;
  background: #1e1e2e; color: #cdd6f4;
  display: flex; flex-direction: column;
  border-right: 1px solid #333;
}
#sidebar h2 { font-size: 11px; padding: 10px 12px 6px; color: #888; text-transform: uppercase; letter-spacing: .5px; }
#studentList { overflow-y: auto; flex: 1; }
.student-item {
  padding: 8px 12px; cursor: pointer; border-bottom: 1px solid #2a2a3e;
  display: flex; justify-content: space-between; align-items: center;
  font-size: 12px;
}
.student-item:hover { background: #2a2a3e; }
.student-item.active { background: #313244; }
.badge {
  font-size: 10px; font-weight: 700; padding: 2px 6px; border-radius: 10px;
  flex-shrink: 0; margin-left: 6px;
}
.badge-green  { background: #a6e3a1; color: #1e1e2e; }
.badge-yellow { background: #f9e2af; color: #1e1e2e; }
.badge-red    { background: #f38ba8; color: #1e1e2e; }
.badge-grey   { background: #585b70; color: #cdd6f4; }
.progress-bar { height: 3px; background: #313244; margin-top: 4px; border-radius: 2px; }
.progress-fill { height: 100%; background: #89b4fa; border-radius: 2px; transition: width .3s; }

/* ── Main panel ── */
#main { flex: 1; display: flex; flex-direction: column; overflow: hidden; min-height: 0; }

/* ── Task bar ── */
#taskBar {
  background: white; border-bottom: 1px solid #ddd;
  padding: 10px 16px; display: flex; align-items: center; gap: 12px; flex-shrink: 0;
}
#taskBar h2 { font-size: 14px; font-weight: 700; margin-right: auto; color: #1e1e2e; }
#taskSelect { padding: 5px 10px; font-size: 13px; border-radius: 4px; border: 1px solid #ccc; }
.nav-btn {
  padding: 5px 10px; border-radius: 4px; border: 1px solid #ccc;
  background: white; cursor: pointer; font-size: 12px;
}
.nav-btn:hover { background: #f0f0f0; }
.max-pts { font-size: 12px; color: #666; white-space: nowrap; }

/* ── Cells area ── */
#cellsArea {
  flex: 1; min-height: 0;
  display: grid; grid-template-columns: 1fr 1fr;
  gap: 0; overflow: hidden;
  border-top: 1px solid #ddd;
}
#cellsArea > div {
  display: flex; flex-direction: column; overflow: hidden; min-height: 0;
  border-right: 1px solid #ddd;
}
.col-header {
  padding: 6px 12px; font-size: 11px; font-weight: 700;
  text-transform: uppercase; letter-spacing: .5px; border-bottom: 1px solid #ddd;
  flex-shrink: 0;
}
.stu-col { background: #fff8e1; }
.sol-col { background: #e8f5e9; }
.col-wrap { flex: 1; overflow-y: auto; }
.col-inner { padding: 8px; }
.nb-cell {
  margin-bottom: 8px; border-radius: 4px; overflow: hidden;
  box-shadow: 0 1px 3px rgba(0,0,0,.08);
}
.cell-head {
  padding: 3px 8px; font-size: 10px; font-weight: 700;
  display: flex; justify-content: space-between;
}
.md-head  { background: #dbeafe; color: #1d4ed8; }
.code-head { background: #f3f4f6; color: #6b7280; }
.cell-body {
  padding: 8px 10px; background: white;
  white-space: pre-wrap; word-break: break-word; line-height: 1.5; font-size: 12px;
}
.cell-body.code { font-family: monospace; background: #fafafa; color: #444; }
.empty-note { color: #aaa; font-style: italic; font-size: 12px; padding: 12px; }
.divider { grid-column: 1 / -1; background: #ddd; height: 1px; }

/* ── Grade panel ── */
#gradePanel {
  background: white; border-top: 1px solid #ddd;
  padding: 10px 16px; display: flex; align-items: flex-start; gap: 14px; flex-shrink: 0;
  flex-wrap: wrap;
}
.grade-field { display: flex; flex-direction: column; gap: 4px; }
.grade-field label { font-size: 11px; color: #666; font-weight: 600; }
#scoreInput {
  width: 80px; padding: 5px 8px; font-size: 14px; font-weight: 700;
  border: 2px solid #ccc; border-radius: 4px; text-align: center;
}
#scoreInput:focus { border-color: #89b4fa; outline: none; }
#commentInput {
  width: 320px; padding: 5px 8px; font-size: 12px;
  border: 1px solid #ccc; border-radius: 4px; resize: vertical; min-height: 36px;
}
#saveGradeBtn {
  padding: 7px 20px; border-radius: 4px; border: none;
  background: #89b4fa; color: #1e1e2e; font-weight: 700; cursor: pointer;
  font-size: 13px; align-self: flex-end;
}
#saveGradeBtn:hover { background: #6fa0e8; }
#nextBtn {
  padding: 7px 14px; border-radius: 4px; border: 1px solid #ccc;
  background: white; cursor: pointer; font-size: 12px; align-self: flex-end;
}
#nextBtn:hover { background: #f0f0f0; }

/* ── Rubric panel ── */
#rubricWrap { width: 100%; margin-top: 4px; }
#rubricToggle { font-size: 11px; color: #89b4fa; cursor: pointer; user-select: none; }
#rubricToggle:hover { text-decoration: underline; }
#rubricBody {
  display: none; margin-top: 6px; background: #f8f9ff;
  border: 1px solid #dde; border-radius: 4px; padding: 8px 12px;
  font-size: 11px; line-height: 1.7; color: #333; white-space: pre-wrap;
  max-height: 160px; overflow-y: auto;
}
</style>
</head>
<body>

<header>
  <h1>&#128202; Exam Grader</h1>
  <button id="exportBtn" onclick="exportXlsx()">Export XLSX</button>
  <span id="status">Loading&hellip;</span>
</header>

<div class="main-wrap">
  <div id="sidebar">
    <h2>Students</h2>
    <div id="studentList"></div>
  </div>

  <div id="main">
    <div id="taskBar">
      <h2 id="studentTitle">Select a student</h2>
      <select id="taskSelect" onchange="loadTask()"></select>
      <span class="max-pts" id="maxPts"></span>
      <button class="nav-btn" onclick="prevTask()">&#8592; Prev</button>
      <button class="nav-btn" onclick="nextTask()">Next &#8594;</button>
    </div>

    <div id="cellsArea">
      <div>
        <div class="col-header stu-col">&#128100; Student</div>
        <div class="col-wrap" id="stuCells"><p class="empty-note">Select a student and task.</p></div>
      </div>
      <div>
        <div class="col-header sol-col">&#10003; Solution</div>
        <div class="col-wrap" id="solCells"></div>
      </div>
    </div>

    <div id="gradePanel">
      <div class="grade-field">
        <label id="scoreLabel">Score</label>
        <input type="number" id="scoreInput" min="0" value="" placeholder="—">
      </div>
      <div class="grade-field" style="flex:1">
        <label>Comment</label>
        <textarea id="commentInput" placeholder="Optional notes…"></textarea>
      </div>
      <button id="saveGradeBtn" onclick="saveGrade()">Save</button>
      <button id="nextBtn" onclick="nextTask()">Next subtask &#8594;</button>
      <div id="rubricWrap">
        <span id="rubricToggle" onclick="toggleRubric()">&#9660; Show Rubric</span>
        <div id="rubricBody"></div>
      </div>
    </div>
  </div>
</div>

<script>
// ── State ──────────────────────────────────────────────────────────────────────
const SUBTASKS = [
  {id:"A",    label:"Part A — Theory",                  max:10},
  {id:"1.1",  label:"Task 1.1 — normalize_and_tokenize",max:12},
  {id:"1.2",  label:"Task 1.2 — Word frequency",        max:8},
  {id:"2.1",  label:"Task 2.1 — Data distribution",     max:5},
  {id:"2.2a", label:"Task 2.2a — RNNClassifier.forward",max:4},
  {id:"2.2b", label:"Task 2.2b — build_vocab",          max:2},
  {id:"2.2c", label:"Task 2.2c — encode_messages",      max:3},
  {id:"2.2d", label:"Task 2.2d — make_dataloaders",     max:2},
  {id:"2.2e", label:"Task 2.2e — train_binary_model",   max:2},
  {id:"2.2f", label:"Task 2.2f — Optimizer + run",      max:2},
  {id:"2.3",  label:"Task 2.3 — TransformerClassifier", max:20},
  {id:"3.1",  label:"Task 3.1 — parse_llm_output",      max:10},
  {id:"3.2",  label:"Task 3.2 — Topic selection",       max:0},
  {id:"3.3a", label:"Task 3.3a — system_prompt_gen",    max:6},
  {id:"3.3b", label:"Task 3.3b — user_prompt_gen",      max:6},
  {id:"3.3c", label:"Task 3.3c — Temperature",          max:6},
  {id:"3.4",  label:"Task 3.4 — Comparison comment",    max:2},
];

let currentStudent = null;  // student key string
let currentTaskIdx = 0;
let studentsCache  = [];

// ── Init ───────────────────────────────────────────────────────────────────────
async function init() {
  populateTaskSelect();
  await refreshStudents();
  setStatus('Ready');
}

function populateTaskSelect() {
  const sel = document.getElementById('taskSelect');
  sel.innerHTML = '';
  SUBTASKS.forEach((s, i) => {
    const opt = document.createElement('option');
    opt.value = i;
    opt.textContent = s.label + (s.max > 0 ? ` [/${s.max}]` : ' [no pts]');
    sel.appendChild(opt);
  });
}

async function refreshStudents() {
  const data = await fetch('/api/students').then(r => r.json());
  studentsCache = data;
  renderStudentList(data);
}

function renderStudentList(students) {
  const list = document.getElementById('studentList');
  list.innerHTML = '';
  students.forEach(s => {
    const div = document.createElement('div');
    div.className = 'student-item' + (s.key === currentStudent ? ' active' : '');
    div.dataset.key = s.key;

    const nameSpan = document.createElement('span');
    nameSpan.textContent = s.name;
    nameSpan.style.overflow = 'hidden';
    nameSpan.style.textOverflow = 'ellipsis';
    nameSpan.style.whiteSpace = 'nowrap';

    const badge = document.createElement('span');
    badge.className = 'badge';
    if (s.total === null || s.total === undefined) {
      badge.className += ' badge-grey';
      badge.textContent = s.graded + '/' + s.of;
    } else {
      badge.textContent = s.total;
      if (s.total >= 80)      badge.className += ' badge-green';
      else if (s.total >= 60) badge.className += ' badge-yellow';
      else                    badge.className += ' badge-red';
    }

    const barWrap = document.createElement('div');
    barWrap.className = 'progress-bar';
    const barFill = document.createElement('div');
    barFill.className = 'progress-fill';
    barFill.style.width = (s.of > 0 ? Math.round(s.graded / s.of * 100) : 0) + '%';
    barWrap.appendChild(barFill);

    const inner = document.createElement('div');
    inner.style.flex = '1';
    inner.style.minWidth = '0';
    inner.appendChild(nameSpan);
    inner.appendChild(barWrap);

    div.appendChild(inner);
    div.appendChild(badge);
    div.addEventListener('click', () => selectStudent(s.key, s.name));
    list.appendChild(div);
  });
}

// ── Student selection ──────────────────────────────────────────────────────────
function selectStudent(key, name) {
  currentStudent = key;
  document.getElementById('studentTitle').textContent = name;
  document.querySelectorAll('.student-item').forEach(el => {
    el.classList.toggle('active', el.dataset.key === key);
  });
  loadTask();
}

// ── Task loading ───────────────────────────────────────────────────────────────
function loadTask() {
  const sel = document.getElementById('taskSelect');
  currentTaskIdx = parseInt(sel.value, 10);
  const sub = SUBTASKS[currentTaskIdx];
  document.getElementById('maxPts').textContent = sub.max > 0 ? `Max: ${sub.max} pts` : 'No separate points';
  document.getElementById('scoreLabel').textContent = `Score (0–${sub.max})`;
  document.getElementById('scoreInput').max = sub.max;

  if (!currentStudent) return;
  setStatus('Loading…');

  fetch(`/api/cells?student=${encodeURIComponent(currentStudent)}&task=${encodeURIComponent(sub.id)}`)
    .then(r => r.json())
    .then(data => {
      renderCells('stuCells', data.student);
      renderCells('solCells', data.solution);
      // Restore saved grade
      const g = data.grade || {};
      document.getElementById('scoreInput').value   = g.score !== null && g.score !== undefined ? g.score : '';
      document.getElementById('commentInput').value = g.comment || '';
      // Rubric
      document.getElementById('rubricBody').textContent = data.rubric || '';
      setStatus('Ready');
    })
    .catch(() => setStatus('Error loading cells'));
}

function renderCells(containerId, cells) {
  const wrap = document.getElementById(containerId);
  if (!cells || cells.length === 0) {
    wrap.innerHTML = '<p class="empty-note">No matching cells found for this subtask.</p>';
    return;
  }
  wrap.innerHTML = '';
  const inner = document.createElement('div');
  inner.className = 'col-inner';
  cells.forEach(c => {
    const cell = document.createElement('div');
    cell.className = 'nb-cell';

    const head = document.createElement('div');
    head.className = 'cell-head ' + (c.type === 'markdown' ? 'md-head' : 'code-head');
    head.innerHTML = (c.type === 'markdown' ? '&#128221; Markdown' : '&#128187; Code')
                   + `<span>#${c.index}</span>`;

    const body = document.createElement('div');
    body.className = 'cell-body' + (c.type === 'code' ? ' code' : '');
    body.textContent = c.source;

    cell.appendChild(head);
    cell.appendChild(body);
    inner.appendChild(cell);
  });
  wrap.appendChild(inner);
}

// ── Grading ────────────────────────────────────────────────────────────────────
async function saveGrade() {
  if (!currentStudent) { setStatus('No student selected'); return; }
  const sub     = SUBTASKS[currentTaskIdx];
  const scoreRaw = document.getElementById('scoreInput').value;
  const score    = scoreRaw === '' ? null : parseInt(scoreRaw, 10);
  const comment  = document.getElementById('commentInput').value;

  setStatus('Saving…');
  const res = await fetch('/api/grade', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({student: currentStudent, task: sub.id, score, comment}),
  }).then(r => r.json());

  const total = res.total !== null ? res.total : '?';
  setStatus(`Saved ✓  (Total so far: ${total})`);
  await refreshStudents();
}

// ── Navigation ─────────────────────────────────────────────────────────────────
function prevTask() {
  const sel = document.getElementById('taskSelect');
  if (currentTaskIdx > 0) {
    sel.value = currentTaskIdx - 1;
    loadTask();
  }
}
function nextTask() {
  const sel = document.getElementById('taskSelect');
  if (currentTaskIdx < SUBTASKS.length - 1) {
    sel.value = currentTaskIdx + 1;
    loadTask();
  }
}

// ── Rubric toggle ──────────────────────────────────────────────────────────────
let rubricOpen = false;
function toggleRubric() {
  rubricOpen = !rubricOpen;
  document.getElementById('rubricBody').style.display = rubricOpen ? 'block' : 'none';
  document.getElementById('rubricToggle').textContent = (rubricOpen ? '▲ Hide' : '▼ Show') + ' Rubric';
}

// ── Export ─────────────────────────────────────────────────────────────────────
function exportXlsx() {
  setStatus('Generating XLSX…');
  window.location.href = '/api/export';
  setTimeout(() => setStatus('Ready'), 2000);
}

// ── Helpers ────────────────────────────────────────────────────────────────────
function setStatus(msg) { document.getElementById('status').textContent = msg; }

init();
</script>
</body>
</html>"""


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Validate paths
    if not STUDENTS_DIR.exists():
        print(f"WARNING: --students path does not exist: {STUDENTS_DIR}")
        print("  The directory will be watched but no students will be listed until files are added.")
    if not SOLUTIONS_DIR.exists():
        print(f"WARNING: --solutions path does not exist: {SOLUTIONS_DIR}")

    # Load saved draft
    grades.update(_load_draft())
    if grades:
        print(f"Loaded draft grades for {len(grades)} student(s) from {DRAFT_JSON}")

    print(f"Exam Grader  →  http://localhost:{PORT}")
    print(f"Students dir:   {STUDENTS_DIR}")
    print(f"Solutions dir:  {SOLUTIONS_DIR}")
    print(f"Output xlsx:    {OUT_XLSX}")
    app.run(debug=False, port=PORT)
