# app/services/ai_model.py
import json
from collections import defaultdict
import os
import re
import torch
import torch.nn.functional as F
import numpy as np
from transformers import AutoTokenizer, AutoModelForTokenClassification
from peft import PeftModel

def extract_text_pypdf(path: str) -> str:
    from pypdf import PdfReader
    reader = PdfReader(path)
    pages = []
    for page_num, page in enumerate(reader.pages):
        text = page.extract_text()
        if text:
            pages.append(f"\n--- PAGE {page_num + 1} ---\n")
            pages.append(text)
    return "\n".join(pages)

def extract_text_pdfplumber(path: str) -> str:
    import pdfplumber
    parts = []
    with pdfplumber.open(path) as pdf:
        for page_num, page in enumerate(pdf.pages):
            parts.append(f"\n--- PAGE {page_num + 1} ---\n")
            text = page.extract_text(x_tolerance=2, y_tolerance=2, keep_blank_chars=False, use_text_flow=True)
            if text:
                parts.append(text)
            for table in page.extract_tables():
                for row in table:
                    row_text = " | ".join(str(cell) for cell in row if cell)
                    if row_text.strip():
                        parts.append(row_text)
    return "\n".join(parts)

def extract_text_from_docx(path: str) -> str:
    from docx import Document
    doc = Document(path)
    parts = []
    for para in doc.paragraphs:
        if para.text.strip():
            parts.append(para.text)
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                if cell.text.strip():
                    parts.append(cell.text)
    return "\n".join(parts)

def load_resume(path: str, prefer_plumber: bool = True) -> str:
    """Load and extract text from resume file."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        if prefer_plumber:
            try:
                text = extract_text_pdfplumber(path)
            except Exception as e:
                print(f"   pdfplumber failed ({e}), falling back to pypdf")
                text = extract_text_pypdf(path)
        else:
            text = extract_text_pypdf(path)
    elif ext == ".docx":
        text = extract_text_from_docx(path)
    elif ext == ".txt":
        text = open(path, encoding="utf-8", errors="replace").read()
    else:
        raise ValueError(f"Unsupported format: {ext}  (supported: .pdf .docx .txt)")
    text = re.sub(r'\\\(', '(', text)
    text = re.sub(r'\\\)', ')', text)
    return text

def clean_text(text) -> str:
    """Light cleaning that PRESERVES character offsets."""
    if text is None:
        return ""
    if not isinstance(text, str):
        try:
            text = str(text)
        except Exception:
            return ""

    replacements = {
        "\u2018": "'", "\u2019": "'",
        "\u201c": '"', "\u201d": '"',
        "\u2013": "-", "\u2014": "-",
        "\u00a0": " ", "\u200b": " ",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)
    return text

def chunk_text(text: str, tokenizer, max_chunk_size: int = 400) -> list:
    """Split long text into overlapping chunks for the model."""
    words = text.split()
    chunks = []
    chunk_size = max_chunk_size
    overlap = 50
    for i in range(0, len(words), chunk_size - overlap):
        chunk = ' '.join(words[i:i + chunk_size])
        if len(chunk.strip()) > 50:
            chunks.append(chunk)
    return chunks

SECTION_PATTERNS = {
    "SKILLS": [
        r"^##\s*Skills\s*$",
        r"^##\s*Technical Skills\s*$",
        r"^\s*Skills\s*",
        r"^\s*TECHNICAL SKILLS\s*",
        r"^\s*Core Competencies\s*",
    ],
    "EXPERIENCE": [
        r"^##\s*Professional Experience\s*$",
        r"^\s*Experience\s*",
        r"^\s*WORK EXPERIENCE\s*",
        r"^\s*PROFESSIONAL EXPERIENCE\s*",
    ],
    "EDUCATION": [
        r"^##\s*Education\s*$",
        r"^\s*Education\s*",
        r"^\s*EDUCATION\s*",
    ],
    "PROJECTS": [
        r"^##\s*Projects\s*$",
        r"^\s*Projects\s*",
        r"^\s*PROJECTS\s*",
        r"^\s*Key Projects\s*",
    ],
    "INTERNSHIPS": [
        r"^##\s*Internships\s*$",
        r"^\s*Internships\s*",
        r"^\s*INTERNSHIPS\s*",
        r"^\s*Training\s*",
    ],
    "LANGUAGES": [
        r"^##\s*Languages\s*$",
        r"^\s*Languages\s*",
        r"^\s*LANGUAGES\s*",
    ],
    "CERTIFICATIONS": [
        r"^##\s*Certifications\s*$",
        r"^##\s*Certificates\s*$",
        r"^\s*Certifications\s*",
        r"^\s*Certificates\s*",
        r"^\s*CERTIFICATIONS\s*",
    ],
    "SUMMARY": [
        r"^##\s*Career objective\s*$",
        r"^##\s*Summary\s*$",
        r"^\s*Objective\s*",
        r"^\s*Profile\s*",
        r"^\s*About Me\s*",
    ],
    "HEADER": [
        r"^\s*HEADER\s*",
    ]
}

TECH_SKILLS = {
    'HTML', 'HTML5', 'CSS', 'CSS3', 'JavaScript', 'PHP', 'Java', 'Python',
    'C', 'C++', 'C#', 'Ruby', 'Go', 'Swift', 'Kotlin', 'TypeScript', 'Dart',
    'Bootstrap', 'jQuery', 'React', 'React.js', 'Angular', 'Vue.js', 'Laravel',
    'Django', 'Flask', 'Spring', 'Express.js', 'Node.js', 'Ruby on Rails',
    'MySQL', 'PostgreSQL', 'MongoDB', 'SQL Server', 'Oracle', 'SQLite', 'Firebase',
    'Git', 'GitHub', 'GitLab', 'Docker', 'Kubernetes', 'Jenkins', 'AWS', 'Azure',
    'GCP', 'Linux', 'Unix', 'XAMPP', 'WAMP', 'MAMP', 'VSCode', 'Postman',
    'RESTful APIs', 'API', 'GraphQL', 'OOP', 'MVC', 'SOLID Principles', 'Clean Code',
    'Design Patterns', 'Agile', 'Scrum', 'Kanban', 'DevOps', 'CI/CD',
    'Responsive Design', 'Web Design', 'Front End', 'Back End', 'Full Stack',
    'Progressive Web Apps', 'SPA', 'SEO', 'Web Performance',
    'Machine Learning', 'Artificial Intelligence', 'Data Science', 'Data Structures',
    'Algorithms', 'Deep Learning', 'NLP', 'Computer Vision',
    'MyFatoorah', 'Gemini API', 'YouTube Data API', 'Laravel Localization',
    'Blade', 'TensorFlow', 'Keras', 'Scikit-learn', 'SVD', 'Windows Forms',
    'SQLite', 'F#', 'Minimax', 'Tkinter', 'TypeScript', 'Microsoft SQL Server',
    'Oracle Server', 'PHP 8.2', 'Laravel 11', 'Bootstrap 5', 'GitHub Pages',
    'Flexbox', 'CSS Grid', 'REST APIs', 'Vue.js', 'jQuery', 'AJAX', 'Pagination',
    'Queue Jobs', 'Real-time Tracking', 'Background Jobs', 'Localization'
}

def detect_sections(text: str) -> dict:
    lines = text.split('\n')
    sections = {}
    current_section = "HEADER"
    current_content = []
    for line in lines:
        line_stripped = line.strip()
        if not line_stripped:
            continue
        found_section = None
        for section, patterns in SECTION_PATTERNS.items():
            for pattern in patterns:
                if re.match(pattern, line_stripped, re.IGNORECASE):
                    found_section = section
                    break
            if found_section:
                break
        if found_section:
            if current_content:
                sections[current_section] = "\n".join(current_content).strip()
            current_section = found_section
            current_content = []
        else:
            current_content.append(line)
    if current_content:
        sections[current_section] = "\n".join(current_content).strip()
    sections = {k: v for k, v in sections.items() if v and len(v) > 10}
    return sections

def extract_skills_from_text(text: str) -> list:
    skills = set()
    for skill in TECH_SKILLS:
        pattern = r'\b' + re.escape(skill) + r'\b'
        if re.search(pattern, text, re.IGNORECASE):
            skills.add(skill)
    lines = text.split('\n')
    for line in lines:
        line = line.strip()
        if not line:
            continue
        line = re.sub(r'^[•·▪▸\-–*✓✅]\s*', '', line)
        line = re.sub(r'^\d+[\.\)]\s*', '', line)
        lang_pattern = r'\b(?:HTML5?|CSS3?|JavaScript|PHP|Java|Python|C\+\+|C#|Ruby|Go|Swift|Kotlin|TypeScript)\b'
        found_langs = re.findall(lang_pattern, line, re.IGNORECASE)
        for lang in found_langs:
            if len(lang) > 1:
                skills.add(lang)
        framework_pattern = r'\b(?:React|Vue|Angular|Laravel|Django|Flask|Spring|Bootstrap|jQuery|Node\.?js|Express|Ruby on Rails)\b'
        found_frameworks = re.findall(framework_pattern, line, re.IGNORECASE)
        for framework in found_frameworks:
            if len(framework) > 1:
                skills.add(framework)
        db_pattern = r'\b(?:MySQL|PostgreSQL|MongoDB|SQL Server|Oracle|SQLite|Firebase|Redis)\b'
        found_dbs = re.findall(db_pattern, line, re.IGNORECASE)
        for db in found_dbs:
            if len(db) > 1:
                skills.add(db)
        tool_pattern = r'\b(?:Git|Docker|Kubernetes|AWS|Azure|Jenkins|Linux|Unix|VSCode|Postman|XAMPP|WAMP)\b'
        found_tools = re.findall(tool_pattern, line, re.IGNORECASE)
        for tool in found_tools:
            if len(tool) > 1:
                skills.add(tool)
    return sorted(list(skills))

def extract_skills_from_section(skills_text: str) -> list:
    if not skills_text:
        return []
    skills = set()
    delimiters = r'[,|;\n\\|\\t]'
    parts = re.split(delimiters, skills_text)
    for part in parts:
        part = part.strip()
        part = re.sub(r'^[•·▪▸\-–*✓✅]\s*', '', part)
        part = re.sub(r'^\d+[\.\)]\s*', '', part)
        if len(part) < 2 or len(part) > 50:
            continue
        if part in TECH_SKILLS:
            skills.add(part)
        else:
            for tech in TECH_SKILLS:
                if tech.lower() in part.lower() and len(tech) > 2:
                    skills.add(tech)
                    break
    return sorted(list(skills))

def extract_projects(sections: dict) -> list:
    """
    Extract projects from the PROJECTS section.

    CV format expected (Nancy-style):
        ProjectName – Subtitle         <date>          ← title line (has year OR next line is tech)
        Tech1 | Tech2 | Tech3 | …      ← tech-stack line (pipe-separated, NO leading bullet)
        • Bullet description …
        • Bullet description …

    A title line is identified by TWO strict criteria (both must hold):
      1. The line does NOT start with a bullet/dash/digit-dot.
      2. The NEXT non-empty line is a pipe-separated tech-stack line
         OR the current line itself ends with a 4-digit year (e.g. "March 2026").

    This prevents bullet-point description lines from ever being mistaken for titles.
    """
    projects_section = sections.get("PROJECTS", "")
    if not projects_section:
        for key in sections:
            if 'project' in key.lower():
                projects_section = sections[key]
                break
    if not projects_section:
        return []

    TECH_PAT = re.compile(
        r'\b(?:Laravel|PHP 8\.2|PHP|MySQL|JavaScript|React\.js|React|Vue\.js|Vue|Bootstrap 5|Bootstrap|'
        r'HTML5|HTML|CSS3|CSS|Python|Java|Git|Docker|API|Gemini API|Gemini|YouTube Data API v3|YouTube|'
        r'AWS|Node\.js|Express|MongoDB|PostgreSQL|SQL Server|jQuery|AJAX|REST APIs|REST|TensorFlow|Keras|'
        r'NLP|Scikit-learn|SVD|Windows Forms|SQLite|F#|Minimax|Tkinter|TypeScript|Spring|Django|Flask|'
        r'Angular|Blade|GitHub Pages|Flexbox|CSS Grid|Pagination|Queue Jobs|Localization|Custom CSS|'
        r'Responsive Web Design|Laravel 11|Laravel Localization|Bootstrap|JavaScript)\b',
        re.IGNORECASE,
    )

    # Bullet prefixes that immediately disqualify a line from being a title
    BULLET_RE = re.compile(r'^[•·▪▸\-–*✓→◦●◆■▲▼▶◀\d]+[\.\):]?\s')

    def is_tech_line(line: str) -> bool:
        """True if line looks like 'Tech1 | Tech2 | Tech3' (pipe-separated, no bullet)."""
        return bool(re.match(r'^[A-Za-z0-9 .,\+#\.]+(?:\s*\|\s*[A-Za-z0-9 .,\+#\.]+){2,}\s*$', line))

    def flush_project(name, tech, desc, date, out):
        clean_desc = [d for d in desc if len(d) > 15]
        if name and (clean_desc or tech):
            out.append({
                "name": name,
                "description": ' '.join(clean_desc)[:800],
                "technologies": sorted(tech)[:25],
                "date": date,
            })

    # Pre-process: strip empty lines, separators, ## markers
    raw_lines = []
    for ln in projects_section.split('\n'):
        s = ln.strip()
        if not s:
            continue
        if re.match(r'^[=_\-]{10,}$', s):
            continue
        if s.startswith('#'):
            s = s.lstrip('#').strip()
        if s:
            raw_lines.append(s)

    projects = []
    cur_name = None
    cur_tech: set = set()
    cur_desc: list = []
    cur_date = ""

    i = 0
    while i < len(raw_lines):
        line = raw_lines[i]

        # ── Determine whether this line is a project TITLE ──────────────────
        # Rule: NOT a bullet AND (next line is tech-stack OR line ends with year)
        next_line = raw_lines[i + 1] if i + 1 < len(raw_lines) else ""
        has_trailing_year = bool(re.search(r'\b(20\d{2})\s*$', line))
        next_is_tech = is_tech_line(next_line)
        is_bullet = bool(BULLET_RE.match(line))

        is_title = (not is_bullet) and (has_trailing_year or next_is_tech)

        if is_title:
            # Save whatever we were collecting
            flush_project(cur_name, cur_tech, cur_desc, cur_date, projects)
            # Strip trailing year/date from title to get clean project name
            cur_name = re.sub(
                r'\s*[-–]?\s*(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|'
                r'Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)'
                r'[\w]*\.?\s+\d{4}(?:\s*[-–]\s*(?:\w+\s+)?\d{4})?$',
                '', line, flags=re.IGNORECASE,
            ).strip()
            # Also try "Month Year – Month Year" pattern already stripped; fall back to just removing trailing year
            if cur_name == line:  # nothing stripped yet
                cur_name = re.sub(r'\s+20\d{2}(?:\s*[-–]\s*20\d{2})?$', '', line).strip()
            # Extract date from original line
            date_m = re.search(
                r'(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|'
                r'Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)'
                r'[\w]*\.?\s+\d{4}(?:\s*[-–]\s*(?:(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|'
                r'May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|'
                r'Dec(?:ember)?)[\w]*\.?\s+)?\d{4})?',
                line, re.IGNORECASE,
            )
            if not date_m:
                date_m = re.search(r'20\d{2}(?:\s*[-–]\s*20\d{2})?', line)
            cur_date = date_m.group().strip() if date_m else ""
            cur_tech = set()
            cur_desc = []
            i += 1
            continue

        # ── Tech-stack line ──────────────────────────────────────────────────
        if is_tech_line(line) and cur_name:
            for t in TECH_PAT.findall(line):
                if len(t) > 1:
                    cur_tech.add(t)
            i += 1
            continue

        # ── Description / bullet line ────────────────────────────────────────
        if cur_name:
            clean = re.sub(r'^[•·▪▸\-–*✓→◦●◆■▲▼▶◀]+\s*', '', line)
            clean = re.sub(r'\\\((\d+)%\\\)', r'\1%', clean).strip()
            if clean and len(clean) > 15:
                for t in TECH_PAT.findall(clean):
                    if len(t) > 1:
                        cur_tech.add(t)
                cur_desc.append(clean[:400])

        i += 1

    # Flush the last project
    flush_project(cur_name, cur_tech, cur_desc, cur_date, projects)

    # Deduplicate by name
    seen: set = set()
    unique = []
    for p in projects:
        if p['name'] not in seen:
            seen.add(p['name'])
            unique.append(p)
    return unique


def extract_work_experience(sections: dict) -> list:
    experiences = []
    exp_section = sections.get("EXPERIENCE", "")
    if not exp_section:
        exp_section = sections.get("WORK EXPERIENCE", "")
    if not exp_section:
        return experiences
    
    lines = exp_section.split('\n')
    current_exp = None
    current_details = []
    
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        
        if not line:
            if current_exp and current_details:
                current_exp["details"] = current_details[:8]
            if current_exp:
                experiences.append(current_exp)
                current_exp = None
                current_details = []
            i += 1
            continue
        
        if re.match(r'^[=_\-]{10,}$', line):
            i += 1
            continue
        
        if line.startswith('#'):
            line = line.lstrip('#').strip()
        
        if not current_exp and line:
            at_match = re.search(r'^(.+?)\s+[Aa]t\s+(.+?)$', line)
            if at_match:
                role = at_match.group(1).strip()
                company = at_match.group(2).strip()
                current_exp = {
                    "role": role,
                    "company": company,
                    "date": "",
                    "details": []
                }
                current_details = []
                i += 1
                continue
            
            if len(line) < 60 and not line.startswith(('•', '-', '*', '·')):
                if i + 1 < len(lines):
                    next_line = lines[i + 1].strip()
                    if next_line and len(next_line) < 50 and not next_line.startswith(('•', '-', '*', '·')):
                        current_exp = {
                            "role": line,
                            "company": next_line,
                            "date": "",
                            "details": []
                        }
                        current_details = []
                        i += 2
                        continue
        
        if current_exp and not current_exp["date"]:
            date_patterns = [
                r'(?:December|January|February|March|April|May|June|July|August|September|October|November|Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{4}\s*[–-]\s*(?:(?:December|January|February|March|April|May|June|July|August|September|October|November|Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{4}|Present|Current)',
                r'(\d{4})\s*[–-]\s*(\d{4}|Present|Current)'
            ]
            date_match = None
            for pattern in date_patterns:
                date_match = re.search(pattern, line, re.I)
                if date_match:
                    current_exp["date"] = date_match.group()
                    break
        
        if current_exp and line:
            clean_line = re.sub(r'^[•·▪▸\-–*✓→◦●◆■▲▼▶◀]+\s*', '', line)
            clean_line = re.sub(r'\\\((\d+)%\\\)', r'\1%', clean_line)
            clean_line = clean_line.strip()
            
            if clean_line and len(clean_line) > 5 and not clean_line == current_exp["company"]:
                current_details.append(clean_line[:400])
        
        i += 1
    
    if current_exp:
        if current_details:
            current_exp["details"] = current_details[:8]
        experiences.append(current_exp)
    
    unique_experiences = []
    seen_keys = set()
    for exp in experiences:
        key = f"{exp.get('role', '')}_{exp.get('company', '')}"
        if key not in seen_keys:
            seen_keys.add(key)
            unique_experiences.append(exp)
    
    return unique_experiences


def extract_internships(sections: dict) -> list:
    """
    Extract internships from the INTERNSHIPS section.

    Handles the CV's main format:
        Role At Company Name  Month YYYY – Month YYYY
        • bullet …
        • bullet …

    The tricky part: the date range sits on the SAME line as the role/company,
    separated by whitespace.  We must strip the date from the company string.
    """
    intern_section = sections.get("INTERNSHIPS", "")
    if not intern_section:
        return []

    # Full month-range pattern (re-used below)
    DATE_PAT = re.compile(
        r'(?:\d{1,2}\s+)?'          # optional leading day number
        r'(?:January|February|March|April|May|June|July|August|September|October|November|December|'
        r'Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{4}'
        r'\s*[–\-]\s*'
        r'(?:(?:\d{1,2}\s+)?(?:January|February|March|April|May|June|July|August|September|October|November|December|'
        r'Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{4}|Present|Current)',
        re.IGNORECASE,
    )
    YEAR_RANGE_PAT = re.compile(r'\d{4}\s*[–\-]\s*(?:\d{4}|Present|Current)', re.IGNORECASE)

    BULLET_RE = re.compile(r'^[•·▪▸\-–*✓→◦●◆■▲▼▶◀]+\s*')
    SKIP_STARTS = re.compile(
        r'^(Built|Developed|Delivered|Implemented|Strengthened|Gained|Successfully|'
        r'Participated|Earned|Completed|Designed|Integrated|Selected|Certificate)', re.IGNORECASE
    )

    def extract_date(text: str):
        m = DATE_PAT.search(text)
        if not m:
            m = YEAR_RANGE_PAT.search(text)
        return m.group().strip() if m else ""

    def is_header_line(line: str) -> bool:
        """True if this line looks like an internship header."""
        if BULLET_RE.match(line):
            return False
        if SKIP_STARTS.match(line):
            return False
        # Case 1: contains " at " / " At " surrounded by non-trivial text
        if re.search(r'\S+\s+[Aa]t\s+\S+', line):
            return True
        # Case 2: short role-like line that ends with a date range (no "at" required)
        # e.g. "CIB Bank Internship Trainee  5 August 2024 – 22 August 2024"
        if DATE_PAT.search(line) or YEAR_RANGE_PAT.search(line):
            if re.match(r'^[A-Z][A-Za-z]', line):
                return True
        return False

    def parse_header(line: str):
        """Return (role, company, date) from a header line."""
        date = extract_date(line)
        line_no_date = DATE_PAT.sub('', line)
        line_no_date = YEAR_RANGE_PAT.sub('', line_no_date).strip().rstrip('–-').strip()
        # Also strip leading digits (e.g. "5 August …" leftover)
        line_no_date = re.sub(r'^\d+\s+', '', line_no_date).strip()

        at_match = re.search(r'^(.+?)\s+[Aa]t\s+(.+)$', line_no_date)
        if at_match:
            role = at_match.group(1).strip()
            company = at_match.group(2).strip().rstrip('–-').strip()
            return role, company, date
        # No "at" — treat the whole cleaned line as role, company unknown
        return line_no_date.strip() or None, None, date

    def flush(intern_obj, desc_lines, out):
        if intern_obj and intern_obj.get('role'):
            intern_obj['description'] = ' '.join(desc_lines)[:500]
            out.append(intern_obj)

    # Pre-process lines
    raw = []
    for ln in intern_section.split('\n'):
        s = ln.strip()
        if not s:
            raw.append('')          # preserve blank lines as separators
            continue
        if re.match(r'^[=_\-]{10,}$', s):
            continue
        if s.startswith('#'):
            s = s.lstrip('#').strip()
        if s:
            raw.append(s)

    internships = []
    cur = None
    cur_desc = []

    for line in raw:
        if not line:
            # blank line — flush only if no more content would come for cur
            # (we don't flush eagerly; a next header will flush)
            continue

        if is_header_line(line):
            flush(cur, cur_desc, internships)
            role, company, date = parse_header(line)
            cur = {"role": role, "company": company, "date": date, "description": ""}
            cur_desc = []
            continue

        if cur:
            clean = BULLET_RE.sub('', line).strip()
            clean = re.sub(r'\\\((\d+)%\\\)', r'\1%', clean)
            if clean and len(clean) > 10:
                # Don't add the company name again as description
                if clean.lower() != (cur.get('company') or '').lower():
                    cur_desc.append(clean[:300])

    flush(cur, cur_desc, internships)

    # Deduplicate
    seen = set()
    unique = []
    for intern in internships:
        key = f"{intern.get('role','')}_{intern.get('company','')}"
        if key not in seen and intern.get('role'):
            seen.add(key)
            unique.append(intern)
    return unique

def extract_education(sections: dict) -> list:
    education = []
    edu_section = sections.get("EDUCATION", "")
    if not edu_section:
        return education
    
    lines = edu_section.split('\n')
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        
        line = re.sub(r'^[•·▪▸\-–*]\s*', '', line)
        
        # Check if this line contains degree information
        if any(keyword in line for keyword in ['Bachelor', 'BSc', 'Master', 'PhD', 'Diploma', 'Degree']):
            edu = {
                "degree": line,
                "institution": "",
                "year": "",
                "grade": ""
            }
            
            # Look at the next line for institution (if it exists and doesn't start with grade/year)
            if i + 1 < len(lines):
                next_line = lines[i + 1].strip()
                next_line = re.sub(r'^[•·▪▸\-–*]\s*', '', next_line)
                
                # Check if next line looks like an institution (has University, College, Institute, etc.)
                if re.search(r'(University|College|Institute|School)', next_line, re.I):
                    edu["institution"] = next_line
                    i += 1  # Skip the next line since we consumed it
                else:
                    # Try to extract institution from current line if not found in next line
                    inst_match = re.search(r'(?:University|College|Institute|School)[^,\n]*', line, re.I)
                    if not inst_match:
                        inst_match = re.search(r'-\s*([^-\n]+(?:University|College|Institute|School)[^,\n]*)', line, re.I)
                    if inst_match:
                        edu["institution"] = inst_match.group().strip().strip('-').strip()
            else:
                # Try to extract institution from current line
                inst_match = re.search(r'(?:University|College|Institute|School)[^,\n]*', line, re.I)
                if not inst_match:
                    inst_match = re.search(r'-\s*([^-\n]+(?:University|College|Institute|School)[^,\n]*)', line, re.I)
                if inst_match:
                    edu["institution"] = inst_match.group().strip().strip('-').strip()
            
            # Look for year pattern (could be on same line or next lines)
            year_match = re.search(r'(20\d{2})\s*[–-]\s*(?:present|current|20\d{2})', line, re.I)
            if not year_match:
                year_match = re.search(r'(20\d{2})\s*[–-]', line, re.I)
            if year_match:
                edu["year"] = year_match.group()
            else:
                # Check next few lines for year
                for j in range(i + 1, min(i + 3, len(lines))):
                    next_line = lines[j].strip()
                    year_match = re.search(r'(20\d{2})\s*[–-]\s*(?:present|current|20\d{2})', next_line, re.I)
                    if not year_match:
                        year_match = re.search(r'(20\d{2})\s*[–-]', next_line, re.I)
                    if year_match:
                        edu["year"] = year_match.group()
                        break
            
            # Extract grade - could be on same line or next lines
            grade_match = re.search(r'Grade:\s*([^,\n]+)', line, re.I)
            if grade_match:
                edu["grade"] = grade_match.group(1).strip()
            else:
                # Check next line for grade
                if i + 1 < len(lines):
                    next_line = lines[i + 1].strip()
                    grade_match = re.search(r'Grade:\s*([^,\n]+)', next_line, re.I)
                    if grade_match:
                        edu["grade"] = grade_match.group(1).strip()
                        if edu["institution"] == next_line:  # If we already used next line as institution
                            edu["grade"] = grade_match.group(1).strip()
                        elif edu["institution"]:  # Institution already found, grade is separate
                            edu["grade"] = grade_match.group(1).strip()
                            i += 1  # Skip this line if it's only grade
                    else:
                        # Check for patterns like "Grade: Excellent" without the colon
                        grade_match = re.search(r'Grade\s+([^,\n]+)', next_line, re.I)
                        if grade_match:
                            edu["grade"] = grade_match.group(1).strip()
                            i += 1
            
            education.append(edu)
            i += 1
        else:
            i += 1
    
    return education
def extract_person_name(text: str) -> str:
    lines = text.split('\n')[:15]
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if re.search(r'@|\.com|github|linkedin|phone|email|http', line, re.I):
            continue
        name_match = re.match(r'^([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,3})', line)
        if name_match:
            name = name_match.group(1).strip()
            if len(name.split()) >= 2 and len(name) > 8:
                return name
    return None

def extract_main_role(text: str, sections: dict = None) -> dict:
    result = {
        "person_name": extract_person_name(text),
        "current_role": "Software Engineer",
        "current_company": None,
        "years_experience": None,
        "email": None,
        "phone": None,
        "location": None,
        "linkedin": None,
        "github": None,
    }
    email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
    emails = re.findall(email_pattern, text)
    if emails:
        result["email"] = emails[0]
    phone_pattern = r'(?:\+20|0)?1[0-9]{9}\b'
    phones = re.findall(phone_pattern, text)
    if phones:
        result["phone"] = phones[0]
    linkedin_pattern = r'(?:linkedin\.com/in/|linkedin\.com/pub/)[\w/-]+'
    linkedin_match = re.search(linkedin_pattern, text, re.I)
    if linkedin_match:
        result["linkedin"] = linkedin_match.group()
    github_pattern = r'(?:github\.com/)[\w-]+'
    github_match = re.search(github_pattern, text, re.I)
    if github_match:
        result["github"] = github_match.group()
    location_match = re.search(r'(?:Giza|Cairo|Alexandria|Egypt)', text, re.I)
    if location_match:
        result["location"] = location_match.group()
    if sections:
        exp_section = sections.get("EXPERIENCE", "")
        if exp_section:
            lines = exp_section.split('\n')
            for i, line in enumerate(lines):
                line = line.strip()
                if not line:
                    continue
                if line.startswith('##'):
                    line = line.lstrip('#').strip()
                clean_line = re.sub(r'^_{10,}$', '', line)
                clean_line = re.sub(r'^[_-]+$', '', clean_line)
                clean_line = clean_line.strip()
                if clean_line and len(clean_line) < 50 and not clean_line.startswith(('•', '-', '*', 'Developed', 'Implemented', 'Designed')):
                    if i + 1 < len(lines):
                        next_line = lines[i + 1].strip()
                        next_line = re.sub(r'^_{10,}$', '', next_line)
                        next_line = re.sub(r'^[_-]+$', '', next_line)
                        next_line = next_line.strip()
                        if next_line and len(next_line) < 60 and not next_line.startswith(('•', '-', '*', 'Developed')):
                            result["current_role"] = clean_line
                            result["current_company"] = next_line
                            break
    if not result["current_role"]:
        header_text = text[:500]
        role_match = re.search(r'(Full Stack|Software|Web)\s+(Developer|Engineer)', header_text, re.I)
        if role_match:
            result["current_role"] = f"{role_match.group(1)} {role_match.group(2)}".strip()
    years = re.findall(r'(\d{4})\s*[–-]\s*(?:present|current|\d{4})', text, re.I)
    if years:
        current_year = 2026
        earliest_year = min(int(y) for y in years if int(y) <= current_year)
        result["years_experience"] = current_year - earliest_year
    else:
        exp_match = re.search(r'over\s+(\d+)\s+years?\s+of\s+experience', text, re.I)
        if exp_match:
            result["years_experience"] = int(exp_match.group(1))
    return result

def extract_entities(resume_text: str, tok, mdl, lbl_cfg,
                     max_len: int = 512, stride: int = 128,
                     min_confidence: float = 0.3) -> dict:
    resume_text = clean_text(resume_text)
    local_id2lbl = {int(k): v for k, v in lbl_cfg["id2label"].items()}
    dev = next(mdl.parameters()).device
    chunks = chunk_text(resume_text, tok, max_chunk_size=400)
    entities = defaultdict(list)
    char_preds = {}
    char_confs = {}

    for chunk_idx, chunk in enumerate(chunks):
        encoding = tok(
            chunk,
            max_length=max_len - 2,
            truncation=True,
            return_offsets_mapping=True,
            padding=False,
        )
        input_ids = [tok.cls_token_id] + encoding["input_ids"] + [tok.sep_token_id]
        attn_mask = [1] * len(input_ids)
        pad_len = max_len - len(input_ids)
        if pad_len > 0:
            input_ids += [tok.pad_token_id] * pad_len
            attn_mask += [0] * pad_len
        offsets = [(0, 0)] + encoding["offset_mapping"] + [(0, 0)]
        if pad_len > 0:
            offsets += [(0, 0)] * pad_len
        batch = {
            "input_ids": torch.tensor([input_ids], dtype=torch.long).to(dev),
            "attention_mask": torch.tensor([attn_mask], dtype=torch.long).to(dev),
        }
        with torch.no_grad():
            outputs = mdl(**batch)
        probs = torch.softmax(outputs.logits[0].cpu(), dim=-1).numpy()
        preds = probs.argmax(axis=-1)
        for tok_i, (cs, ce) in enumerate(offsets):
            if cs == 0 and ce == 0:
                continue
            if cs >= len(chunk):
                continue
            lbl_str = local_id2lbl.get(int(preds[tok_i]), "O")
            conf = float(probs[tok_i].max())
            chunk_start_char = len(' '.join(chunks[:chunk_idx])) + (1 if chunk_idx > 0 else 0)
            global_cs = chunk_start_char + cs
            global_ce = chunk_start_char + ce
            for ci in range(global_cs, min(global_ce, len(resume_text))):
                if ci not in char_preds:
                    char_preds[ci] = lbl_str
                    char_confs[ci] = conf

    i, text_len = 0, len(resume_text)
    while i < text_len:
        lbl = char_preds.get(i, "O")
        if lbl.startswith("B-"):
            etype = lbl[2:]
            j = i + 1
            while j < text_len and char_preds.get(j, "O") == f"I-{etype}":
                j += 1
            span = resume_text[i:j].strip()
            if span and len(span) > 1:
                span_confs = [char_confs.get(ci, 0.0) for ci in range(i, j) if ci in char_confs]
                avg_conf = float(np.mean(span_confs)) if span_confs else 0.0
                if avg_conf >= min_confidence and len(span) < 100:
                    entities[etype].append((span, round(avg_conf, 4)))
            i = j
        else:
            i += 1

    for etype in entities:
        seen = set()
        unique = []
        for span, conf in entities[etype]:
            if span.lower() not in seen:
                unique.append((span, conf))
                seen.add(span.lower())
        entities[etype] = unique
    return dict(entities)

def run_full_pipeline(text: str, tok, mdl, lbl_cfg,
                      min_confidence: float = 0.3) -> dict:
    """Run the complete extraction pipeline on pre-extracted text."""
    sections = detect_sections(text)
    ner_entities = extract_entities(text, tok, mdl, lbl_cfg,
                                    min_confidence=min_confidence)
    person_info = extract_main_role(text, sections)
    projects = extract_projects(sections)
    work_experience = extract_work_experience(sections)
    internships = extract_internships(sections)
    education = extract_education(sections)
    
    all_skills = set()
    skills_section = sections.get("SKILLS", "")
    if skills_section:
        skills_from_section = extract_skills_from_section(skills_section)
        all_skills.update(skills_from_section)
    skills_from_text = extract_skills_from_text(text)
    all_skills.update(skills_from_text)
    extracted_skills = sorted(list(all_skills))
    
    structured = {
        "person_information": person_info,
        "sections_detected": list(sections.keys()),
        "structured_sections": {
            "education": education,
            "work_experience": work_experience,
            "internships": internships,
            "projects": projects
        },
        "entities": {
            etype: [
                {"value": span, "confidence": conf}
                for span, conf in sorted(spans, key=lambda x: -x[1])[:15]
            ]
            for etype, spans in sorted(ner_entities.items())
            if spans and etype != "SKILL"
        },
    }
    if extracted_skills:
        structured["entities"]["SKILL"] = [{"value": s, "confidence": 1.0} for s in extracted_skills[:50]]
    structured["summary"] = {
        "person_name": person_info.get("person_name", "Not found"),
        "current_role": person_info.get("current_role", "Not specified"),
        "current_company": person_info.get("current_company", "Not specified"),
        "years_experience": person_info.get("years_experience", "Unknown"),
        "top_skills": extracted_skills[:20] if extracted_skills else [],
        "email": person_info.get("email", "Not found"),
        "location": person_info.get("location", "Not specified"),
        "education": education[0].get("degree", "Not specified") if education else "Not specified",
        "projects_count": len(projects),
        "experience_count": len(work_experience),
        "internships_count": len(internships)
    }
    return structured, text, sections

def load_inference_model(model_path: str, base_model: str):
    """Load the trained model and tokenizer."""
    model_path = os.path.normpath(model_path)
    tok = AutoTokenizer.from_pretrained(model_path)
    with open(os.path.join(model_path, "label_config.json"), encoding="utf-8") as f:
        lbl_cfg = json.load(f)
    base = AutoModelForTokenClassification.from_pretrained(
        base_model,
        num_labels=lbl_cfg["num_labels"],
        id2label={int(k): v for k, v in lbl_cfg["id2label"].items()},
        label2id=lbl_cfg["label2id"],
        ignore_mismatched_sizes=True,
        low_cpu_mem_usage=True,
    )
    peft_mdl = PeftModel.from_pretrained(base, model_path)
    peft_mdl.eval()
    return tok, peft_mdl, lbl_cfg