from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
PLACEHOLDER = re.compile(r"\[(?:입력|출력|학번|작성|기입)[^\]]*\]|\b(?:TODO|TBD|FIXME)\b", re.I)
SECRET_ASSIGNMENT = re.compile(
    r"\b(?:api[_-]?key|secret[_-]?key|access[_-]?token)\s*=\s*['\"][^'\"]{8,}['\"]",
    re.I,
)
EMAIL = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)
PHONE = re.compile(r"(?<!\d)01[016789]-?\d{3,4}-?\d{4}(?!\d)")
SENSITIVE_COLUMN = re.compile(r"이름|학번|연락처|주소")


def check_readme() -> tuple[bool, str]:
    path = ROOT / "README.md"
    if not path.is_file():
        return False, "README.md가 없습니다"
    text = path.read_text(encoding="utf-8")
    has_problem = "넣으면" in text and "분류" in text
    has_placeholder = PLACEHOLDER.search(text) is not None
    return has_problem and not has_placeholder, "문제 문장 및 빈칸 표시"


def check_data() -> tuple[bool, str]:
    path = ROOT / "data" / "clean.csv"
    if not path.is_file():
        return False, "data/clean.csv가 없습니다"
    frame = pd.read_csv(path)
    return len(frame) >= 100, f"정제 데이터 {len(frame)}행"


def check_syntax() -> tuple[bool, str]:
    files = sorted(ROOT.rglob("*.py"))
    files = [path for path in files if ".venv" not in path.parts and "__pycache__" not in path.parts]
    errors = []
    for path in files:
        try:
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except (SyntaxError, UnicodeDecodeError) as exc:
            errors.append(f"{path.relative_to(ROOT)}: {exc}")
    return not errors, f"파이썬 파일 {len(files)}개 문법 검사" if not errors else "; ".join(errors)


def check_execution_log() -> tuple[bool, str]:
    log = ROOT / "results" / "train_log.txt"
    sources = (ROOT / "train.py", ROOT / "clean.py", ROOT / "data" / "clean.csv")
    if not log.is_file():
        return False, "results/train_log.txt가 없습니다"
    missing = [path.name for path in sources if not path.is_file()]
    if missing:
        return False, f"필수 파일 없음: {', '.join(missing)}"
    log_time = log.stat().st_mtime_ns
    stale = [path.name for path in sources if log_time <= path.stat().st_mtime_ns]
    return not stale, "로그가 소스보다 최신" if not stale else f"로그보다 최신인 파일: {', '.join(stale)}"


def check_wrong_examples() -> tuple[bool, str]:
    path = ROOT / "results" / "wrong_examples.csv"
    return path.is_file(), "results/wrong_examples.csv 존재"


def check_secrets() -> tuple[bool, str]:
    files = list(ROOT.glob("*.py")) + list(ROOT.glob("*.md"))
    matches = [
        path.name
        for path in files
        if SECRET_ASSIGNMENT.search(path.read_text(encoding="utf-8")) is not None
    ]
    return not matches, "코드·문서의 비밀키 패턴" if not matches else f"의심 파일: {', '.join(matches)}"


def check_privacy() -> tuple[bool, str]:
    path = ROOT / "data" / "clean.csv"
    if not path.is_file():
        return False, "data/clean.csv가 없습니다"
    frame = pd.read_csv(path, dtype="string")
    sensitive_columns = [str(column) for column in frame.columns if SENSITIVE_COLUMN.search(str(column))]
    text_values = frame.fillna("").astype(str).to_numpy().ravel().tolist()
    has_contact = any(PHONE.search(value) or EMAIL.search(value) for value in text_values)
    return not sensitive_columns and not has_contact, "정제 데이터 열 이름·연락처 형태 검사"


def check_ai_log() -> tuple[bool, str]:
    path = ROOT / "AI_LOG.md"
    if not path.is_file():
        return False, "AI_LOG.md가 없습니다"
    text = path.read_text(encoding="utf-8")
    return bool(text.strip()) and PLACEHOLDER.search(text) is None, "AI_LOG.md 빈칸 표시"


def main() -> int:
    checks = [
        ("README", check_readme),
        ("데이터", check_data),
        ("코드 문법", check_syntax),
        ("실행 증거", check_execution_log),
        ("틀린 사례", check_wrong_examples),
        ("비밀키", check_secrets),
        ("개인정보", check_privacy),
        ("AI 기록", check_ai_log),
    ]
    report = []
    for name, check in checks:
        passed, detail = check()
        report.append(f"{'PASS' if passed else 'FAIL'} {name}: {detail}")
    failures = sum(line.startswith("FAIL ") for line in report)
    report.append(f"FAIL {failures}개")
    print("\n".join(report))

    if len(sys.argv) > 1:
        output = Path(sys.argv[1])
        output.write_text("\n".join(report) + "\n", encoding="utf-8")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
