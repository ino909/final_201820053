import ast
import re
import sys
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
PLACEHOLDER_PATTERNS = [
    r"\bTODO\b",
    r"\bTBD\b",
    r"___+",
    r"\[입력\]",
    r"\[출력\]",
    r"작성\s*예정",
]
SECRET_PATTERN = re.compile(
    r"(?:api[_-]?key|secret[_-]?key|access[_-]?token)\s*=\s*['\"][^'\"]+['\"]",
    re.IGNORECASE,
)
PHONE_PATTERN = re.compile(r"01[016789]-\d{3,4}-\d{4}")
EMAIL_PATTERN = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PII_COL_KEYWORDS = ["이름", "학번", "연락처", "주소"]


def has_placeholder(text: str) -> bool:
    return any(re.search(pat, text) for pat in PLACEHOLDER_PATTERNS)


def run_checks() -> list[tuple[int, str, bool, str]]:
    results = []

    # 1. README 검사
    readme_path = BASE_DIR / "README.md"
    if not readme_path.exists():
        results.append((1, "README", False, "README.md 파일 없음"))
    else:
        txt = readme_path.read_text(encoding="utf-8")
        ok = ("넣으면" in txt) and (not has_placeholder(txt))
        detail = "문제 문장('넣으면') 포함 및 빈칸 없음" if ok else "'넣으면' 누락 또는 빈칸 표시 잔존"
        results.append((1, "README", ok, detail))

    # 2. 데이터 검사
    clean_path = BASE_DIR / "data" / "clean.csv"
    if not clean_path.exists():
        results.append((2, "데이터", False, "data/clean.csv 파일 없음"))
    else:
        line_count = len(clean_path.read_text(encoding="utf-8-sig").splitlines())
        ok = line_count >= 100
        results.append((2, "데이터", ok, f"data/clean.csv 총 {line_count}줄"))

    # 3. 코드 문법 검사 (ast.parse)
    py_files = sorted(BASE_DIR.glob("*.py"))
    syntax_errors = []
    for pf in py_files:
        try:
            ast.parse(pf.read_text(encoding="utf-8"), filename=str(pf.name))
        except SyntaxError as exc:
            syntax_errors.append(f"{pf.name}: {exc.msg}")
    ok = len(py_files) > 0 and len(syntax_errors) == 0
    detail = f".py {len(py_files)}개 문법 오류 없음" if ok else "; ".join(syntax_errors)
    results.append((3, "코드 문법", ok, detail))

    # 4. 실행 증거 검사
    log_path = BASE_DIR / "results" / "train_log.txt"
    deps = [BASE_DIR / "train.py", BASE_DIR / "clean.py", clean_path]
    if not log_path.exists() or any(not p.exists() for p in deps):
        results.append((4, "실행 증거", False, "train_log.txt 또는 의존 파일 누락"))
    else:
        log_mtime = log_path.stat().st_mtime
        ok = all(log_mtime >= p.stat().st_mtime for p in deps)
        detail = "train_log.txt가 clean.py·train.py·clean.csv 이후 생성됨" if ok else "train_log.txt가 의존 파일보다 오래됨"
        results.append((4, "실행 증거", ok, detail))

    # 5. 틀린 사례 검사
    wrong_path = BASE_DIR / "results" / "wrong_examples.csv"
    ok = wrong_path.exists() and wrong_path.stat().st_size > 0
    results.append((5, "틀린 사례", ok, "results/wrong_examples.csv 존재" if ok else "results/wrong_examples.csv 없음"))

    # 6. 비밀키 검사
    secret_hits = []
    for ext in ("*.py", "*.md", "*.txt"):
        for fp in BASE_DIR.glob(ext):
            if fp.name == "check.py":
                continue
            content = fp.read_text(encoding="utf-8", errors="ignore")
            if SECRET_PATTERN.search(content):
                secret_hits.append(fp.name)
    ok = len(secret_hits) == 0
    results.append((6, "비밀키", ok, "비밀키 할당 구문 없음" if ok else f"발견: {', '.join(secret_hits)}"))

    # 7. 개인정보 검사
    if not clean_path.exists():
        results.append((7, "개인정보", False, "data/clean.csv 없음"))
    else:
        df = pd.read_csv(clean_path)
        bad_cols = [c for c in df.columns if any(k in str(c) for k in PII_COL_KEYWORDS)]
        pii_val_found = False
        for col in df.columns:
            series = df[col].astype(str)
            if series.str.contains(PHONE_PATTERN).any() or series.str.contains(EMAIL_PATTERN).any():
                pii_val_found = True
                break
        ok = (len(bad_cols) == 0) and (not pii_val_found)
        detail = "개인정보 열·값 없음" if ok else f"문제 발견(열={bad_cols}, 값={pii_val_found})"
        results.append((7, "개인정보", ok, detail))

    # 8. AI 기록 검사
    ai_log_path = BASE_DIR / "AI_LOG.md"
    if not ai_log_path.exists():
        results.append((8, "AI 기록", False, "AI_LOG.md 파일 없음"))
    else:
        txt = ai_log_path.read_text(encoding="utf-8")
        ok = len(txt.strip()) > 0 and (not has_placeholder(txt))
        detail = "AI_LOG.md 작성 완료 및 빈칸 없음" if ok else "AI_LOG.md가 비었거나 빈칸 표시 잔존"
        results.append((8, "AI 기록", ok, detail))

    return results


def main() -> None:
    checks = run_checks()
    lines = []
    fail_count = 0
    for idx, name, ok, detail in checks:
        status = "PASS" if ok else "FAIL"
        if not ok:
            fail_count += 1
        lines.append(f"[{status}] {idx}. {name} - {detail}")
    lines.append(f"FAIL {fail_count}개")

    output = "\n".join(lines) + "\n"
    print(output, end="")

    if len(sys.argv) >= 2:
        out_file = Path(sys.argv[1])
        if not out_file.is_absolute():
            out_file = BASE_DIR / out_file
        out_file.write_text(output, encoding="utf-8")


if __name__ == "__main__":
    main()
