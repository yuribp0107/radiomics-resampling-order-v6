#!/usr/bin/env python3
"""Automated QA Gate for the revised European Radiology Experimental (ERE) submission package."""
from __future__ import annotations

import pathlib
import re
import sys

DIR = pathlib.Path(__file__).resolve().parent
MS_PATH = DIR / "manuscript_h1_v60_ere_revised.md"
ESM_PATH = DIR / "esm_h1_v60_ere_revised.md"
GA_PNG = DIR / "graphical_abstract.png"
GA_PDF = DIR / "graphical_abstract.pdf"
GA_SCRIPT = DIR / "generate_graphical_abstract.py"
ASSETS_DIR = (DIR / "assets_final") if (DIR / "assets_final").is_dir() else (DIR.parent / "estudio" / "assets_final")


def count_words(text: str) -> int:
    return len(text.split())


def check_markdown_tables(text: str, label: str) -> list[str]:
    errors = []
    lines = text.splitlines()
    in_table = False
    expected_cols = 0
    for idx, ln in enumerate(lines, 1):
        s = ln.strip()
        if s.startswith("|") and s.endswith("|"):
            cols = re.split(r"(?<!\\)\|", s)[1:-1]
            if not in_table:
                in_table = True
                expected_cols = len(cols)
            elif len(cols) != expected_cols:
                errors.append(f"{label} L{idx}: expected {expected_cols} cols, got {len(cols)}")
        else:
            in_table = False
            expected_cols = 0
    return errors


def main() -> int:
    ms = MS_PATH.read_text(encoding="utf-8")
    esm = ESM_PATH.read_text(encoding="utf-8")
    ga_code = GA_SCRIPT.read_text(encoding="utf-8")

    failures: list[str] = []

    # 1. Title <= 15 words
    title = [ln[2:].strip() for ln in ms.splitlines() if ln.startswith("# ")][0]
    title_words = count_words(title)
    print(f"[Gate 1] Title ({title_words} words): {title}")
    if title_words > 15:
        failures.append(f"Title exceeds 15 words ({title_words})")

    # 2. Main body <= 3,000 words (Background .. Conclusions)
    bg_i = ms.index("## Background")
    tb_i = ms.index("## Tables")
    body = ms[bg_i:tb_i]
    # Remove markdown heading markers for clean count
    body_clean = re.sub(r"(?m)^#{1,4}\s+", "", body)
    wc_split = count_words(body_clean)
    wc_regex = len(re.findall(r"\b[\w\-\u2013\u2014\.\/]+\b", body_clean))
    print(f"[Gate 2] Main body word count: split={wc_split}, regex={wc_regex} (limit <= 3,000)")
    if wc_split > 3000 or wc_regex > 3000:
        failures.append(f"Main body exceeds 3,000 words (split={wc_split}, regex={wc_regex})")

    # 3. Structured Abstract <= 250 words with exact ERE headings
    abs_start = ms.index("## Abstract") + len("## Abstract")
    abs_end = ms.index("## Key Points")
    abs_text = ms[abs_start:abs_end].strip()
    abs_words = count_words(abs_text)
    req_hdrs = ["**Objectives:**", "**Materials and Methods:**", "**Results:**", "**Conclusion:**"]
    hdrs_ok = all(h in abs_text for h in req_hdrs) and ("pre-registered" in abs_text)
    print(f"[Gate 3] ERE Abstract: {abs_words} words (limit <= 250), required headings+prereg={hdrs_ok}")
    if abs_words > 250 or not hdrs_ok:
        failures.append(f"Abstract failed (words={abs_words}, hdrs_ok={hdrs_ok})")

    # 4. Key Points structured format
    kp_start = ms.index("## Key Points")
    kp_end = ms.index("## Keywords")
    kp_text = ms[kp_start:kp_end]
    q_m = re.search(r"\*\*Question:\*\*\s*(.+)", kp_text)
    f_m = re.search(r"\*\*Findings:\*\*\s*(.+)", kp_text)
    r_m = re.search(r"\*\*Relevance Statement:\*\*\s*(.+)", kp_text)
    if not (q_m and f_m and r_m):
        failures.append("Missing structured Key Points fields (Question/Findings/Relevance Statement)")
    else:
        qw, fw, rw = count_words(q_m.group(1)), count_words(f_m.group(1)), count_words(r_m.group(1))
        print(f"[Gate 4] Key Points: Question={qw}w (20-25), Findings={fw}w (20-25), Relevance={rw}w (<=40)")
        if not (20 <= qw <= 25) or not (20 <= fw <= 25) or rw > 40:
            failures.append(f"Key Points word counts out of range: Q={qw}, F={fw}, R={rw}")

    # 5. List of Abbreviations & Graphical Abstract
    has_abbr = "## List of Abbreviations" in ms
    ga_ok = GA_PNG.is_file() and GA_PNG.stat().st_size > 10000 and GA_PDF.is_file() and GA_PDF.stat().st_size > 5000
    print(f"[Gate 5] Abbreviations={has_abbr}, Graphical Abstract PNG+PDF={ga_ok}")
    if not has_abbr or not ga_ok:
        failures.append(f"Missing Abbreviations ({has_abbr}) or Graphical Abstract ({ga_ok})")

    # 6. Anti-spin isolation (no IR >= 3 in Title, ERE Abstract, Key Points, Keywords, Conclusions, GA)
    conc_start = ms.index("## Conclusions")
    conc_end = ms.index("## Tables")
    restricted = [
        ("Title", title),
        ("ERE_Abstract", abs_text),
        ("Key_Points", kp_text),
        ("Keywords", ms[ms.index("## Keywords"):ms.index("## List of Abbreviations")]),
        ("Conclusions", ms[conc_start:conc_end]),
        ("Graphical_Abstract_Code", ga_code),
    ]
    spin_hits = []
    for zname, ztxt in restricted:
        if re.search(r"IR\s*(?:≥|>=)\s*3", ztxt):
            spin_hits.append(zname)
    print(f"[Gate 6] Anti-spin isolation hits in restricted zones: {spin_hits}")
    if spin_hits:
        failures.append(f"Post-hoc IR>=3 leaked into: {spin_hits}")

    # 7. References 1..40 100% cited AND strictly sequential Vancouver order
    ref_sec = ms[ms.index("## References"):]
    ref_nums = [int(m) for m in re.findall(r"(?m)^(\d+)\.\s+", ref_sec)]
    cited_raw = re.findall(r"\[(\d+(?:[–\-,\s]+\d+)*)\]", body)
    cited_order: list[int] = []
    cited_set: set[int] = set()
    for blk in cited_raw:
        for part in blk.split(","):
            part = part.strip()
            m_rng = re.fullmatch(r"(\d+)[–\-](\d+)", part)
            nums = list(range(int(m_rng.group(1)), int(m_rng.group(2)) + 1)) if m_rng else ([int(part)] if part.isdigit() else [])
            for n in nums:
                if n not in cited_set:
                    cited_set.add(n)
                    cited_order.append(n)
    uncited = sorted(set(ref_nums) - cited_set)
    extra = sorted(cited_set - set(ref_nums))
    seq_ok = cited_order == list(range(1, 42))
    print(f"[Gate 7] References={len(ref_nums)}, cited={len(cited_set)}, sequential_1_41={seq_ok}, uncited={uncited}, extra={extra}")
    if ref_nums != list(range(1, 42)) or uncited or extra or not seq_ok:
        failures.append(f"Reference mismatch/order: seq_ok={seq_ok}, uncited={uncited}, extra={extra}")

    # 8. Ground-truth & audit fix tokens present, stale bugs absent
    req_tokens = [
        ("MS", ms, ["b521d826", "ebd18b77", "9324d60e", "55a3f584", "5087287c", "radiomics_resampling",
                    "raw_h1_v60_complete.tar.gz", "0.000e+00", "10.5281/zenodo.25581942",
                    "github.com/yuribp0107/radiomics-resampling-order-v6", "Hosny2018C", "Petrillo2023",
                    "1,970.49", "101.1%", "0.4421", "OVERSAMP(3)", "0.00404", "NO_LOCK",
                    "git_available", "generate_all_figures_aligned.py", "VALID_MLE",
                    "12:71", "7:203", "0.5611", "S4b", "all 18 figure files",
                    "pre-registered", "2.93", "0.4934", "0.4982", "upper-bound",
                    "difference-in-differences", "99.4%", "0.500", "DROP_INNER_TRAIN_ONLY", "build_inner_splits"]),
        ("ESM", esm, ["b521d826", "ebd18b77", "9324d60e", "55a3f584", "5087287c", "radiomics_resampling",
                      "raw_h1_v60_complete.tar.gz", "0.000e+00", "10.5281/zenodo.25581942",
                      "github.com/yuribp0107/radiomics-resampling-order-v6", "gcp_std32_full", "OVERSAMP(3)",
                      "0.00404", "VALID_MLE", "NO_LOCK", "L152", "L17",
                      "0.10", "HAMILTON_LARGEST_REMAINDER", "S4b", "S9a-ii", "S9b-ii",
                      "S5.3", "S5.5", "S5.6", "577", "28 YES", "81.2%", "0.4934", "0.5611",
                      "R0_CW − R0_NONE", "E1 − R0_NONE", "balanced_subsample", "summed", "99.4%", "TOST", "renv.lock", "**28 YES**, **10 NO**"]),
    ]
    missing_toks = []
    for doc_name, txt, toks in req_tokens:
        for t in toks:
            if t not in txt:
                missing_toks.append(f"{doc_name}:{t}")

    leg_sec = ms[ms.index("## Figure Legends"):ms.index("## Declarations")]
    stale_patterns = [
        ("MS", ms, r"2d7c359a[^\n]*all 5,328"),
        ("MS", ms, r"≤\s*13\.3%\s*of\s*folds"),
        ("MS", ms, r"\*\*`[^`]+`\*\*|\*\*\$[^$]+\$\*\*"),
        ("MS", ms, r"all 16 figure files|p_Holm3\s*=\s*2\.20|37/0 worse|all nine sensitivity tiers|Raw out-of-fold fold traces|\(primary exploratory\)|0/5,328 overlap|were unretained|No feature-space near-duplicate scan was run|ZENODO_DOI_PENDING_DEPOSIT"),
        ("MS_LEGENDS", leg_sec, r"assets_final/fig|graphical_abstract\.png"),
        ("ESM", esm, r"Frozen LR \(4\), SVM \(12\), RF \(36\) hyperparameter grids"),
        ("ESM", esm, r"2d7c359a[^\n]*Identical across all 5,328"),
        ("ESM", esm, r"n_train_RUS\s*≤\s*k"),
        ("ESM", esm, r"informe_03|phase D|Secondary Track A Target"),
        ("ESM", esm, r"assets_final/fig"),
        ("ESM", esm, r"\*\*`[^`]+`\*\*|\*\*\$[^$]+\$\*\*"),
        ("ESM", esm, r"30 YES, 8 NO|29 YES|9 nested cohort subsets|9 nested sensitivity tiers|9 clean tiers|9 tiers \(N=36\.\.25\)|9 sensitivity tiers|6\.44×10\^-15|Full 64-Character SHA-256 Verification Ledger|not retained in archive|no systematic feature-space near-duplicate scan"),
        ("GA_SCRIPT", ga_code, r"overfitting <0\.5|ax4\.barh\("),
    ]
    stale_hits = []
    for doc_name, txt, pat in stale_patterns:
        if re.search(pat, txt):
            stale_hits.append(f"{doc_name}:{pat}")
    print(f"[Gate 8] Missing required tokens={missing_toks}, Stale bug hits={stale_hits}")
    if missing_toks or stale_hits:
        failures.append(f"Token/stale check failed: missing={missing_toks}, stale={stale_hits}")

    # 9. Markdown tables & 16 figure files in estudio/assets_final
    tbl_errs = check_markdown_tables(ms, "MS") + check_markdown_tables(esm, "ESM")
    n_figs = len(list(ASSETS_DIR.glob("fig*.png"))) + len(list(ASSETS_DIR.glob("fig*.pdf")))
    print(f"[Gate 9] Table pipe errors={len(tbl_errs)}, assets_final figure files={n_figs}/16")
    if tbl_errs or n_figs != 16:
        failures.append(f"Tables/figures failed: tbl_errs={tbl_errs}, n_figs={n_figs}")

    # 10. Clean ERE hygiene: zero [INSERT ...], no JIIM block, all ESM Tables S1-S12 & Figs S1-S3 cited
    insert_hits = re.findall(r"\[INSERT[^\]]*\]", ms + "\n" + esm)
    has_jiim = "Ready-to-Swap" in ms
    esm_tbl_cited: set[int] = set()
    for m in re.finditer(r"Tables?\s+S(\d+)(?:[–\-]S(\d+))?", body):
        a = int(m.group(1))
        b = int(m.group(2)) if m.group(2) else a
        esm_tbl_cited.update(range(a, b + 1))
    missing_esm_tbls = sorted(set(range(1, 13)) - esm_tbl_cited)
    has_s4b = "S4b" in body
    print(f"[Gate 10] Placeholders={insert_hits}, JIIM_block={has_jiim}, missing_ESM_tables={missing_esm_tbls}, S4b_cited={has_s4b}")
    if insert_hits or has_jiim or missing_esm_tbls or not has_s4b:
        failures.append(f"ERE hygiene failed: placeholders={insert_hits}, jiim={has_jiim}, missing_esm_tbls={missing_esm_tbls}, S4b={has_s4b}")

    if failures:
        print("\nQA GATE FAILED:")
        for f in failures:
            print("  -", f)
        return 1
    print("\nALL 10 ERE QA GATES PASSED (100% PASS).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
