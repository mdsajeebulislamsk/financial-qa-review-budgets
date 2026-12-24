"""The rule count. Functions are copied from the archived notebook without changes to their logic."""
import math,re
import numpy as np,pandas as pd

BN_TO_EN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")

NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")

PERCENT_CUES = {"percent", "percentage", "%", "rate", "margin", "growth", "increase", "decrease",
                "শতাংশ", "হার", "মার্জিন", "বৃদ্ধি", "হ্রাস", "বেড়েছে", "কমেছে"}

CURRENCY_CUES = {"$", "usd", "dollar", "dollars", "৳", "tk", "taka", "bdt", "ডলার", "টাকা"}

ARITHMETIC_CUES = {"increase", "decrease", "difference", "change", "growth", "decline", "compared",
                    "ratio", "margin", "percentage", "percent", "average", "total", "sum",
                    "বৃদ্ধি", "হ্রাস", "পার্থক্য", "পরিবর্তন", "তুলনায়", "অনুপাত", "শতাংশ"}

def clean_text(x):
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return ""
    x = str(x).translate(BN_TO_EN_DIGITS)
    x = x.replace("−", "-").replace("–", "-").replace("—", "-")
    x = x.replace("，", ",").replace("％", "%")
    return re.sub(r"\s+", " ", x).strip()

def extract_nums(text):
    if not text:
        return []
    text = str(text).translate(BN_TO_EN_DIGITS)
    out = []
    for m in NUM_RE.findall(text):
        try:
            out.append(float(m.replace(",", "")))
        except ValueError:
            continue
    return out

def contains_any(text, cues):
    t = (text or "").lower()
    return any(c in t for c in cues)

def sentence_split(text):
    text = clean_text(text)
    if not text:
        return []
    parts = re.split(r"(?<=[.!?।])\s+|\n+", text)
    return [p.strip() for p in parts if p.strip()]

def lexical_overlap_score(a, b):
    a_words = set(re.findall(r"[a-zA-Z0-9\u0980-\u09FF]+", clean_text(a).lower()))
    b_words = set(re.findall(r"[a-zA-Z0-9\u0980-\u09FF]+", clean_text(b).lower()))
    if not a_words or not b_words:
        return 0.0
    return len(a_words & b_words) / max(len(a_words), 1)

def select_bilnef_evidence(question, context, max_chars=1600, top_k=6):
    context = clean_text(context)
    if len(context) <= max_chars:
        return context
    sents = sentence_split(context)
    if not sents:
        return context[:max_chars]
    scored = []
    for i, s in enumerate(sents):
        score = lexical_overlap_score(question, s) + 0.25 * min(len(extract_nums(s)), 6)
        if i == 0:
            score += 0.15
        scored.append((score, i, s))
    chosen = sorted(sorted(scored, key=lambda x: x[0], reverse=True)[:top_k], key=lambda x: x[1])
    out = ""
    for _, _, s in chosen:
        if len(out) + len(s) + 1 > max_chars:
            break
        out += (" " if out else "") + s
    return clean_text(out)[:max_chars]

def _safe_div(a, b):
    return a / b if abs(b) > 1e-9 else float("nan")

def arithmetic_candidate_ops(a, b):
    return {
        "sum": a + b,
        "diff_ab": a - b,
        "diff_ba": b - a,
        "ratio_ab": _safe_div(a, b),
        "ratio_ba": _safe_div(b, a),
        "pct_change_ab": _safe_div(a - b, abs(b)) * 100 if abs(b) > 1e-9 else float("nan"),
        "pct_change_ba": _safe_div(b - a, abs(a)) * 100 if abs(a) > 1e-9 else float("nan"),
        "avg": (a + b) / 2.0,
    }

def best_arithmetic_match(pred_value, evidence_nums, rel_tol=1e-2, abs_tol=1e-2, max_pairs=30):
    nums = list(evidence_nums)[:max_pairs]
    best = {"matched": False, "op": None, "rel_error": float("inf"), "operand_a": None, "operand_b": None}
    if pred_value is None or not nums:
        return best
    for i in range(len(nums)):
        for j in range(len(nums)):
            if i == j:
                continue
            for op_name, val in arithmetic_candidate_ops(nums[i], nums[j]).items():
                if val is None or (isinstance(val, float) and math.isnan(val)):
                    continue
                rel_err = abs(val - pred_value) / max(abs(pred_value), 1.0)
                if rel_err < best["rel_error"]:
                    best.update({"op": op_name, "rel_error": rel_err, "operand_a": nums[i], "operand_b": nums[j]})
    best["matched"] = bool(best["rel_error"] <= max(rel_tol, abs_tol))
    return best

def output_contract_guard_row(row, prediction_col="prediction"):
    question = clean_text(row.get("question", ""))
    context = clean_text(row.get("context", ""))
    pred = clean_text(row.get(prediction_col, ""))
    evidence = row.get("evidence_selected") or select_bilnef_evidence(question, context)
    flags = []

    pred_nums = extract_nums(pred)
    evidence_nums = extract_nums(evidence)
    context_nums = extract_nums(context)

    q_has_pct = contains_any(question, PERCENT_CUES)
    q_has_curr = contains_any(question, CURRENCY_CUES)
    q_has_arith = contains_any(question, ARITHMETIC_CUES)

    pred_has_pct = int("%" in pred or "percent" in pred.lower())
    pred_has_curr = int(any(x in pred.lower() for x in ["$", "usd", "dollar", "৳", "bdt", "taka", "tk"]))

    if len(pred) == 0:
        flags.append("G1_empty_answer")
    if len(pred.split()) > 25:
        flags.append("G2_too_verbose")
    if len(pred_nums) == 0:
        flags.append("G3_no_numeric_answer")
    if len(pred_nums) > 4:
        flags.append("G4_too_many_numbers")
    if q_has_pct and not pred_has_pct:
        flags.append("G5_missing_percentage_symbol")
    if (not q_has_pct) and pred_has_pct and "margin" not in question.lower():
        flags.append("G6_unexpected_percentage")
    if q_has_curr and not pred_has_curr and len(pred_nums) > 0:
        flags.append("G7_missing_currency_marker")

    if len(pred_nums) > 0:
        first_num = pred_nums[0]
        if context_nums:
            max_ctx = max(abs(x) for x in context_nums)
            if max_ctx > 0 and abs(first_num) > 10 * max_ctx:
                flags.append("G8_possible_scale_error")
        match = best_arithmetic_match(first_num, evidence_nums)
        if not q_has_arith and not match["matched"]:
            flags.append("G9_numeric_answer_not_in_evidence")
        if q_has_arith and not match["matched"]:
            flags.append("G10_computed_answer_requires_verification")

    return ";".join(flags) if flags else "passed"


def rule_count(question,context,prediction,evidence):
    """evidence is the report text placed in the prompt, context the full source text."""
    flags=output_contract_guard_row({"question":question,"context":context,"prediction":prediction,"evidence_selected":evidence})
    return 0 if flags=="passed" else len(flags.split(";"))
