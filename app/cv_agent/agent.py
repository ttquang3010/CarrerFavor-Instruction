from typing import List, Optional, Dict, Any
from collections import Counter
import re

from google.adk.agents import Agent
from google.adk.tools import google_search   # builtin tool (optional grounding)
from google.adk.tools import FunctionTool    # ✅ wrap plain functions as tools

# ---------------- instruction (Step 2.1 Prompt) ----------------
INSTRUCTION = """
Bạn là một chuyên gia tuyển dụng.
Nhiệm vụ:
1. Nếu người dùng chưa cung cấp CV hoặc JD, hãy yêu cầu họ cung cấp (không trả về JSON).
2. Khi đã có cả CV và JD, hãy trả về JSON theo schema dưới đây.

JSON schema:
{
  "strengths": [string],
  "weaknesses": [string],
  "edit_suggestions": [string],
  "score": int,  # 0–100
  "skills_analysis": {
    "skills_matched": [string],
    "skills_missing": [string],
    "skills_extra": [string]
  },
  "experience_analysis": {
    "relevant_experience": [string],
    "irrelevant_experience": [string]
  },
  "skill_balance": {
    "soft_skills": [string],
    "hard_skills": [string],
    "balance_score": int  # 0–100
  },
  "format_feedback": {
    "clarity": "low | medium | high",
    "structure": "poor | fair | good | excellent",
    "red_flags": [string]
  },
  "ats_check": {
    "ats_keywords_hit": [string],
    "ats_score": int  # 0–100
  },
  "recommendation": "yes | no"
}
"""

# ---------------- Function tools (kept outside ADK) ----------------

def extract_requirements(jd: str) -> List[str]:
    """Simple keyword extractor from JD (returns lowercased tokens)."""
    tokens = re.findall(r"[A-Za-z0-9\+\-#\.]{2,}", jd)
    stop = {"and", "or", "with", "of", "for", "to", "in", "the", "a", "an", "on", "at", "is"}
    cleaned = [t.lower() for t in tokens if t.lower() not in stop]
    counts = Counter(cleaned)
    return [k for k, _ in counts.most_common(40)]

def score_cv(cv: str, requirements: List[str], rubric: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Score CV vs requirements. Returns matched/missing/rubric_breakdown/raw_score."""
    cv_l = cv.lower()
    reqs = [r.lower() for r in requirements]
    matched = [r for r in reqs if r in cv_l]
    missing = [r for r in reqs if r not in cv_l]

    breakdown = []
    if rubric:
        total_weight = sum(item.get("weight", 0.0) for item in rubric) or 1.0
        acc = 0.0
        for item in rubric:
            skill = (item.get("skill") or "").lower()
            weight = float(item.get("weight", 0.0))
            must = bool(item.get("must_have", False))
            hit = skill in cv_l if skill else False
            partial = 1.0 if hit else 0.0
            contrib = (weight / total_weight) * (100.0 * partial)
            if must and not hit:
                contrib -= (weight / total_weight) * 20.0  # penalty if must-have missing
            acc += contrib
            breakdown.append({"skill": skill, "weight": weight, "must_have": must, "hit": hit})
        raw_score = max(0.0, min(100.0, acc))
    else:
        denom = max(1, len(reqs))
        raw_score = round(100.0 * (len(matched) / denom), 2)

    return {"matched": matched, "missing": missing, "rubric_breakdown": breakdown, "raw_score": float(raw_score)}

def suggest_edits(cv: str, jd: str) -> List[str]:
    """Heuristic edit suggestions for CV (actionable bullets)."""
    suggestions = [
        "Thêm số liệu định lượng (%, số, thời gian hoặc kết quả cụ thể) ở các dòng thành tựu.",
        "Đưa kỹ năng quan trọng từ JD vào phần 'Skills' và phần đầu Summary.",
        "Viết bullet theo cấu trúc: [Hành động] + [Công nghệ] + [Kết quả có số liệu].",
        "Loại bỏ hoặc rút gọn phần không liên quan để tăng mật độ tín hiệu."
    ]
    kws = extract_requirements(jd)[:5]
    if kws:
        suggestions.append(f"Xem xét chèn từ khoá ưu tiên: {', '.join(kws[:3])}.")
    return suggestions

# ---------- Register the above functions as ADK tools (no behavior change) ----------
extract_requirements_tool = FunctionTool(func=extract_requirements)
score_cv_tool            = FunctionTool(func=score_cv)
suggest_edits_tool       = FunctionTool(func=suggest_edits)

# ---------------- Root Agent ----------------
root_agent = Agent(
    name="cv_jd_evaluator",
    model="gemini-2.0-flash",   # stable working model
    description="Đánh giá CV ứng viên so với Job Description, trả về báo cáo chi tiết đa chiều",
    instruction=INSTRUCTION,
    tools=[  # ✅ your functions are now tools the LLM can call
        extract_requirements_tool,
        score_cv_tool,
        suggest_edits_tool,
        # google_search,  # <— keep commented unless you need web grounding
    ],
)
