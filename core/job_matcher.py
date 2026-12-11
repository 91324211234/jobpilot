from __future__ import annotations

import csv
import io
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from core.tools import calculate_match_metrics

DEFAULT_DEMO_JOBS_PATH = Path(__file__).resolve().parent.parent / "data" / "demo_jobs.json"
DEFAULT_PREF_THRESHOLD = 72
DEFAULT_ABILITY_THRESHOLD = 60

_ROLE_KEYWORD_CLUSTERS: Dict[str, Tuple[str, ...]] = {
    "tech_ai": (
        "python", "fastapi", "rag", "llm", "agent", "mcp", "prompt",
        "大模型", "智能体", "向量", "api", "sql", "mysql", "git", "linux",
    ),
    "tech_backend": (
        "python", "fastapi", "django", "flask", "sql", "mysql", "postgresql",
        "redis", "linux", "git", "api", "restful", "后端", "接口", "数据库",
    ),
    "tech_data": (
        "python", "sql", "数据分析", "机器学习", "深度学习", "pytorch",
        "scikit-learn", "tableau", "excel", "算法", "评测", "统计", "向量",
    ),
    "tech_qa_full": (
        "python", "vue", "react", "javascript", "sql", "mysql", "postgresql",
        "git", "linux", "测试", "全栈", "ci/cd", "html", "接口",
    ),
    "pm_product": (
        "产品", "axure", "figma", "prd", "原型", "需求", "用户",
        "留存", "转化", "ab测试", "a/b", "竞品", "商业化", "埋点", "sql", "excel",
    ),
}

_RESUME_HINTS = (
    "教育", "本科", "硕士", "大学", "专业", "技能", "项目", "实习",
    "工作", "经历", "简历", "负责", "开发", "获奖", "python", "java",
    "sql", "产品", "运营", "分析", "学校", "学院", "成绩",
)

_COMPANY_TYPE_PRIORS: Dict[str, Dict[str, int]] = {
    "国企/央企": {"stability": 94, "overtime": 90, "wlb": 91, "growth": 70},
    "银行/金融科技": {"stability": 89, "overtime": 78, "wlb": 80, "growth": 72},
    "外企研发中心": {"stability": 84, "overtime": 93, "wlb": 95, "growth": 80},
    "上市行业软件": {"stability": 82, "overtime": 80, "wlb": 82, "growth": 75},
    "互联网大厂": {"stability": 72, "overtime": 44, "wlb": 46, "growth": 90},
    "AI 独角兽": {"stability": 53, "overtime": 42, "wlb": 44, "growth": 93},
    "创业公司": {"stability": 48, "overtime": 40, "wlb": 42, "growth": 90},
}

_NEGATIVE_OVERTIME_STRONG = ("大小周", "996", "单休", "超级单双休", "单双休")
_NEGATIVE_OVERTIME_MILD = ("抗压", "高强度", "快节奏", "弹性加班", "接受加班", "接受出差", "随叫随到", "冲刺", "晚9", "晚10", "频繁加班")
_POSITIVE_WLB_KEYWORDS = ("955", "不加班", "严禁无效加班", "准点下班", "严格双休", "双休", "朝九晚五", "早9晚5", "早9晚6")
_POSITIVE_REMOTE_KEYWORDS = ("混合办公", "远程", "居家", "remote", "hybrid")
_POSITIVE_WELFARE_KEYWORDS = ("六险二金", "补充医疗", "年假15", "15天年假", "15 天起带薪年假")
_HIGH_RISK_TRAPS = ("培训协议", "分期扣款", "培训贷", "交押金")


def _clamp(val: int, lo: int = 15, hi: int = 98) -> int:
    return max(lo, min(hi, int(val)))


def _norm_city(city: str) -> str:
    return (city or "").strip().rstrip("市")


def _is_valid_resume(resume_text: str) -> bool:
    clean = (resume_text or "").strip()
    if "[非简历图片" in clean or len(clean) < 40:
        return False
    hits = sum(1 for h in _RESUME_HINTS if h in clean.lower())
    return hits >= 2


def load_demo_jobs(data_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """加载内置融合演示岗位池（默认 22 个岗位，含 2 个典型排雷测试岗）。"""
    path = data_path or DEFAULT_DEMO_JOBS_PATH
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("岗位数据文件格式错误，应为 JSON 数组。")
    return data


def infer_implicit_signals(
    jd_text: str, company_type: str = "", schedule: str = "", work_mode: str = ""
) -> Dict[str, Any]:
    """
    隐性维度（稳定性、工作时间、加班强度、成长空间）可解释推断引擎：
    结合企业性质先验 + JD 暗语规则 + 作息描述给出量化分数与推导依据。
    """
    prior = _COMPANY_TYPE_PRIORS.get(
        (company_type or "").strip(),
        {"stability": 68, "overtime": 62, "wlb": 62, "growth": 78},
    )
    stability = prior["stability"]
    overtime = prior["overtime"]
    wlb = prior["wlb"]
    growth = prior["growth"]

    combined = f"{jd_text or ''} {schedule or ''} {work_mode or ''}".lower()
    signals: List[str] = []

    if company_type:
        signals.append(f"企业性质「{company_type}」基准：稳定性先验 {stability} 分 / 作息先验 {overtime} 分")

    strong_neg_hits = [kw for kw in _NEGATIVE_OVERTIME_STRONG if kw in combined]
    if strong_neg_hits:
        penalty = min(30, len(strong_neg_hits) * 16)
        overtime -= penalty
        wlb -= penalty
        signals.append(f"检测到强加班暗语（{'、'.join(strong_neg_hits)}），作息与加班分下调 {penalty} 分")

    mild_neg_hits = [kw for kw in _NEGATIVE_OVERTIME_MILD if kw in combined]
    if mild_neg_hits:
        penalty = min(22, len(mild_neg_hits) * 7)
        overtime -= penalty
        wlb -= penalty
        signals.append(f"检测到隐性节奏信号（{'、'.join(mild_neg_hits[:4])}），加班风险上升")

    pos_wlb_hits = [kw for kw in _POSITIVE_WLB_KEYWORDS if kw in combined]
    if pos_wlb_hits:
        bonus = min(16, len(pos_wlb_hits) * 6)
        overtime += bonus
        wlb += bonus
        signals.append(f"出现正向作息承诺（{'、'.join(pos_wlb_hits[:3])}），WLB 评分提升")

    remote_hits = [kw for kw in _POSITIVE_REMOTE_KEYWORDS if kw in combined]
    if remote_hits:
        wlb += 8
        overtime += 4
        signals.append(f"支持灵活办公模式（{'、'.join(remote_hits[:2])}），通勤与时间弹性加分")

    welfare_hits = [kw for kw in _POSITIVE_WELFARE_KEYWORDS if kw in combined]
    if welfare_hits:
        stability += 4
        wlb += 4
        signals.append(f"附加长效福利信号（{'、'.join(welfare_hits[:2])}），稳定性加分")

    stability = _clamp(stability)
    overtime = _clamp(overtime)
    wlb = _clamp(wlb)
    growth = _clamp(growth)

    if overtime >= 80:
        overtime_level = "几乎不加班"
    elif overtime >= 65:
        overtime_level = "轻度加班"
    elif overtime >= 42:
        overtime_level = "中度加班"
    else:
        overtime_level = "重度加班"

    if stability >= 88:
        stability_level = "极高"
    elif stability >= 78:
        stability_level = "高"
    elif stability >= 65:
        stability_level = "中高"
    elif stability >= 52:
        stability_level = "中等（成长期）"
    else:
        stability_level = "偏低（高波动）"

    if not signals:
        signals.append("基于通用行业模板评估工作时间与平台稳定性")

    return {
        "overtime_score": overtime,
        "wlb_score": wlb,
        "stability_score": stability,
        "growth_score": growth,
        "overtime_level": overtime_level,
        "stability_level": stability_level,
        "inferred_signals": signals,
    }


def _parse_int_k(val: Any, default: int) -> int:
    if val is None:
        return default
    s = str(val).strip().lower().replace("k", "").replace("千", "")
    m = re.search(r"\d+(\.\d+)?", s)
    if not m:
        return default
    num = float(m.group(0))
    if num >= 1000:
        num = num / 1000.0
    return max(1, int(round(num)))


def _parse_float(val: Any, default: float) -> float:
    if val is None:
        return default
    m = re.search(r"\d+(\.\d+)?", str(val).strip())
    return float(m.group(0)) if m else default


def _pick_col(row: Dict[str, Any], keys: Tuple[str, ...], default: str = "") -> str:
    for k in keys:
        if k in row and str(row[k] or "").strip():
            return str(row[k]).strip()
    return default


def parse_custom_jd_text(
    raw_text: str,
    title: str = "",
    company: str = "",
    city: str = "上海",
    salary_min_k: int = 16,
    salary_max_k: int = 24,
    company_type: str = "互联网大厂",
    schedule: str = "",
    salary_months: int = 14,
    role_category: str = "自定义岗位",
    job_id: str = "CUSTOM-01",
) -> Dict[str, Any]:
    """将单条手动粘贴的 JD 文本封装为标准岗位字典，自动推断隐性加班与稳定性指标。"""
    clean_jd = (raw_text or "").strip()
    first_line = clean_jd.splitlines()[0].strip() if clean_jd else "自定义目标岗位"
    inferred_title = title.strip() or re.sub(r"^(岗位名称|职位名称)[：:]\s*", "", first_line)[:36] or "自定义岗位"
    inferred_company = company.strip() or "目标企业（自定义导入）"
    inferred_city = _norm_city(city) or "上海"
    s_min = max(1, int(salary_min_k))
    s_max = max(s_min, int(salary_max_k))

    sig = infer_implicit_signals(clean_jd, company_type=company_type, schedule=schedule)
    return {
        "job_id": job_id,
        "title": inferred_title,
        "company": inferred_company,
        "company_type": company_type or "互联网大厂",
        "city": inferred_city,
        "work_mode": "混合办公" if "混合" in clean_jd or "远程" in clean_jd else "线下坐班",
        "salary_min_k": s_min,
        "salary_max_k": s_max,
        "salary_months": max(12, int(salary_months)),
        "schedule": schedule.strip() or "按 JD 与企业类型推断作息",
        "overtime_level": sig["overtime_level"],
        "overtime_score": sig["overtime_score"],
        "stability_level": sig["stability_level"],
        "stability_score": sig["stability_score"],
        "wlb_score": sig["wlb_score"],
        "growth_score": sig["growth_score"],
        "role_category": role_category or "自定义岗位",
        "education_req": "本科",
        "experience_req": "校招/社招",
        "jd_signals": sig["inferred_signals"],
        "tags": ["自定义导入", company_type or "企业", inferred_city],
        "jd_text": clean_jd,
    }


def parse_custom_jobs_csv(csv_bytes: bytes) -> Tuple[List[Dict[str, Any]], str]:
    """批量解析用户上传的 CSV 岗位清单，自动兼容 UTF-8 / UTF-8-SIG / GBK 编码与中英文表头。"""
    text: Optional[str] = None
    for enc in ("utf-8-sig", "utf-8", "gb18030", "gbk"):
        try:
            text = csv_bytes.decode(enc)
            break
        except UnicodeDecodeError:
            continue

    if text is None:
        return [], "无法识别 CSV 文件编码，请另存为 UTF-8 或 GBK 格式后重试。"

    reader = csv.DictReader(io.StringIO(text.strip()))
    if not reader.fieldnames:
        return [], "CSV 表头为空，请先下载标准模板再填写。"

    jobs: List[Dict[str, Any]] = []
    for idx, row in enumerate(reader, start=1):
        norm_row = {str(k).strip(): v for k, v in row.items() if k is not None}
        title = _pick_col(norm_row, ("title", "岗位名称", "职位名称", "岗位"))
        jd_text = _pick_col(norm_row, ("jd_text", "岗位JD", "JD全文", "JD", "岗位职责", "职位描述"))
        if not title and not jd_text:
            continue
        if not jd_text:
            jd_text = f"岗位名称：{title}\n岗位职责：负责 {title} 相关核心研发与业务推进。"

        company = _pick_col(norm_row, ("company", "公司名称", "企业名称", "公司"), f"企业-{idx}")
        city = _norm_city(_pick_col(norm_row, ("city", "工作城市", "城市", "工作地点", "地点"), "上海"))
        company_type = _pick_col(norm_row, ("company_type", "企业性质", "公司类型"), "互联网大厂")
        schedule = _pick_col(norm_row, ("schedule", "工作时间", "作息"), "")
        role_category = _pick_col(norm_row, ("role_category", "岗位方向", "类别"), "自定义岗位")

        sal_range = _pick_col(norm_row, ("薪资范围", "薪资", "salary"))
        if sal_range and not norm_row.get("salary_min_k") and not norm_row.get("最低月薪k"):
            nums = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)", sal_range)]
            if nums:
                if nums[0] >= 1000:
                    nums = [x / 1000.0 for x in nums]
                s_min = max(1, int(round(min(nums))))
                s_max = max(s_min, int(round(max(nums))))
            else:
                s_min, s_max = 16, 22
        else:
            s_min = _parse_int_k(norm_row.get("salary_min_k") or norm_row.get("最低月薪k") or norm_row.get("最低薪资"), 16)
            s_max = _parse_int_k(norm_row.get("salary_max_k") or norm_row.get("最高月薪k") or norm_row.get("最高薪资"), max(s_min + 4, 22))
        months = int(round(_parse_float(norm_row.get("salary_months") or norm_row.get("年薪月数") or norm_row.get("薪数"), 14)))

        job = parse_custom_jd_text(
            raw_text=jd_text,
            title=title,
            company=company,
            city=city,
            salary_min_k=s_min,
            salary_max_k=max(s_min, s_max),
            company_type=company_type,
            schedule=schedule,
            salary_months=months,
            role_category=role_category,
            job_id=f"CSV-{idx:02d}",
        )
        jobs.append(job)

    if not jobs:
        return [], "未从 CSV 中解析出有效岗位行，请确保至少包含「岗位名称」和「岗位JD/JD全文」列。"
    return jobs, ""


def generate_csv_template() -> str:
    """生成带 UTF-8 BOM 的标准岗位批量导入 CSV 模板。"""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        ["岗位名称", "公司名称", "城市", "最低月薪k", "最高月薪k", "年薪月数", "企业性质", "工作时间", "岗位方向", "JD全文"]
    )
    writer.writerow(
        [
            "AI 应用开发工程师",
            "示例科技公司",
            "上海",
            "20",
            "28",
            "15",
            "外企研发中心",
            "955 混合办公 双休",
            "AI/大模型开发",
            "负责基于 Python、FastAPI、RAG 与 Agent 工作流的企业级智能体平台研发，熟悉 SQL、Redis、Docker，955 双休。",
        ]
    )
    writer.writerow(
        [
            "数据分析产品经理",
            "示例金融数科",
            "北京",
            "18",
            "24",
            "14",
            "银行/金融科技",
            "早9晚6 双休",
            "产品/商业化/解决方案",
            "负责数据分析平台 PRD 编写、Figma 原型设计、SQL取数与 A/B 测试复盘，注重跨部门沟通与稳健交付。",
        ]
    )
    return "\ufeff" + buf.getvalue()


def _score_salary(job: Dict[str, Any], expected_salary_k: int) -> int:
    s_min = float(job.get("salary_min_k", 15))
    s_max = float(job.get("salary_max_k", 22))
    months = float(job.get("salary_months", 14))
    eff_k = ((s_min + s_max) / 2.0) * (months / 12.0)
    target = max(8.0, float(expected_salary_k))
    ratio = eff_k / target
    if ratio >= 1.20:
        return 98
    if ratio >= 1.0:
        return int(round(82 + (ratio - 1.0) / 0.20 * 16))
    if ratio >= 0.70:
        return int(round(45 + (ratio - 0.70) / 0.30 * 37))
    return _clamp(int(round(ratio / 0.70 * 45)), 20, 45)


def _compute_role_alignment(resume_text: str, job: Dict[str, Any]) -> int:
    """结合岗位所属方向与核心技能簇，评估候选人与该岗位领域的对口程度。"""
    resume_low = (resume_text or "").lower()
    cat = str(job.get("role_category", ""))
    title = str(job.get("title", "")).lower()

    if "ai/大模型" in cat or "大模型" in title or "agent" in title:
        cluster = _ROLE_KEYWORD_CLUSTERS["tech_ai"]
    elif "后端" in cat or "python" in title or "java" in title:
        cluster = _ROLE_KEYWORD_CLUSTERS["tech_backend"]
    elif "数据" in cat or "算法" in cat:
        cluster = _ROLE_KEYWORD_CLUSTERS["tech_data"]
    elif "测开" in cat or "全栈" in cat or "政企" in cat:
        cluster = _ROLE_KEYWORD_CLUSTERS["tech_qa_full"]
    elif "产品" in cat or "商业化" in cat or "解决方案" in cat or "product" in title or "产品" in title:
        cluster = _ROLE_KEYWORD_CLUSTERS["pm_product"]
    else:
        cluster = _ROLE_KEYWORD_CLUSTERS["tech_backend"]

    hits = sum(1 for kw in cluster if kw in resume_low)
    ratio = hits / max(len(cluster), 1)
    return _clamp(int(round(26 + min(1.0, ratio / 0.50) * 66)), 24, 92)


def _score_city(job: Dict[str, Any], preferred_cities: List[str]) -> int:
    if not preferred_cities:
        return 95
    norm_prefs = {_norm_city(c) for c in preferred_cities if c}
    job_city = _norm_city(str(job.get("city", "")))
    if job_city in norm_prefs:
        return 100
    work_mode = str(job.get("work_mode", ""))
    if "远程" in work_mode or "混合" in work_mode:
        return 85
    yangtze = {"上海", "苏州", "杭州", "南京"}
    pearl = {"深圳", "广州"}
    if (job_city in yangtze and norm_prefs & yangtze) or (job_city in pearl and norm_prefs & pearl):
        return 62
    return 38


def _classify_quadrant(
    preference_score: int,
    ability_score: Optional[int],
    pref_threshold: int = DEFAULT_PREF_THRESHOLD,
    ability_threshold: int = DEFAULT_ABILITY_THRESHOLD,
) -> str:
    if ability_score is None:
        return "🌟 高意愿优先" if preference_score >= pref_threshold else "📋 待补充简历核验"
    if preference_score >= pref_threshold and ability_score >= ability_threshold:
        return "🌟 黄金首选岗"
    if preference_score >= pref_threshold and ability_score < ability_threshold:
        return "🚀 梦想冲刺岗"
    if preference_score < pref_threshold and ability_score >= ability_threshold:
        return "🛡️ 稳妥保底岗"
    return "⚠️ 建议暂缓"


def _check_hard_constraints(job: Dict[str, Any], preferences: Dict[str, Any]) -> List[str]:
    violations: List[str] = []
    pref_cities = [_norm_city(c) for c in preferences.get("preferred_cities", []) if c]
    if pref_cities and _norm_city(str(job.get("city", ""))) not in pref_cities:
        violations.append(f"城市不在意向范围（岗位为 {job.get('city', '未知')}）")

    min_sal = int(preferences.get("min_salary_k", 0) or 0)
    if min_sal > 0 and int(job.get("salary_max_k", 0)) < min_sal:
        violations.append(f"薪资上限 {job.get('salary_max_k')}k 低于底线 {min_sal}k")

    tol = str(preferences.get("max_overtime_tolerance", "不限"))
    ot_score = int(job.get("overtime_score", 60))
    if tol == "拒绝高强度加班" and ot_score < 50:
        violations.append(f"加班偏多（{job.get('overtime_level', '中重度加班')}，作息分 {ot_score} < 50）")
    elif tol == "仅接受几乎不加班/准点双休" and ot_score < 78:
        violations.append(f"不符合准点双休要求（{job.get('overtime_level', '存在加班')}，作息分 {ot_score} < 78）")

    comp_types = [c for c in preferences.get("company_types", []) if c]
    if comp_types and str(job.get("company_type", "")) not in comp_types:
        violations.append(f"企业性质为「{job.get('company_type', '未知')}」")

    role_cats = [r for r in preferences.get("role_categories", []) if r]
    if role_cats and str(job.get("role_category", "")) not in role_cats:
        violations.append(f"岗位方向为「{job.get('role_category', '未知')}」")

    return violations


def _build_relaxation_suggestions(
    jobs: List[Dict[str, Any]], preferences: Dict[str, Any]
) -> List[str]:
    suggestions: List[str] = []

    min_sal = int(preferences.get("min_salary_k", 0) or 0)
    if min_sal > 16:
        for step_sal in (max(12, min_sal - 6), max(10, min_sal - 12), 14):
            if step_sal >= min_sal:
                continue
            alt = {**preferences, "min_salary_k": step_sal}
            cnt = sum(1 for j in jobs if not _check_hard_constraints(j, alt))
            if cnt > 0:
                suggestions.append(f"将最低可接受月薪从 **{min_sal}k** 放宽至 **{step_sal}k**，可立即解锁 **{cnt}** 个匹配岗位。")
                break

    tol = str(preferences.get("max_overtime_tolerance", "不限"))
    if tol != "不限":
        next_tol = "拒绝高强度加班" if tol == "仅接受几乎不加班/准点双休" else "不限"
        alt = {**preferences, "max_overtime_tolerance": next_tol}
        cnt = sum(1 for j in jobs if not _check_hard_constraints(j, alt))
        if cnt > 0:
            suggestions.append(f"将加班容忍度从「{tol}」调整为「{next_tol}」，可解锁 **{cnt}** 个岗位。")

    pref_cities = preferences.get("preferred_cities", [])
    if pref_cities:
        alt = {**preferences, "preferred_cities": []}
        cnt = sum(1 for j in jobs if not _check_hard_constraints(j, alt))
        if cnt > 0:
            suggestions.append(f"放宽城市限制（不仅限于 {'/'.join(pref_cities)}），可解锁 **{cnt}** 个符合其余条件的岗位。")

    comp_types = preferences.get("company_types", [])
    if comp_types:
        alt = {**preferences, "company_types": []}
        cnt = sum(1 for j in jobs if not _check_hard_constraints(j, alt))
        if cnt > 0:
            suggestions.append(f"放宽企业性质限制（不限 {'/'.join(comp_types)}），可解锁 **{cnt}** 个岗位（例如外企或银行科技岗兼具高薪与低加班）。")

    if not suggestions:
        suggestions.append("当前多项硬条件交叉冲突，建议在上方先取消 1~2 项严格过滤条件后重新评估。")
    return suggestions[:4]


def _detect_risk_flags(job: Dict[str, Any], exclude_flags: List[str]) -> Tuple[List[str], int]:
    full_text = " ".join(
        [
            str(job.get("company", "")),
            str(job.get("title", "")),
            str(job.get("schedule", "")),
            str(job.get("work_mode", "")),
            str(job.get("jd_text") or job.get("jd") or ""),
        ]
    )
    risk_hits: List[str] = []
    for flag in exclude_flags:
        if flag and flag in full_text and flag not in risk_hits:
            risk_hits.append(flag)
    for trap in _HIGH_RISK_TRAPS:
        if trap in full_text and trap not in risk_hits:
            risk_hits.append(f"高危:{trap}")
    penalty = min(40, len(risk_hits) * 20)
    return risk_hits, penalty


def rank_jobs_by_preference(
    resume_text: str, jobs: List[Dict[str, Any]], preferences: Dict[str, Any]
) -> Dict[str, Any]:
    """
    融合多因子求职意愿匹配、能力胜任度算分与排雷红线拦截引擎（纯 Python 代码模块）。
    """
    has_resume = _is_valid_resume(resume_text)
    pref_cities = list(preferences.get("preferred_cities", []) or [])
    exclude_flags = [str(f).strip() for f in (preferences.get("exclude_flags") or []) if str(f).strip()]
    raw_weights = {
        "薪资待遇": max(0.0, float(preferences.get("w_salary", 25))),
        "工作地点": max(0.0, float(preferences.get("w_city", 15))),
        "平台稳定性": max(0.0, float(preferences.get("w_stability", 20))),
        "工作时间与加班": max(0.0, float(preferences.get("w_wlb", 25))),
        "成长空间": max(0.0, float(preferences.get("w_growth", 15))),
    }
    active_keys = list(raw_weights.keys()) if pref_cities else [k for k in raw_weights if k != "工作地点"]
    active_sum = sum(raw_weights[k] for k in active_keys)
    if active_sum <= 0:
        norm_weights = {k: (round(1.0 / len(active_keys), 4) if k in active_keys else 0.0) for k in raw_weights}
    else:
        norm_weights = {k: (round(raw_weights[k] / active_sum, 4) if k in active_keys else 0.0) for k in raw_weights}

    ability_weight = min(0.8, max(0.0, float(preferences.get("ability_weight", 0.40))))
    min_sal = int(preferences.get("min_salary_k", 0) or 0)
    expected_sal = int(preferences.get("expected_salary_k", max(min_sal + 4, 20)) or 20)

    bottlenecks = {
        "城市限制": 0,
        "最低薪资": 0,
        "加班容忍度": 0,
        "企业性质": 0,
        "岗位方向": 0,
    }

    scored_all: List[Dict[str, Any]] = []
    passed_jobs: List[Dict[str, Any]] = []

    for idx, raw_job in enumerate(jobs, start=1):
        job = dict(raw_job)
        if "job_id" not in job:
            job["job_id"] = str(job.get("id") or f"JOB-{idx:02d}")
        if "jd_text" not in job:
            job["jd_text"] = str(job.get("jd") or "")
        if "overtime_score" not in job or "stability_score" not in job:
            sig = infer_implicit_signals(
                str(job.get("jd_text", "")),
                company_type=str(job.get("company_type", "")),
                schedule=str(job.get("schedule", "")),
                work_mode=str(job.get("work_mode", "")),
            )
            job.update(sig)
            if "jd_signals" not in job:
                job["jd_signals"] = sig["inferred_signals"]

        sal_sub = _score_salary(job, expected_sal)
        city_sub = _score_city(job, pref_cities)
        stab_sub = int(job.get("stability_score", 70))
        wlb_sub = int(round(int(job.get("overtime_score", 60)) * 0.65 + int(job.get("wlb_score", 60)) * 0.35))
        growth_sub = int(job.get("growth_score", 75))

        dim_scores = {
            "薪资待遇": sal_sub,
            "工作地点": city_sub,
            "平台稳定性": stab_sub,
            "工作时间与加班": wlb_sub,
            "成长空间": growth_sub,
        }
        pref_score = int(round(sum(dim_scores[k] * norm_weights[k] for k in dim_scores)))
        pref_score = _clamp(pref_score, 10, 99)

        ability_score: Optional[int] = None
        matched_kws: List[str] = []
        missing_kws: List[str] = []
        if has_resume:
            m = calculate_match_metrics(resume_text, str(job.get("jd_text", "")))
            skill_sub = int(m["dimensions"].get("岗位关键词匹配", m["overall_score"]))
            role_align = _compute_role_alignment(resume_text, job)
            ability_score = _clamp(
                int(round(skill_sub * 0.55 + role_align * 0.25 + int(m["overall_score"]) * 0.20)),
                18,
                96,
            )
            matched_kws = m["matched_keywords"]
            missing_kws = m["missing_keywords"]
            base_composite = int(round(pref_score * (1.0 - ability_weight) + ability_score * ability_weight))
        else:
            base_composite = pref_score

        risk_hits, risk_penalty = _detect_risk_flags(job, exclude_flags)
        composite = max(5, base_composite - risk_penalty)
        is_risk_flagged = len(risk_hits) > 0

        if is_risk_flagged:
            quadrant = "🛑 高危排雷"
        else:
            quadrant = _classify_quadrant(
                pref_score,
                ability_score,
                pref_threshold=DEFAULT_PREF_THRESHOLD,
                ability_threshold=DEFAULT_ABILITY_THRESHOLD,
            )

        violations = _check_hard_constraints(job, preferences)
        for v in violations:
            if v.startswith("城市"):
                bottlenecks["城市限制"] += 1
            elif v.startswith("薪资"):
                bottlenecks["最低薪资"] += 1
            elif v.startswith("加班") or v.startswith("不符合准点"):
                bottlenecks["加班容忍度"] += 1
            elif v.startswith("企业性质"):
                bottlenecks["企业性质"] += 1
            elif v.startswith("岗位方向"):
                bottlenecks["岗位方向"] += 1

        entry = {
            **job,
            "preference_score": pref_score,
            "ability_score": ability_score,
            "composite_score": composite,
            "preference_dimensions": dim_scores,
            "matched_keywords": matched_kws,
            "missing_keywords": missing_kws,
            "risk_hits": risk_hits,
            "risk_penalty": risk_penalty,
            "is_risk_flagged": is_risk_flagged,
            "quadrant": quadrant,
            "violated_constraints": violations,
            "passed_hard_filters": len(violations) == 0,
        }
        scored_all.append(entry)
        if not violations:
            passed_jobs.append(entry)

    passed_jobs.sort(key=lambda x: (not x["is_risk_flagged"], x["composite_score"], x["preference_score"]), reverse=True)
    scored_all.sort(key=lambda x: (not x["is_risk_flagged"], x["composite_score"], x["preference_score"]), reverse=True)

    zero_match = len(passed_jobs) == 0
    relaxation_suggestions = _build_relaxation_suggestions(jobs, preferences) if zero_match else []
    relaxed_candidates = scored_all[:3] if zero_match else []

    quadrant_counts: Dict[str, int] = {}
    for j in passed_jobs:
        q = j["quadrant"]
        quadrant_counts[q] = quadrant_counts.get(q, 0) + 1

    return {
        "has_resume": has_resume,
        "total_jobs": len(jobs),
        "passed_count": len(passed_jobs),
        "risk_count": sum(1 for j in passed_jobs if j.get("is_risk_flagged")),
        "zero_match": zero_match,
        "normalized_weights": norm_weights,
        "ability_weight": ability_weight,
        "thresholds": {
            "preference": DEFAULT_PREF_THRESHOLD,
            "ability": DEFAULT_ABILITY_THRESHOLD,
        },
        "scored_jobs": passed_jobs,
        "all_scored_jobs": scored_all,
        "bottlenecks": bottlenecks,
        "relaxation_suggestions": relaxation_suggestions,
        "relaxed_candidates": relaxed_candidates,
        "quadrant_counts": quadrant_counts,
    }
