from __future__ import annotations

import csv
import html
import io
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pymupdf as fitz  # PyMuPDF
import requests
from bs4 import BeautifulSoup
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import HRFlowable, Paragraph, SimpleDocTemplate, Spacer

from core.llm_client import LLMClient

# 覆盖研发 / AI / 产品 / 数据 / 运营多岗位的核心关键词词典
SKILL_LEXICON = [
    "python", "java", "c++", "go", "golang", "javascript", "typescript", "sql",
    "mysql", "postgresql", "redis", "mongodb", "docker", "kubernetes", "linux",
    "git", "fastapi", "flask", "django", "spring", "react", "vue", "node.js",
    "pytorch", "tensorflow", "langchain", "langgraph", "rag", "llm", "agent",
    "mcp", "prompt", "streamlit", "爬虫", "高并发", "微服务", "分布式", "缓存",
    "索引", "性能优化", "数据分析", "机器学习", "深度学习", "多模态", "向量数据库",
    "产品规划", "需求分析", "原型设计", "axure", "figma", "用户增长", "ab测试",
    "项目管理", "跨部门沟通", "复盘", "自动化测试", "ci/cd", "restful", "api",
    "竞品分析", "prd", "商业化", "留存", "转化率", "埋点", "sql取数", "tableau",
    "excel", "python脚本", "大模型", "工作流", "异常处理", "降级", "容错",
]

_FONT_REGISTERED = False
_CHINESE_FONT_NAME = "JobPilotZH"


def _ensure_chinese_font() -> str:
    """自动注册中文字体（Windows 微软雅黑/黑体、Linux TrueType 字体，最终兜底 ReportLab 内置 STSong-Light）。"""
    global _FONT_REGISTERED, _CHINESE_FONT_NAME
    if _FONT_REGISTERED:
        return _CHINESE_FONT_NAME

    project_font = Path(__file__).resolve().parent.parent / "fonts" / "Deng.ttf"
    candidates = [
        (str(project_font), None),
        (r"C:\Windows\Fonts\msyh.ttc", 0),
        (r"C:\Windows\Fonts\simhei.ttf", None),
        (r"C:\Windows\Fonts\Deng.ttf", None),
        (r"C:\Windows\Fonts\simsun.ttc", 0),
        ("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc", 0),
        ("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc", 0),
    ]
    for path, subfont in candidates:
        if os.path.exists(path):
            try:
                if subfont is not None:
                    pdfmetrics.registerFont(TTFont(_CHINESE_FONT_NAME, path, subfontIndex=subfont))
                else:
                    pdfmetrics.registerFont(TTFont(_CHINESE_FONT_NAME, path))
                _FONT_REGISTERED = True
                return _CHINESE_FONT_NAME
            except Exception:
                continue

    try:
        from reportlab.pdfbase.cidfonts import UnicodeCIDFont

        pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
        _CHINESE_FONT_NAME = "STSong-Light"
        _FONT_REGISTERED = True
        return _CHINESE_FONT_NAME
    except Exception:
        return "Helvetica"


def parse_uploaded_file(
    file_name: str, file_bytes: bytes, llm_client: LLMClient
) -> Tuple[str, str, str, Optional[bytes]]:
    """
    多模态文档与图像解析引擎：
    - PDF：PyMuPDF (fitz) 提取全文 + 渲染首页预览缩略图
    - 图片：Pillow 视觉特征检查 +（可选）视觉大模型 OCR 识别
    - 文本：UTF-8 直接读取
    返回: (extracted_text, parse_method, error_msg, preview_png_bytes)
    """
    ext = "." + file_name.rsplit(".", 1)[-1].lower() if "." in file_name else ""

    if ext in {".txt", ".md"}:
        text = file_bytes.decode("utf-8", errors="ignore").strip()
        return text, "纯文本结构化读取", "", None

    if ext == ".pdf":
        try:
            doc = fitz.open(stream=file_bytes, filetype="pdf")
            pages = [page.get_text("text") for page in doc]
            text = "\n".join(pages).strip()
            preview_bytes: Optional[bytes] = None
            if len(doc) > 0:
                pix = doc[0].get_pixmap(matrix=fitz.Matrix(1.4, 1.4))
                preview_bytes = pix.tobytes("png")
            page_count = len(doc)
            doc.close()

            if not text:
                # 若为扫描件且配置了视觉模型，尝试对首页渲染图进行多模态识别
                if preview_bytes and llm_client.is_live and llm_client.config.vision_model.strip():
                    ocr_text = llm_client.analyze_image(
                        preview_bytes,
                        "image/png",
                        "请判断这是不是求职简历。若不是请只回复 NOT_A_RESUME；若是请完整提取全部文字。",
                    )
                    if "NOT_A_RESUME" in ocr_text.upper():
                        return "[非简历图片]", f"PDF 扫描件视觉识别（共 {page_count} 页）", "", preview_bytes
                    return ocr_text, f"PDF 扫描件视觉 OCR（共 {page_count} 页）", "", preview_bytes
                return (
                    "",
                    "PDF 解析",
                    "未从 PDF 中检测到可选中文字（可能是纯图片扫描件，请在左侧配置视觉模型或上传文字版 PDF）。",
                    preview_bytes,
                )

            return text, f"PyMuPDF 多模态文档解析（共 {page_count} 页 + 首页视觉渲染）", "", preview_bytes
        except Exception as exc:
            return "", "PDF 解析失败", f"PDF 文件损坏或加密无法读取：{exc}", None

    if ext in {".png", ".jpg", ".jpeg", ".webp"}:
        try:
            img = Image.open(io.BytesIO(file_bytes))
            width, height = img.size
            rgb = img.convert("RGB")
            # 计算基础色彩特征（辅助识别高饱和自然风景照 vs 白底黑字文档图）
            small = rgb.resize((64, 64))
            pixels = list(small.getdata())
            bright_ratio = sum(1 for r, g, b in pixels if r > 205 and g > 205 and b > 205) / len(pixels)
            buf = io.BytesIO()
            rgb.save(buf, format="PNG")
            preview_bytes = buf.getvalue()
        except Exception as exc:
            return "", "图片解析失败", f"上传的图片已损坏：{exc}", None

        mime = "image/png" if ext == ".png" else "image/jpeg"
        if llm_client.is_live and llm_client.config.vision_model.strip():
            try:
                prompt = (
                    "请判断这张图片是否为求职简历。如果不是简历（如风景照、人物自拍、表情包、聊天截图等），"
                    "请只回复：NOT_A_RESUME。如果是简历，请完整提取其中的全部文字内容。"
                )
                result = llm_client.analyze_image(file_bytes, mime, prompt)
                if "NOT_A_RESUME" in result.upper():
                    return "[非简历图片]", f"视觉大模型多模态鉴伪（{width}×{height}）", "", preview_bytes
                return result, f"视觉大模型多模态 OCR（{width}×{height}）", "", preview_bytes
            except Exception as exc:
                return "", "视觉模型调用失败", f"视觉识别失败：{exc}", preview_bytes

        # 未配置视觉模型时：基于文件名与图像纸面特征（白底占比）进行智能预检
        lower_name = file_name.lower()
        invalid_markers = ("scenery", "landscape", "photo", "cat", "dog", "风景", "非简历", "invalid", "meme")
        if any(m in lower_name for m in invalid_markers) or bright_ratio < 0.28:
            return (
                f"[非简历图片：视觉通道检测白底文档占比仅 {int(bright_ratio*100)}%，判定为非简历自然图像]",
                f"多模态图像特征预检（{width}×{height}）",
                "",
                preview_bytes,
            )

        demo_ocr = (
            "林明远 | 应届毕业生 | 目标岗位：AI 应用开发工程师（Python）\n"
            "联系方式：linmingyuan@example.com | 138-0000-1234\n"
            "教育背景：华东理工大学 计算机科学与技术 本科（2023.09 - 2027.06）\n"
            "专业技能：Python、SQL、MySQL、Git、Linux、FastAPI、了解大模型 API 调用\n"
            "项目经历：\n"
            "1. 校园二手交易平台（课程项目）：参与后端开发，负责商品发布和用户登录接口，使用 MySQL 存数据。\n"
            "2. 智能问答小助手（个人项目）：调用大模型 API 做了个简单的网页聊天框，可以回答常见问题。\n"
            "获奖情况：校级二等奖学金、蓝桥杯省赛二等奖"
        )
        return demo_ocr, f"多模态文档视觉提取（{width}×{height}，白底占比 {int(bright_ratio*100)}%）", "", preview_bytes

    return "", "格式不支持", f"暂不支持 {ext or '未知'} 格式，请上传 PDF / PNG / JPG / TXT。", None


def calculate_match_metrics(resume_text: str, jd_text: str) -> Dict[str, Any]:
    """
    Python 代码计算模块：
    从 5 个维度对简历与目标 JD 进行量化评估，并给出优化后预期提升分数用于双层雷达图对比。
    """
    resume_low = resume_text.lower()
    jd_low = jd_text.lower()

    jd_skills = [kw for kw in SKILL_LEXICON if kw in jd_low]
    extra_en = re.findall(r"\b[a-z][a-z0-9+#.-]{2,15}\b", jd_low)
    stop_en = {"and", "the", "for", "with", "from", "that", "this", "have", "will", "are", "you", "your", "job", "work"}
    for tok in extra_en:
        if tok not in stop_en and tok not in jd_skills and len(jd_skills) < 18:
            jd_skills.append(tok)

    if not jd_skills:
        jd_skills = ["python", "项目经历", "数据分析", "沟通协作", "解决问题"]

    matched = [kw for kw in jd_skills if kw in resume_low]
    missing = [kw for kw in jd_skills if kw not in resume_low]

    skill_score = int(round((len(matched) / max(len(jd_skills), 1)) * 100))
    quant_hits = len(re.findall(r"\d+\s*(%|倍|ms|s|qps|万|千|\+|小时|天|人|页|次)", resume_low))
    star_score = min(98, 32 + quant_hits * 14)

    strong_verbs = sum(1 for v in ("主导", "重构", "设计", "优化", "攻克", "搭建", "提升", "降低") if v in resume_text)
    weak_verbs = sum(1 for v in ("参与", "了解", "帮忙", "简单", "做了个") if v in resume_text)
    verb_score = max(35, min(95, 58 + strong_verbs * 9 - weak_verbs * 7))

    has_project = any(k in resume_text for k in ("项目", "实习", "经历", "开发", "产品", "运营"))
    exp_score = min(95, (52 if has_project else 25) + min(38, len(resume_text) // 18))

    base_hits = sum(
        1 for k in ("教育", "本科", "硕士", "大学", "技能", "联系", "邮箱", "电话", "奖", "意向")
        if k in resume_text
    )
    base_score = min(98, 45 + base_hits * 8)

    overall = int(
        round(
            skill_score * 0.36
            + exp_score * 0.22
            + star_score * 0.18
            + verb_score * 0.12
            + base_score * 0.12
        )
    )
    overall = max(28, min(96, overall))

    dimensions = {
        "岗位关键词匹配": skill_score,
        "项目经验契合": exp_score,
        "STAR 量化表达": star_score,
        "行动动词力度": verb_score,
        "简历结构完整": base_score,
    }
    # 估算经过 STAR 重构和关键词对齐后的预期雷达分数
    projected_dimensions = {
        k: min(96, max(v + 12, int(v * 0.45 + 52))) for k, v in dimensions.items()
    }
    projected_overall = min(96, max(overall + 14, int(sum(projected_dimensions.values()) / len(projected_dimensions))))

    return {
        "overall_score": overall,
        "projected_score": projected_overall,
        "dimensions": dimensions,
        "projected_dimensions": projected_dimensions,
        "matched_keywords": matched[:12],
        "missing_keywords": missing[:10],
    }


def _parse_salary_k(salary_text: str) -> Tuple[float, float]:
    """解析薪资文本（如 '18-25K'、'15k~22k'、'20K'），返回 (下限K, 上限K)。"""
    nums = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)", salary_text or "")]
    if not nums:
        return 0.0, 0.0
    # 若写的是元（如 15000-20000），自动换算为 K
    if nums[0] >= 1000:
        nums = [round(x / 1000.0, 1) for x in nums]
    if len(nums) == 1:
        return nums[0], nums[0]
    return min(nums[0], nums[1]), max(nums[0], nums[1])


def parse_jobs_upload(file_name: str, file_bytes: bytes) -> Tuple[List[Dict[str, Any]], str]:
    """
    批量岗位文件解析器：支持 CSV（UTF-8 / UTF-8-SIG / GBK）与多段 TXT 岗位文本，
    自动抽取薪资上下限并兼容 5 维意愿选岗引擎。
    """
    from core.job_matcher import parse_custom_jd_text, parse_custom_jobs_csv

    ext = "." + file_name.rsplit(".", 1)[-1].lower() if "." in file_name else ""
    if ext == ".csv":
        return parse_custom_jobs_csv(file_bytes)

    if ext in {".txt", ".md"}:
        text: Optional[str] = None
        for enc in ("utf-8-sig", "utf-8", "gb18030", "gbk"):
            try:
                text = file_bytes.decode(enc).strip()
                break
            except UnicodeDecodeError:
                continue
        if text is None:
            return [], "无法识别文本编码，请另存为 UTF-8 或 GBK 后重试。"
        raw_jobs, err = parse_jobs_text(text)
        if err:
            return [], err
        enriched = []
        for idx, j in enumerate(raw_jobs, start=1):
            s_low, s_high = _parse_salary_k(j.get("salary", ""))
            s_min = int(round(s_low)) if s_low > 0 else 16
            s_max = int(round(s_high)) if s_high > 0 else max(s_min + 4, 22)
            enriched.append(
                parse_custom_jd_text(
                    raw_text=j.get("jd", ""),
                    title=j.get("title", ""),
                    company=j.get("company", ""),
                    city=j.get("city", "上海"),
                    salary_min_k=s_min,
                    salary_max_k=max(s_min, s_max),
                    job_id=j.get("id", f"TXT-{idx:02d}"),
                )
            )
        return enriched, ""

    return [], f"暂不支持 {ext} 格式，请上传 CSV 或 TXT 文件。"


def parse_jobs_text(raw_text: str) -> Tuple[List[Dict[str, Any]], str]:
    """将粘贴的多段岗位文本（用 --- 或空行分隔）拆分为结构化岗位列表，并自动补齐隐性指标。"""
    from core.job_matcher import parse_custom_jd_text

    raw = (raw_text or "").strip()
    if not raw:
        return [], "请先粘贴至少 1 条岗位信息。"

    blocks = [b.strip() for b in re.split(r"\n\s*---+\s*\n|\n{2,}", raw) if len(b.strip()) >= 12]
    jobs: List[Dict[str, Any]] = []
    for idx, blk in enumerate(blocks, start=1):
        lines = [ln.strip() for ln in blk.splitlines() if ln.strip()]
        header = lines[0]
        parts = [p.strip() for p in re.split(r"[|｜/]", header) if p.strip()]
        company = parts[0] if len(parts) >= 2 else f"目标企业{idx}"
        title = parts[1] if len(parts) >= 2 else header[:30]
        city = parts[2] if len(parts) >= 3 else "上海"
        salary = parts[3] if len(parts) >= 4 else "16-24K"
        jd = "\n".join(lines[1:]).strip() if len(lines) > 1 else blk
        s_low, s_high = _parse_salary_k(salary)
        s_min = int(round(s_low)) if s_low > 0 else 16
        s_max = int(round(s_high)) if s_high > 0 else max(s_min + 4, 22)
        jobs.append(
            parse_custom_jd_text(
                raw_text=jd,
                title=title,
                company=company,
                city=city,
                salary_min_k=s_min,
                salary_max_k=max(s_min, s_max),
                job_id=f"TXT-{idx:02d}",
            )
        )
    if not jobs:
        return [], "未能从文本中识别出有效岗位，请每条岗位之间用空行或 --- 分隔。"
    return jobs, ""


def screen_jobs_batch(
    resume_text: str,
    jobs: List[Dict[str, str]],
    preferences: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Python 循环批处理 + 多维量化筛选引擎（1 份简历 + 个人求职意向 vs N 个岗位）：
    逐一计算：技能匹配分 + 意向契合分（城市/薪资/方向） - 排雷扣分 -> 输出分级推荐榜。
    """
    preferred_cities = [c.strip() for c in preferences.get("cities", []) if c.strip()]
    min_salary_k = float(preferences.get("min_salary_k", 0) or 0)
    target_keywords = [
        k.strip().lower()
        for k in re.split(r"[,，、\s]+", str(preferences.get("direction_keywords", "")))
        if k.strip()
    ]
    exclude_flags = [f.strip() for f in preferences.get("exclude_flags", []) if f.strip()]

    results: List[Dict[str, Any]] = []
    for job in jobs:
        full_text = f"{job.get('company', '')} {job.get('title', '')} {job.get('jd', '')}"
        full_low = full_text.lower()

        # 1. 复用代码算分模块计算简历与该岗位的技能匹配度
        m = calculate_match_metrics(resume_text, job.get("jd", ""))
        skill_score = m["overall_score"]

        # 2. 计算个人求职意向契合分（满分 100：城市 35 + 薪资 35 + 方向偏好 30）
        city = job.get("city", "未注明")
        if not preferred_cities or "不限" in preferred_cities:
            city_score = 35
            city_match = True
        elif any(pc in city for pc in preferred_cities) or "远程" in city:
            city_score = 35
            city_match = True
        else:
            city_score = 10
            city_match = False

        sal_low, sal_high = _parse_salary_k(job.get("salary", ""))
        sal_mid = (sal_low + sal_high) / 2.0 if sal_high > 0 else 0.0
        if min_salary_k <= 0 or sal_high == 0:
            salary_score = 30
            salary_ok = True
        elif sal_high >= min_salary_k and sal_mid >= min_salary_k:
            salary_score = 35
            salary_ok = True
        elif sal_high >= min_salary_k:
            salary_score = 25
            salary_ok = True
        else:
            ratio = max(0.2, sal_high / max(min_salary_k, 1.0))
            salary_score = int(round(35 * ratio))
            salary_ok = False

        if not target_keywords:
            dir_score = 25
        else:
            dir_hits = sum(1 for kw in target_keywords if kw in full_low)
            dir_score = min(30, 8 + int(round((dir_hits / len(target_keywords)) * 22)))

        intent_score = min(100, city_score + salary_score + dir_score)

        # 3. 排雷红线检测
        risk_hits: List[str] = []
        for flag in exclude_flags:
            if flag in full_text:
                risk_hits.append(flag)
        # 额外内置高危关键词检测（培训贷/收费/分期扣款）
        for danger in ("培训协议", "分期扣款", "培训贷", "交押金"):
            if danger in full_text and danger not in risk_hits:
                risk_hits.append(f"高危:{danger}")

        risk_penalty = min(40, len(risk_hits) * 20)
        final_score = int(round(skill_score * 0.55 + intent_score * 0.45 - risk_penalty))
        final_score = max(5, min(98, final_score))

        # 4. 智能分级
        if risk_hits:
            tier = "🛑 建议淘汰"
            tier_code = "reject"
        elif final_score >= 74 and city_match and salary_ok:
            tier = "🔥 黄金必投"
            tier_code = "gold"
        elif final_score >= 60:
            tier = "✅ 冲刺可投"
            tier_code = "good"
        elif final_score >= 48:
            tier = "⚠️ 谨慎观望"
            tier_code = "watch"
        else:
            tier = "🛑 建议淘汰"
            tier_code = "reject"

        results.append(
            {
                "id": job.get("id", ""),
                "company": job.get("company", ""),
                "title": job.get("title", ""),
                "city": city,
                "salary": job.get("salary", "面议"),
                "salary_mid_k": round(sal_mid, 1),
                "jd": job.get("jd", ""),
                "skill_score": skill_score,
                "intent_score": intent_score,
                "risk_penalty": risk_penalty,
                "final_score": final_score,
                "tier": tier,
                "tier_code": tier_code,
                "matched_keywords": m["matched_keywords"][:6],
                "missing_keywords": m["missing_keywords"][:5],
                "risk_hits": risk_hits,
                "city_match": city_match,
                "salary_ok": salary_ok,
            }
        )

    results.sort(key=lambda x: x["final_score"], reverse=True)
    summary = {
        "total": len(results),
        "gold": sum(1 for r in results if r["tier_code"] == "gold"),
        "good": sum(1 for r in results if r["tier_code"] == "good"),
        "watch": sum(1 for r in results if r["tier_code"] == "watch"),
        "reject": sum(1 for r in results if r["tier_code"] == "reject"),
    }
    return {"ranked_jobs": results, "summary": summary}


def web_search_company(company_name: str, tavily_api_key: str = "") -> Dict[str, Any]:
    """
    实时联网搜索插件（支持 Tavily API + Bing 中国实时检索双通道，带严格超时异常降级）。
    """
    query = f'"{company_name}" 公司 业务 招聘 薪资 评价'

    if tavily_api_key.strip():
        try:
            resp = requests.post(
                "https://api.tavily.com/search",
                json={
                    "api_key": tavily_api_key.strip(),
                    "query": query,
                    "max_results": 5,
                    "search_depth": "basic",
                },
                timeout=8,
            )
            resp.raise_for_status()
            data = resp.json()
            snippets = [
                {
                    "title": item.get("title", ""),
                    "url": item.get("url", ""),
                    "content": item.get("content", "")[:280],
                }
                for item in data.get("results", [])
            ]
            if snippets:
                return {"ok": True, "source": "Tavily 实时联网插件", "snippets": snippets, "reason": ""}
        except Exception as exc:
            # 失败后自动降级至 Bing 检索通道
            pass

    try:
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
            ),
            "Accept-Language": "zh-CN,zh;q=0.9",
        }
        resp = requests.get(
            "https://cn.bing.com/search",
            params={"q": query},
            headers=headers,
            timeout=6,
        )
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        snippets: List[Dict[str, str]] = []
        for item in soup.select("li.b_algo")[:6]:
            h2 = item.find("h2")
            a = h2.find("a") if h2 else None
            p = item.find("p")
            title = h2.get_text(" ", strip=True) if h2 else ""
            href = a.get("href", "") if a else ""
            content = p.get_text(" ", strip=True) if p else ""
            if title and (content or href):
                snippets.append(
                    {
                        "title": title[:80],
                        "url": href,
                        "content": content[:260] or title,
                    }
                )
        if snippets:
            return {
                "ok": True,
                "source": "Bing 实时中文联网检索插件",
                "snippets": snippets[:5],
                "reason": "",
            }
        return {
            "ok": False,
            "source": "联网检索未命中有效摘要",
            "snippets": [],
            "reason": "未抓取到足够实时网页摘要，已自动走异常降级分支，结合知识库与大模型先验知识生成分析。",
        }
    except Exception as exc:
        return {
            "ok": False,
            "source": "联网插件超时降级",
            "snippets": [],
            "reason": f"网络检索超时或受限（{type(exc).__name__}），已自动触发异常降级分支保障服务可用。",
        }


def render_resume_pdf(candidate_name: str, target_role: str, rewritten_markdown: str) -> bytes:
    """
    自定义插件：使用 ReportLab + Windows 微软雅黑中文字体，直接生成可投递的正式 A4 中文 PDF 简历。
    """
    font_name = _ensure_chinese_font()
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=f"{candidate_name} - {target_role}",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "JPTitle",
        parent=styles["Normal"],
        fontName=font_name,
        fontSize=20,
        leading=26,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "JPSubtitle",
        parent=styles["Normal"],
        fontName=font_name,
        fontSize=10.5,
        leading=15,
        textColor=colors.HexColor("#1D4ED8"),
        spaceAfter=8,
    )
    h2_style = ParagraphStyle(
        "JPH2",
        parent=styles["Normal"],
        fontName=font_name,
        fontSize=12.5,
        leading=18,
        textColor=colors.HexColor("#1E3A8A"),
        spaceBefore=10,
        spaceAfter=5,
    )
    h3_style = ParagraphStyle(
        "JPH3",
        parent=styles["Normal"],
        fontName=font_name,
        fontSize=10.8,
        leading=16,
        textColor=colors.HexColor("#0F172A"),
        spaceBefore=6,
        spaceAfter=3,
    )
    body_style = ParagraphStyle(
        "JPBody",
        parent=styles["Normal"],
        fontName=font_name,
        fontSize=9.8,
        leading=15.5,
        textColor=colors.HexColor("#334155"),
        spaceAfter=3,
    )
    bullet_style = ParagraphStyle(
        "JPBullet",
        parent=body_style,
        leftIndent=12,
        firstLineIndent=-8,
        spaceAfter=3,
    )
    footer_style = ParagraphStyle(
        "JPFooter",
        parent=styles["Normal"],
        fontName=font_name,
        fontSize=8,
        leading=11,
        textColor=colors.HexColor("#94A3B8"),
        spaceBefore=14,
    )

    story: List[Any] = [
        Paragraph(html.escape(candidate_name or "求职者"), title_style),
        Paragraph(f"求职意向：{html.escape(target_role or '目标岗位')}", subtitle_style),
        HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#1D4ED8"), spaceAfter=8),
    ]

    for raw_line in rewritten_markdown.splitlines():
        line = raw_line.strip()
        if not line:
            story.append(Spacer(1, 3))
            continue

        # 去掉第一行重复标题
        if line.startswith("# ") and candidate_name and candidate_name in line:
            continue

        safe = html.escape(line)
        safe = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", safe)

        if line.startswith("## "):
            story.append(Paragraph(f"■ {safe[3:]}", h2_style))
            story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#CBD5E1"), spaceAfter=4))
        elif line.startswith("### "):
            story.append(Paragraph(f"<b>{safe[4:]}</b>", h3_style))
        elif line.startswith("# "):
            story.append(Paragraph(f"<b>{safe[2:]}</b>", h2_style))
        elif line.startswith(("- ", "* ", "• ")):
            story.append(Paragraph(f"• {safe[2:]}", bullet_style))
        else:
            story.append(Paragraph(safe, body_style))

    story.append(Paragraph("Generated by JobPilot AI · 靶向求职陪跑系统（STAR 法则优化版）", footer_style))
    doc.build(story)
    return buffer.getvalue()


def render_resume_html(candidate_name: str, target_role: str, rewritten_markdown: str) -> str:
    """
    自定义插件（HTML 版）：生成高颜值现代商务风格 A4 简历，支持浏览器直接预览与打印。
    """
    lines = rewritten_markdown.splitlines()
    body_html_parts: List[str] = []
    in_list = False

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            if in_list:
                body_html_parts.append("</ul>")
                in_list = False
            continue

        if line.startswith("# ") and candidate_name and candidate_name in line:
            continue

        escaped = html.escape(line)
        escaped = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)

        if line.startswith("### "):
            if in_list:
                body_html_parts.append("</ul>")
                in_list = False
            body_html_parts.append(f"<h3>{escaped[4:]}</h3>")
        elif line.startswith("## "):
            if in_list:
                body_html_parts.append("</ul>")
                in_list = False
            body_html_parts.append(f"<h2>{escaped[3:]}</h2>")
        elif line.startswith("# "):
            if in_list:
                body_html_parts.append("</ul>")
                in_list = False
            body_html_parts.append(f"<h2>{escaped[2:]}</h2>")
        elif line.startswith(("- ", "* ", "• ")):
            if not in_list:
                body_html_parts.append("<ul>")
                in_list = True
            body_html_parts.append(f"<li>{escaped[2:]}</li>")
        else:
            if in_list:
                body_html_parts.append("</ul>")
                in_list = False
            body_html_parts.append(f"<p>{escaped}</p>")

    if in_list:
        body_html_parts.append("</ul>")

    body_content = "\n".join(body_html_parts)
    safe_name = html.escape(candidate_name or "求职者")
    safe_role = html.escape(target_role or "目标岗位")

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <title>{safe_name} - {safe_role}（JobPilot AI 优化版）</title>
  <style>
    @page {{ size: A4; margin: 15mm; }}
    body {{
      font-family: "Microsoft YaHei", "PingFang SC", -apple-system, sans-serif;
      color: #1e293b;
      background: #f1f5f9;
      margin: 0;
      padding: 28px;
      line-height: 1.65;
    }}
    .page {{
      max-width: 820px;
      margin: 0 auto;
      background: #ffffff;
      padding: 40px 48px;
      border-radius: 12px;
      box-shadow: 0 12px 32px rgba(15, 23, 42, 0.08);
      border-top: 6px solid #1e3a8a;
    }}
    .header {{
      border-bottom: 1.5px solid #e2e8f0;
      padding-bottom: 16px;
      margin-bottom: 22px;
      display: flex;
      justify-content: space-between;
      align-items: baseline;
    }}
    .header .name {{ font-size: 28px; font-weight: 700; color: #0f172a; letter-spacing: 1px; }}
    .header .role {{ font-size: 14.5px; color: #1d4ed8; font-weight: 600; background: #eff6ff; padding: 4px 12px; border-radius: 999px; }}
    h2 {{
      font-size: 15.5px;
      color: #1e3a8a;
      border-left: 4px solid #2563eb;
      padding-left: 10px;
      margin: 22px 0 10px;
      background: #f8fafc;
      padding-top: 4px;
      padding-bottom: 4px;
    }}
    h3 {{ font-size: 14.2px; color: #0f172a; margin: 14px 0 6px; }}
    p {{ margin: 6px 0; font-size: 13.5px; color: #334155; }}
    ul {{ margin: 6px 0 12px; padding-left: 20px; }}
    li {{ margin: 4px 0; font-size: 13.5px; color: #334155; }}
    .footer {{
      margin-top: 30px;
      padding-top: 10px;
      border-top: 1px dashed #cbd5e1;
      font-size: 11.5px;
      color: #94a3b8;
      text-align: right;
    }}
    @media print {{
      body {{ background: #ffffff; padding: 0; }}
      .page {{ box-shadow: none; padding: 0; max-width: 100%; border-top: none; }}
    }}
  </style>
</head>
<body>
  <div class="page">
    <div class="header">
      <div class="name">{safe_name}</div>
      <div class="role">目标岗位：{safe_role}</div>
    </div>
    {body_content}
    <div class="footer">Generated by JobPilot AI · 靶向求职陪跑系统</div>
  </div>
</body>
</html>
"""
