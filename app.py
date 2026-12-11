from __future__ import annotations

import html
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv

from core.job_matcher import (
    generate_csv_template,
    load_demo_jobs,
    parse_custom_jd_text,
)
from core.llm_client import LLMClient, LLMConfig
from core.rag import LocalKnowledgeBase
from core.tools import parse_jobs_text, parse_jobs_upload, parse_uploaded_file
from core.workflow import JobPilotWorkflow, TraceStep

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

st.set_page_config(
    page_title="JobPilot AI · 智能求职工作台",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- AWS Cloudscape / Lightsail 极简清爽商务样式 ----------
st.markdown(
    """
<style>
  /* 1. 纯净留白画布与居中最大宽度（告别拥挤平铺） */
  .stApp {
    background-color: #FFFFFF;
    color: #0F1419;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
  }
  .main .block-container {
    max-width: 1060px;
    padding-top: 2.2rem;
    padding-bottom: 4.5rem;
    padding-left: 2.5rem;
    padding-right: 2.5rem;
  }

  /* 2. AWS 风格极简浅灰左侧导航栏 */
  section[data-testid="stSidebar"] {
    background-color: #FAFAFA;
    border-right: 1px solid #EAEDED;
    width: 248px !important;
  }
  section[data-testid="stSidebar"] > div {
    padding-top: 1.4rem;
    padding-left: 1rem;
    padding-right: 1rem;
  }
  .nav-brand {
    font-size: 18px;
    font-weight: 700;
    color: #0F1419;
    letter-spacing: -0.2px;
    margin-bottom: 2px;
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .nav-sub {
    font-size: 12px;
    color: #687078;
    margin-bottom: 18px;
  }
  /* 左侧导航栏：纯平一条条 AWS Lightsail 风格（无圆点、无胶囊框） */
  section[data-testid="stSidebar"] .stButton {
    margin-bottom: 2px !important;
  }
  section[data-testid="stSidebar"] .stButton > button {
    border: none !important;
    border-radius: 6px !important;
    box-shadow: none !important;
    justify-content: flex-start !important;
    text-align: left !important;
    padding: 7px 12px !important;
    font-size: 14px !important;
    min-height: 36px !important;
  }
  section[data-testid="stSidebar"] .stButton > button[kind="secondary"],
  section[data-testid="stSidebar"] .stButton > button[data-testid="stBaseButton-secondary"] {
    background-color: transparent !important;
    color: #354150 !important;
    font-weight: 500 !important;
    border: none !important;
  }
  section[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover,
  section[data-testid="stSidebar"] .stButton > button[data-testid="stBaseButton-secondary"]:hover {
    background-color: #EFF2F5 !important;
    color: #0F1419 !important;
  }
  section[data-testid="stSidebar"] .stButton > button[kind="primary"],
  section[data-testid="stSidebar"] .stButton > button[data-testid="stBaseButton-primary"] {
    background-color: #EEF6FC !important;
    color: #0972D3 !important;
    font-weight: 700 !important;
    border: none !important;
    border-left: 3px solid #0972D3 !important;
    border-radius: 0 6px 6px 0 !important;
  }
  section[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover,
  section[data-testid="stSidebar"] .stButton > button[data-testid="stBaseButton-primary"]:hover {
    background-color: #E3F0FB !important;
    color: #0972D3 !important;
  }
  .nav-group-label {
    font-size: 11.5px;
    font-weight: 600;
    color: #7D8998;
    letter-spacing: 0.4px;
    padding: 4px 12px 6px 12px;
    margin-top: 4px;
  }

  /* 3. AWS 风格页面标题区 */
  .page-header {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    padding-bottom: 14px;
    margin-bottom: 22px;
    border-bottom: 1px solid #EAEDED;
  }
  .page-title {
    font-size: 26px;
    font-weight: 700;
    color: #0F1419;
    margin: 0;
    line-height: 1.25;
  }
  .page-desc {
    font-size: 13.5px;
    color: #5F6B7A;
    margin-top: 5px;
  }

  /* 4. AWS Lightsail 风格三列元数据概览卡 */
  .aws-card {
    background: #FFFFFF;
    border: 1px solid #D5DBDB;
    border-radius: 10px;
    padding: 18px 22px;
    margin-bottom: 22px;
  }
  .aws-card-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 18px;
  }
  .aws-kv-label {
    font-size: 12px;
    color: #5F6B7A;
    font-weight: 600;
    margin-bottom: 4px;
  }
  .aws-kv-val {
    font-size: 14px;
    color: #0F1419;
    font-weight: 600;
  }
  .status-green {
    color: #037F0C;
    font-weight: 600;
  }
  .status-amber {
    color: #8D6605;
    font-weight: 600;
  }

  /* 5. AWS 风格柔和提示横幅（复刻截图中的金边浅黄提示条） */
  .aws-notice {
    background: #FFFDF3;
    border: 1px solid #C2A44F;
    border-radius: 10px;
    padding: 14px 18px;
    margin-bottom: 20px;
    font-size: 13.5px;
    color: #354150;
    line-height: 1.6;
  }
  .aws-notice b {
    color: #0F1419;
  }

  /* 6. AWS Cloudscape 胶囊按钮风格（仅作用于主内容区） */
  .main .stButton > button, .main .stDownloadButton > button {
    border-radius: 20px !important;
    font-size: 13.5px !important;
    font-weight: 600 !important;
    padding: 0.42rem 1.15rem !important;
    transition: all 0.15s ease !important;
  }
  .main .stButton > button[kind="secondary"],
  .main .stButton > button[data-testid="stBaseButton-secondary"],
  .main .stDownloadButton > button[kind="secondary"],
  .main .stDownloadButton > button[data-testid="stBaseButton-secondary"] {
    background-color: #FFFFFF !important;
    color: #0972D3 !important;
    border: 1.5px solid #0972D3 !important;
  }
  .main .stButton > button[kind="secondary"]:hover,
  .main .stButton > button[data-testid="stBaseButton-secondary"]:hover,
  .main .stDownloadButton > button[kind="secondary"]:hover,
  .main .stDownloadButton > button[data-testid="stBaseButton-secondary"]:hover {
    background-color: #F2F8FD !important;
    border-color: #033160 !important;
    color: #033160 !important;
  }
  .main .stButton > button[kind="primary"],
  .main .stButton > button[data-testid="stBaseButton-primary"],
  .main .stDownloadButton > button[kind="primary"],
  .main .stDownloadButton > button[data-testid="stBaseButton-primary"] {
    background-color: #0972D3 !important;
    color: #FFFFFF !important;
    border: 1.5px solid #0972D3 !important;
  }
  .main .stButton > button[kind="primary"]:hover,
  .main .stButton > button[data-testid="stBaseButton-primary"]:hover,
  .main .stDownloadButton > button[kind="primary"]:hover,
  .main .stDownloadButton > button[data-testid="stBaseButton-primary"]:hover {
    background-color: #033160 !important;
    border-color: #033160 !important;
  }

  /* 7. 柔和关键词标签与区块标题 */
  .sec-title {
    font-size: 16px;
    font-weight: 700;
    color: #0F1419;
    margin: 18px 0 10px 0;
  }
  .kw-wrap {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin: 6px 0 12px 0;
  }
  .kw-hit {
    background: #F2FBF5;
    color: #037F0C;
    border: 1px solid #B7E4C7;
    padding: 2px 10px;
    border-radius: 14px;
    font-size: 12.5px;
    font-weight: 500;
  }
  .kw-miss {
    background: #FFF5F5;
    color: #B42318;
    border: 1px solid #FECDCA;
    padding: 2px 10px;
    border-radius: 14px;
    font-size: 12.5px;
    font-weight: 500;
  }

  /* 8. 工作流追踪卡片 */
  .trace-row {
    background: #FFFFFF;
    border: 1px solid #EAEDED;
    border-left: 3px solid #0972D3;
    border-radius: 6px;
    padding: 10px 14px;
    margin-bottom: 10px;
    font-size: 13px;
  }
  .trace-row.warn { border-left-color: #B8860B; background: #FFFDF5; }
  .trace-row.blocked { border-left-color: #D91515; background: #FFF5F5; }

  /* 8.5 四象限与排雷徽章 */
  .q-badge {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 14px;
    font-size: 12px;
    font-weight: 600;
  }
  .q-gold { background: #F2FBF5; color: #037F0C; border: 1px solid #B7E4C7; }
  .q-sprint { background: #EEF6FC; color: #0972D3; border: 1px solid #B6D7F2; }
  .q-safe { background: #FFFDF3; color: #8D6605; border: 1px solid #E2C97E; }
  .q-hold { background: #F4F6F8; color: #5F6B7A; border: 1px solid #D5DBDB; }
  .q-risk { background: #FFF5F5; color: #D91515; border: 1px solid #FECDCA; }

  /* 9. 清理默认多余装饰 */
  #MainMenu { visibility: hidden; }
  footer { visibility: hidden; }
  header[data-testid="stHeader"] {
    background-color: rgba(255, 255, 255, 0.92);
    border-bottom: 1px solid #EAEDED;
  }
</style>
""",
    unsafe_allow_html=True,
)

# ---------- 示例场景 ----------
SCENARIOS = {
    "AI / Python 开发岗（校招）": {
        "role": "AI 应用开发工程师（Python）",
        "resume": """林明远 | 应届毕业生 | 目标岗位：AI 应用开发工程师（Python）
联系方式：linmingyuan@example.com | 138-0000-1234
教育背景：华东理工大学 计算机科学与技术 本科（2023.09 - 2027.06）
专业技能：Python、SQL、MySQL、Git、Linux、FastAPI、了解大模型 API 调用
项目经历：
1. 校园二手交易平台（课程项目）：参与后端开发，负责商品发布和用户登录接口，使用 MySQL 存数据。
2. 智能问答小助手（个人项目）：调用大模型 API 做了个简单的网页聊天框，可以回答常见问题。
获奖情况：校级二等奖学金、蓝桥杯省赛二等奖""",
        "jd": """岗位名称：AI 应用开发工程师（Python / 校招）
岗位职责：
1. 负责基于大语言模型（LLM）的多智能体（Agent）工作流设计与 Python 后端开发（FastAPI）；
2. 搭建并优化垂直领域知识库 RAG 向量检索链路，提升召回准确率并降低模型幻觉；
3. 封装外部工具插件与标准 MCP 服务，支持多模态文档解析与业务集成；
4. 保障线上服务稳定性，具备完善的异常处理、超时降级与 MySQL/Redis 性能优化经验。
任职要求：
- 计算机相关专业本科及以上，熟练掌握 Python、SQL、MySQL、Redis、Git；
- 熟悉 Prompt 工程、RAG、Agent 工作流或 MCP 协议者优先；
- 具备扎实的工程落地与问题排查能力。""",
    },
    "互联网产品经理岗（校招）": {
        "role": "AI 产品经理（校招/实习）",
        "resume": """陈思琪 | 应届毕业生 | 目标岗位：AI 产品经理
联系方式：chensiqi@example.com | 139-0000-5678
教育背景：南京大学 信息管理与信息系统 本科（2023.09 - 2027.06）
专业技能：Axure、Figma、Excel、基础 SQL、了解大模型产品与用户调研
实习与项目经历：
1. 某教育科技公司产品实习生：协助产品经理整理用户反馈，画了几个页面的原型图，跟进研发上线。
2. 校园自习室预约小程序：负责需求文档编写，帮同学解决抢座问题。
获奖情况：全国大学生电子商务三创赛省一等奖""",
        "jd": """岗位名称：AI 产品经理（校招）
岗位职责：
1. 负责面向年轻用户的 AI 效率工具产品规划与核心流程设计，输出高质量 PRD 与原型设计（Figma / Axure）；
2. 深度分析核心业务数据，通过 SQL取数、埋点分析与 A/B 测试持续提升用户留存与转化率；
3. 协同算法与研发团队推进大模型功能落地，具备竞品分析与跨部门沟通推动能力。
任职要求：
- 本科及以上学历，具备良好的数据分析、需求分析与商业化思维；
- 有 AI 产品体验深度或完整从 0 到 1 项目复盘经验者优先。""",
    },
}

PRESETS = {
    "DeepSeek（已预置 Key）": ("https://api.deepseek.com/v1", "deepseek-chat", ""),
    "阿里云百炼 (Qwen)": ("https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen-plus", "qwen-vl-max"),
    "智谱 AI (GLM)": ("https://open.bigmodel.cn/api/paas/v4", "glm-4-flash", "glm-4v-flash"),
    "OpenAI": ("https://api.openai.com/v1", "gpt-4o-mini", "gpt-4o-mini"),
    "自定义兼容接口": ("", "", ""),
}

PREF_PRESETS: Dict[str, Dict[str, Any]] = {
    "balanced": {
        "preferred_cities": [],
        "min_salary_k": 12,
        "expected_salary_k": 26,
        "max_overtime_tolerance": "不限",
        "company_types": [],
        "role_categories": [],
        "exclude_flags": ["外包", "驻场", "大小周", "单休", "培训", "销售"],
        "w_salary": 25,
        "w_city": 15,
        "w_stability": 20,
        "w_wlb": 25,
        "w_growth": 15,
        "ability_weight": 0.40,
    },
    "high_salary": {
        "preferred_cities": ["北京", "上海", "深圳", "杭州"],
        "min_salary_k": 24,
        "expected_salary_k": 34,
        "max_overtime_tolerance": "不限",
        "company_types": [],
        "role_categories": [],
        "exclude_flags": ["外包", "驻场", "大小周", "单休", "培训", "销售"],
        "w_salary": 45,
        "w_city": 10,
        "w_stability": 10,
        "w_wlb": 5,
        "w_growth": 30,
        "ability_weight": 0.35,
    },
    "stable_wlb": {
        "preferred_cities": [],
        "min_salary_k": 14,
        "expected_salary_k": 22,
        "max_overtime_tolerance": "仅接受几乎不加班/准点双休",
        "company_types": [],
        "role_categories": [],
        "exclude_flags": ["外包", "驻场", "大小周", "单休", "培训", "销售"],
        "w_salary": 15,
        "w_city": 15,
        "w_stability": 35,
        "w_wlb": 30,
        "w_growth": 5,
        "ability_weight": 0.40,
    },
    "conflict": {
        "preferred_cities": ["成都"],
        "min_salary_k": 35,
        "expected_salary_k": 40,
        "max_overtime_tolerance": "仅接受几乎不加班/准点双休",
        "company_types": ["国企/央企"],
        "role_categories": [],
        "exclude_flags": ["外包", "驻场", "大小周", "单休", "培训", "销售"],
        "w_salary": 35,
        "w_city": 20,
        "w_stability": 25,
        "w_wlb": 20,
        "w_growth": 0,
        "ability_weight": 0.40,
    },
}

NAV_ITEMS = [
    "概览与简历配置",
    "批量岗位海选",
    "简历诊断与重构",
    "企业实时背调",
    "模拟面试间",
    "7 天冲刺计划",
    "系统监控与 MCP",
]

INTENT_TO_NAV = {
    "screen": "批量岗位海选",
    "resume": "简历诊断与重构",
    "company": "企业实时背调",
    "interview": "模拟面试间",
    "roadmap": "7 天冲刺计划",
}


@st.cache_resource
def get_knowledge_base() -> LocalKnowledgeBase:
    return LocalKnowledgeBase(BASE_DIR / "knowledge_base")


def _clean_company_name(raw_company: str) -> str:
    cleaned = re.sub(r"[（(].*?[)）]", "", raw_company or "").strip()
    return cleaned or (raw_company or "").strip()


def _lock_job_and_jump(job: Dict[str, Any]) -> None:
    """全站协同：锁定优选岗位，同步 JD 与企业名并自动跳转至简历诊断页面。"""
    clean_comp = _clean_company_name(str(job.get("company", "")))
    st.session_state["target_role"] = f"{clean_comp} · {job.get('title', '目标岗位')}"
    st.session_state["jd_text"] = str(job.get("jd_text") or job.get("jd") or "")
    st.session_state["company_input_val"] = clean_comp
    st.session_state["selected_job_meta"] = {
        "job_id": job.get("job_id", ""),
        "title": job.get("title", ""),
        "company": job.get("company", ""),
        "clean_company": clean_comp,
        "company_type": job.get("company_type", ""),
        "city": job.get("city", ""),
        "salary_range": f"{job.get('salary_min_k', 0)}-{job.get('salary_max_k', 0)}k × {job.get('salary_months', 14)}薪",
        "overtime_level": job.get("overtime_level", ""),
        "stability_level": job.get("stability_level", ""),
        "composite_score": job.get("composite_score", 0),
        "preference_score": job.get("preference_score", 0),
        "ability_score": job.get("ability_score"),
        "quadrant": job.get("quadrant", ""),
    }
    st.session_state["diagnosis_result"] = None
    st.session_state["company_result"] = None
    st.session_state["roadmap_result"] = None
    st.session_state["interview_active"] = False
    st.session_state["interview_finished"] = False
    st.session_state["interview_round"] = 0
    st.session_state["interview_messages"] = []
    st.session_state["interview_scores"] = None
    st.session_state["interview_rag_hits"] = []
    st.session_state["form_sync_rev"] = int(st.session_state.get("form_sync_rev", 0)) + 1
    prev_traces = list(st.session_state.get("traces", []))
    prev_traces.append(
        TraceStep(
            node="跨页协同联动",
            tech_tag="海选 → 单岗靶向上下文注入",
            status="success",
            detail=f"已锁定「{job.get('company', '')} · {job.get('title', '')}」，自动同步 JD 与企业名并切换至「简历诊断与重构」。",
        )
    )
    st.session_state["traces"] = prev_traces
    st.session_state["nav_page"] = "简历诊断与重构"


def init_session_state() -> None:
    default_sc = SCENARIOS["AI / Python 开发岗（校招）"]
    env_key = os.getenv("OPENAI_API_KEY", "").strip()
    try:
        initial_jobs = load_demo_jobs()
    except Exception:
        initial_jobs = []
    defaults: Dict[str, Any] = {
        "nav_page": "概览与简历配置",
        "demo_mode": not bool(env_key),
        "api_key": env_key,
        "base_url": os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com/v1"),
        "model": os.getenv("OPENAI_MODEL", "deepseek-chat"),
        "vision_model": os.getenv("VISION_MODEL", ""),
        "tavily_key": os.getenv("TAVILY_API_KEY", ""),
        "resume_text": default_sc["resume"],
        "resume_preview_png": None,
        "parse_method": "示例场景：AI / Python 校招",
        "jd_text": default_sc["jd"],
        "target_role": default_sc["role"],
        "company_input_val": "字节跳动",
        "traces": [],
        "mcp_logs": [],
        "intent_hint": None,
        "batch_jobs": initial_jobs,
        "batch_screen_result": None,
        "selected_job_meta": None,
        "pref_config": dict(PREF_PRESETS["balanced"]),
        "pref_rev": 0,
        "form_sync_rev": 0,
        "job_rank_page": 1,
        "job_rank_last_sig": "",
        "diagnosis_result": None,
        "company_result": None,
        "roadmap_result": None,
        "interview_active": False,
        "interview_finished": False,
        "interview_round": 0,
        "interview_max_rounds": 3,
        "interview_messages": [],
        "interview_scores": None,
        "interview_rag_hits": [],
        "tts_enabled": True,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def record_telemetry(traces: List[TraceStep], mcp_logs: List[Dict[str, Any]] | None = None) -> None:
    st.session_state["traces"] = traces
    if mcp_logs is not None:
        st.session_state["mcp_logs"] = mcp_logs


# ---------- 清爽白底 Plotly 图表 ----------
def build_gauge_chart(current_score: int, projected_score: int) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=current_score,
            delta={
                "reference": projected_score,
                "increasing": {"color": "#037F0C"},
                "decreasing": {"color": "#0972D3"},
                "prefix": "距优化目标 ",
                "suffix": " 分",
            },
            title={"text": "人岗综合匹配度", "font": {"size": 14, "color": "#0F1419"}},
            number={"font": {"size": 38, "color": "#0972D3"}, "suffix": "分"},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#B8C2CC"},
                "bar": {"color": "#0972D3", "thickness": 0.25},
                "bgcolor": "#F4F6F8",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 50], "color": "#FDECEC"},
                    {"range": [50, 75], "color": "#FFF7E6"},
                    {"range": [75, 100], "color": "#EAF8EE"},
                ],
                "threshold": {"line": {"color": "#037F0C", "width": 3}, "thickness": 0.78, "value": projected_score},
            },
        )
    )
    fig.update_layout(
        height=245,
        margin=dict(l=20, r=20, t=38, b=8),
        paper_bgcolor="#FFFFFF",
        font={"family": "-apple-system, Microsoft YaHei, sans-serif"},
    )
    return fig


def build_radar_chart(
    current_dims: Dict[str, int],
    projected_dims: Dict[str, int] | None = None,
    title: str = "五维竞争力对比",
) -> go.Figure:
    categories = list(current_dims.keys())
    cur_vals = list(current_dims.values())
    cats_c = categories + [categories[0]]
    cur_c = cur_vals + [cur_vals[0]]

    fig = go.Figure()
    if projected_dims:
        proj_c = [projected_dims[c] for c in categories] + [projected_dims[categories[0]]]
        fig.add_trace(
            go.Scatterpolar(
                r=proj_c,
                theta=cats_c,
                fill="toself",
                name="STAR 重构后预期",
                line=dict(color="#037F0C", width=2, dash="dash"),
                fillcolor="rgba(3, 127, 12, 0.10)",
            )
        )
    fig.add_trace(
        go.Scatterpolar(
            r=cur_c,
            theta=cats_c,
            fill="toself",
            name="当前水平" if projected_dims else "面试表现得分",
            line=dict(color="#0972D3", width=2.2),
            fillcolor="rgba(9, 114, 211, 0.15)",
        )
    )
    fig.update_layout(
        title={"text": title, "font": {"size": 14, "color": "#0F1419"}, "x": 0.5},
        polar=dict(
            bgcolor="#FFFFFF",
            radialaxis=dict(visible=True, range=[0, 100], tickfont={"size": 10}, gridcolor="#EAEDED"),
            angularaxis=dict(tickfont={"size": 11.5, "color": "#354150"}, gridcolor="#EAEDED"),
        ),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5),
        height=275,
        margin=dict(l=30, r=30, t=38, b=36),
        paper_bgcolor="#FFFFFF",
        font={"family": "-apple-system, Microsoft YaHei, sans-serif"},
    )
    return fig


def build_screening_scatter(
    scored_jobs: List[Dict[str, Any]],
    pref_threshold: int = 72,
    ability_threshold: int = 60,
) -> go.Figure:
    quadrant_styles = {
        "🌟 黄金首选岗": ("#037F0C", "circle", 14),
        "🚀 梦想冲刺岗": ("#0972D3", "diamond", 12),
        "🛡️ 稳妥保底岗": ("#B8860B", "square", 12),
        "⚠️ 建议暂缓": ("#8A95A5", "circle-open", 10),
        "🛑 高危排雷": ("#D91515", "x", 12),
    }
    fig = go.Figure()
    for q_name, (color, symbol, size) in quadrant_styles.items():
        subset = [j for j in scored_jobs if j.get("quadrant") == q_name and j.get("ability_score") is not None]
        if not subset:
            continue
        fig.add_trace(
            go.Scatter(
                x=[j["ability_score"] for j in subset],
                y=[j["preference_score"] for j in subset],
                mode="markers+text",
                name=f"{q_name} ({len(subset)})",
                text=[_clean_company_name(j["company"])[:6] for j in subset],
                textposition="top center",
                textfont={"size": 10, "color": "#354150"},
                marker=dict(
                    size=[max(size, j["composite_score"] * 0.28) for j in subset],
                    color=color,
                    symbol=symbol,
                    opacity=0.88,
                    line=dict(width=1.5, color="#FFFFFF"),
                ),
                hovertemplate=(
                    "<b>%{customdata[0]} · %{customdata[1]}</b><br>"
                    "城市：%{customdata[2]} | 薪资：%{customdata[3]}<br>"
                    "能力胜任：%{x} 分 | 意愿契合：%{y} 分<br>"
                    "综合推荐分：<b>%{customdata[4]} 分</b> | 加班：%{customdata[5]}<extra></extra>"
                ),
                customdata=[
                    [
                        j["company"],
                        j["title"],
                        j["city"],
                        f"{j.get('salary_min_k', 0)}-{j.get('salary_max_k', 0)}k×{j.get('salary_months', 14)}薪",
                        j["composite_score"],
                        j.get("overtime_level", "待核实"),
                    ]
                    for j in subset
                ],
            )
        )
    fig.add_vline(x=ability_threshold, line_dash="dot", line_color="#B8C2CC")
    fig.add_hline(y=pref_threshold, line_dash="dot", line_color="#B8C2CC")
    annotations = [
        dict(x=98, y=98, text="🌟 黄金首选区", showarrow=False, font=dict(size=10.5, color="#037F0C"), xanchor="right", yanchor="top"),
        dict(x=18, y=98, text="🚀 梦想冲刺区", showarrow=False, font=dict(size=10.5, color="#0972D3"), xanchor="left", yanchor="top"),
        dict(x=98, y=18, text="🛡️ 稳妥保底区", showarrow=False, font=dict(size=10.5, color="#8D6605"), xanchor="right", yanchor="bottom"),
        dict(x=18, y=18, text="⚠️ 暂缓 / 🛑 排雷", showarrow=False, font=dict(size=10.5, color="#687078"), xanchor="left", yanchor="bottom"),
    ]
    fig.update_layout(
        title={"text": "岗位决策四象限（X: 能力胜任 × Y: 意愿契合）", "font": {"size": 14, "color": "#0F1419"}, "x": 0.5},
        xaxis=dict(title="能力胜任度（分）", range=[15, 102], gridcolor="#F2F3F3"),
        yaxis=dict(title="求职意愿契合度（分）", range=[15, 102], gridcolor="#F2F3F3"),
        annotations=annotations,
        legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="center", x=0.5),
        height=350,
        margin=dict(l=40, r=20, t=38, b=58),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font={"family": "-apple-system, Microsoft YaHei, sans-serif"},
    )
    return fig


def build_screening_bar(scored_jobs: List[Dict[str, Any]], has_resume: bool = True) -> go.Figure:
    top = list(reversed(scored_jobs[:10]))
    def _bar_color(j: Dict[str, Any]) -> str:
        q = str(j.get("quadrant", ""))
        if j.get("is_risk_flagged") or "排雷" in q:
            return "#D91515"
        if "黄金" in q or "高意愿" in q:
            return "#037F0C"
        if "梦想" in q:
            return "#0972D3"
        if "稳妥" in q:
            return "#B8860B"
        return "#8A95A5"

    title_txt = "综合匹配分排行（Top 10）" if has_resume else "纯意愿契合度排行（Top 10）"
    fig = go.Figure(
        go.Bar(
            x=[j["composite_score"] for j in top],
            y=[f"{_clean_company_name(j['company'])[:6]}·{j['title'][:10]}" for j in top],
            orientation="h",
            marker_color=[_bar_color(j) for j in top],
            text=[f"{j['composite_score']}分" for j in top],
            textposition="outside",
        )
    )
    fig.update_layout(
        title={"text": title_txt, "font": {"size": 14, "color": "#0F1419"}, "x": 0.5},
        xaxis=dict(title="综合评分", range=[0, 108], gridcolor="#F2F3F3"),
        yaxis=dict(tickfont={"size": 11.5}),
        height=350,
        margin=dict(l=10, r=35, t=38, b=36),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font={"family": "-apple-system, Microsoft YaHei, sans-serif"},
    )
    return fig


def _quadrant_badge_class(quadrant: str) -> str:
    if "排雷" in quadrant:
        return "q-risk"
    if "黄金" in quadrant or "高意愿" in quadrant:
        return "q-gold"
    if "梦想" in quadrant:
        return "q-sprint"
    if "稳妥" in quadrant:
        return "q-safe"
    return "q-hold"


def _render_aws_job_card(
    job: Dict[str, Any], rank_idx: int, show_violations: bool = False, key_prefix: str = "rank"
) -> None:
    q_label = str(job.get("quadrant", "待评估"))
    q_cls = _quadrant_badge_class(q_label)
    ability_val = job.get("ability_score")
    ability_str = f"{ability_val} 分" if ability_val is not None else "纯意愿"

    with st.container(border=True):
        top_l, top_r = st.columns([3.5, 1.25])
        with top_l:
            st.markdown(
                f"""
                <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:4px;">
                  <span style="background:#0F1419;color:#FFFFFF;padding:2px 8px;border-radius:4px;font-size:11.5px;font-weight:700;">TOP {rank_idx}</span>
                  <span class="q-badge {q_cls}">{html.escape(q_label)}</span>
                  <span style="font-size:15.5px;font-weight:700;color:#0F1419;">{html.escape(str(job.get('title', '')))}</span>
                </div>
                <div style="font-size:13.5px;color:#354150;margin-bottom:4px;">
                  <b>{html.escape(str(job.get('company', '')))}</b>（{html.escape(str(job.get('company_type', '企业')))}） ·
                  {html.escape(str(job.get('city', '')))}（{html.escape(str(job.get('work_mode', '线下坐班')))}） ·
                  <b>{job.get('salary_min_k', 0)}-{job.get('salary_max_k', 0)}k × {job.get('salary_months', 14)}薪</b>
                </div>
                <div style="font-size:12.5px;color:#5F6B7A;">
                  作息：{html.escape(str(job.get('schedule', '')))} |
                  加班评级：<b>{html.escape(str(job.get('overtime_level', '')))}</b>（{job.get('overtime_score', 0)}分） |
                  稳定性：<b>{html.escape(str(job.get('stability_level', '')))}</b>（{job.get('stability_score', 0)}分）
                </div>
                """,
                unsafe_allow_html=True,
            )
        with top_r:
            score_color = "#D91515" if job.get("is_risk_flagged") else "#0972D3"
            st.markdown(
                f"""
                <div style="background:#FAFAFA;border:1px solid #EAEDED;border-radius:8px;padding:8px 10px;text-align:center;">
                  <div style="font-size:11px;color:#5F6B7A;">综合推荐分</div>
                  <div style="font-size:24px;font-weight:700;color:{score_color};line-height:1.15;">{job.get('composite_score', 0)}</div>
                  <div style="font-size:11px;color:#354150;margin-top:3px;">意愿 {job.get('preference_score', 0)} · 能力 {ability_str}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        if job.get("risk_hits"):
            st.error(f"🛑 触发排雷红线（已扣减 {job.get('risk_penalty', 0)} 分）：{'、'.join(job['risk_hits'])}")
        if show_violations and job.get("violated_constraints"):
            st.warning("⚠️ 折中提示（未完全满足硬约束）：" + "；".join(job["violated_constraints"]))

        if job.get("ai_reason"):
            st.caption(f"💡 顾问点评：{job['ai_reason']}")

        dim_scores = job.get("preference_dimensions", {})
        dim_text = " | ".join(f"{k}: **{v}**" for k, v in dim_scores.items())
        st.caption(f"📊 5 维意愿分：{dim_text}")

        with st.expander("查看隐性加班/稳定性推导依据、技能匹配与完整 JD", expanded=False):
            for sig in job.get("jd_signals", []):
                st.markdown(f"- 🔍 {sig}")
            if job.get("matched_keywords") or job.get("missing_keywords"):
                hit_html = "".join(f'<span class="kw-hit">✓ {html.escape(k)}</span>' for k in job.get("matched_keywords", [])[:10]) or "<span style='color:#687078'>暂无</span>"
                miss_html = "".join(f'<span class="kw-miss">✕ {html.escape(k)}</span>' for k in job.get("missing_keywords", [])[:8]) or "<span style='color:#037F0C'>全部覆盖</span>"
                st.markdown(
                    f'<div style="font-size:12.5px;font-weight:700;color:#0F1419;margin-top:6px;">已命中关键词</div><div class="kw-wrap">{hit_html}</div>'
                    f'<div style="font-size:12.5px;font-weight:700;color:#0F1419;">缺失关键词（去改简历可靶向补齐）</div><div class="kw-wrap">{miss_html}</div>',
                    unsafe_allow_html=True,
                )
            st.text_area(
                "岗位 JD 原文",
                value=job.get("jd_text", ""),
                height=120,
                disabled=True,
                key=f"{key_prefix}_jd_{job.get('job_id', rank_idx)}_{rank_idx}",
            )

        if st.button(
            "设为目标并去改简历 →",
            key=f"{key_prefix}_lock_{job.get('job_id', rank_idx)}_{rank_idx}",
            type="primary" if rank_idx == 1 and not job.get("is_risk_flagged") else "secondary",
            use_container_width=True,
        ):
            _lock_job_and_jump(job)
            st.rerun()


def render_speech_button(text: str, key_suffix: str) -> None:
    clean = text.replace("#", "").replace("*", "").replace("`", "").replace("\n", "。").strip()[:400]
    js_text = json.dumps(clean, ensure_ascii=False)
    components.html(
        f"""
        <div style="display:flex;align-items:center;gap:8px;font-family:-apple-system,'Microsoft YaHei',sans-serif;">
          <button onclick="
            window.speechSynthesis.cancel();
            const u = new SpeechSynthesisUtterance({js_text});
            u.lang = 'zh-CN';
            u.rate = 1.05;
            window.speechSynthesis.speak(u);
          " style="background:#FFFFFF;color:#0972D3;border:1.5px solid #0972D3;border-radius:18px;padding:4px 14px;font-size:12.5px;cursor:pointer;font-weight:600;">
            🔊 语音播报问题
          </button>
          <button onclick="window.speechSynthesis.cancel();" style="background:#FAFAFA;color:#5F6B7A;border:1px solid #D5DBDB;border-radius:18px;padding:4px 12px;font-size:12px;cursor:pointer;">
            ⏹ 停止
          </button>
        </div>
        """,
        height=40,
    )


def build_workflow(kb: LocalKnowledgeBase) -> tuple[JobPilotWorkflow, bool]:
    cfg = LLMConfig(
        api_key=st.session_state["api_key"],
        base_url=st.session_state["base_url"],
        model=st.session_state["model"],
        vision_model=st.session_state["vision_model"],
        demo_mode=st.session_state["demo_mode"],
    )
    llm_client = LLMClient(cfg)
    return JobPilotWorkflow(llm=llm_client, kb=kb, tavily_key=st.session_state["tavily_key"]), llm_client.is_live


def render_sidebar(kb: LocalKnowledgeBase, is_live: bool) -> str:
    with st.sidebar:
        st.markdown('<div class="nav-brand">🎯 JobPilot AI</div>', unsafe_allow_html=True)
        st.markdown('<div class="nav-sub">智能靶向求职工作台 · V2.5</div>', unsafe_allow_html=True)

        current = st.session_state["nav_page"]
        st.markdown('<div class="nav-group-label">求职工作流</div>', unsafe_allow_html=True)
        for item in NAV_ITEMS[:6]:
            btn_type = "primary" if item == current else "secondary"
            if st.button(item, key=f"nav_{item}", type=btn_type, use_container_width=True):
                st.session_state["nav_page"] = item
                st.rerun()

        st.divider()
        st.markdown('<div class="nav-group-label">监控与配置</div>', unsafe_allow_html=True)
        sys_item = NAV_ITEMS[6]
        if st.button(
            sys_item,
            key=f"nav_{sys_item}",
            type="primary" if sys_item == current else "secondary",
            use_container_width=True,
        ):
            st.session_state["nav_page"] = sys_item
            st.rerun()

        st.divider()

        # 简洁运行模式切换（不喧宾夺主）
        use_live = st.toggle(
            "DeepSeek 真实引擎",
            value=not st.session_state["demo_mode"],
            help="关闭后立即切换为离线演示模式，防答辩断网",
        )
        st.session_state["demo_mode"] = not use_live

        if is_live:
            st.markdown(f'<div style="font-size:12.5px;color:#037F0C;font-weight:600;">● Running · {st.session_state["model"]}</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div style="font-size:12.5px;color:#8D6605;font-weight:600;">● 离线演示模式就绪</div>', unsafe_allow_html=True)

        st.caption(f"知识库：{len(kb.chunks)} 向量切片 · MCP：5 工具")
        if st.session_state.get("traces"):
            st.caption(f"最近工作流：{len(st.session_state['traces'])} 个节点已执行")

    return st.session_state["nav_page"]


def render_context_summary_card(kb: LocalKnowledgeBase, is_live: bool) -> None:
    """仿 AWS Lightsail 实例概览卡：清爽三列展示当前简历、锁定岗位与系统状态。"""
    resume_raw = st.session_state["resume_text"].strip()
    if "[非简历图片" in resume_raw:
        resume_status = '<span style="color:#D91515;font-weight:600;">⚠ 异常图像（待拦截测试）</span>'
    elif len(resume_raw) < 40:
        resume_status = '<span class="status-amber">待补充简历</span>'
    else:
        first_line = resume_raw.splitlines()[0][:22]
        resume_status = f'{first_line} <span class="status-green">✓</span>'

    engine_html = (
        f'<span class="status-green">● Running ({st.session_state["model"]})</span>'
        if is_live
        else '<span class="status-amber">● Demo Mode</span>'
    )
    st.markdown(
        f"""
        <div class="aws-card">
          <div class="aws-card-grid">
            <div>
              <div class="aws-kv-label">当前简历档案</div>
              <div class="aws-kv-val">{resume_status}</div>
            </div>
            <div>
              <div class="aws-kv-label">当前目标岗位</div>
              <div class="aws-kv-val">{st.session_state['target_role']}</div>
            </div>
            <div>
              <div class="aws-kv-label">引擎与工具状态</div>
              <div class="aws-kv-val">{engine_html} · RAG {len(kb.chunks)}片 · MCP 5工具</div>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, desc: str) -> None:
    st.markdown(
        f"""
        <div class="page-header">
          <div>
            <div class="page-title">{title}</div>
            <div class="page-desc">{desc}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==================== 页面 1：概览与简历配置 ====================
def page_overview(workflow: JobPilotWorkflow, kb: LocalKnowledgeBase, is_live: bool) -> None:
    render_page_header(
        "概览与简历配置",
        "在此上传简历与目标岗位 JD，或输入一句话通过意图识别自动跳转对应智能体工作区。",
    )
    render_context_summary_card(kb, is_live)

    # 柔和的 AWS 风格意图分流卡片
    with st.container(border=True):
        c1, c2 = st.columns([4.4, 1.3])
        cmd = c1.text_input(
            "自然语言意图识别",
            placeholder="输入你的求职诉求，例如：“帮我从 10 个岗位里挑出最值得投的” / “帮我改简历导出 PDF” / “背调字节跳动”",
            label_visibility="collapsed",
        )
        if c2.button("意图识别跳转", type="primary", use_container_width=True):
            res = workflow.classify_intent(cmd)
            st.session_state["intent_hint"] = res
            record_telemetry(
                [
                    TraceStep(
                        node="自然语言意图识别节点",
                        tech_tag="意图识别 + 条件路由",
                        status="success",
                        detail=f"识别结果：{res.get('label')}（置信度 {int(float(res.get('confidence', 0.92))*100)}%）",
                    )
                ]
            )
            target_nav = INTENT_TO_NAV.get(res.get("intent", ""), "概览与简历配置")
            if res.get("company_name"):
                st.session_state["company_input_val"] = res["company_name"]
            st.session_state["nav_page"] = target_nav
            st.rerun()

    st.write("")

    # 场景快捷切换按钮行（AWS 胶囊按钮风格）
    sync_rev = int(st.session_state.get("form_sync_rev", 0))
    st.markdown('<div class="sec-title">快速载入场景或异常测试</div>', unsafe_allow_html=True)
    b1, b2, b3, b4 = st.columns([1.3, 1.3, 1.3, 1.1])
    if b1.button("AI / Python 校招示例", use_container_width=True):
        sc = SCENARIOS["AI / Python 开发岗（校招）"]
        st.session_state["resume_text"] = sc["resume"]
        st.session_state["jd_text"] = sc["jd"]
        st.session_state["target_role"] = sc["role"]
        st.session_state["resume_preview_png"] = None
        st.session_state["parse_method"] = "示例场景：AI / Python 校招"
        st.session_state["selected_job_meta"] = None
        st.session_state["form_sync_rev"] = sync_rev + 1
        st.rerun()
    if b2.button("产品经理校招示例", use_container_width=True):
        sc = SCENARIOS["互联网产品经理岗（校招）"]
        st.session_state["resume_text"] = sc["resume"]
        st.session_state["jd_text"] = sc["jd"]
        st.session_state["target_role"] = sc["role"]
        st.session_state["resume_preview_png"] = None
        st.session_state["parse_method"] = "示例场景：互联网产品经理"
        st.session_state["selected_job_meta"] = None
        st.session_state["form_sync_rev"] = sync_rev + 1
        st.rerun()
    if b3.button("模拟异常：非简历图片", use_container_width=True):
        st.session_state["resume_text"] = "[非简历图片：视觉通道检测白底文档占比仅 8%，判定为风景图像]"
        st.session_state["resume_preview_png"] = None
        st.session_state["parse_method"] = "多模态异常鉴伪测试"
        st.session_state["form_sync_rev"] = sync_rev + 1
        st.rerun()
    if b4.button("去海选岗位 →", type="primary", use_container_width=True):
        st.session_state["nav_page"] = "批量岗位海选"
        st.rerun()

    st.write("")

    # 干净的两栏资料表单
    col_l, col_r = st.columns(2, gap="large")
    with col_l:
        with st.container(border=True):
            st.markdown("##### 个人简历（支持多模态解析）")
            uploaded = st.file_uploader(
                "上传 PDF / PNG / JPG / TXT 简历",
                type=["pdf", "png", "jpg", "jpeg", "webp", "txt", "md"],
            )
            if uploaded is not None:
                raw_bytes = uploaded.getvalue()
                file_sig = f"{uploaded.name}:{len(raw_bytes)}"
                if st.session_state.get("last_uploaded_sig") != file_sig:
                    extracted, method, err, preview_png = parse_uploaded_file(
                        uploaded.name, raw_bytes, workflow.llm
                    )
                    st.session_state["last_uploaded_sig"] = file_sig
                    st.session_state["resume_preview_png"] = preview_png
                    if err:
                        st.error(f"解析异常：{err}")
                    else:
                        st.session_state["resume_text"] = extracted
                        st.session_state["parse_method"] = method
                        st.session_state["form_sync_rev"] = sync_rev + 1
                        st.success(f"解析完成：{method}")

            if st.session_state.get("resume_preview_png"):
                with st.expander("查看多模态文件渲染预览", expanded=False):
                    st.image(st.session_state["resume_preview_png"], caption=st.session_state["parse_method"], width=300)

            st.session_state["resume_text"] = st.text_area(
                f"简历正文（来源：{st.session_state['parse_method']}）",
                value=st.session_state["resume_text"],
                height=240,
                key=f"overview_resume_area_{sync_rev}",
            )

    with col_r:
        with st.container(border=True):
            st.markdown("##### 目标岗位 JD")
            st.session_state["target_role"] = st.text_input(
                "目标岗位名称",
                value=st.session_state["target_role"],
                key=f"overview_role_input_{sync_rev}",
            )
            st.session_state["jd_text"] = st.text_area(
                "岗位职责与任职要求",
                value=st.session_state["jd_text"],
                height=262,
                key=f"overview_jd_area_{sync_rev}",
            )


# ==================== 页面 2：批量岗位海选 ====================
def page_batch_screening(workflow: JobPilotWorkflow, kb: LocalKnowledgeBase, is_live: bool) -> None:
    render_page_header(
        "批量岗位海选与意愿选岗（第一部分）",
        "支持 5 维求职意愿自定义权重、隐性加班/稳定性推断、高危排雷拦截与四象限决策，一键锁定跳转靶向冲刺。",
    )
    render_context_summary_card(kb, is_live)

    # 4 个意愿预设快捷胶囊
    p_btns = st.columns(4)
    if p_btns[0].button("⚖️ 均衡发展型", use_container_width=True):
        st.session_state["pref_config"] = dict(PREF_PRESETS["balanced"])
        st.session_state["pref_rev"] = int(st.session_state.get("pref_rev", 0)) + 1
        st.rerun()
    if p_btns[1].button("💰 高薪冲刺型", use_container_width=True):
        st.session_state["pref_config"] = dict(PREF_PRESETS["high_salary"])
        st.session_state["pref_rev"] = int(st.session_state.get("pref_rev", 0)) + 1
        st.rerun()
    if p_btns[2].button("🏡 稳定 WLB 型", use_container_width=True):
        st.session_state["pref_config"] = dict(PREF_PRESETS["stable_wlb"])
        st.session_state["pref_rev"] = int(st.session_state.get("pref_rev", 0)) + 1
        st.rerun()
    if p_btns[3].button("🛑 模拟冲突：苛刻意愿", use_container_width=True):
        st.session_state["pref_config"] = dict(PREF_PRESETS["conflict"])
        st.session_state["pref_rev"] = int(st.session_state.get("pref_rev", 0)) + 1
        st.rerun()

    st.write("")
    loaded_jobs: List[Dict[str, Any]] = st.session_state.get("batch_jobs", [])
    all_cities = sorted({str(j.get("city", "")).strip() for j in loaded_jobs if j.get("city")}) or ["北京", "上海", "深圳", "杭州", "南京", "苏州", "成都"]
    all_comp_types = sorted({str(j.get("company_type", "")).strip() for j in loaded_jobs if j.get("company_type")}) or ["国企/央企", "银行/金融科技", "外企研发中心", "上市行业软件", "互联网大厂", "AI 独角兽", "创业公司"]
    all_role_cats = sorted({str(j.get("role_category", "")).strip() for j in loaded_jobs if j.get("role_category")})

    pref_cfg = st.session_state.get("pref_config", PREF_PRESETS["balanced"])
    prev = int(st.session_state.get("pref_rev", 0))

    cfg_l, cfg_r = st.columns(2, gap="large")
    with cfg_l:
        with st.container(border=True):
            st.markdown("##### 1. 硬性底线约束 & 排雷红线")
            default_cities = [c for c in pref_cfg.get("preferred_cities", []) if c in all_cities]
            preferred_cities = st.multiselect(
                "期望工作城市（留空表示不限城市）",
                options=all_cities,
                default=default_cities,
                key=f"bs_cities_{prev}",
            )
            sc1, sc2 = st.columns(2)
            min_salary_k = sc1.slider(
                "最低可接受月薪上限 (K)",
                0, 40, int(pref_cfg.get("min_salary_k", 14)), 2,
                key=f"bs_min_sal_{prev}",
            )
            expected_salary_k = sc2.slider(
                "理想目标月薪 (K)",
                10, 45, int(pref_cfg.get("expected_salary_k", 26)), 2,
                key=f"bs_exp_sal_{prev}",
            )
            tol_options = ["不限", "拒绝高强度加班", "仅接受几乎不加班/准点双休"]
            cur_tol = pref_cfg.get("max_overtime_tolerance", "不限")
            tol_idx = tol_options.index(cur_tol) if cur_tol in tol_options else 0
            max_overtime_tolerance = st.radio(
                "加班容忍度底线",
                options=tol_options,
                index=tol_idx,
                horizontal=True,
                key=f"bs_tol_{prev}",
            )
            default_comps = [c for c in pref_cfg.get("company_types", []) if c in all_comp_types]
            company_types = st.multiselect(
                "偏好企业性质（留空表示不限）",
                options=all_comp_types,
                default=default_comps,
                key=f"bs_comp_{prev}",
            )
            role_categories = st.multiselect(
                "目标岗位方向（留空表示全方向对比）",
                options=all_role_cats,
                default=[r for r in pref_cfg.get("role_categories", []) if r in all_role_cats],
                key=f"bs_role_{prev}",
            )
            exclude_options = ["外包", "驻场", "大小周", "单休", "培训", "销售", "无底薪"]
            exclude_flags = st.multiselect(
                "排雷红线（命中自动扣分并标红）",
                options=exclude_options,
                default=[f for f in pref_cfg.get("exclude_flags", ["外包", "驻场", "大小周", "单休", "培训", "销售"]) if f in exclude_options],
                key=f"bs_flags_{prev}",
            )

    with cfg_r:
        with st.container(border=True):
            st.markdown("##### 2. 五维求职意愿权重 & 能力配比")
            w_salary = st.slider("💰 薪资待遇权重", 0, 100, int(pref_cfg.get("w_salary", 25)), key=f"bs_wsal_{prev}")
            w_city = st.slider("📍 工作地点权重", 0, 100, int(pref_cfg.get("w_city", 15)), key=f"bs_wcity_{prev}")
            w_stability = st.slider("🛡️ 平台稳定性权重", 0, 100, int(pref_cfg.get("w_stability", 20)), key=f"bs_wstab_{prev}")
            w_wlb = st.slider("🕒 工作时间与少加班（WLB）权重", 0, 100, int(pref_cfg.get("w_wlb", 25)), key=f"bs_wwlb_{prev}")
            w_growth = st.slider("🚀 成长空间与履历含金量权重", 0, 100, int(pref_cfg.get("w_growth", 15)), key=f"bs_wgrow_{prev}")

            w_sum = max(1, w_salary + w_city + w_stability + w_wlb + w_growth)
            st.caption(
                f"当前权重占比：薪资 `{int(round(w_salary/w_sum*100))}%` · 地点 `{int(round(w_city/w_sum*100))}%` · "
                f"稳定性 `{int(round(w_stability/w_sum*100))}%` · WLB `{int(round(w_wlb/w_sum*100))}%` · 成长 `{int(round(w_growth/w_sum*100))}%`"
            )
            ability_pct = st.slider(
                "综合排序中「简历能力胜任度」占比 (%)",
                0, 80, int(round(float(pref_cfg.get("ability_weight", 0.40)) * 100)), 5,
                help="默认 40% 简历能力 + 60% 求职意愿；设为 0% 则纯按意愿排序。",
                key=f"bs_wabil_{prev}",
            )

    current_prefs = {
        "preferred_cities": preferred_cities,
        "min_salary_k": min_salary_k,
        "expected_salary_k": expected_salary_k,
        "max_overtime_tolerance": max_overtime_tolerance,
        "company_types": company_types,
        "role_categories": role_categories,
        "exclude_flags": exclude_flags,
        "w_salary": w_salary,
        "w_city": w_city,
        "w_stability": w_stability,
        "w_wlb": w_wlb,
        "w_growth": w_growth,
        "ability_weight": ability_pct / 100.0,
    }
    st.session_state["pref_config"] = current_prefs

    with st.expander(f"3. 候选岗位池管理（当前共 {len(loaded_jobs)} 个岗位 · 支持切换 22 岗 / 10 岗示例、CSV 导入与粘贴）", expanded=False):
        sw_c1, sw_c2, sw_c3 = st.columns(3)
        if sw_c1.button("加载 22 岗融合演示池（推荐）", use_container_width=True):
            st.session_state["batch_jobs"] = load_demo_jobs()
            st.session_state["batch_screen_result"] = None
            st.success("已恢复 22 个多元校招岗位（含 2 个排雷测试岗）。")
            st.rerun()
        if sw_c2.button("加载 10 岗精简示例 CSV", use_container_width=True):
            sample_csv = BASE_DIR / "samples" / "示例岗位池_10个校招岗位.csv"
            parsed_jobs, j_err = parse_jobs_upload(sample_csv.name, sample_csv.read_bytes())
            if not j_err:
                st.session_state["batch_jobs"] = parsed_jobs
                st.session_state["batch_screen_result"] = None
                st.success(f"已载入 {len(parsed_jobs)} 个示例岗位。")
                st.rerun()
        sw_c3.download_button(
            "下载标准导入 CSV 模板",
            data=generate_csv_template().encode("utf-8"),
            file_name="JobPilot_岗位导入模板.csv",
            mime="text/csv",
            use_container_width=True,
        )

        if loaded_jobs:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "编号": j.get("job_id"),
                            "公司": j.get("company"),
                            "岗位名称": j.get("title"),
                            "性质": j.get("company_type", "企业"),
                            "城市": j.get("city"),
                            "薪资": f"{j.get('salary_min_k', 0)}-{j.get('salary_max_k', 0)}k×{j.get('salary_months', 14)}",
                            "加班评级": j.get("overtime_level", ""),
                            "稳定性": j.get("stability_level", ""),
                        }
                        for j in loaded_jobs
                    ]
                ),
                use_container_width=True,
                hide_index=True,
                height=210,
            )

        up_c1, up_c2 = st.columns(2, gap="large")
        with up_c1:
            jobs_file = st.file_uploader(
                "上传自定义 CSV 岗位表或分段 TXT",
                type=["csv", "txt", "md"],
                key="batch_jobs_uploader",
            )
            if jobs_file is not None:
                parsed_jobs, j_err = parse_jobs_upload(jobs_file.name, jobs_file.getvalue())
                if j_err:
                    st.error(j_err)
                else:
                    st.info(f"已解析 `{jobs_file.name}` 中 **{len(parsed_jobs)}** 个岗位：")
                    ib1, ib2 = st.columns(2)
                    if ib1.button("➕ 追加到当前岗位池", use_container_width=True):
                        st.session_state["batch_jobs"] = loaded_jobs + parsed_jobs
                        st.session_state["batch_screen_result"] = None
                        st.rerun()
                    if ib2.button("🔄 替换当前岗位池", use_container_width=True):
                        st.session_state["batch_jobs"] = parsed_jobs
                        st.session_state["batch_screen_result"] = None
                        st.rerun()

        with up_c2:
            raw_paste = st.text_area("或粘贴多段岗位文本（用 --- 分隔，首行：公司 | 岗位 | 城市 | 薪资）", height=105)
            if st.button("解析粘贴文本并替换岗位池", use_container_width=True):
                parsed_jobs, j_err = parse_jobs_text(raw_paste)
                if j_err:
                    st.error(j_err)
                else:
                    st.session_state["batch_jobs"] = parsed_jobs
                    st.session_state["batch_screen_result"] = None
                    st.success(f"已解析 {len(parsed_jobs)} 个岗位。")
                    st.rerun()

    st.write("")
    if st.button("开始批量岗位智能海选", type="primary"):
        if not st.session_state.get("batch_jobs"):
            st.warning("当前岗位池为空，请先在上方「3. 候选岗位池管理」加载演示岗位或导入自定义岗位。")
        elif "[非简历图片" in st.session_state.get("resume_text", ""):
            val = workflow.validate_inputs(
                st.session_state["resume_text"], st.session_state["jd_text"], require_jd=False
            )
            record_telemetry(val.traces)
            st.session_state["batch_screen_result"] = None
            st.error(f"触发异常拦截分支 [{val.error_type}]：{val.message}")
        else:
            with st.status("MCP 循环批处理引擎正在筛选岗位...", expanded=True) as status:
                st.write(f"正在循环遍历 {len(st.session_state['batch_jobs'])} 个岗位执行硬过滤、5 维意愿打分与排雷...")
                s_res = workflow.run_batch_job_screening(
                    st.session_state["resume_text"], st.session_state["batch_jobs"], current_prefs
                )
                status.update(label="批量岗位海选与四象限评估已完成", state="complete")
            record_telemetry(s_res["traces"], s_res["mcp_logs"])
            st.session_state["batch_screen_result"] = s_res
            st.session_state["job_rank_page"] = 1
            st.rerun()

    s_res = st.session_state.get("batch_screen_result")
    if not s_res:
        return

    st.divider()
    ranking = s_res["ranking"]
    q_counts = ranking["quadrant_counts"]

    if not ranking["has_resume"]:
        st.info("当前未检测到完整简历文本，本次已自动降级为 **100% 纯意愿打分模式**；补充简历后即可解锁四象限散点图。")

    if ranking["zero_match"]:
        st.error(
            f"🛑 **触发意愿冲突异常处理分支**：在全部 **{ranking['total_jobs']}** 个岗位中，同时满足当前所有硬性底线的岗位为 **0 个**。"
        )
        b_col, s_col = st.columns(2, gap="large")
        with b_col:
            with st.container(border=True):
                st.markdown("##### 📊 各硬约束淘汰统计")
                for k, cnt in ranking["bottlenecks"].items():
                    if cnt > 0:
                        st.markdown(f"- **{k}**：淘汰了 `{cnt}` 个岗位")
        with s_col:
            with st.container(border=True):
                st.markdown("##### 💡 Pareto 冲突放宽建议")
                for tip in ranking["relaxation_suggestions"]:
                    st.markdown(f"- {tip}")

        st.markdown(
            f'<div class="aws-notice"><b>海选决策顾问冲突诊断</b><br/>{s_res["executive_summary"]}</div>',
            unsafe_allow_html=True,
        )
        st.markdown('<div class="sec-title">折中备选推荐（Top 3 最接近您意愿的岗位）</div>', unsafe_allow_html=True)
        for idx, job in enumerate(ranking["relaxed_candidates"], start=1):
            _render_aws_job_card(job, idx, show_violations=True, key_prefix="relaxed")
        return

    scored_jobs = ranking["scored_jobs"]
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("通过硬筛选", f"{ranking['passed_count']} / {ranking['total_jobs']}")
    k2.metric("🌟 黄金首选", f"{q_counts.get('🌟 黄金首选岗', 0)} 岗")
    k3.metric("🚀 梦想冲刺", f"{q_counts.get('🚀 梦想冲刺岗', 0)} 岗")
    k4.metric("🛡️ 稳妥保底", f"{q_counts.get('🛡️ 稳妥保底岗', 0)} 岗")
    k5.metric("🛑 排雷拦截", f"{ranking.get('risk_count', 0)} 岗")

    tips_md = "\n".join(f"- {t}" for t in s_res.get("decision_tips", []))
    alerts_md = "\n".join(f"- {a}" for a in s_res.get("risk_alerts", []))
    st.markdown(
        f'<div class="aws-notice"><b>海选决策顾问总评</b><br/>{s_res["executive_summary"]}</div>',
        unsafe_allow_html=True,
    )
    with st.expander("展开顾问策略建议、避坑提醒与 RAG 引用证据", expanded=False):
        ad_l, ad_r = st.columns(2)
        with ad_l:
            st.markdown("**🎯 投递优先级建议**")
            st.markdown(tips_md)
        with ad_r:
            st.markdown("**⚠️ 隐性风险与谈薪提醒**")
            st.markdown(alerts_md)
        for hit in s_res.get("rag_hits", []):
            st.caption(f"📚 `{hit.chunk.chunk_id}` · {hit.chunk.title}（余弦相似度 `{hit.score}`）：{hit.chunk.content[:220]}...")

    thresholds = ranking.get("thresholds", {"preference": 72, "ability": 60})
    g1, g2 = st.columns(2, gap="medium")
    with g1:
        with st.container(border=True):
            if ranking["has_resume"]:
                st.plotly_chart(
                    build_screening_scatter(
                        scored_jobs,
                        pref_threshold=int(thresholds.get("preference", 72)),
                        ability_threshold=int(thresholds.get("ability", 60)),
                    ),
                    use_container_width=True,
                )
            else:
                st.info("补充完整简历后，此处将显示「能力胜任 × 意愿契合」四象限决策图。")
    with g2:
        with st.container(border=True):
            st.plotly_chart(build_screening_bar(scored_jobs, has_resume=ranking["has_resume"]), use_container_width=True)

    # ---------- 5 条一页分页排行榜 + 导出 CSV ----------
    st.markdown('<div class="sec-title">岗位匹配度排行（每页 5 条 · 点击即可一键锁定并去改简历）</div>', unsafe_allow_html=True)
    export_df = pd.DataFrame(
        [
            {
                "象限分级": j["quadrant"],
                "综合推荐分": j["composite_score"],
                "意愿契合分": j["preference_score"],
                "能力胜任分": j.get("ability_score") if j.get("ability_score") is not None else "-",
                "公司": j["company"],
                "企业性质": j.get("company_type", ""),
                "岗位名称": j["title"],
                "城市": j["city"],
                "薪资": f"{j.get('salary_min_k', 0)}-{j.get('salary_max_k', 0)}k×{j.get('salary_months', 14)}",
                "加班评级": j.get("overtime_level", ""),
                "稳定性": j.get("stability_level", ""),
                "排雷预警": "、".join(j.get("risk_hits", [])) or "无",
                "AI 推荐 / 劝退理由": j.get("ai_reason", ""),
            }
            for j in scored_jobs
        ]
    )

    sc_l, sc_m, sc_r = st.columns([1.6, 1.5, 1.0])
    sort_by = sc_l.selectbox(
        "排序方式",
        ["综合匹配分（推荐）", "意愿契合度优先", "简历能力胜任度优先", "薪资上限由高到低"],
        key="aws_job_sort",
    )
    quad_options = ["全部象限"] + [
        q for q in ("🌟 黄金首选岗", "🚀 梦想冲刺岗", "🛡️ 稳妥保底岗", "⚠️ 建议暂缓", "🛑 高危排雷")
        if any(j.get("quadrant") == q for j in scored_jobs)
    ]
    quad_filter = sc_m.selectbox("按象限 / 排雷筛选", quad_options, key="aws_job_quad")
    sc_r.write("")
    sc_r.write("")
    sc_r.download_button(
        "导出海选 CSV",
        data=export_df.to_csv(index=False).encode("utf-8-sig"),
        file_name="JobPilot_岗位海选结果.csv",
        mime="text/csv",
        use_container_width=True,
    )

    sorted_list = list(scored_jobs)
    if sort_by == "意愿契合度优先":
        sorted_list.sort(key=lambda x: (not x.get("is_risk_flagged"), x["preference_score"], x["composite_score"]), reverse=True)
    elif sort_by == "简历能力胜任度优先":
        sorted_list.sort(key=lambda x: (not x.get("is_risk_flagged"), x.get("ability_score") or 0, x["composite_score"]), reverse=True)
    elif sort_by == "薪资上限由高到低":
        sorted_list.sort(key=lambda x: (x.get("salary_max_k", 0), x["composite_score"]), reverse=True)

    filtered_list = [j for j in sorted_list if quad_filter == "全部象限" or j.get("quadrant") == quad_filter]

    page_size = 5
    total_filtered = len(filtered_list)
    total_pages = max(1, (total_filtered + page_size - 1) // page_size)
    top_id = scored_jobs[0].get("job_id", "") if scored_jobs else ""
    rank_sig = f"{len(scored_jobs)}:{sort_by}:{quad_filter}:{top_id}"
    if st.session_state.get("job_rank_last_sig") != rank_sig:
        st.session_state["job_rank_page"] = 1
        st.session_state["job_rank_last_sig"] = rank_sig

    cur_page = max(1, min(total_pages, int(st.session_state.get("job_rank_page", 1))))
    st.session_state["job_rank_page"] = cur_page
    start_idx = (cur_page - 1) * page_size
    end_idx = min(total_filtered, start_idx + page_size)

    for offset, job in enumerate(filtered_list[start_idx:end_idx]):
        _render_aws_job_card(job, start_idx + offset + 1, show_violations=False, key_prefix="passed")

    if total_pages > 1:
        pg_l, pg_m, pg_r = st.columns([1, 2, 1])
        if pg_l.button("⬅️ 上一页", disabled=(cur_page <= 1), use_container_width=True, key="aws_page_prev"):
            st.session_state["job_rank_page"] = cur_page - 1
            st.rerun()
        pg_m.markdown(
            f"<div style='text-align:center;padding-top:8px;font-size:13.5px;color:#354150;'>"
            f"第 <b>{cur_page}</b> / <b>{total_pages}</b> 页（显示第 {start_idx + 1}~{end_idx} 条，共 {total_filtered} 个岗位）"
            f"</div>",
            unsafe_allow_html=True,
        )
        if pg_r.button("下一页 ➡️", disabled=(cur_page >= total_pages), use_container_width=True, key="aws_page_next"):
            st.session_state["job_rank_page"] = cur_page + 1
            st.rerun()
    else:
        st.caption(f"共 {total_filtered} 个岗位（当前已全部展示）")


# ==================== 页面 3：简历诊断与重构 ====================
def page_resume_diagnosis(workflow: JobPilotWorkflow, kb: LocalKnowledgeBase, is_live: bool) -> None:
    render_page_header(
        "简历诊断与 STAR 重构",
        "基于 Python 量化算分、本地向量 RAG 与子智能体 A，输出对比雷达图、STAR 改写与正式 A4 中文 PDF。",
    )
    render_context_summary_card(kb, is_live)

    locked_meta = st.session_state.get("selected_job_meta")
    if locked_meta:
        st.markdown(
            f'<div class="aws-notice"><b>🔗 已锁定来自海选的优选岗位</b>：{html.escape(str(locked_meta["company"]))} · {html.escape(str(locked_meta["title"]))}'
            f'（{html.escape(str(locked_meta["city"]))} | {html.escape(str(locked_meta["salary_range"]))} | 加班：{html.escape(str(locked_meta["overtime_level"]))} | 稳定性：{html.escape(str(locked_meta["stability_level"]))}）</div>',
            unsafe_allow_html=True,
        )

    c_btn1, c_btn2, _ = st.columns([1.4, 1.2, 2.4])
    if c_btn1.button("启动靶向诊断与重构", type="primary", use_container_width=True):
        val = workflow.validate_inputs(
            st.session_state["resume_text"], st.session_state["jd_text"], require_jd=True
        )
        if not val.valid:
            record_telemetry(val.traces)
            st.session_state["diagnosis_result"] = None
            st.error(f"触发异常拦截分支 [{val.error_type}]：{val.message}")
        else:
            with st.status("正在执行靶向诊断、RAG 检索与 PDF 渲染...", expanded=True) as status:
                res = workflow.run_resume_diagnosis(
                    st.session_state["resume_text"],
                    st.session_state["jd_text"],
                    st.session_state["target_role"],
                )
                status.update(label="诊断重构与中文 PDF 生成完成", state="complete")
            record_telemetry(val.traces + res["traces"], res["mcp_logs"])
            st.session_state["diagnosis_result"] = res
            st.rerun()

    if c_btn2.button("修改简历 / JD", use_container_width=True):
        st.session_state["nav_page"] = "概览与简历配置"
        st.rerun()

    res = st.session_state.get("diagnosis_result")
    if res:
        metrics = res["metrics"]
        diag = res["diagnosis"]

        st.write("")
        ats_verdict = diag.get("ats_verdict") or f"当前匹配度 {metrics['overall_score']} 分"
        st.markdown(
            f'<div class="aws-notice"><b>ATS 初筛评估：{ats_verdict}</b><br/>{diag.get("summary", "")}</div>',
            unsafe_allow_html=True,
        )

        ch1, ch2 = st.columns([1, 1.25], gap="medium")
        with ch1:
            with st.container(border=True):
                st.plotly_chart(
                    build_gauge_chart(metrics["overall_score"], metrics["projected_score"]),
                    use_container_width=True,
                )
        with ch2:
            with st.container(border=True):
                st.plotly_chart(
                    build_radar_chart(
                        metrics["dimensions"],
                        metrics["projected_dimensions"],
                        title="五维竞争力对比（现状 vs STAR 优化预期）",
                    ),
                    use_container_width=True,
                )

        hit_html = "".join(f'<span class="kw-hit">✓ {k}</span>' for k in metrics["matched_keywords"]) or "<span style='color:#687078'>无</span>"
        miss_html = "".join(f'<span class="kw-miss">✕ {k}</span>' for k in metrics["missing_keywords"]) or "<span style='color:#037F0C'>全部覆盖</span>"
        with st.container(border=True):
            st.markdown(
                f"""
                <div style="font-size:13px;font-weight:700;color:#0F1419;">已命中岗位关键词</div>
                <div class="kw-wrap">{hit_html}</div>
                <div style="font-size:13px;font-weight:700;color:#0F1419;">缺失高优关键词</div>
                <div class="kw-wrap">{miss_html}</div>
                """,
                unsafe_allow_html=True,
            )

        st.write("")
        sw1, sw2 = st.columns(2, gap="medium")
        with sw1:
            with st.container(border=True):
                st.markdown("##### 简历核心亮点")
                for item in diag.get("strengths", []):
                    st.markdown(f"- {item}")
        with sw2:
            with st.container(border=True):
                st.markdown("##### 关键短板与改进点")
                for item in diag.get("weaknesses", []):
                    st.markdown(f"- {item}")

        comparisons = diag.get("comparisons", [])
        if comparisons:
            st.markdown('<div class="sec-title">STAR 法则修改前后对比</div>', unsafe_allow_html=True)
            st.table(
                [
                    {
                        "修改前": c.get("before", ""),
                        "修改后（STAR 靶向重构）": c.get("after", ""),
                        "优化依据": c.get("reason", ""),
                    }
                    for c in comparisons
                ]
            )

        with st.expander("查看本次 RAG 知识库向量召回证据", expanded=False):
            for hit in res["rag_hits"]:
                st.markdown(f"**`{hit.chunk.chunk_id}` · `{hit.chunk.source}` · {hit.chunk.title}**（余弦相似度：`{hit.score}`）")
                st.caption(hit.chunk.content[:360] + ("..." if len(hit.chunk.content) > 360 else ""))

        st.markdown('<div class="sec-title">一键导出优化版简历（MCP 自定义插件）</div>', unsafe_allow_html=True)
        cand_name = diag.get("candidate_name", "求职者")
        d1, d2, d3 = st.columns(3)
        d1.download_button(
            "下载正式 A4 中文 PDF",
            data=res["pdf_bytes"],
            file_name=f"{cand_name}_{st.session_state['target_role']}_优化版.pdf",
            mime="application/pdf",
            type="primary",
            use_container_width=True,
        )
        d2.download_button(
            "下载商务 HTML 版",
            data=res["html_resume"].encode("utf-8"),
            file_name=f"{cand_name}_{st.session_state['target_role']}_优化版.html",
            mime="text/html",
            use_container_width=True,
        )
        d3.download_button(
            "下载 Markdown 源码",
            data=(diag.get("rewritten_resume_md") or "").encode("utf-8"),
            file_name=f"{cand_name}_{st.session_state['target_role']}_优化版.md",
            mime="text/markdown",
            use_container_width=True,
        )
        with st.expander("展开预览优化后完整简历", expanded=False):
            st.markdown(diag.get("rewritten_resume_md", ""))


# ==================== 页面 4：企业实时背调 ====================
def page_company_research(workflow: JobPilotWorkflow, kb: LocalKnowledgeBase, is_live: bool) -> None:
    render_page_header(
        "目标企业实时背调",
        "通过 MCP 外部实时联网插件抓取企业动态，结合劳动法与谈薪知识库生成避雷决策报告。",
    )
    render_context_summary_card(kb, is_live)

    locked_meta = st.session_state.get("selected_job_meta")
    if locked_meta:
        st.markdown(
            f'<div class="aws-notice"><b>🔗 已自动预填锁定企业</b>：{html.escape(str(locked_meta["clean_company"]))}'
            f'（海选阶段信号：加班「{html.escape(str(locked_meta["overtime_level"]))}」、稳定性「{html.escape(str(locked_meta["stability_level"]))}」，可进一步结合实时联网核验口碑）</div>',
            unsafe_allow_html=True,
        )

    sync_rev = int(st.session_state.get("form_sync_rev", 0))
    with st.container(border=True):
        q_cols = st.columns([1, 1, 1, 1, 3])
        for idx, cname in enumerate(["字节跳动", "腾讯", "阿里巴巴", "华为"]):
            if q_cols[idx].button(cname, use_container_width=True):
                st.session_state["company_input_val"] = cname
                st.session_state["form_sync_rev"] = sync_rev + 1
                st.rerun()

        c1, c2 = st.columns([3.6, 1.3])
        company_name = c1.text_input(
            "目标企业名称",
            value=st.session_state.get("company_input_val", "字节跳动"),
            placeholder="输入目标公司全称或简称...",
            key=f"aws_company_input_{sync_rev}",
        )
        st.session_state["company_input_val"] = company_name
        c2.write("")
        c2.write("")
        if c2.button("启动实时背调", type="primary", use_container_width=True):
            if len(company_name.strip()) < 2:
                st.error("触发异常拦截：请输入至少 2 个字的有效企业名称。")
            else:
                st.session_state["company_input_val"] = company_name.strip()
                with st.status(f"正在检索「{company_name.strip()}」最新公开情报...", expanded=True) as status:
                    comp_res = workflow.run_company_research(
                        company_name.strip(), st.session_state["target_role"]
                    )
                    status.update(label="企业背调报告生成完成", state="complete")
                record_telemetry(comp_res["traces"], comp_res["mcp_logs"])
                st.session_state["company_result"] = comp_res
                st.rerun()

    comp_res = st.session_state.get("company_result")
    if comp_res:
        st.write("")
        sr = comp_res["search_result"]
        if sr["ok"]:
            st.success(f"联网插件命中：{sr['source']}（获取 {len(sr['snippets'])} 条公开网页来源）")
            with st.expander("查看抓取到的实时网页来源", expanded=False):
                for s in sr["snippets"]:
                    link = f"（[查看原文]({s['url']})）" if s.get("url") else ""
                    st.markdown(f"- **{s['title']}** {link}  \n  {s['content']}")
        else:
            st.warning(f"联网插件已自动走异常降级分支：{sr['reason']}")

        with st.container(border=True):
            st.markdown(comp_res["report_md"])

        with st.expander("查看本次引用的 RAG 避坑知识库片段", expanded=False):
            for hit in comp_res["rag_hits"]:
                st.markdown(f"**`{hit.chunk.chunk_id}` · `{hit.chunk.source}` · {hit.chunk.title}**（相似度 `{hit.score}`）")
                st.caption(hit.chunk.content[:340])


# ==================== 页面 5：模拟面试间 ====================
def page_mock_interview(workflow: JobPilotWorkflow, kb: LocalKnowledgeBase, is_live: bool) -> None:
    render_page_header(
        "靶向多轮模拟面试间",
        "由子智能体 C（严厉面试官）紧扣简历漏洞与 RAG 高频真题循环追问，支持语音播报与终局雷达复盘。",
    )
    render_context_summary_card(kb, is_live)

    with st.container(border=True):
        c1, c2, c3, c4 = st.columns([2.2, 1.3, 1.2, 0.9])
        max_rounds = c1.slider("面试轮次（循环节点）", 2, 5, 3)
        st.session_state["tts_enabled"] = c2.toggle("语音播报题目", value=st.session_state["tts_enabled"])
        start_btn = c3.button("开始模拟面试", type="primary", use_container_width=True)
        reset_btn = c4.button("重置", use_container_width=True)

    if reset_btn:
        st.session_state["interview_active"] = False
        st.session_state["interview_finished"] = False
        st.session_state["interview_round"] = 0
        st.session_state["interview_messages"] = []
        st.session_state["interview_scores"] = None
        st.rerun()

    if start_btn:
        val = workflow.validate_inputs(
            st.session_state["resume_text"], st.session_state["jd_text"], require_jd=True
        )
        if not val.valid:
            record_telemetry(val.traces)
            st.error(f"触发异常拦截分支 [{val.error_type}]：{val.message}")
        else:
            with st.spinner("面试官正在审阅简历并抽取高频考点..."):
                reply, finished, scores, rag_hits, traces, mcp_logs = workflow.run_interview_turn(
                    resume_text=st.session_state["resume_text"],
                    jd_text=st.session_state["jd_text"],
                    target_role=st.session_state["target_role"],
                    history=[],
                    user_answer="",
                    current_round=1,
                    max_rounds=max_rounds,
                )
            st.session_state["interview_active"] = True
            st.session_state["interview_finished"] = finished
            st.session_state["interview_max_rounds"] = max_rounds
            st.session_state["interview_round"] = 1
            st.session_state["interview_messages"] = [{"role": "assistant", "content": reply}]
            st.session_state["interview_scores"] = scores
            st.session_state["interview_rag_hits"] = rag_hits
            record_telemetry(val.traces + traces, mcp_logs)
            st.rerun()

    if st.session_state["interview_active"]:
        cur_r = st.session_state["interview_round"]
        max_r = st.session_state["interview_max_rounds"]
        st.progress(
            min(1.0, cur_r / max_r),
            text=(
                "面试已结束 · 综合复盘报告已生成"
                if st.session_state["interview_finished"]
                else f"当前进度：第 {cur_r} / {max_r} 轮追问"
            ),
        )

        for idx, msg in enumerate(st.session_state["interview_messages"]):
            avatar = "🧑‍💼" if msg["role"] == "assistant" else "🎓"
            with st.chat_message(msg["role"], avatar=avatar):
                st.markdown(msg["content"])
                if (
                    msg["role"] == "assistant"
                    and st.session_state["tts_enabled"]
                    and idx == len(st.session_state["interview_messages"]) - 1
                    and not st.session_state["interview_finished"]
                ):
                    render_speech_button(msg["content"], key_suffix=f"m_{idx}")

        if st.session_state["interview_finished"] and st.session_state.get("interview_scores"):
            with st.container(border=True):
                st.plotly_chart(
                    build_radar_chart(
                        st.session_state["interview_scores"],
                        projected_dims=None,
                        title="模拟面试五维表现雷达评估",
                    ),
                    use_container_width=True,
                )

        if not st.session_state["interview_finished"]:
            ans = st.chat_input("输入你的回答，按回车提交给面试官点评并进入下一轮...")
            if ans:
                history_before = list(st.session_state["interview_messages"])
                st.session_state["interview_messages"].append({"role": "user", "content": ans})
                next_round = cur_r + 1
                st.session_state["interview_round"] = next_round
                with st.spinner("面试官正在点评并生成下一题..."):
                    reply, finished, scores, rag_hits, traces, mcp_logs = workflow.run_interview_turn(
                        resume_text=st.session_state["resume_text"],
                        jd_text=st.session_state["jd_text"],
                        target_role=st.session_state["target_role"],
                        history=history_before,
                        user_answer=ans,
                        current_round=next_round,
                        max_rounds=max_r,
                    )
                st.session_state["interview_messages"].append({"role": "assistant", "content": reply})
                st.session_state["interview_finished"] = finished
                st.session_state["interview_scores"] = scores
                st.session_state["interview_rag_hits"] = rag_hits
                record_telemetry(traces, mcp_logs)
                st.rerun()

        if st.session_state.get("interview_rag_hits"):
            with st.expander("查看面试官召回的 RAG 岗位真题依据", expanded=False):
                for hit in st.session_state["interview_rag_hits"]:
                    st.markdown(f"**`{hit.chunk.chunk_id}` · `{hit.chunk.source}` · {hit.chunk.title}**（相似度 `{hit.score}`）")
                    st.caption(hit.chunk.content[:300])


# ==================== 页面 6：7 天冲刺计划 ====================
def page_roadmap(workflow: JobPilotWorkflow, kb: LocalKnowledgeBase, is_live: bool) -> None:
    render_page_header(
        "7 天靶向求职冲刺计划",
        "跨智能体上下文协同：自动承接简历诊断识别出的短板，制定 Day 1 ~ Day 7 可落地行动表。",
    )
    render_context_summary_card(kb, is_live)

    diag_res = st.session_state.get("diagnosis_result")
    missing_kws = diag_res["metrics"]["missing_keywords"] if diag_res else []
    if missing_kws:
        st.markdown(
            f'<div class="aws-notice"><b>已自动承接上游缺失短板</b>：{"、".join(missing_kws[:6])}</div>',
            unsafe_allow_html=True,
        )

    if st.button("生成 7 天冲刺行动表", type="primary"):
        val = workflow.validate_inputs(
            st.session_state["resume_text"], st.session_state["jd_text"], require_jd=True
        )
        if not val.valid:
            record_telemetry(val.traces)
            st.error(f"触发异常拦截分支 [{val.error_type}]：{val.message}")
        else:
            with st.spinner("子智能体 D 正在编排 7 天冲刺日程..."):
                rm_res = workflow.run_career_roadmap(
                    st.session_state["resume_text"],
                    st.session_state["jd_text"],
                    st.session_state["target_role"],
                    missing_kws,
                )
            record_telemetry(val.traces + rm_res["traces"], rm_res["mcp_logs"])
            st.session_state["roadmap_result"] = rm_res
            st.rerun()

    rm_res = st.session_state.get("roadmap_result")
    if rm_res:
        st.write("")
        with st.container(border=True):
            st.markdown(rm_res["plan_md"])
        st.download_button(
            "下载 7 天冲刺计划 (.md)",
            data=rm_res["plan_md"].encode("utf-8"),
            file_name=f"{st.session_state['target_role']}_7天冲刺计划.md",
            mime="text/markdown",
        )


# ==================== 页面 7：系统监控、知识库与 MCP 日志 ====================
def page_system_console(workflow: JobPilotWorkflow, kb: LocalKnowledgeBase, is_live: bool) -> None:
    render_page_header(
        "系统监控、知识库与 MCP 审计",
        "集中管理大模型引擎配置、本地 RAG 向量知识库、实时工作流节点追踪与 JSON-RPC 2.0 MCP 协议日志。",
    )

    t_trace, t_kb, t_api = st.tabs(["工作流追踪与 MCP 审计", "本地 RAG 知识库管理", "大模型接口配置"])

    with t_trace:
        c1, c2 = st.columns(2, gap="large")
        with c1:
            st.markdown("##### 最近一次工作流节点追踪")
            traces: List[TraceStep] = st.session_state.get("traces", [])
            if not traces:
                st.caption("尚未运行过工作流，请先在任意功能页执行一次任务。")
            else:
                for idx, step in enumerate(traces, start=1):
                    cls = "blocked" if step.status == "blocked" else ("warn" if step.status == "warning" else "")
                    icon = "🛑" if step.status == "blocked" else ("⚠️" if step.status == "warning" else "✅")
                    st.markdown(
                        f"""<div class="trace-row {cls}">
                            <b>{idx}. {icon} {step.node}</b> &nbsp;
                            <span style="color:#0972D3;font-size:12px;">[{step.tech_tag}]</span><br/>
                            <span style="color:#5F6B7A;">{step.detail}</span>
                        </div>""",
                        unsafe_allow_html=True,
                    )
        with c2:
            st.markdown("##### MCP JSON-RPC 2.0 协议审计日志")
            mcp_logs = st.session_state.get("mcp_logs", [])
            if not mcp_logs:
                st.caption("暂无 MCP 工具调用记录。")
            else:
                for entry in reversed(mcp_logs):
                    with st.expander(f"tools/call · {entry['tool']} ({entry['latency_ms']} ms)", expanded=False):
                        st.json({"request": entry["request"], "response": entry["response"]})

            with st.expander("查看 MCP Server 已注册工具清单 (tools/list)", expanded=False):
                st.json(workflow.mcp.list_tools())

    with t_kb:
        docs = kb.list_documents()
        st.caption(f"当前已索引 **{len(docs)} 份文档**，共 **{len(kb.chunks)} 个向量切片**（scikit-learn TF-IDF 余弦相似度）")
        st.dataframe(
            pd.DataFrame([{"文件名": d["file"], "分类": d["category"], "向量切片数": d["chunks"]} for d in docs]),
            use_container_width=True,
            hide_index=True,
        )
        new_kb = st.file_uploader("上传新的行业知识文档 (.md / .txt) 并实时重建索引", type=["md", "txt"])
        if new_kb is not None:
            total = kb.add_document(new_kb.name, new_kb.getvalue().decode("utf-8", errors="ignore"))
            st.success(f"文档 `{new_kb.name}` 已入库，当前共 {total} 个向量切片！")

    with t_api:
        with st.container(border=True):
            provider = st.selectbox("快捷厂商预设", list(PRESETS.keys()))
            p_url, p_model, p_vision = PRESETS[provider]
            st.session_state["base_url"] = st.text_input("Base URL", value=p_url or st.session_state["base_url"])
            st.session_state["api_key"] = st.text_input("API Key", value=st.session_state["api_key"], type="password")
            st.session_state["model"] = st.text_input("对话模型", value=p_model or st.session_state["model"])
            st.session_state["vision_model"] = st.text_input("多模态视觉模型（可选）", value=p_vision or st.session_state["vision_model"])
            st.session_state["tavily_key"] = st.text_input("Tavily 联网 Key（可选）", value=st.session_state["tavily_key"], type="password")
            st.caption("修改后立即生效（仅保存在当前会话，不会泄露到代码仓库）。")


def main() -> None:
    init_session_state()
    kb = get_knowledge_base()
    workflow, is_live = build_workflow(kb)
    page = render_sidebar(kb, is_live)

    if page == "概览与简历配置":
        page_overview(workflow, kb, is_live)
    elif page == "批量岗位海选":
        page_batch_screening(workflow, kb, is_live)
    elif page == "简历诊断与重构":
        page_resume_diagnosis(workflow, kb, is_live)
    elif page == "企业实时背调":
        page_company_research(workflow, kb, is_live)
    elif page == "模拟面试间":
        page_mock_interview(workflow, kb, is_live)
    elif page == "7 天冲刺计划":
        page_roadmap(workflow, kb, is_live)
    elif page == "系统监控与 MCP":
        page_system_console(workflow, kb, is_live)


if __name__ == "__main__":
    main()
