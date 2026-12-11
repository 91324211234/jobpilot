from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv

from core.llm_client import LLMClient, LLMConfig
from core.rag import LocalKnowledgeBase
from core.tools import parse_jobs_text, parse_jobs_upload, parse_uploaded_file
from core.workflow import JobPilotWorkflow, TraceStep

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

st.set_page_config(
    page_title="JobPilot AI · 智能靶向求职陪跑平台",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- 正式商务级定制 CSS ----------
st.markdown(
    """
<style>
  /* 全局背景与字体 */
  .stApp {
    background-color: #F8FAFC;
    font-family: "Microsoft YaHei", "PingFang SC", -apple-system, BlinkMacSystemFont, sans-serif;
  }
  /* 侧边栏深浅协调 */
  section[data-testid="stSidebar"] {
    background-color: #FFFFFF;
    border-right: 1px solid #E2E8F0;
  }
  /* 顶部 Hero 商务横幅 */
  .hero-banner {
    background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 58%, #2563EB 100%);
    color: #FFFFFF;
    padding: 26px 32px;
    border-radius: 14px;
    margin-bottom: 20px;
    box-shadow: 0 10px 28px rgba(15, 23, 42, 0.14);
  }
  .hero-title {
    font-size: 28px;
    font-weight: 700;
    letter-spacing: 0.5px;
    margin: 0 0 6px 0;
    color: #FFFFFF;
  }
  .hero-subtitle {
    font-size: 14.5px;
    color: #DBEAFE;
    margin: 0 0 14px 0;
  }
  .hero-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
  }
  .hero-pill {
    background: rgba(255, 255, 255, 0.14);
    border: 1px solid rgba(255, 255, 255, 0.24);
    color: #F8FAFC;
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 12.5px;
    font-weight: 500;
  }
  /* 关键词胶囊 */
  .kw-wrap {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-top: 6px;
    margin-bottom: 10px;
  }
  .kw-hit {
    background: #ECFDF5;
    color: #065F46;
    border: 1px solid #A7F3D0;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 12.5px;
    font-weight: 600;
  }
  .kw-miss {
    background: #FEF2F2;
    color: #991B1B;
    border: 1px solid #FECACA;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 12.5px;
    font-weight: 600;
  }
  /* 指标卡片 */
  .info-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 16px 20px;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    margin-bottom: 12px;
  }
  .info-card-title {
    font-size: 15px;
    font-weight: 700;
    color: #0F172A;
    margin-bottom: 8px;
  }
  .ats-badge {
    display: inline-block;
    background: #EFF6FF;
    color: #1D4ED8;
    border: 1px solid #BFDBFE;
    padding: 4px 12px;
    border-radius: 6px;
    font-size: 13px;
    font-weight: 600;
    margin-bottom: 10px;
  }
  /* 侧边栏追踪卡片 */
  .trace-card {
    background: #F8FAFC;
    border-left: 3px solid #2563EB;
    padding: 8px 10px;
    border-radius: 6px;
    margin-bottom: 8px;
    font-size: 12.5px;
  }
  .trace-card.warn { border-left-color: #D97706; background: #FFFBEB; }
  .trace-card.blocked { border-left-color: #DC2626; background: #FEF2F2; }
  /* 隐藏多余默认顶栏装饰，保持正式感 */
  #MainMenu { visibility: hidden; }
  footer { visibility: hidden; }
</style>
""",
    unsafe_allow_html=True,
)

# ---------- 多场景内置测试数据（体现可推广性） ----------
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


@st.cache_resource
def get_knowledge_base() -> LocalKnowledgeBase:
    return LocalKnowledgeBase(BASE_DIR / "knowledge_base")


def init_session_state() -> None:
    default_sc = SCENARIOS["AI / Python 开发岗（校招）"]
    defaults: Dict[str, Any] = {
        "resume_text": default_sc["resume"],
        "resume_preview_png": None,
        "parse_method": "内置示例简历（可直接上传 PDF/图片替换）",
        "jd_text": default_sc["jd"],
        "target_role": default_sc["role"],
        "traces": [],
        "mcp_logs": [],
        "intent_hint": None,
        "diagnosis_result": None,
        "company_result": None,
        "roadmap_result": None,
        "batch_jobs": [],
        "batch_screen_result": None,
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


# ---------- Plotly 商业级可视化图表 ----------
def build_gauge_chart(current_score: int, projected_score: int) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=current_score,
            delta={
                "reference": projected_score,
                "increasing": {"color": "#10B981"},
                "decreasing": {"color": "#2563EB"},
                "prefix": "距离优化目标 ",
                "suffix": " 分",
            },
            title={"text": "人岗综合匹配度（满分 100）", "font": {"size": 15, "color": "#0F172A"}},
            number={"font": {"size": 42, "color": "#1E3A8A"}, "suffix": "分"},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#94A3B8"},
                "bar": {"color": "#2563EB", "thickness": 0.28},
                "bgcolor": "#F1F5F9",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 50], "color": "#FEE2E2"},
                    {"range": [50, 75], "color": "#FEF3C7"},
                    {"range": [75, 100], "color": "#D1FAE5"},
                ],
                "threshold": {
                    "line": {"color": "#059669", "width": 4},
                    "thickness": 0.8,
                    "value": projected_score,
                },
            },
        )
    )
    fig.update_layout(
        height=260,
        margin=dict(l=20, r=20, t=42, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": "Microsoft YaHei, PingFang SC, sans-serif"},
    )
    return fig


def build_radar_chart(
    current_dims: Dict[str, int],
    projected_dims: Dict[str, int] | None = None,
    title: str = "五维竞争力对比雷达图",
) -> go.Figure:
    categories = list(current_dims.keys())
    cur_vals = list(current_dims.values())
    categories_closed = categories + [categories[0]]
    cur_closed = cur_vals + [cur_vals[0]]

    fig = go.Figure()
    if projected_dims:
        proj_vals = [projected_dims[c] for c in categories]
        proj_closed = proj_vals + [proj_vals[0]]
        fig.add_trace(
            go.Scatterpolar(
                r=proj_closed,
                theta=categories_closed,
                fill="toself",
                name="STAR 重构后预期",
                line=dict(color="#10B981", width=2, dash="dash"),
                fillcolor="rgba(16, 185, 129, 0.16)",
            )
        )

    fig.add_trace(
        go.Scatterpolar(
            r=cur_closed,
            theta=categories_closed,
            fill="toself",
            name="当前水平" if projected_dims else "面试评估得分",
            line=dict(color="#2563EB", width=2.5),
            fillcolor="rgba(37, 99, 235, 0.22)",
        )
    )

    fig.update_layout(
        title={"text": title, "font": {"size": 15, "color": "#0F172A"}, "x": 0.5},
        polar=dict(
            bgcolor="#FFFFFF",
            radialaxis=dict(visible=True, range=[0, 100], tickfont={"size": 10}, gridcolor="#E2E8F0"),
            angularaxis=dict(tickfont={"size": 12, "color": "#1E293B"}, gridcolor="#E2E8F0"),
        ),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.18, xanchor="center", x=0.5),
        height=290,
        margin=dict(l=35, r=35, t=42, b=38),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": "Microsoft YaHei, PingFang SC, sans-serif"},
    )
    return fig


def build_screening_scatter(ranked_jobs: List[Dict[str, Any]]) -> go.Figure:
    """岗位海选四象限气泡图：X=技能匹配度，Y=求职意向契合度。"""
    color_map = {
        "gold": "#059669",
        "good": "#2563EB",
        "watch": "#D97706",
        "reject": "#DC2626",
    }
    label_map = {
        "gold": "🔥 黄金必投",
        "good": "✅ 冲刺可投",
        "watch": "⚠️ 谨慎观望",
        "reject": "🛑 建议淘汰",
    }
    fig = go.Figure()
    for code in ("gold", "good", "watch", "reject"):
        subset = [j for j in ranked_jobs if j["tier_code"] == code]
        if not subset:
            continue
        fig.add_trace(
            go.Scatter(
                x=[j["skill_score"] for j in subset],
                y=[j["intent_score"] for j in subset],
                mode="markers+text",
                name=label_map[code],
                text=[j["company"][:6] for j in subset],
                textposition="top center",
                marker=dict(
                    size=[max(14, j["final_score"] * 0.34) for j in subset],
                    color=color_map[code],
                    opacity=0.85,
                    line=dict(width=1.5, color="#FFFFFF"),
                ),
                hovertemplate=(
                    "<b>%{customdata[0]} · %{customdata[1]}</b><br>"
                    "城市：%{customdata[2]} | 薪资：%{customdata[3]}<br>"
                    "技能匹配：%{x} 分 | 意向契合：%{y} 分<br>"
                    "综合推荐分：<b>%{customdata[4]} 分</b><extra></extra>"
                ),
                customdata=[
                    [j["company"], j["title"], j["city"], j["salary"], j["final_score"]]
                    for j in subset
                ],
            )
        )
    fig.add_vline(x=60, line_dash="dot", line_color="#CBD5E1")
    fig.add_hline(y=65, line_dash="dot", line_color="#CBD5E1")
    fig.update_layout(
        title={"text": "岗位决策四象限分布（右上角为黄金必投区）", "font": {"size": 14.5, "color": "#0F172A"}, "x": 0.5},
        xaxis=dict(title="简历技能匹配度", range=[15, 105], gridcolor="#F1F5F9"),
        yaxis=dict(title="个人意向契合度（城市/薪资/方向）", range=[15, 105], gridcolor="#F1F5F9"),
        legend=dict(orientation="h", yanchor="bottom", y=-0.24, xanchor="center", x=0.5),
        height=340,
        margin=dict(l=45, r=20, t=42, b=55),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        font={"family": "Microsoft YaHei, PingFang SC, sans-serif"},
    )
    return fig


def build_screening_bar(ranked_jobs: List[Dict[str, Any]]) -> go.Figure:
    """岗位综合推荐分横向柱状图。"""
    top = list(reversed(ranked_jobs[:10]))
    color_map = {"gold": "#059669", "good": "#2563EB", "watch": "#D97706", "reject": "#DC2626"}
    fig = go.Figure(
        go.Bar(
            x=[j["final_score"] for j in top],
            y=[f"{j['company'][:6]}·{j['title'][:10]}" for j in top],
            orientation="h",
            marker_color=[color_map.get(j["tier_code"], "#2563EB") for j in top],
            text=[f"{j['final_score']}分" for j in top],
            textposition="outside",
        )
    )
    fig.update_layout(
        title={"text": "候选岗位综合推荐分排行（Top 10）", "font": {"size": 14.5, "color": "#0F172A"}, "x": 0.5},
        xaxis=dict(title="综合推荐分", range=[0, 108], gridcolor="#F1F5F9"),
        yaxis=dict(tickfont={"size": 11.5}),
        height=340,
        margin=dict(l=10, r=35, t=42, b=40),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        font={"family": "Microsoft YaHei, PingFang SC, sans-serif"},
    )
    return fig


def render_speech_button(text: str, key_suffix: str) -> None:
    """多模态语音播报组件（浏览器原生 Web Speech API 中文朗读，无需额外依赖）。"""
    clean = (
        text.replace("#", "")
        .replace("*", "")
        .replace("`", "")
        .replace("\n", "。")
        .strip()[:400]
    )
    js_text = json.dumps(clean, ensure_ascii=False)
    components.html(
        f"""
        <div style="display:flex;align-items:center;gap:8px;font-family:'Microsoft YaHei',sans-serif;">
          <button id="play_{key_suffix}" onclick="
            window.speechSynthesis.cancel();
            const u = new SpeechSynthesisUtterance({js_text});
            u.lang = 'zh-CN';
            u.rate = 1.05;
            window.speechSynthesis.speak(u);
          " style="background:#EFF6FF;color:#1D4ED8;border:1px solid #BFDBFE;border-radius:8px;padding:5px 12px;font-size:12.5px;cursor:pointer;font-weight:600;">
            🔊 语音播报面试官问题
          </button>
          <button onclick="window.speechSynthesis.cancel();" style="background:#F8FAFC;color:#64748B;border:1px solid #CBD5E1;border-radius:8px;padding:5px 10px;font-size:12px;cursor:pointer;">
            ⏹ 停止播报
          </button>
        </div>
        """,
        height=42,
    )


def render_sidebar(kb: LocalKnowledgeBase) -> tuple[JobPilotWorkflow, bool]:
    with st.sidebar:
        st.markdown("### ⚙️ 系统控制台")

        env_key = os.getenv("OPENAI_API_KEY", "").strip()
        mode = st.radio(
            "推理引擎模式",
            ["🚀 真实大模型模式（DeepSeek）", "🛡️ 离线演示模式（防断网备用）"],
            index=0 if env_key else 1,
        )
        demo_mode = mode.startswith("🛡️")

        api_key = env_key
        base_url = os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com/v1")
        model = os.getenv("OPENAI_MODEL", "deepseek-chat")
        vision_model = os.getenv("VISION_MODEL", "")
        tavily_key = os.getenv("TAVILY_API_KEY", "")

        if not demo_mode:
            with st.expander("🔑 模型接口配置（已自动加载 DeepSeek）", expanded=False):
                provider = st.selectbox("厂商预设", list(PRESETS.keys()))
                p_url, p_model, p_vision = PRESETS[provider]
                base_url = st.text_input("Base URL", value=p_url or base_url)
                api_key = st.text_input("API Key", value=api_key, type="password")
                model = st.text_input("主对话模型", value=p_model or model)
                vision_model = st.text_input("视觉模型（可选）", value=p_vision or vision_model)
                tavily_key = st.text_input("Tavily 搜索 Key（可选）", value=tavily_key, type="password")

            if api_key:
                st.success(f"引擎在线：`{model}`")
            else:
                st.warning("未检测到 API Key，将自动回退至离线演示模式。")
        else:
            st.info("当前为离线演示模式，完整流程可零网络运行。")

        st.divider()

        # ---------- 本地 RAG 知识库管理 ----------
        st.markdown("### 📚 本地 RAG 向量知识库")
        docs = kb.list_documents()
        st.caption(f"已索引 **{len(docs)} 份专业文档** · 共 **{len(kb.chunks)} 个向量切片**")
        with st.expander("查看文档清单 / 上传新知识", expanded=False):
            for d in docs:
                st.markdown(f"- `{d['file']}` ({d['category']} · {d['chunks']}片)")
            new_kb = st.file_uploader("动态扩充知识库 (.md / .txt)", type=["md", "txt"], key="kb_uploader")
            if new_kb is not None:
                content = new_kb.getvalue().decode("utf-8", errors="ignore")
                total_chunks = kb.add_document(new_kb.name, content)
                st.success(f"已入库并重建向量索引（当前共 {total_chunks} 个切片）！")

        st.divider()

        # ---------- 实时工作流追踪 ----------
        st.markdown("### 🧭 工作流执行追踪")
        traces: List[TraceStep] = st.session_state.get("traces", [])
        if not traces:
            st.caption("运行右侧任意功能后，此处将实时展示触发的工作流节点与技术标签。")
        else:
            for idx, step in enumerate(traces, start=1):
                cls = "blocked" if step.status == "blocked" else ("warn" if step.status == "warning" else "")
                icon = "🛑" if step.status == "blocked" else ("⚠️" if step.status == "warning" else "✅")
                st.markdown(
                    f"""<div class="trace-card {cls}">
                        <b>{idx}. {icon} {step.node}</b><br/>
                        <span style="color:#1D4ED8;font-weight:600;">[{step.tech_tag}]</span><br/>
                        <span style="color:#475569;">{step.detail}</span>
                    </div>""",
                    unsafe_allow_html=True,
                )

        # ---------- MCP JSON-RPC 协议日志 ----------
        mcp_logs = st.session_state.get("mcp_logs", [])
        if mcp_logs:
            with st.expander(f"🔌 MCP JSON-RPC 2.0 审计日志 ({len(mcp_logs)})", expanded=False):
                for entry in reversed(mcp_logs):
                    st.caption(f"工具：`{entry['tool']}` · 耗时 `{entry['latency_ms']} ms`")
                    st.json({"request": entry["request"], "response": entry["response"]})

    cfg = LLMConfig(
        api_key=api_key,
        base_url=base_url,
        model=model,
        vision_model=vision_model,
        demo_mode=demo_mode,
    )
    llm_client = LLMClient(cfg)
    wf = JobPilotWorkflow(llm=llm_client, kb=kb, tavily_key=tavily_key)
    return wf, llm_client.is_live


def main() -> None:
    init_session_state()
    kb = get_knowledge_base()
    workflow, is_live = render_sidebar(kb)

    # ---------- 顶部商务横幅 ----------
    engine_badge = (
        f"🟢 真实引擎在线 · {workflow.llm.config.model}" if is_live else "🟡 离线演示引擎就绪"
    )
    st.markdown(
        f"""
        <div class="hero-banner">
          <div class="hero-title">🎯 JobPilot AI · 智能靶向求职陪跑平台</div>
          <div class="hero-subtitle">
            围绕「个人简历 + 求职意向 + 岗位池」，构建 批量岗位海选 → 诊断评分 → STAR 重构导出 → 实时企业背调 → 多轮语音模拟面试 → 7天冲刺 全链路闭环
          </div>
          <div class="hero-pills">
            <span class="hero-pill">{engine_badge}</span>
            <span class="hero-pill">📚 本地 RAG 知识库：{len(kb.chunks)} 切片</span>
            <span class="hero-pill">🔌 MCP 协议服务：5 工具在线</span>
            <span class="hero-pill">🛡️ 多模态解析 + 异常拦截守卫</span>
            <span class="hero-pill">🤖 5 大子智能体协同编排</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---------- 智能意图路由快捷指令栏 ----------
    with st.container(border=True):
        ic1, ic2 = st.columns([4.5, 1.2])
        user_cmd = ic1.text_input(
            "🧭 自然语言意图识别入口（可输入任意求职诉求，体验自动分流路由）",
            placeholder="例如：“帮我诊断这份简历并导出 PDF” / “帮我背调一下字节跳动避避雷” / “我想练一轮严厉面试” / “给我制定 7 天冲刺计划”",
            label_visibility="collapsed",
        )
        if ic2.button("✨ 意图识别分流", use_container_width=True):
            intent_res = workflow.classify_intent(user_cmd)
            st.session_state["intent_hint"] = intent_res
            record_telemetry(
                [
                    TraceStep(
                        node="自然语言意图识别节点",
                        tech_tag="意图识别 + 条件路由",
                        status="success",
                        detail=f"识别结果：{intent_res.get('label')}（置信度 {int(float(intent_res.get('confidence', 0.92))*100)}%）",
                    )
                ]
            )
            st.rerun()

        if st.session_state.get("intent_hint"):
            ih = st.session_state["intent_hint"]
            st.info(
                f"🧭 **意图识别结果**：系统已将您的诉求路由至 **【{ih.get('label')}】**（置信度 `{int(float(ih.get('confidence', 0.92))*100)}%`），请直接切换下方对应工作区执行！"
            )

    # ---------- 第一步：多模态资料输入区 ----------
    with st.container(border=True):
        h_left, h_right = st.columns([2, 3])
        h_left.markdown("#### 📥 第一步：导入简历与目标岗位 JD")

        # 一键场景切换 & 异常测试快捷按钮
        btn_c1, btn_c2, btn_c3 = h_right.columns(3)
        if btn_c1.button("💻 AI/Python 校招示例", use_container_width=True):
            sc = SCENARIOS["AI / Python 开发岗（校招）"]
            st.session_state["resume_text"] = sc["resume"]
            st.session_state["jd_text"] = sc["jd"]
            st.session_state["target_role"] = sc["role"]
            st.session_state["resume_preview_png"] = None
            st.session_state["parse_method"] = "示例场景：AI / Python 校招"
            st.rerun()
        if btn_c2.button("📱 产品经理示例（可复用）", use_container_width=True):
            sc = SCENARIOS["互联网产品经理岗（校招）"]
            st.session_state["resume_text"] = sc["resume"]
            st.session_state["jd_text"] = sc["jd"]
            st.session_state["target_role"] = sc["role"]
            st.session_state["resume_preview_png"] = None
            st.session_state["parse_method"] = "示例场景：互联网产品经理"
            st.rerun()
        if btn_c3.button("🛑 模拟异常：非简历拦截", use_container_width=True):
            st.session_state["resume_text"] = "[非简历图片：视觉通道检测白底文档占比仅 8%，判定为风景图像]"
            st.session_state["resume_preview_png"] = None
            st.session_state["parse_method"] = "多模态异常鉴伪测试"
            st.rerun()

        col_l, col_r = st.columns(2, gap="large")
        with col_l:
            uploaded = st.file_uploader(
                "上传个人简历（支持 PDF / PNG / JPG / TXT · PyMuPDF 与多模态解析）",
                type=["pdf", "png", "jpg", "jpeg", "webp", "txt", "md"],
            )
            if uploaded is not None:
                extracted, method, err, preview_png = parse_uploaded_file(
                    uploaded.name, uploaded.getvalue(), workflow.llm
                )
                st.session_state["resume_preview_png"] = preview_png
                if err:
                    st.error(f"解析异常：{err}")
                else:
                    st.session_state["resume_text"] = extracted
                    st.session_state["parse_method"] = method
                    st.success(f"解析成功：{method}")

            if st.session_state.get("resume_preview_png"):
                with st.expander("🖼️ 查看多模态文件视觉渲染预览", expanded=False):
                    st.image(st.session_state["resume_preview_png"], caption=st.session_state["parse_method"], width=340)

            st.session_state["resume_text"] = st.text_area(
                f"简历文本内容（当前来源：{st.session_state['parse_method']}）",
                value=st.session_state["resume_text"],
                height=195,
            )

        with col_r:
            st.session_state["target_role"] = st.text_input(
                "目标岗位名称", value=st.session_state["target_role"]
            )
            st.session_state["jd_text"] = st.text_area(
                "目标岗位 JD（职位职责与任职要求）",
                value=st.session_state["jd_text"],
                height=210,
            )

    st.write("")

    # ---------- 五大智能体工作区 ----------
    tab_screen, tab1, tab2, tab3, tab4 = st.tabs(
        [
            "🔎 批量岗位海选筛选（1对多）",
            "🎯 简历诊断与 PDF 重构",
            "🔍 目标企业实时背调",
            "🎙️ 靶向多轮模拟面试",
            "🗓️ 7 天求职冲刺规划",
        ]
    )

    # ==================== TAB 0: 批量岗位海选筛选 ====================
    with tab_screen:
        st.markdown(
            "全链路执行：**导入多个岗位 + 设置个人求职意向 → MCP 循环批处理算分与排雷 → 子智能体 E（海选决策顾问）→ 一键锁定目标岗位全站联动**"
        )
        with st.container(border=True):
            st.markdown("##### 1️⃣ 设置个人求职意向与排雷红线")
            p1, p2, p3 = st.columns([1.4, 1.1, 1.5])
            pref_cities = p1.multiselect(
                "期望工作城市",
                ["不限", "北京", "上海", "深圳", "杭州", "广州", "成都", "南京", "远程"],
                default=["北京", "上海", "杭州", "深圳"],
            )
            min_salary_k = p2.slider("最低期望月薪 (K)", min_value=0, max_value=40, value=16, step=1)
            dir_keywords = p3.text_input(
                "偏好方向关键词（逗号分隔）",
                value="AI, Agent, Python, RAG, 后端",
            )
            exclude_flags = st.multiselect(
                "排雷红线（岗位中命中以下词汇将自动扣分并标红预警）",
                ["外包", "驻场", "大小周", "单休", "销售", "培训", "无底薪"],
                default=["外包", "大小周", "单休", "培训", "销售"],
            )

        with st.container(border=True):
            st.markdown("##### 2️⃣ 批量导入候选岗位池（支持 CSV / TXT 上传、粘贴或一键加载示例）")
            imp1, imp2 = st.columns([2.2, 1.3])
            jobs_file = imp1.file_uploader(
                "上传岗位表（CSV 含：公司名称,岗位名称,工作城市,薪资范围,岗位JD；或分段 TXT）",
                type=["csv", "txt", "md"],
                key="batch_jobs_uploader",
            )
            if jobs_file is not None:
                parsed_jobs, j_err = parse_jobs_upload(jobs_file.name, jobs_file.getvalue())
                if j_err:
                    st.error(j_err)
                else:
                    st.session_state["batch_jobs"] = parsed_jobs
                    st.success(f"成功从 `{jobs_file.name}` 解析 {len(parsed_jobs)} 个候选岗位！")

            imp2.write("")
            imp2.write("")
            if imp2.button("📦 一键加载 10 个模拟校招岗位池", use_container_width=True):
                sample_csv = BASE_DIR / "samples" / "示例岗位池_10个校招岗位.csv"
                parsed_jobs, j_err = parse_jobs_upload(sample_csv.name, sample_csv.read_bytes())
                if not j_err:
                    st.session_state["batch_jobs"] = parsed_jobs
                    st.success(f"已加载 {len(parsed_jobs)} 个覆盖大厂/创业/外包/坑岗的测试岗位池！")

            with st.expander("或者直接粘贴多段岗位文本（每条岗位用 --- 分隔）", expanded=False):
                raw_paste = st.text_area(
                    "粘贴多条岗位文本（首行格式：公司 | 岗位 | 城市 | 薪资）",
                    height=130,
                    placeholder="字节跳动 | AI应用开发 | 北京 | 22-30K\n负责Python、RAG与Agent开发...\n---\n某外包公司 | 驻场开发 | 上海 | 10-14K\n大小周驻场维护脚本...",
                )
                if st.button("📥 解析粘贴的岗位文本"):
                    parsed_jobs, j_err = parse_jobs_text(raw_paste)
                    if j_err:
                        st.error(j_err)
                    else:
                        st.session_state["batch_jobs"] = parsed_jobs
                        st.success(f"已解析 {len(parsed_jobs)} 个岗位！")

            loaded_jobs = st.session_state.get("batch_jobs", [])
            if loaded_jobs:
                st.caption(f"📋 当前岗位池已就绪：共 **{len(loaded_jobs)} 个岗位**（下方可直接启动 1 对多智能筛选）")
                with st.expander("预览已导入的岗位池清单", expanded=False):
                    st.dataframe(
                        pd.DataFrame(
                            [
                                {
                                    "编号": j["id"],
                                    "公司": j["company"],
                                    "岗位名称": j["title"],
                                    "城市": j["city"],
                                    "薪资": j["salary"],
                                }
                                for j in loaded_jobs
                            ]
                        ),
                        use_container_width=True,
                        hide_index=True,
                    )

        if st.button("🚀 启动 1 对多批量岗位智能海选筛选", type="primary"):
            if not st.session_state.get("batch_jobs"):
                st.warning("请先上传岗位表，或点击上方「📦 一键加载 10 个模拟校招岗位池」。")
            else:
                val = workflow.validate_inputs(
                    st.session_state["resume_text"], st.session_state["jd_text"], require_jd=False
                )
                if not val.valid:
                    record_telemetry(val.traces)
                    st.session_state["batch_screen_result"] = None
                    st.error(f"🛑 **触发异常处理分支 [{val.error_type}]**：{val.message}")
                else:
                    prefs = {
                        "cities": pref_cities,
                        "min_salary_k": min_salary_k,
                        "direction_keywords": dir_keywords,
                        "exclude_flags": exclude_flags,
                    }
                    with st.status("正在循环遍历岗位池执行多维匹配与排雷...", expanded=True) as status:
                        st.write(f"① 通过简历校验，启动 MCP 循环批处理引擎遍历 {len(st.session_state['batch_jobs'])} 个岗位...")
                        st.write("② 逐一计算技能匹配度、城市/薪资意向契合度与避雷红线扣分...")
                        st.write("③ 子智能体 E（海选决策顾问）正在结合 DeepSeek 生成投递优先级建议...")
                        s_res = workflow.run_batch_job_screening(
                            st.session_state["resume_text"],
                            st.session_state["batch_jobs"],
                            prefs,
                        )
                        status.update(label="✅ 批量岗位海选筛选与智能分级完成！", state="complete")
                    record_telemetry(val.traces + s_res["traces"], s_res["mcp_logs"])
                    st.session_state["batch_screen_result"] = s_res
                    st.rerun()

        s_res = st.session_state.get("batch_screen_result")
        if s_res:
            st.divider()
            sm = s_res["summary"]
            ranked = s_res["ranked_jobs"]

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("🔥 黄金必投", f"{sm['gold']} 个")
            k2.metric("✅ 冲刺可投", f"{sm['good']} 个")
            k3.metric("⚠️ 谨慎观望", f"{sm['watch']} 个")
            k4.metric("🛑 建议淘汰/避雷", f"{sm['reject']} 个")

            st.info(f"🧠 **海选决策顾问总评**：{s_res['executive_summary']}")

            g1, g2 = st.columns(2)
            with g1:
                st.plotly_chart(build_screening_scatter(ranked), use_container_width=True)
            with g2:
                st.plotly_chart(build_screening_bar(ranked), use_container_width=True)

            st.markdown("#### 📊 批量岗位筛选分级明细榜")
            df_rank = pd.DataFrame(
                [
                    {
                        "优先级分级": j["tier"],
                        "综合分": j["final_score"],
                        "公司": j["company"],
                        "岗位名称": j["title"],
                        "城市": j["city"],
                        "薪资": j["salary"],
                        "技能分": j["skill_score"],
                        "意向分": j["intent_score"],
                        "排雷预警": "、".join(j["risk_hits"]) if j["risk_hits"] else "无",
                        "AI 推荐 / 劝退理由": j.get("ai_reason", ""),
                    }
                    for j in ranked
                ]
            )
            st.dataframe(df_rank, use_container_width=True, hide_index=True)

            # 全站无缝联动：选中任意岗位一键同步到后续模块
            with st.container(border=True):
                st.markdown("##### 🎯 全站联动：锁定心仪岗位，无缝进入简历改写 / 企业背调 / 模拟面试")
                options = [
                    f"{j['tier']} | {j['final_score']}分 | {j['company']} - {j['title']} ({j['city']} · {j['salary']})"
                    for j in ranked
                ]
                lk1, lk2, lk3 = st.columns([3, 1.5, 1.2])
                chosen_label = lk1.selectbox("选择要进一步攻坚的目标岗位", options, label_visibility="collapsed")
                chosen_idx = options.index(chosen_label)
                chosen_job = ranked[chosen_idx]

                if lk2.button("🎯 一键设为当前目标岗位", type="primary", use_container_width=True):
                    st.session_state["target_role"] = f"{chosen_job['company']} · {chosen_job['title']}"
                    st.session_state["jd_text"] = (
                        f"公司名称：{chosen_job['company']}\n"
                        f"岗位名称：{chosen_job['title']}\n"
                        f"工作城市：{chosen_job['city']} | 薪资范围：{chosen_job['salary']}\n"
                        f"岗位职责与要求：\n{chosen_job['jd']}"
                    )
                    st.session_state["company_input_val"] = chosen_job["company"]
                    st.success(
                        f"已锁定「{chosen_job['company']} · {chosen_job['title']}」！现在切换到右侧「🎯 简历诊断」「🔍 企业背调」「🎙️ 模拟面试」即可直接针对该岗位展开！"
                    )

                lk3.download_button(
                    "⬇️ 导出筛选榜 CSV",
                    data=df_rank.to_csv(index=False).encode("utf-8-sig"),
                    file_name="JobPilot_批量岗位筛选结果.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

    # ==================== TAB 1 ====================
    with tab1:
        st.markdown(
            "全链路执行：**异常守卫校验 → MCP 代码量化算分 → MCP 向量 RAG → 子智能体 A（STAR 重构）→ MCP 原生中文 PDF 导出**"
        )
        run_col1, run_col2 = st.columns([2, 3])
        if run_col1.button("🚀 启动靶向诊断与简历重构", type="primary", use_container_width=True):
            val = workflow.validate_inputs(
                st.session_state["resume_text"], st.session_state["jd_text"], require_jd=True
            )
            if not val.valid:
                record_telemetry(val.traces)
                st.session_state["diagnosis_result"] = None
                st.error(f"🛑 **触发异常处理分支 [{val.error_type}]**：{val.message}")
            else:
                with st.status("工作流引擎正在协同执行...", expanded=True) as status:
                    st.write("① 通过输入守卫校验，正在通过 MCP 协议调用 Python 量化算分模块...")
                    st.write("② 正在检索本地向量 RAG 知识库（STAR 规范 & ATS 初筛法则）...")
                    st.write("③ 子智能体 A（简历重构官）正在基于 DeepSeek 深度改写并生成正式 A4 PDF...")
                    res = workflow.run_resume_diagnosis(
                        st.session_state["resume_text"],
                        st.session_state["jd_text"],
                        st.session_state["target_role"],
                    )
                    status.update(label="✅ 靶向诊断、STAR 重构与 PDF 生成全部完成！", state="complete")
                record_telemetry(val.traces + res["traces"], res["mcp_logs"])
                st.session_state["diagnosis_result"] = res
                st.rerun()

        res = st.session_state.get("diagnosis_result")
        if res:
            metrics = res["metrics"]
            diag = res["diagnosis"]

            st.divider()
            # 仪表盘 + 双层雷达图
            chart_l, chart_r = st.columns([1, 1.25])
            with chart_l:
                st.plotly_chart(
                    build_gauge_chart(metrics["overall_score"], metrics["projected_score"]),
                    use_container_width=True,
                )
            with chart_r:
                st.plotly_chart(
                    build_radar_chart(
                        metrics["dimensions"],
                        metrics["projected_dimensions"],
                        title="五维竞争力对比（当前简历 vs STAR 优化后预期）",
                    ),
                    use_container_width=True,
                )

            # ATS 结论 + 关键词矩阵
            ats_verdict = diag.get("ats_verdict") or f"综合匹配度 {metrics['overall_score']} 分"
            hit_html = "".join(f'<span class="kw-hit">✓ {k}</span>' for k in metrics["matched_keywords"]) or "<span style='color:#64748B'>暂无</span>"
            miss_html = "".join(f'<span class="kw-miss">✕ {k}</span>' for k in metrics["missing_keywords"]) or "<span style='color:#059669'>全部覆盖</span>"

            st.markdown(
                f"""
                <div class="info-card">
                  <div class="ats-badge">📌 ATS 机器初筛评估：{ats_verdict}</div>
                  <p style="font-size:14.5px;color:#1E293B;margin:4px 0 12px 0;">{diag.get('summary', '')}</p>
                  <div style="font-size:13px;font-weight:700;color:#065F46;">已命中岗位核心关键词</div>
                  <div class="kw-wrap">{hit_html}</div>
                  <div style="font-size:13px;font-weight:700;color:#991B1B;">缺失高优关键词（建议重点补充）</div>
                  <div class="kw-wrap">{miss_html}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # 亮点与短板
            sw1, sw2 = st.columns(2)
            with sw1:
                with st.container(border=True):
                    st.markdown("##### ✅ 简历核心亮点")
                    for item in diag.get("strengths", []):
                        st.markdown(f"- {item}")
            with sw2:
                with st.container(border=True):
                    st.markdown("##### ⚠️ 关键短板与扣分项")
                    for item in diag.get("weaknesses", []):
                        st.markdown(f"- {item}")

            # STAR 改写对比表
            comparisons = diag.get("comparisons", [])
            if comparisons:
                st.markdown("#### ✨ STAR 法则逐段重构前后对比")
                st.table(
                    [
                        {
                            "修改前（原始表述）": c.get("before", ""),
                            "修改后（靶向 STAR 重构）": c.get("after", ""),
                            "优化依据": c.get("reason", ""),
                        }
                        for c in comparisons
                    ]
                )

            # RAG 引用溯源
            with st.expander("📚 查看本次 RAG 知识库向量召回证据（余弦相似度溯源）", expanded=False):
                for hit in res["rag_hits"]:
                    st.markdown(
                        f"**`{hit.chunk.chunk_id}` · `{hit.chunk.source}` · {hit.chunk.title}**（余弦相似度：`{hit.score}`）"
                    )
                    st.caption(hit.chunk.content[:380] + ("..." if len(hit.chunk.content) > 380 else ""))

            # 自定义 MCP 导出插件：真 PDF + HTML + MD
            st.markdown("#### 📄 一键交付：下载靶向优化版简历（MCP 自定义插件生成）")
            cand_name = diag.get("candidate_name", "求职者")
            d1, d2, d3 = st.columns(3)
            d1.download_button(
                "⬇️ 下载正式 A4 中文 PDF 简历（推荐）",
                data=res["pdf_bytes"],
                file_name=f"{cand_name}_{st.session_state['target_role']}_优化版.pdf",
                mime="application/pdf",
                type="primary",
                use_container_width=True,
            )
            d2.download_button(
                "⬇️ 下载高颜值商务 HTML 简历",
                data=res["html_resume"].encode("utf-8"),
                file_name=f"{cand_name}_{st.session_state['target_role']}_优化版.html",
                mime="text/html",
                use_container_width=True,
            )
            d3.download_button(
                "⬇️ 下载 Markdown 简历源码",
                data=(diag.get("rewritten_resume_md") or "").encode("utf-8"),
                file_name=f"{cand_name}_{st.session_state['target_role']}_优化版.md",
                mime="text/markdown",
                use_container_width=True,
            )
            with st.expander("展开在线预览优化后的简历全文", expanded=False):
                st.markdown(diag.get("rewritten_resume_md", ""))

    # ==================== TAB 2 ====================
    with tab2:
        st.markdown(
            "全链路执行：**MCP 实时联网搜索插件（带超时异常降级）+ 劳动法避坑 RAG → 子智能体 B（企业背调分析师）**"
        )
        q_cols = st.columns([1, 1, 1, 1, 4])
        default_comp = st.session_state.get("company_input_val", "字节跳动")
        for idx, cname in enumerate(["字节跳动", "腾讯", "阿里巴巴", "华为"]):
            if q_cols[idx].button(cname, use_container_width=True):
                st.session_state["company_input_val"] = cname
                st.rerun()

        c1, c2 = st.columns([3.5, 1.3])
        company_name = c1.text_input(
            "输入目标企业名称",
            value=st.session_state.get("company_input_val", default_comp),
            placeholder="例如：字节跳动 / 美团 / 蚂蚁集团 / 任意目标公司...",
        )
        if c2.button("🔍 启动实时联网背调", type="primary", use_container_width=True):
            if len(company_name.strip()) < 2:
                st.error("🛑 触发异常拦截：请输入至少 2 个字的有效企业名称。")
            else:
                with st.status(f"正在对「{company_name.strip()}」执行实时联网背调...", expanded=True) as status:
                    st.write("① 通过 MCP 调用外部联网搜索插件抓取最新公开动态与招聘评价...")
                    st.write("② 检索本地知识库《劳动法与避雷指南》《谈薪策略》...")
                    st.write("③ 子智能体 B 正在综合研判并生成结构化入职决策报告...")
                    comp_res = workflow.run_company_research(
                        company_name.strip(), st.session_state["target_role"]
                    )
                    status.update(label="✅ 企业背调与避雷报告生成完成！", state="complete")
                record_telemetry(comp_res["traces"], comp_res["mcp_logs"])
                st.session_state["company_result"] = comp_res
                st.rerun()

        comp_res = st.session_state.get("company_result")
        if comp_res:
            sr = comp_res["search_result"]
            if sr["ok"]:
                st.success(f"🌐 实时联网插件命中：{sr['source']}（抓取 {len(sr['snippets'])} 条公开网页情报）")
                with st.expander("🔗 查看实时抓取到的原始网页情报来源", expanded=False):
                    for s in sr["snippets"]:
                        link = f"（[查看来源]({s['url']})）" if s.get("url") else ""
                        st.markdown(f"- **{s['title']}** {link}  \n  {s['content']}")
            else:
                st.warning(f"🛡️ 联网插件已触发异常降级分支：{sr['reason']}")

            with st.container(border=True):
                st.markdown(comp_res["report_md"])

            with st.expander("📚 查看本次引用的 RAG 避坑与谈薪知识库片段"):
                for hit in comp_res["rag_hits"]:
                    st.markdown(f"**`{hit.chunk.chunk_id}` · `{hit.chunk.source}` · {hit.chunk.title}**（相似度 `{hit.score}`）")
                    st.caption(hit.chunk.content[:340])

    # ==================== TAB 3 ====================
    with tab3:
        st.markdown(
            "全链路执行：**循环状态机 + RAG 岗位高频真题 + 多模态语音播报 → 子智能体 C（严厉面试官）→ 终局五维雷达复盘**"
        )
        ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([2, 1.3, 1.2, 1])
        max_rounds = ctrl1.slider("模拟面试轮次（循环节点）", min_value=2, max_value=5, value=3)
        st.session_state["tts_enabled"] = ctrl2.toggle("🔊 开启面试官语音播报", value=st.session_state["tts_enabled"])
        start_btn = ctrl3.button("🎙️ 开始模拟面试", type="primary", use_container_width=True)
        reset_btn = ctrl4.button("🔄 重置", use_container_width=True)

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
                st.error(f"🛑 **触发异常处理分支 [{val.error_type}]**：{val.message}")
            else:
                with st.spinner("严厉面试官正在审阅简历并从 RAG 题库抽题..."):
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
                    "🏁 模拟面试已圆满结束 · 已生成五维复盘评分报告"
                    if st.session_state["interview_finished"]
                    else f"🔥 面试进行中：第 {cur_r} / {max_r} 轮深度追问"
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
                st.plotly_chart(
                    build_radar_chart(
                        st.session_state["interview_scores"],
                        projected_dims=None,
                        title="模拟面试五维表现雷达评估",
                    ),
                    use_container_width=True,
                )

            if not st.session_state["interview_finished"]:
                ans = st.chat_input("输入你的面试作答，按回车提交给严厉面试官点评并进入下一轮...")
                if ans:
                    history_before = list(st.session_state["interview_messages"])
                    st.session_state["interview_messages"].append({"role": "user", "content": ans})
                    next_round = cur_r + 1
                    st.session_state["interview_round"] = next_round

                    with st.spinner("面试官正在犀利点评并准备下一题..."):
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
                with st.expander("📚 查看面试官召回的 RAG 岗位真题依据"):
                    for hit in st.session_state["interview_rag_hits"]:
                        st.markdown(f"**`{hit.chunk.chunk_id}` · `{hit.chunk.source}` · {hit.chunk.title}**（相似度 `{hit.score}`）")
                        st.caption(hit.chunk.content[:320])

    # ==================== TAB 4 ====================
    with tab4:
        st.markdown(
            "全链路执行：**跨智能体上下文协同（承接简历诊断识别出的短板）→ 子智能体 D（7 天求职冲刺规划师）**"
        )
        diag_res = st.session_state.get("diagnosis_result")
        missing_kws = diag_res["metrics"]["missing_keywords"] if diag_res else []
        if missing_kws:
            st.caption(f"🔗 已自动承接上游「简历诊断官」识别出的待补齐短板：`{'`、`'.join(missing_kws[:6])}`")
        else:
            st.caption("💡 提示：建议先运行「分支 1 简历诊断」，规划师将自动承接你的个人缺失技能清单。")

        if st.button("🗓️ 生成我的 7 天靶向求职冲刺计划", type="primary"):
            val = workflow.validate_inputs(
                st.session_state["resume_text"], st.session_state["jd_text"], require_jd=True
            )
            if not val.valid:
                record_telemetry(val.traces)
                st.error(f"🛑 **触发异常处理分支 [{val.error_type}]**：{val.message}")
            else:
                with st.spinner("子智能体 D 正在整合你的能力短板并编排 7 天冲刺日程..."):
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
            with st.container(border=True):
                st.markdown(rm_res["plan_md"])
            st.download_button(
                "⬇️ 下载 7 天冲刺行动计划 (.md)",
                data=rm_res["plan_md"].encode("utf-8"),
                file_name=f"{st.session_state['target_role']}_7天冲刺计划.md",
                mime="text/markdown",
            )


if __name__ == "__main__":
    main()
