from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

from core.llm_client import LLMClient
from core.mcp_server import JobPilotMCPServer
from core.rag import LocalKnowledgeBase, RetrievedChunk


@dataclass
class TraceStep:
    node: str
    tech_tag: str
    status: str  # "success" | "warning" | "blocked"
    detail: str


@dataclass
class ValidationResult:
    valid: bool
    error_type: str = ""
    message: str = ""
    traces: List[TraceStep] = field(default_factory=list)


RESUME_HINTS = (
    "教育", "本科", "硕士", "大学", "专业", "技能", "项目", "实习",
    "工作", "经历", "简历", "负责", "开发", "获奖", "python", "java",
    "sql", "产品", "运营", "分析", "学校", "学院", "成绩",
)


class JobPilotWorkflow:
    """
    JobPilot AI 核心工作流与多智能体编排引擎（V2.0 正式版）：
    - 节点 1：异常校验分支（拦截非简历图片、无效简历、过短 JD）
    - 节点 2：智能意图识别与多分支路由（支持自然语言指令分流）
    - 节点 3A：子智能体 A「简历诊断与 STAR 重构官」+ MCP 算分/RAG/PDF 导出
    - 节点 3B：子智能体 B「企业情报与避雷分析师」+ MCP 实时联网/RAG
    - 节点 3C：子智能体 C「严厉面试官」+ 多轮循环追问 + 雷达复盘评分
    - 节点 3D：子智能体 D「7 天求职冲刺规划师」+ 跨智能体上下文协同
    """

    def __init__(self, llm: LLMClient, kb: LocalKnowledgeBase, tavily_key: str = "") -> None:
        self.llm = llm
        self.kb = kb
        self.mcp = JobPilotMCPServer(kb=kb, tavily_key=tavily_key)

    def classify_intent(self, user_command: str) -> Dict[str, Any]:
        """意图识别节点：将自然语言需求路由到对应子智能体分支。"""
        text = (user_command or "").strip()
        if not text:
            return {"intent": "resume", "label": "简历诊断与靶向改写", "confidence": 0.95}

        if self.llm.is_live:
            try:
                res = self.llm.chat_json(
                    system_prompt=(
                        "你是求职系统的意图识别路由器。请将用户输入分类为以下 5 类之一："
                        "screen（筛选岗位/海选/对比多个岗位/帮我挑工作）、"
                        "resume（改简历/匹配度/诊断/导出PDF）、company（查公司/背调/避雷/薪资风评）、"
                        "interview（模拟面试/押题/练习回答）、roadmap（学习计划/7天冲刺/备考规划）。"
                        "严格返回 JSON：{\"intent\":\"...\",\"label\":\"...\",\"confidence\":0.95,\"company_name\":\"如提到公司则提取否则空字符串\"}"
                    ),
                    user_prompt=f"用户需求：{text}",
                )
                if res.get("intent") in {"screen", "resume", "company", "interview", "roadmap"}:
                    return res
            except Exception:
                pass

        # 规则兜底路由
        low = text.lower()
        if any(
            k in low
            for k in (
                "筛选", "海选", "挑工作", "选岗位", "选岗", "筛岗", "推荐岗位",
                "意愿", "工作时间", "稳定性", "多个岗位", "批量", "对比岗位",
                "适合的工作", "岗位里",
            )
        ) or ("薪资" in low and "地点" in low):
            return {"intent": "screen", "label": "批量岗位智能筛选（海选看板）", "confidence": 0.94, "company_name": ""}
        if any(k in low for k in ("面试", "押题", "追问", "面试官", "面经")):
            return {"intent": "interview", "label": "靶向多轮模拟面试", "confidence": 0.92, "company_name": ""}
        if any(k in low for k in ("公司", "背调", "避雷", "风评", "加班", "企业", "跳动", "腾讯", "阿里", "华为", "美团")):
            return {"intent": "company", "label": "目标企业实时背调", "confidence": 0.91, "company_name": ""}
        if any(k in low for k in ("计划", "规划", "路线", "冲刺", "怎么准备", "学习")):
            return {"intent": "roadmap", "label": "7 天求职冲刺规划", "confidence": 0.90, "company_name": ""}
        return {"intent": "resume", "label": "简历诊断与靶向改写", "confidence": 0.93, "company_name": ""}

    def validate_inputs(
        self, resume_text: str, jd_text: str, require_jd: bool = True
    ) -> ValidationResult:
        traces: List[TraceStep] = []
        clean_resume = (resume_text or "").strip()
        clean_jd = (jd_text or "").strip()

        if "[非简历图片" in clean_resume:
            traces.append(
                TraceStep(
                    node="异常校验守卫节点",
                    tech_tag="多模态鉴伪 + 异常处理分支",
                    status="blocked",
                    detail="视觉通道识别为非简历图像（如风景/日常图），主动熔断流程以节约算力。",
                )
            )
            return ValidationResult(
                valid=False,
                error_type="NON_RESUME_IMAGE",
                message="检测到您上传的似乎不是求职简历（视觉特征判定为日常/风景图片）。系统已安全触发异常拦截分支，请重新上传清晰的简历 PDF 或截图。",
                traces=traces,
            )

        hint_hits = sum(1 for h in RESUME_HINTS if h in clean_resume.lower())
        if len(clean_resume) < 40 or hint_hits < 2:
            traces.append(
                TraceStep(
                    node="异常校验守卫节点",
                    tech_tag="逻辑判断 + 异常处理分支",
                    status="blocked",
                    detail=f"简历文本特征不足（字数={len(clean_resume)}，命中求职特征词={hint_hits}），阻断下游调用。",
                )
            )
            return ValidationResult(
                valid=False,
                error_type="INVALID_RESUME",
                message="未检测到有效的简历内容（缺少教育背景、技能或项目经历）。请上传完整简历文件，或点击上方「一键加载示例场景」。",
                traces=traces,
            )

        if require_jd and len(clean_jd) < 15:
            traces.append(
                TraceStep(
                    node="异常校验守卫节点",
                    tech_tag="逻辑判断 + 异常处理分支",
                    status="blocked",
                    detail=f"目标岗位 JD 信息不足（字数={len(clean_jd)}），触发异常拦截。",
                )
            )
            return ValidationResult(
                valid=False,
                error_type="INVALID_JD",
                message="目标岗位 JD 过短（少于 15 字），无法完成精准靶向匹配。请粘贴完整岗位职责，或点击「一键填入示例 JD」。",
                traces=traces,
            )

        traces.append(
            TraceStep(
                node="异常校验守卫节点",
                tech_tag="逻辑判断 + 输入守卫",
                status="success",
                detail=f"简历（{len(clean_resume)} 字）与目标 JD（{len(clean_jd)} 字）全部通过合法性校验。",
            )
        )
        return ValidationResult(valid=True, traces=traces)

    def run_resume_diagnosis(
        self, resume_text: str, jd_text: str, target_role: str = "目标岗位"
    ) -> Dict[str, Any]:
        traces: List[TraceStep] = [
            TraceStep(
                node="意图路由节点",
                tech_tag="意图识别 + 工作流编排",
                status="success",
                detail="路由至分支 A「子智能体：简历诊断与 STAR 重构官」。",
            )
        ]

        # 1. MCP 调用 Python 代码计算模块
        metrics = self.mcp.call_tool(
            "score_resume_jd", {"resume_text": resume_text, "jd_text": jd_text}
        )
        traces.append(
            TraceStep(
                node="MCP · 量化算分工具",
                tech_tag="MCP 协议 + Python 代码模块",
                status="success",
                detail=(
                    f"初始匹配度 {metrics['overall_score']} 分 → 优化预期 {metrics['projected_score']} 分"
                    f"（命中 {len(metrics['matched_keywords'])} 词 / 缺失 {len(metrics['missing_keywords'])} 词）。"
                ),
            )
        )

        # 2. MCP 调用本地向量知识库 RAG
        rag_hits: List[RetrievedChunk] = self.mcp.call_tool(
            "query_career_rag",
            {"query": f"简历 STAR 法则 量化 ATS 初筛 {target_role} {jd_text[:150]}", "top_k": 3},
        )
        rag_context = "\n\n".join(
            f"[{h.chunk.chunk_id} | {h.chunk.source} | {h.chunk.title} | 相似度 {h.score}]\n{h.chunk.content}"
            for h in rag_hits
        )
        traces.append(
            TraceStep(
                node="MCP · 本地向量知识库 RAG",
                tech_tag="知识库 + RAG（scikit-learn）",
                status="success",
                detail=f"向量检索召回 {len(rag_hits)} 条权威规范（最高余弦相似度 {rag_hits[0].score if rag_hits else 0}）。",
            )
        )

        # 3. 子智能体 A：DeepSeek 真实深度诊断与 STAR 改写
        if self.llm.is_live:
            system_prompt = (
                "你是顶级大厂资深技术招聘官与「简历 STAR 重构专家」。请严格按以下要求工作：\n"
                "1. 深度结合【原始简历】、【目标岗位 JD】、【量化算分结果】与【RAG 知识库规范】输出专业、具体、一针见血的诊断；\n"
                "2. 严禁凭空捏造用户没做过的公司或虚假经历，但在改写时要用 STAR 法则强化动词与结构，对缺失数据可用「[建议补充：如降低XX%]」标注；\n"
                "3. 严格输出一个合法 JSON 对象，必须包含以下字段：\n"
                "   - candidate_name (字符串，从简历中提取姓名)\n"
                "   - summary (字符串，120字以内高管级总评)\n"
                "   - ats_verdict (字符串，一句话评估 ATS 机器初筛风险等级，如“中风险：缺少核心关键词”)\n"
                "   - strengths (字符串数组，3条亮点)\n"
                "   - weaknesses (字符串数组，3条致命短板)\n"
                "   - comparisons (对象数组，2~3条，每项含 before, after, reason)\n"
                "   - rewritten_resume_md (完整改写后的 Markdown 简历，含 ## 教育背景、## 核心技能、## 核心项目经历 等清晰二级标题，适合直接排版导出 A4 PDF)。"
            )
            user_prompt = (
                f"【目标岗位】{target_role}\n\n"
                f"【目标 JD】\n{jd_text}\n\n"
                f"【候选人原始简历】\n{resume_text}\n\n"
                f"【Python 量化算分结果】\n综合匹配度：{metrics['overall_score']}/100；"
                f"已命中词：{metrics['matched_keywords']}；缺失关键词：{metrics['missing_keywords']}\n\n"
                f"【RAG 检索到的知识库规范】\n{rag_context}"
            )
            try:
                agent_out = self.llm.chat_json(system_prompt, user_prompt)
                traces.append(
                    TraceStep(
                        node="子智能体 A：简历重构官",
                        tech_tag=f"多智能体协作（{self.llm.config.model}）",
                        status="success",
                        detail="DeepSeek 真实大模型已完成 ATS 诊断、STAR 对比重构与新版简历生成。",
                    )
                )
            except Exception as exc:
                agent_out = self._demo_resume_diagnosis(resume_text, target_role, metrics)
                traces.append(
                    TraceStep(
                        node="子智能体 A（异常降级）",
                        tech_tag="异常处理分支",
                        status="warning",
                        detail=f"API 响应异常（{exc}），已自动触发兜底分支保障输出不中断。",
                    )
                )
        else:
            agent_out = self._demo_resume_diagnosis(resume_text, target_role, metrics)
            traces.append(
                TraceStep(
                    node="子智能体 A：简历重构官",
                    tech_tag="多智能体协作（离线演示模式）",
                    status="success",
                    detail="已完成靶向诊断、STAR 改写对比与新版简历生成。",
                )
            )

        # 4. MCP 调用自定义简历导出插件（同时生成原生中文 A4 PDF + HTML）
        candidate_name = str(agent_out.get("candidate_name") or "求职者").strip()
        rewritten_md = str(agent_out.get("rewritten_resume_md") or resume_text).strip()
        bundle = self.mcp.call_tool(
            "export_resume_bundle",
            {
                "candidate_name": candidate_name,
                "target_role": target_role,
                "rewritten_markdown": rewritten_md,
            },
        )
        traces.append(
            TraceStep(
                node="MCP · 自定义 PDF 导出插件",
                tech_tag="自定义插件 + ReportLab PDF",
                status="success",
                detail=f"已生成正式 A4 中文 PDF 简历（{len(bundle['pdf_bytes']) // 1024} KB）与现代商务 HTML 版。",
            )
        )

        return {
            "metrics": metrics,
            "rag_hits": rag_hits,
            "diagnosis": agent_out,
            "pdf_bytes": bundle["pdf_bytes"],
            "html_resume": bundle["html_str"],
            "traces": traces,
            "mcp_logs": self.mcp.recent_logs_json(6),
        }

    def run_company_research(self, company_name: str, target_role: str = "") -> Dict[str, Any]:
        traces: List[TraceStep] = [
            TraceStep(
                node="意图路由节点",
                tech_tag="意图识别 + 工作流编排",
                status="success",
                detail=f"路由至分支 B「子智能体：企业情报与避雷分析师」（目标：{company_name}）。",
            )
        ]

        # 1. MCP 调用实时联网搜索插件
        search_res = self.mcp.call_tool("search_company_intel", {"company_name": company_name})
        traces.append(
            TraceStep(
                node="MCP · 实时联网搜索插件",
                tech_tag="外部插件 + 超时降级",
                status="success" if search_res["ok"] else "warning",
                detail=(
                    f"{search_res['source']}：成功抓取 {len(search_res['snippets'])} 条公开网页情报。"
                    if search_res["ok"]
                    else f"{search_res['source']}：{search_res['reason']}"
                ),
            )
        )

        # 2. MCP 调用 RAG 检索劳动法与谈薪策略
        rag_hits: List[RetrievedChunk] = self.mcp.call_tool(
            "query_career_rag",
            {"query": "试用期 劳动合同 薪资结构 避雷 谈薪 面试反问", "top_k": 3},
        )
        rag_context = "\n\n".join(f"[{h.chunk.chunk_id} | {h.chunk.title}]\n{h.chunk.content}" for h in rag_hits)
        traces.append(
            TraceStep(
                node="MCP · 本地向量知识库 RAG",
                tech_tag="知识库 + RAG",
                status="success",
                detail=f"召回 {len(rag_hits)} 条劳动法合规、薪资拆解与反问策略知识。",
            )
        )

        # 3. 子智能体 B 生成结构化背调报告
        if self.llm.is_live:
            system_prompt = (
                "你是「企业情报与求职避雷分析师」。请基于提供的实时联网搜索结果和本地避坑知识库，"
                "为求职者生成一份专业、客观、正式的 Markdown《企业背调与入职决策报告》，必须包含：\n"
                "### 1. 企业概况与核心业务线\n"
                "### 2. 近期公开动态与岗位环境（引用搜索到的真实片段；如联网降级请明确标注）\n"
                "### 3. 入职前必查避雷与合同核验清单（务必引用知识库中的试用期/社保/薪资结构法规要点）\n"
                "### 4. 终面高情商反问话术（3个直接可用的问题）\n"
                "不要编造未经证实的负面谣言，保持客观专业。"
            )
            snippets_text = "\n".join(
                f"- {s['title']} ({s['url']}): {s['content']}" for s in search_res["snippets"]
            ) or "（本次实时检索未返回足够片段，请基于公开常识给出分析框架并提醒候选人进一步核验）"
            user_prompt = (
                f"目标企业：{company_name}\n目标岗位：{target_role or '未指定'}\n\n"
                f"【实时联网检索结果】\n{snippets_text}\n\n"
                f"【RAG 避坑与谈薪知识库】\n{rag_context}"
            )
            try:
                report_md = self.llm.chat(system_prompt, user_prompt, temperature=0.35)
                traces.append(
                    TraceStep(
                        node="子智能体 B：企业背调官",
                        tech_tag=f"多智能体协作（{self.llm.config.model}）",
                        status="success",
                        detail="DeepSeek 已融合实时联网情报与法规知识库，生成正式背调报告。",
                    )
                )
            except Exception as exc:
                report_md = self._demo_company_report(company_name, target_role, search_res)
                traces.append(
                    TraceStep(
                        node="子智能体 B（异常降级）",
                        tech_tag="异常处理分支",
                        status="warning",
                        detail=f"模型请求异常（{exc}），已切换兜底分析报告。",
                    )
                )
        else:
            report_md = self._demo_company_report(company_name, target_role, search_res)
            traces.append(
                TraceStep(
                    node="子智能体 B：企业背调官",
                    tech_tag="多智能体协作（离线演示模式）",
                    status="success",
                    detail="已生成企业背调与避雷核查报告。",
                )
            )

        return {
            "search_result": search_res,
            "rag_hits": rag_hits,
            "report_md": report_md,
            "traces": traces,
            "mcp_logs": self.mcp.recent_logs_json(6),
        }

    def run_interview_turn(
        self,
        resume_text: str,
        jd_text: str,
        target_role: str,
        history: List[Dict[str, str]],
        user_answer: str,
        current_round: int,
        max_rounds: int = 3,
    ) -> Tuple[str, bool, Dict[str, int] | None, List[RetrievedChunk], List[TraceStep], List[Dict[str, Any]]]:
        """
        子智能体 C：严厉面试官（多轮循环节点）。
        返回: (assistant_reply, is_finished, eval_scores, rag_hits, traces, mcp_logs)
        """
        is_final_eval = current_round > max_rounds
        traces: List[TraceStep] = [
            TraceStep(
                node=(
                    "模拟面试复盘评估节点"
                    if is_final_eval
                    else f"模拟面试循环节点（第 {current_round}/{max_rounds} 轮）"
                ),
                tech_tag="循环状态机 + 多智能体协作",
                status="success",
                detail="由「子智能体 C：严厉面试官」结合上下文与简历漏洞开展靶向追问。",
            )
        ]

        rag_hits: List[RetrievedChunk] = self.mcp.call_tool(
            "query_career_rag",
            {"query": f"高频面试真题 考点 框架 {target_role} {jd_text[:120]}", "top_k": 2},
        )
        rag_context = "\n\n".join(f"[{h.chunk.chunk_id} | {h.chunk.title}]\n{h.chunk.content}" for h in rag_hits)
        traces.append(
            TraceStep(
                node="MCP · 面试真题 RAG 检索",
                tech_tag="知识库 + RAG",
                status="success",
                detail=f"召回 {len(rag_hits)} 条目标岗位高频面试真题与答题框架。",
            )
        )

        eval_scores: Dict[str, int] | None = None

        if self.llm.is_live:
            if is_final_eval:
                system_prompt = (
                    "你是资深招聘面试官。本次多轮模拟面试已全部结束，请严格输出一个 JSON 对象：\n"
                    "{\n"
                    '  "scores": {"专业技术深度": 0-100整数, "逻辑表达清晰度": 0-100整数, "项目实战真实度": 0-100整数, "岗位需求契合度": 0-100整数, "抗压与应变能力": 0-100整数},\n'
                    '  "report_md": "完整的 Markdown《模拟面试综合复盘报告》，包含综合结论、亮点、暴露出的薄弱点、以及针对刚才每一道题的【高分参考话术】"\n'
                    "}"
                )
                transcript = "\n".join(
                    f"{'面试官' if m['role'] == 'assistant' else '候选人'}：{m['content']}"
                    for m in history
                )
                user_prompt = (
                    f"目标岗位：{target_role}\n\n"
                    f"【完整面试记录】\n{transcript}\n候选人最终回答：{user_answer}\n\n"
                    "请客观公正打分并输出复盘报告 JSON。"
                )
                try:
                    out = self.llm.chat_json(system_prompt, user_prompt)
                    eval_scores = out.get("scores") or {
                        "专业技术深度": 80,
                        "逻辑表达清晰度": 84,
                        "项目实战真实度": 79,
                        "岗位需求契合度": 82,
                        "抗压与应变能力": 83,
                    }
                    reply = str(out.get("report_md") or "面试复盘已生成。")
                    return reply, True, eval_scores, rag_hits, traces, self.mcp.recent_logs_json(6)
                except Exception as exc:
                    traces.append(
                        TraceStep(
                            node="面试评估（异常降级）",
                            tech_tag="异常处理分支",
                            status="warning",
                            detail=f"复盘评分异常（{exc}），切换兜底复盘报告。",
                        )
                    )
            else:
                system_prompt = (
                    f"你是目标岗位「{target_role}」的资深严厉面试官。现在是第 {current_round}/{max_rounds} 轮面试。\n"
                    "规则：\n"
                    "1. 语气专业、正式、略带压迫感，不要过度客套；\n"
                    "2. 如果是第 1 轮，直接开场并针对候选人简历中最薄弱或最关键的项目提出第 1 个深度追问；\n"
                    "3. 如果是第 2 轮及以后，先用 2~3 句话一针见血地点评候选人刚才的回答（指出亮点与漏洞），再紧扣 JD 或 RAG 考点抛出下一道题；\n"
                    "4. 每次严格只问 1 个核心问题，字数控制在 220 字以内，便于语音播报。\n\n"
                    f"【候选人简历】\n{resume_text[:1300]}\n\n"
                    f"【目标 JD】\n{jd_text[:800]}\n\n"
                    f"【RAG 岗位高频真题参考】\n{rag_context}"
                )
                user_prompt = user_answer or "面试官您好，我已准备好，请开始模拟面试。"
                try:
                    reply = self.llm.chat(system_prompt, user_prompt, history=history, temperature=0.5)
                    return reply, False, None, rag_hits, traces, self.mcp.recent_logs_json(6)
                except Exception as exc:
                    traces.append(
                        TraceStep(
                            node="面试官（异常降级）",
                            tech_tag="异常处理分支",
                            status="warning",
                            detail=f"大模型调用异常（{exc}），已切换内置面试脚本。",
                        )
                    )

        # 演示模式 / 降级兜底
        reply = self._demo_interview_reply(target_role, current_round, max_rounds)
        if is_final_eval:
            eval_scores = {
                "专业技术深度": 80,
                "逻辑表达清晰度": 86,
                "项目实战真实度": 78,
                "岗位需求契合度": 82,
                "抗压与应变能力": 85,
            }
        return reply, is_final_eval, eval_scores, rag_hits, traces, self.mcp.recent_logs_json(6)

    def run_career_roadmap(
        self,
        resume_text: str,
        jd_text: str,
        target_role: str,
        missing_keywords: List[str],
    ) -> Dict[str, Any]:
        """子智能体 D：求职 7 天冲刺行动规划师（跨智能体上下文协同）。"""
        traces: List[TraceStep] = [
            TraceStep(
                node="子智能体 D：7 天冲刺规划师",
                tech_tag="多智能体上下文协同",
                status="success",
                detail="接收上游简历诊断缺失关键词，制定个性化 7 天靶向冲刺计划。",
            )
        ]

        rag_hits: List[RetrievedChunk] = self.mcp.call_tool(
            "query_career_rag",
            {"query": f"高频考点 谈薪 面试准备 {target_role} {' '.join(missing_keywords[:5])}", "top_k": 2},
        )
        rag_context = "\n\n".join(f"[{h.chunk.title}]\n{h.chunk.content}" for h in rag_hits)

        if self.llm.is_live:
            system_prompt = (
                "你是「资深职业规划与求职冲刺教练」。请根据候选人简历现状、目标岗位 JD 以及上游智能体识别出的缺失技能，"
                "制定一份极度落地、可直接执行的《7 天靶向求职冲刺行动表》（Markdown 格式）：\n"
                "- 用 Markdown 表格呈现 Day 1 到 Day 7 的每日核心目标、具体实操任务与验收产出；\n"
                "- 结尾给出 3 条针对本岗位的投递渠道与冲刺建议。"
            )
            user_prompt = (
                f"目标岗位：{target_role}\n"
                f"上游诊断识别出的缺失关键词：{', '.join(missing_keywords) or '需强化项目量化深度'}\n"
                f"简历摘要：{resume_text[:800]}\n"
                f"JD 摘要：{jd_text[:800]}\n"
                f"RAG 参考：{rag_context}"
            )
            try:
                plan_md = self.llm.chat(system_prompt, user_prompt, temperature=0.4)
                return {
                    "plan_md": plan_md,
                    "rag_hits": rag_hits,
                    "traces": traces,
                    "mcp_logs": self.mcp.recent_logs_json(6),
                }
            except Exception as exc:
                traces.append(
                    TraceStep(
                        node="冲刺规划师（异常降级）",
                        tech_tag="异常处理分支",
                        status="warning",
                        detail=f"API 异常（{exc}），已切换内置 7 天计划模板。",
                    )
                )

        miss = "、".join(missing_keywords[:4]) or "高并发优化、RAG 评测指标"
        plan_md = (
            f"### 🗓️ 「{target_role}」7 天靶向冲刺行动表\n\n"
            "| 天数 | 核心主题 | 具体落地任务 | 验收产出物 |\n"
            "| :--- | :--- | :--- | :--- |\n"
            "| **Day 1** | 简历定稿与 ATS 对齐 | 按 STAR 法则补齐项目量化指标，导出 A4 正式 PDF 简历 | 可投递终版 PDF 简历 |\n"
            f"| **Day 2-3** | 核心短板突击 | 针对缺失关键词（**{miss}**）完成原理梳理与小型 Demo 实操 | 1 份核心技术笔记 |\n"
            "| **Day 4** | 项目深挖防拷打 | 为简历中每段项目准备 5 个“为什么这样设计 / 遇到什么坑”的问答 | 项目深挖 QA 文档 |\n"
            "| **Day 5** | 企业背调与精准投递 | 筛选 15 家目标企业，完成背调避雷并分批次精准投递 | 投递进度追踪表 |\n"
            "| **Day 6** | 高压全真模拟面试 | 在本系统完成 2 轮严厉面试官追问与语音复盘 | 面试评分达到 85+ |\n"
            "| **Day 7** | 谈薪与反问准备 | 结合《谈薪与反问策略》准备薪资带宽与 3 个终面高情商反问 | 终面谈薪清单 |\n"
        )
        return {
            "plan_md": plan_md,
            "rag_hits": rag_hits,
            "traces": traces,
            "mcp_logs": self.mcp.recent_logs_json(6),
        }

    def run_batch_job_screening(
        self,
        resume_text: str,
        jobs: List[Dict[str, Any]],
        preferences: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        子智能体 E：批量岗位海选与多维意愿决策顾问（1 份简历 + 5 维求职意愿 + 排雷红线 vs N 个岗位）。
        """
        traces: List[TraceStep] = [
            TraceStep(
                node="意图路由节点",
                tech_tag="意图识别 + 双阶段工作流编排",
                status="success",
                detail=f"路由至「子智能体 E：批量岗位海选顾问」（共载入 {len(jobs)} 个候选岗位）。",
            )
        ]

        # 1. MCP 调用融合批处理算分与排雷引擎
        ranking_res = self.mcp.call_tool(
            "batch_screen_jobs",
            {"resume_text": resume_text, "jobs": jobs, "preferences": preferences},
        )
        traces.append(
            TraceStep(
                node=f"MCP · 循环批处理筛选引擎（共 {ranking_res['total_jobs']} 次循环）",
                tech_tag="循环节点 + Python 代码模块 + MCP",
                status="success",
                detail=(
                    f"完成硬约束过滤、5 维意愿加权与能力算分：通过 {ranking_res['passed_count']} 岗"
                    f"（含排雷拦截 {ranking_res['risk_count']} 岗，简历联动：{'是' if ranking_res['has_resume'] else '纯意愿模式'}）。"
                ),
            )
        )

        if ranking_res["zero_match"]:
            traces.append(
                TraceStep(
                    node="意愿冲突守卫节点",
                    tech_tag="条件逻辑判断 + Pareto 冲突降级",
                    status="blocked",
                    detail="当前硬性求职意愿相互冲突导致 0 岗位命中，已自动生成 Pareto 放宽建议与 Top 3 折中推荐。",
                )
            )

        # 2. MCP 调用 RAG 检索避坑指南
        rag_hits: List[RetrievedChunk] = self.mcp.call_tool(
            "query_career_rag",
            {"query": "求职避雷 培训贷 薪资结构 加班 稳定性 选岗决策 试用期", "top_k": 2},
        )
        rag_context = "\n\n".join(f"[{h.chunk.title}]\n{h.chunk.content}" for h in rag_hits)
        traces.append(
            TraceStep(
                node="MCP · 避坑知识库 RAG",
                tech_tag="知识库 + RAG",
                status="success",
                detail=f"召回 {len(rag_hits)} 条薪资结构、加班风险与选岗决策规范。",
            )
        )

        # 3. 子智能体 E 生成策略总评、投递建议、避坑提醒与逐岗理由
        ai_advice = self._demo_batch_advice(ranking_res, preferences)
        candidates = ranking_res["scored_jobs"][:12] or ranking_res["relaxed_candidates"][:3]

        if self.llm.is_live and candidates:
            compact_jobs = [
                {
                    "job_id": j["job_id"],
                    "company": j["company"],
                    "title": j["title"],
                    "city": j["city"],
                    "salary": f"{j.get('salary_min_k', 0)}-{j.get('salary_max_k', 0)}k",
                    "composite_score": j["composite_score"],
                    "preference_score": j["preference_score"],
                    "ability_score": j["ability_score"],
                    "overtime_level": j.get("overtime_level", ""),
                    "stability_level": j.get("stability_level", ""),
                    "quadrant": j["quadrant"],
                    "risk_hits": j["risk_hits"],
                    "missing_keywords": j["missing_keywords"][:3],
                }
                for j in candidates
            ]
            system_prompt = (
                "你是「资深求职海选与意愿决策顾问（子智能体 E）」。请根据 5 维求职意愿权重、四象限算分结果与避坑知识库，"
                "给出客观犀利的投递优先级策略与逐岗推荐/劝退理由。严格输出合法 JSON 对象：\n"
                "{\n"
                '  "executive_summary": "130字以内策略总评",\n'
                '  "decision_tips": ["建议1", "建议2", "建议3"],\n'
                '  "risk_alerts": ["风险提醒1", "风险提醒2"],\n'
                '  "job_reasons": {"JOB-01": "一句话精准推荐或劝退理由（25~45字）", ...}\n'
                "}"
            )
            user_prompt = (
                f"【归一化意愿权重】{ranking_res['normalized_weights']}\n"
                f"【是否触发 0 命中冲突】{ranking_res['zero_match']}\n"
                f"【批量算分排名结果】\n{compact_jobs}\n\n"
                f"【RAG 避坑知识库】\n{rag_context}"
            )
            try:
                parsed = self.llm.chat_json(system_prompt, user_prompt)
                if isinstance(parsed.get("executive_summary"), str) and parsed["executive_summary"].strip():
                    ai_advice = {
                        "executive_summary": parsed["executive_summary"],
                        "decision_tips": parsed.get("decision_tips") or ai_advice["decision_tips"],
                        "risk_alerts": parsed.get("risk_alerts") or ai_advice["risk_alerts"],
                        "job_reasons": parsed.get("job_reasons") if isinstance(parsed.get("job_reasons"), dict) else ai_advice["job_reasons"],
                    }
                traces.append(
                    TraceStep(
                        node="子智能体 E：岗位海选决策顾问",
                        tech_tag=f"多智能体协作（{self.llm.config.model}）",
                        status="success",
                        detail="DeepSeek 已结合意愿权重与排雷信号生成投递策略与逐岗点评。",
                    )
                )
            except Exception as exc:
                traces.append(
                    TraceStep(
                        node="子智能体 E（异常降级）",
                        tech_tag="异常处理分支",
                        status="warning",
                        detail=f"大模型点评异常（{exc}），已自动使用确定性规则点评兜底。",
                    )
                )
        else:
            traces.append(
                TraceStep(
                    node="子智能体 E：岗位海选决策顾问",
                    tech_tag="多智能体协作（离线演示模式）",
                    status="success",
                    detail="已基于 5 维意愿权重、四象限分布与排雷红线生成选岗策略与逐岗点评。",
                )
            )

        reasons_map = ai_advice.get("job_reasons") or {}
        for job in ranking_res["scored_jobs"] + ranking_res["relaxed_candidates"]:
            job["ai_reason"] = reasons_map.get(job["job_id"]) or self._fallback_job_reason(job)

        return {
            "ranking": ranking_res,
            "advice": ai_advice,
            "executive_summary": ai_advice.get("executive_summary", ""),
            "decision_tips": ai_advice.get("decision_tips", []),
            "risk_alerts": ai_advice.get("risk_alerts", []),
            "rag_hits": rag_hits,
            "traces": traces,
            "mcp_logs": self.mcp.recent_logs_json(6),
        }

    @staticmethod
    def _fallback_job_reason(job: Dict[str, Any]) -> str:
        if job.get("risk_hits"):
            return f"触发排雷红线（{'/'.join(job['risk_hits'])}），存在较高入职/作息风险，建议直接淘汰。"
        quad = str(job.get("quadrant", ""))
        if "黄金" in quad:
            return f"意愿（{job['preference_score']}分）与能力（{job.get('ability_score', '-')}分）双高，强烈建议锁定后精修简历主投。"
        if "梦想" in quad:
            miss = "、".join(job.get("missing_keywords", [])[:2]) or "核心技术深度"
            return f"高意愿高回报方向，建议针对缺失项「{miss}」补强后作为冲刺目标投递。"
        if "稳妥" in quad:
            return f"能力胜任度高（{job.get('ability_score', '-')}分），但薪资/作息或稳定性略折中，适合作为稳妥保底选项。"
        return "意愿契合度与当前简历匹配度均偏低，投入产出比不高，建议暂缓。"

    @classmethod
    def _demo_batch_advice(
        cls, ranking_res: Dict[str, Any], preferences: Dict[str, Any]
    ) -> Dict[str, Any]:
        weights = ranking_res["normalized_weights"]
        top_dim = max(weights.items(), key=lambda kv: kv[1])[0]
        top_pct = int(round(weights[top_dim] * 100))

        if ranking_res["zero_match"]:
            relaxed = ranking_res["relaxed_candidates"]
            best_alt = relaxed[0] if relaxed else {}
            return {
                "executive_summary": (
                    f"您的核心权重倾向「{top_dim}（{top_pct}%）」，但当前叠加的硬约束相互排斥，导致 {ranking_res['total_jobs']} 个岗位中 0 个完全命中。"
                    f"建议参考 Pareto 放宽方案微调 1 项条件（例如优先考虑折中榜首「{best_alt.get('company', '备选企业')}」）。"
                ),
                "decision_tips": [
                    "明确“唯一不可妥协项”（如城市或绝不重度加班），将次要条件从硬过滤改为权重打分。",
                    "若同时看重高薪与少加班，可重点关注外企研发中心或头部银行金融科技岗。",
                    "选中下方折中备选岗位后，可直接点击「设为目标并去改简历」测试具体人岗差距。",
                ],
                "risk_alerts": [
                    "警惕同时承诺“零基础高薪 + 岗前收费/签培训协议”的伪管培生岗位。",
                    "引用 RAG 规范：签约前重点核对试用期工资（不得低于转正 80%）与合同约定工作地点。",
                ],
                "job_reasons": {
                    j["job_id"]: cls._fallback_job_reason(j)
                    for j in ranking_res["relaxed_candidates"]
                },
            }

        scored = ranking_res["scored_jobs"]
        normal_top = [j for j in scored if not j.get("is_risk_flagged")]
        top_names = "、".join(f"{j['company']}（{j['title']}）" for j in normal_top[:2]) or "暂无"
        q_counts = ranking_res["quadrant_counts"]
        gold_cnt = q_counts.get("🌟 黄金首选岗", 0)
        sprint_cnt = q_counts.get("🚀 梦想冲刺岗", 0)
        risk_cnt = ranking_res.get("risk_count", 0)
        top1_ref = normal_top[0] if normal_top else (scored[0] if scored else {})

        return {
            "executive_summary": (
                f"在您的「{top_dim}（权重 {top_pct}%）」主导意愿下，共通过 **{ranking_res['passed_count']} 个**岗位："
                f"锁定 **{gold_cnt} 个黄金首选岗** 与 **{sprint_cnt} 个梦想冲刺岗**（主推 **{top_names}**），"
                f"并成功排雷预警 **{risk_cnt} 个外包/培训贷/高危岗**。"
            ),
            "decision_tips": [
                f"**优先主投**：先锁定 {top_names} 一键跳转到「简历诊断与重构」，补齐缺失关键词后优先投递。",
                "**四象限分层**：黄金首选直接冲；梦想冲刺用 7 天计划补短板；稳妥保底作心态托底。",
                "**一票排雷**：对标红的「🛑 高危排雷」岗位建议直接跳过，避免浪费校招宝贵投递机会。",
            ],
            "risk_alerts": [
                f"榜首岗位作息评级为「{top1_ref.get('overtime_level', '待核实')}」、稳定性「{top1_ref.get('stability_level', '待核实')}」，锁定后建议顺手做一次「企业实时背调」。",
                "引用 RAG 避雷指南：重点核对固定底薪与绩效比例，坚决拒签含培训贷、分期扣款的入职协议。",
            ],
            "job_reasons": {
                j["job_id"]: cls._fallback_job_reason(j) for j in scored
            },
        }

    @staticmethod
    def _demo_resume_diagnosis(
        resume_text: str, target_role: str, metrics: Dict[str, Any]
    ) -> Dict[str, Any]:
        first_line = resume_text.splitlines()[0].strip() if resume_text.strip() else "求职者"
        name = first_line.split("|")[0].strip()[:12] or "林明远"
        missing_str = "、".join(metrics["missing_keywords"][:5]) or "Redis 缓存、RAG 评测指标"

        return {
            "candidate_name": name,
            "ats_verdict": f"中风险：初始匹配度 {metrics['overall_score']} 分，缺少 {len(metrics['missing_keywords'])} 个 JD 核心检索词",
            "summary": (
                f"当前简历与「{target_role}」综合匹配度为 **{metrics['overall_score']} 分**（优化后预计可达 **{metrics['projected_score']} 分**）。"
                f"候选人具备良好专业基础，但项目表述停留在“功能罗列”，缺少 STAR 量化指标，且未覆盖 JD 高优词 **{missing_str}**。"
            ),
            "strengths": [
                "教育背景与竞赛奖项扎实，学习与工程动手能力强。",
                f"已精准覆盖部分核心技术词：{', '.join(metrics['matched_keywords'][:6]) or 'Python、MySQL'}。",
                "具备从 0 到 1 的端到端项目开发意识，便于在面试中展开讲细节。",
            ],
            "weaknesses": [
                "项目经历几乎没有量化数据（耗时、并发、准确率、用户规模），HR 难以判断产出含金量。",
                "高频出现“参与开发”“负责”“做了个简单的”等弱表达，削弱个人主导权与专业度。",
                f"ATS 初筛关键热词缺失明显：{missing_str}。",
            ],
            "comparisons": [
                {
                    "before": "参与后端开发，负责商品发布和用户登录接口，使用 MySQL 存数据。",
                    "after": "主导校园交易平台核心交易与鉴权模块设计落地，针对高频检索建立 MySQL 联合索引并引入缓存分层，核心接口平均延迟降低 [建议补充：如 60%]。",
                    "reason": "套用知识库 STAR 法则：将“参与/负责”升级为“主导/设计落地”，补充架构优化动作与量化结果占位。",
                },
                {
                    "before": "调用大模型 API 做了个简单的网页聊天框，可以回答常见问题。",
                    "after": "独立构建基于本地向量 RAG 与多智能体工作流的垂直领域问答系统，集成标准 MCP 工具协议与异常输入熔断机制，显著提升回答准确率与系统稳定性。",
                    "reason": "精准对齐目标岗位 JD 关键词（RAG、多智能体、工作流、MCP、异常处理），大幅提升 ATS 初筛通过率。",
                },
            ],
            "rewritten_resume_md": (
                f"# {name}\n\n"
                f"**求职意向**：{target_role} | **邮箱**：linmingyuan@example.com | **状态**：可随时到岗\n\n"
                "## 教育背景\n"
                "- **计算机科学与技术（本科）** | 2023.09 - 2027.06\n"
                "- 主修课程：数据结构与算法、操作系统、数据库原理、人工智能导论；获校级二等奖学金、蓝桥杯省赛二等奖。\n\n"
                "## 核心技能\n"
                "- **后端与工程**：熟练掌握 Python、FastAPI、SQL、MySQL 索引优化、Git、Linux 常用运维。\n"
                "- **AI 应用开发**：熟悉 LLM API 集成、Prompt 结构化工程、本地向量 RAG 检索、多智能体工作流与 MCP 工具封装。\n\n"
                "## 核心项目经历（STAR 法则靶向优化版）\n"
                "### 1. JobPilot AI · 靶向求职陪跑多智能体系统 | 核心开发者\n"
                "- **背景与架构**：针对求职者简历不匹配 JD 的痛点，设计“异常守卫 → 意图路由 → 多智能体协同”端到端工作流。\n"
                "- **核心实现**：基于 scikit-learn 构建本地向量 RAG 检索链路，封装标准 JSON-RPC 2.0 MCP 服务，集成实时联网背调与 ReportLab 原生 PDF 导出插件。\n"
                "- **稳定性与成果**：实现非简历图片拦截、API 超时降级与 JSON 自动修复重试，端到端全链路稳定运行。\n\n"
                "### 2. 高并发校园二手交易平台后端 | 后端核心开发\n"
                "- **核心开发**：独立设计并落地用户鉴权、商品发布检索与订单流转 RESTful API。\n"
                "- **性能优化**：排查慢查询 SQL 并优化 MySQL 联合索引，显著降低高峰期接口响应耗时 [建议补充具体毫秒数据]。\n"
            ),
        }

    @staticmethod
    def _demo_company_report(
        company_name: str, target_role: str, search_res: Dict[str, Any]
    ) -> str:
        if search_res["ok"] and search_res["snippets"]:
            snippet_md = "\n".join(
                f"- **{s['title']}**：{s['content']}" for s in search_res["snippets"]
            )
        else:
            snippet_md = f"> ⚠️ {search_res['reason'] or '当前为离线演示模式，已展示标准企业背调核验框架。'}"

        return (
            f"### 1. {company_name} 企业概况与业务方向\n"
            f"针对目标岗位 **{target_role or '核心业务岗'}**，系统已检索该企业的公开业务布局与招聘动态。\n\n"
            f"### 2. 近期公开动态与实时检索摘要\n{snippet_md}\n\n"
            "### 3. 入职前必查避雷与劳动合同核验清单（引用 RAG 知识库）\n"
            "- **薪资结构拆解**：重点核对 Offer 写入合同的“基本底薪”与“浮动绩效”比例，警惕低底薪高绩效陷阱。\n"
            "- **试用期合规校验**：3 年期劳动合同试用期上限为 6 个月，1~3 年合同不得超过 2 个月；试用期工资不得低于转正工资 80%，且必须依法缴纳五险一金。\n"
            "- **团队与业务健康度**：建议结合脉脉、企查查交叉验证近 6 个月组织架构变动与核心业务盈利状况。\n\n"
            "### 4. 终面高情商反问话术\n"
            "1. “如果我有幸加入团队，在入职前 30 到 90 天内，做到什么产出算是超出预期？”\n"
            "2. “目前团队在业务或技术架构上最大的挑战是什么？这个岗位会优先切入哪一块？”\n"
            "3. “本次招聘名额属于业务扩张新增 HC，还是原有人员替补？”\n"
        )

    @staticmethod
    def _demo_interview_reply(target_role: str, current_round: int, max_rounds: int) -> str:
        if current_round == 1:
            return (
                f"你好，欢迎参加 **{target_role}** 的模拟面试。接下来我将围绕你的简历与岗位要求进行 {max_rounds} 轮深度追问。\n\n"
                "**【第 1 题 · 项目核心深挖】**\n"
                "我看你简历里写到了后端接口与大模型应用开发。请具体讲讲：你在项目里遇到过**最棘手的一个性能瓶颈或大模型输出不稳定问题**是什么？你当时是怎么一步步排查并量化验证优化效果的？"
            )
        if current_round == 2:
            return (
                "点评：思路比较清晰，但在真实面试中，面试官会非常看重你的**量化前后对比数据**（例如延迟从多少降到多少、召回率提升多少）。\n\n"
                "**【第 2 题 · RAG 与系统设计（召回自知识库真题）】**\n"
                "如果业务文档从几十篇增长到十万篇，你设计的 RAG 检索系统出现**召回不准、回答胡编乱造（幻觉）**时，你会从哪几个环节系统性优化？"
            )
        if current_round <= max_rounds:
            return (
                "点评：切入点准确，如果能补充切片策略（Chunking）、混合检索（BM25+向量）和 Rerank 重排的分层思路会更具说服力。\n\n"
                f"**【第 {current_round} 题 · 工程稳定性与边界容错】**\n"
                "线上生产环境中，外部插件超时、大模型返回非法 JSON 或用户恶意上传非简历文件都很常见，**你在架构层面如何设计容错与降级方案？**"
            )

        return (
            "### 📊 模拟面试综合复盘报告\n\n"
            "**综合结论**：整体表现达到 **82 / 100 分**（校招/初级岗通过线以上），逻辑框架清晰且具备工程容错意识，但在量化指标与底层原理解释上仍有冲刺空间。\n\n"
            "#### ✅ 表现亮点\n"
            "- 回答有条理，能结合自己做过的项目案例印证观点，没有空谈概念。\n"
            "- 对异常拦截、超时降级等工程落地问题有清晰认知。\n\n"
            "#### ⚠️ 核心失分点\n"
            "- 缺乏具体的压测或评测数字支撑，建议提前整理好 3 组核心数据指标。\n\n"
            "#### 💡 高分参考话术示范\n"
            "> “针对 RAG 检索不准和幻觉问题，我分三层治理：数据层按语义标题切片并保留上下文重叠；检索层采用关键词 + 向量混合召回并引入 Rerank 重排；生成层在 Prompt 中强制约束仅依据召回证据作答，并输出引用来源编号。”"
        )
