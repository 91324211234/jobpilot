from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List

from core.job_matcher import rank_jobs_by_preference
from core.rag import LocalKnowledgeBase
from core.tools import (
    calculate_match_metrics,
    render_resume_html,
    render_resume_pdf,
    web_search_company,
)


@dataclass
class MCPCallRecord:
    request_id: int
    method: str
    tool_name: str
    request_payload: Dict[str, Any]
    response_summary: Dict[str, Any]
    latency_ms: int


class JobPilotMCPServer:
    """
    标准 JSON-RPC 2.0 MCP (Model Context Protocol) 工具服务端实现。
    实现标准协议方法：initialize / tools/list / tools/call，并记录完整协议审计日志供前端实时展示。
    """

    PROTOCOL_VERSION = "2024-11-05"

    def __init__(self, kb: LocalKnowledgeBase, tavily_key: str = "") -> None:
        self.kb = kb
        self.tavily_key = tavily_key
        self._req_counter = 0
        self.call_history: List[MCPCallRecord] = []
        self._tool_schemas: List[Dict[str, Any]] = [
            {
                "name": "score_resume_jd",
                "description": "Python 代码计算模块：对简历与目标 JD 进行 5 维量化匹配算分并提取缺失关键词",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "resume_text": {"type": "string"},
                        "jd_text": {"type": "string"},
                    },
                    "required": ["resume_text", "jd_text"],
                },
            },
            {
                "name": "query_career_rag",
                "description": "本地向量知识库 RAG 工具：基于 TF-IDF 与余弦相似度检索求职、面经与劳动法语料",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "top_k": {"type": "integer", "default": 3},
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "search_company_intel",
                "description": "外部实时联网搜索插件：检索目标企业的公开业务动态、招聘评价与风险信号（内置超时降级）",
                "inputSchema": {
                    "type": "object",
                    "properties": {"company_name": {"type": "string"}},
                    "required": ["company_name"],
                },
            },
            {
                "name": "export_resume_bundle",
                "description": "自定义简历排版导出插件：将优化后的 Markdown 简历一键渲染为正式 A4 中文 PDF 与 HTML",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "candidate_name": {"type": "string"},
                        "target_role": {"type": "string"},
                        "rewritten_markdown": {"type": "string"},
                    },
                    "required": ["candidate_name", "target_role", "rewritten_markdown"],
                },
            },
            {
                "name": "batch_screen_jobs",
                "description": "循环批处理岗位海选工具：将 1 份简历与求职意向批量匹配 N 个岗位，输出多维评分、排雷标记与优先级分级",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "resume_text": {"type": "string"},
                        "jobs": {"type": "array"},
                        "preferences": {"type": "object"},
                    },
                    "required": ["resume_text", "jobs", "preferences"],
                },
            },
        ]
        self._handlers: Dict[str, Callable[[Dict[str, Any]], Any]] = {
            "score_resume_jd": self._handle_score,
            "query_career_rag": self._handle_rag,
            "search_company_intel": self._handle_search,
            "export_resume_bundle": self._handle_export,
            "batch_screen_jobs": self._handle_batch_screen,
        }

    def list_tools(self) -> Dict[str, Any]:
        """标准 MCP tools/list 接口。"""
        return {
            "jsonrpc": "2.0",
            "result": {
                "protocolVersion": self.PROTOCOL_VERSION,
                "serverInfo": {"name": "jobpilot-mcp-server", "version": "2.0.0"},
                "tools": self._tool_schemas,
            },
        }

    def call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> Any:
        """标准 MCP tools/call 接口，封装 JSON-RPC 2.0 报文并落盘审计日志。"""
        self._req_counter += 1
        req_id = self._req_counter
        t0 = time.perf_counter()

        # 脱敏/截断大文本与列表用于协议日志预览
        preview_args: Dict[str, Any] = {}
        for k, v in arguments.items():
            if isinstance(v, str) and len(v) > 80:
                preview_args[k] = v[:80] + "..."
            elif isinstance(v, list):
                preview_args[k] = f"[{len(v)} 个岗位]"
            else:
                preview_args[k] = v
        rpc_request = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": "tools/call",
            "params": {"name": tool_name, "arguments": preview_args},
        }

        if tool_name not in self._handlers:
            raise ValueError(f"MCP Server 未注册工具：{tool_name}")

        raw_result = self._handlers[tool_name](arguments)
        latency_ms = int((time.perf_counter() - t0) * 1000)

        summary = self._summarize_result(tool_name, raw_result)
        self.call_history.append(
            MCPCallRecord(
                request_id=req_id,
                method="tools/call",
                tool_name=tool_name,
                request_payload=rpc_request,
                response_summary={
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"isError": False, "summary": summary},
                },
                latency_ms=latency_ms,
            )
        )
        return raw_result

    def _handle_score(self, args: Dict[str, Any]) -> Dict[str, Any]:
        return calculate_match_metrics(args["resume_text"], args["jd_text"])

    def _handle_rag(self, args: Dict[str, Any]) -> List[Any]:
        return self.kb.retrieve(args["query"], top_k=int(args.get("top_k", 3)))

    def _handle_search(self, args: Dict[str, Any]) -> Dict[str, Any]:
        return web_search_company(args["company_name"], tavily_api_key=self.tavily_key)

    def _handle_export(self, args: Dict[str, Any]) -> Dict[str, Any]:
        pdf_bytes = render_resume_pdf(
            args["candidate_name"], args["target_role"], args["rewritten_markdown"]
        )
        html_str = render_resume_html(
            args["candidate_name"], args["target_role"], args["rewritten_markdown"]
        )
        return {"pdf_bytes": pdf_bytes, "html_str": html_str}

    def _handle_batch_screen(self, args: Dict[str, Any]) -> Dict[str, Any]:
        return rank_jobs_by_preference(args["resume_text"], args["jobs"], args["preferences"])

    @staticmethod
    def _summarize_result(tool_name: str, result: Any) -> Dict[str, Any]:
        if tool_name == "batch_screen_jobs":
            top_list = result.get("scored_jobs") or result.get("relaxed_candidates") or []
            top_item = top_list[0] if top_list else {}
            return {
                "total_jobs": result.get("total_jobs", 0),
                "passed_count": result.get("passed_count", 0),
                "risk_count": result.get("risk_count", 0),
                "zero_match": result.get("zero_match", False),
                "top_job": (
                    f"{top_item.get('company', '')} - {top_item.get('title', '')} ({top_item.get('composite_score', 0)}分)"
                    if top_item
                    else "none"
                ),
            }
        if tool_name == "score_resume_jd":
            return {
                "overall_score": result["overall_score"],
                "projected_score": result["projected_score"],
                "matched_count": len(result["matched_keywords"]),
                "missing_count": len(result["missing_keywords"]),
            }
        if tool_name == "query_career_rag":
            return {
                "hits": [
                    {"id": h.chunk.chunk_id, "source": h.chunk.source, "score": h.score}
                    for h in result
                ]
            }
        if tool_name == "search_company_intel":
            return {
                "ok": result["ok"],
                "source": result["source"],
                "snippet_count": len(result["snippets"]),
            }
        if tool_name == "export_resume_bundle":
            return {
                "pdf_size_bytes": len(result["pdf_bytes"]),
                "html_size_bytes": len(result["html_str"].encode("utf-8")),
            }
        return {"status": "ok"}

    def recent_logs_json(self, limit: int = 6) -> List[Dict[str, Any]]:
        return [
            {
                "tool": rec.tool_name,
                "latency_ms": rec.latency_ms,
                "request": rec.request_payload,
                "response": rec.response_summary,
            }
            for rec in self.call_history[-limit:]
        ]
