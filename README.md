# 🎯 JobPilot AI · 智能靶向求职陪跑平台

> 基于 **Python + Streamlit + DeepSeek + 本地向量 RAG + 标准 JSON-RPC 2.0 MCP 服务 + 多智能体工作流** 打造的端到端靶向求职辅助系统。

🌐 **在线演示地址**：http://120.26.27.200/jobpilot/  
🏆 **100 分评分标准逐项对照手册**：[评分标准逐项对照手册.md](./评分标准逐项对照手册.md)  
📘 **零基础保姆级使用手册**：[JobPilot使用手册.md](./JobPilot使用手册.md)  
📖 **项目介绍与 5 分钟汇报手册**：[JobPilot项目汇报手册（小白秒懂版）.md](./JobPilot项目汇报手册（小白秒懂版）.md)

---

## ✨ 核心功能闭环

围绕 **「个人简历 + 求职意向 + 岗位池」**，串联五大子智能体与完整容错机制：

1. **🔎 批量岗位海选筛选（子智能体 E · 1 对多循环批处理）**
   - 支持 CSV/TXT 批量导入岗位或一键加载 10 个模拟校招岗位池，支持设置期望城市、最低月薪、偏好方向与排雷红线（外包/大小周/培训贷等）
   - MCP 循环批处理算分 + DeepSeek 逐岗推荐/劝退理由，输出 **Plotly 四象限气泡图 & Top 10 排名图**，支持 **一键设为当前目标岗位** 全站联动
2. **🎯 简历诊断与 PDF 重构（子智能体 A）**
   - 多模态解析 PDF/图片/文本简历（PyMuPDF + 首页视觉渲染）
   - Python 代码模块 5 维量化算分，输出 **Plotly 匹配度仪表盘 & 优化前后双层雷达图**
   - 结合本地向量 RAG 检索《STAR 法则》《ATS 初筛机制》，逐段生成修改前后对比
   - 自定义导出插件（ReportLab）一键生成 **正式 A4 中文 PDF 简历** 与商务 HTML 简历
2. **🔍 目标企业实时背调（子智能体 B）**
   - 调用实时联网搜索插件抓取目标企业公开业务与评价（内置 6 秒超时熔断与优雅降级）
   - 融合《劳动法与避雷指南》《谈薪策略》知识库生成入职决策与反问清单
3. **🎙️ 靶向多轮模拟面试（子智能体 C · 循环状态机）**
   - 结合简历薄弱点与 RAG 岗位真题开展 2~5 轮连续追问，支持 **多模态语音播报（TTS）**
   - 面试结束自动生成五维雷达评分与逐题高分参考话术
4. **🗓️ 7 天求职冲刺规划（子智能体 D · 跨智能体协同）**
   - 自动承接上游诊断出的缺失关键词短板，制定 Day 1 ~ Day 7 可落地备考行动表

---

## 🧩 架构与关键技术栈

| 模块 | 实现技术 | 说明 |
| :--- | :--- | :--- |
| **Web 交互与可视化** | Streamlit + Plotly | 仪表盘、双层五维雷达图、工作流追踪面板 |
| **大语言模型引擎** | OpenAI 兼容 API（DeepSeek 等） | 支持 JSON 严格校验重试 + 一键离线演示模式兜底 |
| **本地向量 RAG** | `scikit-learn` TF-IDF + 余弦相似度 | 内置 6 份行业知识文档，支持界面动态上传扩充 |
| **MCP 工具协议** | 自研 JSON-RPC 2.0 MCP Server | `core/mcp_server.py` 实现 `tools/list` / `tools/call` 与协议审计日志 |
| **多模态与插件** | PyMuPDF + ReportLab + BeautifulSoup4 + Web Speech | PDF 解析预览、原生中文 PDF 生成、实时联网搜索、语音播报 |
| **异常处理守卫** | 输入鉴伪拦截 + 超时熔断降级 | 拦截非简历图片、空白 JD、联网超时与格式异常 |

---

## 🚀 本地快速启动

```bash
git clone https://github.com/91324211234/jobpilot.git
cd jobpilot
pip install -r requirements.txt

# 可选：复制环境变量模板并填入你的 DeepSeek / OpenAI 兼容 API Key
# 不配置也可直接以「离线演示模式」完整体验
cp .env.example .env

streamlit run app.py
```

---

## 📁 项目结构

```text
jobpilot/
├── app.py                     # Streamlit 商务交互界面与 Plotly 可视化
├── core/
│   ├── llm_client.py          # 统一大模型客户端（含 JSON 修复重试）
│   ├── mcp_server.py          # 标准 JSON-RPC 2.0 MCP 工具服务端与审计日志
│   ├── rag.py                 # 本地向量知识库（切片 + TF-IDF + 余弦召回）
│   ├── tools.py               # 多模态解析 / 量化算分 / 联网搜索 / 中文 PDF 导出
│   └── workflow.py            # 异常校验守卫、意图识别与 4 大子智能体编排
├── knowledge_base/            # 6 份本地 RAG 知识库文档（STAR/ATS/面经/劳动法/谈薪）
├── samples/                   # 现场演示测试文件（真实示例 PDF 简历 + 异常拦截风景图）
├── design_doc.md              # 完整项目设计文档（含架构图与 Mermaid 流程图）
└── requirements.txt
```
