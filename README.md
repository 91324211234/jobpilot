# JobPilot AI · 智能靶向求职陪跑平台（V2.0 正式版）

## 一键启动（Windows）
双击项目目录下的 **`启动系统.bat`**，然后在浏览器访问：http://localhost:8501

或命令行运行：
```powershell
cd d:\0project\antigravity\jobpilot
D:\Anaconda3\python.exe -m streamlit run app.py --server.port 8501
```

## 核心特性（全面对标 100 分评分表）
- **真实大模型引擎**：已预置 DeepSeek API（`.env`），同时支持一键切换「离线演示模式」防止答辩断网。
- **多模态能力**：PyMuPDF 解析真实 PDF 并渲染首页预览图；支持图片简历鉴伪预检；模拟面试支持浏览器语音播报（TTS）。
- **本地 RAG 知识库**：内置 6 份专业求职/面经/劳动法文档（`scikit-learn` TF-IDF 向量检索 + 余弦相似度溯源），支持界面动态上传新文档。
- **标准 MCP 协议服务**：`core/mcp_server.py` 实现 JSON-RPC 2.0 `tools/list` & `tools/call`，侧边栏实时展示协议报文与耗时。
- **自定义插件**：ReportLab + 微软雅黑一键生成正式 A4 中文 PDF 简历 + 现代商务 HTML 简历。
- **四大子智能体与异常处理**：简历重构官 / 企业背调官（Bing 实时联网 + 超时降级） / 严厉面试官（多轮循环 + 雷达复盘） / 7 天冲刺规划师 + 入口异常拦截守卫。

## 现场演示素材
- 真实测试 PDF 简历：`samples/示例简历_林明远_AI开发.pdf`
- 异常拦截测试图片：`samples/异常测试_风景图.png`
- 完整答辩讲稿与 PPT 大纲：上级目录 `JobPilot项目汇报手册（小白秒懂版）.md`
