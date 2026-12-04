# 美见 Meijian

面向面部可见特征观察的AI应用工程作品：从不可信模型候选，到证据校验、报告、知识解释与报告追问。

**这是求职展示快照。默认演示无需密钥或真人照片，不调用模型。合成报告与示意图不证明视觉识别准确性，也不是医疗诊断。**

![合成报告演示入口与追问](frontend/public/assets/demo-report.png)

## 先体验

支持Windows本机。需要Python 3.12+、Node.js和npm。以下命令在本仓库根目录执行：

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.lock
.\.venv\Scripts\python.exe -m pip install --no-deps --no-build-isolation -e .
Push-Location frontend
npm ci
Pop-Location
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\start-local.ps1
```

显示`LOCAL_READY`后打开 **http://127.0.0.1:5273/?demo=1**，点击“载入完整合成演示”。后端仅监听`127.0.0.1:8870`。脚本拒绝占用端口，不结束其他进程；启动会打印本机进程PID。

你可以查看鼻梁候选的解释，问“鼻梁凸形的依据是哪张”，切换获准示意图，补充可跳过的背景并查看演示行动提示，最后清空会话。http://127.0.0.1:5273/ 保留原上传/界面Mock与可选真实适配入口。两个入口均为本地页面，不是已部署的网站。

不配置`.env`也能完成完整合成演示。真实分析是单独的实验入口，需要自行选择兼容服务、填写本地配置并逐次确认外传和费用；本展示包未验证任何中转站的底层模型身份或留存政策。不要为了体验项目而上传敏感照片。

## 工程重点

| 能力 | 实现要点 |
|---|---|
| 可信报告边界 | Pydantic严格结构与确定性规则验证模型候选，检查部位、视角、属性和证据引用；校验通过不等于图片事实正确 |
| 报告与证据绑定 | 当前结果身份、观察ID、图号及源版本检查；未知左右不猜测；错误和无法评估分开 |
| 可追溯知识 | 精确匹配获准组合，校验包/来源哈希与用途；未覆盖时保留原观察并显示暂缺 |
| 有限多轮追问 | 规则意图路由、焦点和歧义澄清、证据动作、背景修订失效；不靠模型兜底产生新事实 |
| 调用与生命周期 | 有界内存、单次发送确认、无自动付费重试、清空与旧响应失效；断网后只读查询原任务 |

技术栈：React 19、TypeScript、Vite；Python、FastAPI、Pydantic、HTTPX、Pillow；pytest与Playwright。采用模块化单体，不为展示引入微服务、向量库或云部署。

## 演示范围与原工程的区别

- 保留v28视觉契约及34个运行region的实现代码。这不是37项全部属性已完成或真人识别准确率声明。
- 本完整演示预置3个部位状态，其中2条合成观察；不对示意图执行视觉推理。视觉校验另有合成候选与MockTransport回归。
- 公开知识包是**新写的3种B07轮廓标签解释和3条合成工作流文案**。它没有复制原工程受限的72条解释、原始Word、机构资料或BM25语料。
- 个性化演示只展示“本人目标与明确回答如何影响内容”，没有实际医疗成因知识、护理处方、项目推荐或专业签审。
- 演示知识只用于服务端创建的演示会话；可选真实分析入口不会拿这些合成文案解释真人结果，未包含的知识保持暂缺。
- 原开发仓库和83次历史保留在本地；此目录是经筛选的展示快照，不冒充完整开发历史。源快照标识见[provenance](docs/snapshot-provenance.json)。

## 验证

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\test-web.ps1
.\.venv\Scripts\python.exe -B scripts/check-public-snapshot.py
Push-Location frontend
npx playwright install chromium
npm test
npm run build
Pop-Location
```

当前具体结果、验证环境和未覆盖项记录在[交付验证](docs/verification.md)。浏览器测试的截图只含合成示意图与固定样例。测试数量不是临床或视觉准确率。

以上脚本验收Web相关接口、规则和合成流程。源码中的Tk实验、标注及Windows专用工具保留用于工程阅读；完整测试命令是`.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q`。本机完整批次仍出现过2项Tk资源初始化错误，单独重跑通过，不能据此声称整组稳定或全量无错误。Web演示不创建Tk窗口。当前不承诺Linux/macOS、生产环境或硬件无关复现。

## 阅读路径

- [架构与数据流](docs/architecture.md)
- [三个面试技术案例](docs/engineering-cases.md)
- [公开范围与许可处理](docs/publication-scope.md)
- [合成知识原文](docs/demo-knowledge.md)
- [安全与隐私边界](SECURITY.md)

项目使用AI辅助设计、实现、回归及复核。源代码、设计记录与可执行用例用于帮助读者核对工程取舍；不据此宣称所有代码均为本人独立手写或经医学专家审核。具体个人职责请由项目所有者在面试中如实说明。

## 权利与限制

这是公开展示、保留权利的作品，不声明为MIT/Apache等OSI开源项目；允许本机下载运行以评估作品，具体见[LICENSE](LICENSE)。第三方依赖保留各自许可，见[THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES.md)。源码仓库为 https://github.com/xionghe79/meijian-showcase ，上文127.0.0.1地址仅用于本机运行。
