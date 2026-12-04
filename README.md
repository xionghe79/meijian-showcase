# 美见 · Meijian

**面向面部可见特征的多模态 AI 工作台。** 两张照片经用户确认后送入视觉模型。系统校验候选结果，把部位、视角和图号绑定到报告，并支持围绕本次报告追问。

[产品预览](#产品预览) · [工程设计](#工程设计) · [复现与验证](#复现与验证) · [本地运行](#本地运行)

[![美见封面，右侧为当前本地照片工作台](docs/assets/showcase-cover.png)](#产品预览)

## 产品预览

首页提供两张照片的本地预览、视角和镜像确认。准备分析与确认发送是两个独立步骤。

**从观察回到证据。** 示例报告给鼻梁候选观察标注了「凸形」，点击 **P02** 即可查看对应示意图。证据不足的部位显示「暂无法评估」。

[![观察报告中的鼻梁候选结果、P02 合成证据图和暂无法评估状态](docs/assets/showcase-evidence.png)](docs/assets/showcase-evidence.png)

**问题与报告冲突时先澄清。** 用户问「凹形」，本次报告记录的是「凸形」。追问提示用户核对当前观察，并提供可选目标。

[![报告追问识别出凹形与凸形冲突，提示用户确认本次观察](docs/assets/showcase-questions.png)](docs/assets/showcase-questions.png)

> 报告截图来自本地合成测试会话。观察为固定样例，证据图由程序绘制，采集过程未上传照片、未调用外部模型。当前首页进入照片工作台，合成报告可通过下方的离线验收核对。

## 工程设计

| 设计 | 实现与取舍 |
| --- | --- |
| **模型候选校验** | Pydantic 校验结构，确定性规则检查照片 ID、部位、视角、证据引用与结论状态。通过校验仅代表候选满足契约，图像事实仍需人工标注评测。 [视觉规则](src/meijian_v2/vision_validation.py#L378) |
| **报告与证据绑定** | 查询证据时校验当前会话、报告、观察 ID 和图号。未返回候选、无法评估与执行失败各有独立状态。 [会话与证据接口](src/meijian_v2/local_live_api.py#L153) |
| **有限报告追问与版本化知识** | 规则路由处理焦点、澄清和证据动作。已配置的本地知识按观察字段、视角和版本精确匹配，缺少获准内容时保留原观察并显示解释暂缺。 [问答实现](src/meijian_v2/report_qa.py) · [本地知识](docs/local-document-knowledge.md) |
| **调用确认与生命周期** | 用户确认后发起一次调用。断网后可查询原任务。清空会话后，迟到的响应无法恢复旧报告。 [执行代码](src/meijian_v2/local_live_api.py#L107) · [竞态测试](tests/test_live_web_race.py) |

**技术栈** · React 19、TypeScript、Vite、FastAPI、Pydantic、HTTPX、Pillow、pytest、Playwright。前后端在本机运行，后端采用模块化单体。

[架构与数据流](docs/architecture.md) · [视觉契约](docs/vision-contract-v1.md) · [工程取舍案例](docs/engineering-cases.md)

## 复现与验证

在干净的 Windows 副本复跑公开提交 [`f1ae9c3`](https://github.com/xionghe79/meijian-showcase/commit/f1ae9c3)，**135 项 Web 后端验收、392 项专项测试、10 项 Playwright 浏览器用例通过**，前端构建和公开快照检查通过。另有 100 个固定合成问答，用于核对意图、状态和适用目标。

以下验证使用合成数据或 Mock。它们覆盖工程行为。真实视觉识别、第三方服务可靠性和医学有效性尚未通过这些测试评估。参见[验证环境、命令和已知限制](docs/verification.md)。先在干净的公开仓库克隆中完成下方依赖安装，再执行这些验证命令。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\test-web.ps1
.\.venv\Scripts\python.exe -B scripts/check-public-snapshot.py
Push-Location frontend
npx playwright install chromium
npm test
npm run build
Pop-Location
```

## 本地运行

支持 Windows 本机，需要 Python 3.12+、Node.js 和 npm。下面用 Python 3.12 演示，在仓库根目录执行。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.lock
.\.venv\Scripts\python.exe -m pip install --no-deps --no-build-isolation -e .
Push-Location frontend
npm ci
Pop-Location
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\start-local.ps1
```

看到 `LOCAL_READY` 后打开 [127.0.0.1:5273](http://127.0.0.1:5273/)。后端监听 `127.0.0.1:8870`。启动脚本发现端口占用时会退出并保留原进程。浏览器回归和离线验收无需配置模型服务。

真实分析需要根据 [`.env.example`](.env.example) 自行配置兼容服务，并逐次确认发送对象、用途和费用风险。浏览器选择照片时仅预览。照片会在用户确认后发送到配置的服务，服务身份和留存政策需自行核实。

## 公开范围与许可

这是公开的作品集快照。仓库保留 v28 视觉契约和 34 个运行部位的实现，以及用于离线验证的合成知识。真实照片、个人报告、原始文档和受限知识均保留在本地。真实报告缺少获准知识包时显示解释暂缺。参见[公开范围](docs/publication-scope.md)、[合成知识](docs/demo-knowledge.md)和[来源记录](docs/snapshot-provenance.json)。

项目使用 AI 辅助设计、实现、回归及复核。观察报告用于了解可见特征，不作医学诊断。公开源码适用[作品集评估许可](LICENSE)，第三方依赖遵循[各自许可](THIRD_PARTY_NOTICES.md)。 [安全与隐私边界](SECURITY.md)
