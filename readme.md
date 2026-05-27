# ComfyUI-Xin-Openai

面向 **OpenAI 兼容接口** `/v1/images/*`、`/v1/chat/completions`）的 ComfyUI 自定义节点，在同一界面内切换「文生图 / 图生图 / 图编辑」与「多模态对话（识图）」两种能力。

> 只要兼容 OpenAI 的接口都可以使用这个组件调用

## 为什么开发这个组件

本人做设计的,对接企业,有很多生图要求,使用 runninghub.cn 的话经常排队,价格最低也比第三平台贵很多

我现在用的是 [`codeagent.cloud`](https://codeagent.cloud/register?aff=ITXH) 这个大模型平台使用GPT-IMAGE-2生一个图才要几分钱,比 runninghub 便宜多了, 支持API,适合企业批量作图~


## 示例图



<p align="center">
  <img src="./example/example.png" alt="images 模式：双 Load Image 接 image1、image2，Xin OpenAI 节点与 Preview 工作流示例" width="100%" />
</p>








## 安装

1. **安装 ComfyUI**（[官方仓库](https://github.com/comfyanonymous/ComfyUI) 或你正在使用的发行版 / 便携包均可）。
2. **将本仓库克隆到 ComfyUI 的 `custom_nodes` 目录**。在终端中进入该目录后执行：

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/leesen86/ComfyUI-Xin-Openai.git
```

若使用 **Windows 便携版**，路径一般为 `ComfyUI_windows_portable\ComfyUI\custom_nodes`，请先 `cd` 到该目录再执行上述 `git clone`（或将仓库解压到该目录下，文件夹名为 `ComfyUI-Xin-Openai` 即可）。

3. **启动 ComfyUI**。在 ComfyUI中搜索添加节点 **`Xin OpenAI - Image/Chat`**。



### 安装 Python 依赖（`requirements.txt`）

**PowerShell**（路径按你本机修改）：

```powershell
cd ComfyUI_windows_portable
$env:PYTHONNOUSERSITE='1'
.\python_embeded\python.exe -m pip install -r ComfyUI\custom_nodes\ComfyUI-Xin-Openai\requirements.txt
```


**CMD：**

```bat
cd ComfyUI_windows_portable
set PYTHONNOUSERSITE=1
python_embeded\python.exe -m pip install -r ComfyUI\custom_nodes\ComfyUI-Xin-Openai\requirements.txt
```
