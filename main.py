"""
OpenAI 兼容节点（与仓库 test.py 用法对齐，HTTP 请求，不依赖 openai SDK）：
- `images`：POST `/images/generations` / `/images/edits`（multipart）
- `chat_completions`：POST `/chat/completions` 多模态 JSON

输出：image、text、request、response（request 为等价 curl 预览，密钥占位；大图 base64 已截断）
可选参考图：参考图1～参考图10（最多 10 张）；chat 多图入消息；images 编辑模式按序上传多图。
"""

import base64
import io
import json
import mimetypes
import os
import random
import shlex
import time
import traceback
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import requests
import torch
from PIL import Image


_RETRYABLE_HTTP_STATUS = frozenset({408, 429, 500, 502, 503, 504})
# 含首次在内最多尝试次数；502/503 等立即重试，无等待
_MAX_TRANSIENT_RETRIES = 3

# 随机种：最多 16 位十进制（与 Comfy 界面长度一致）；勿用输入名 seed，以免前端自动挂「生成后控制」
_SEED_INT_MAX = 10**16 - 1
_DEBUG_PREFIX = "[Xin-OpenAI]"

def _now_ms() -> int:
    return int(time.time() * 1000)

def _log(message: str) -> None:
    print(f"{_DEBUG_PREFIX} {time.strftime('%H:%M:%S')} {message}", flush=True)

def _elapsed(start_ms: int) -> str:
    return f"{(_now_ms() - start_ms) / 1000:.2f}s"

def _mask_key(key: str) -> str:
    k = (key or "").strip()
    if not k:
        return "<empty>"
    if len(k) <= 10:
        return "***"
    return f"{k[:6]}...{k[-4:]}"

_UI_API_MODE_TO_INTERNAL: Dict[str, str] = {
    "图像生成": "images",
    "多模态对话": "chat_completions",
    "images": "images",
    "chat_completions": "chat_completions",
}


def _coerce_api_mode(ui: str) -> str:
    return _UI_API_MODE_TO_INTERNAL.get((ui or "").strip(), "images")


def _join_api(base_url: str, path: str) -> str:
    return base_url.rstrip("/") + "/" + path.lstrip("/")


def _auth_headers(api_key: str, json_body: bool = True) -> Dict[str, str]:
    h = {"Authorization": f"Bearer {api_key}"}
    if json_body:
        h["Content-Type"] = "application/json"
    return h


def _parse_json_response(resp: requests.Response) -> Dict[str, Any]:
    text = resp.text or ""
    try:
        data = resp.json() if text else {}
    except json.JSONDecodeError:
        if not resp.ok:
            raise RuntimeError(f"HTTP {resp.status_code}: {text[:500]}")
        raise RuntimeError(f"非 JSON 响应: {text[:300]}")
    if not isinstance(data, dict):
        data = {"raw": data}
    if not resp.ok:
        err = data.get("error")
        msg = err.get("message") if isinstance(err, dict) else text[:500]
        exc = RuntimeError(f"HTTP {resp.status_code}: {msg}")
        setattr(exc, "status_code", resp.status_code)
        raise exc
    err = data.get("error")
    if isinstance(err, dict):
        em = err.get("message") or str(err)
        raise RuntimeError(f"API error: {em}")
    return data


def _http_post_json(
    base_url: str, api_key: str, path: str, payload: Dict[str, Any], timeout: int = 300
) -> Dict[str, Any]:
    url = _join_api(base_url, path)
    resp = requests.post(
        url,
        headers=_auth_headers(api_key),
        json=payload,
        timeout=timeout,
    )
    return _parse_json_response(resp)


def _http_post_images_edit(
    base_url: str,
    api_key: str,
    fields: Dict[str, str],
    png_blobs: List[Tuple[str, bytes]],
    timeout: int = 300,
) -> Dict[str, Any]:
    url = _join_api(base_url, "images/edits")
    if len(png_blobs) == 1:
        name, raw = png_blobs[0]
        mime = mimetypes.guess_type(name)[0] or "image/png"
        files: Union[Dict[str, Any], List[Tuple[str, Any]]] = {
            "image": (name, raw, mime),
        }
    else:
        files = []
        for name, raw in png_blobs:
            mime = mimetypes.guess_type(name)[0] or "image/png"
            files.append(("image[]", (name, raw, mime)))
    resp = requests.post(
        url,
        headers=_auth_headers(api_key, json_body=False),
        data=fields,
        files=files,
        timeout=timeout,
    )
    return _parse_json_response(resp)


def _is_retryable_request_error(exc: BaseException) -> bool:
    code = getattr(exc, "status_code", None)
    if code in _RETRYABLE_HTTP_STATUS:
        return True
    if isinstance(exc, (requests.Timeout, requests.ConnectionError)):
        return True
    return False


def _call_with_transient_retry(fn, label: str = "request"):
    """502/503 等瞬时错误时最多重试 _MAX_TRANSIENT_RETRIES 次（含首次）。"""
    total_started = _now_ms()
    last_exc: Optional[BaseException] = None
    for attempt in range(_MAX_TRANSIENT_RETRIES):
        attempt_started = _now_ms()
        if attempt == 0:
            _log(f"{label}: started (max {_MAX_TRANSIENT_RETRIES} attempts)")
        else:
            _log(f"{label}: retry {attempt + 1}/{_MAX_TRANSIENT_RETRIES}")
        try:
            result = fn()
            _log(
                f"{label}: succeeded in {_elapsed(attempt_started)} "
                f"(attempt {attempt + 1}/{_MAX_TRANSIENT_RETRIES}, total {_elapsed(total_started)})"
            )
            return result
        except Exception as e:
            last_exc = e
            code = getattr(e, "status_code", None)
            if _is_retryable_request_error(e) and attempt < _MAX_TRANSIENT_RETRIES - 1:
                if code is not None:
                    _log(
                        f"{label}: HTTP status={code} after {_elapsed(attempt_started)}: {e}; "
                        f"immediate retry ({attempt + 2}/{_MAX_TRANSIENT_RETRIES})"
                    )
                else:
                    _log(
                        f"{label}: {type(e).__name__} after {_elapsed(attempt_started)}: {e}; "
                        f"immediate retry ({attempt + 2}/{_MAX_TRANSIENT_RETRIES})"
                    )
                continue
            if code is not None:
                _log(
                    f"{label}: HTTP status={code} after {_elapsed(attempt_started)}: {e}; "
                    f"no more retries (total {_elapsed(total_started)})"
                )
            else:
                _log(
                    f"{label}: failed after {_elapsed(attempt_started)}: {type(e).__name__}: {e}; "
                    f"no more retries (total {_elapsed(total_started)})"
                )
            raise
    if last_exc is not None:
        raise last_exc
    raise RuntimeError(f"{label}: request failed without exception")


def _should_retry_without_response_format(exc: BaseException) -> bool:
    """只有明确是 response_format 不支持时，才发第二次无 response_format 请求。"""
    msg = str(exc).lower()
    return "response_format" in msg or "unknown parameter" in msg or "unsupported parameter" in msg


def _normalize_base_url(url: str) -> str:
    """
    - api.openai.com：裸域名 → .../v1
    - codeagent.cloud：裸域名 → .../v1；
    测试确认 /v1/images/generations 和 /v1/images/edits 都可用
    其它带自定义路径的网关（Azure、/pricing 等）原样返回。
    """
    u = (url or "").strip().rstrip("/")
    if not u:
        return u
    parsed = urllib.parse.urlparse(u)
    netloc = (parsed.netloc or "").lower()
    path = (parsed.path or "").rstrip("/")
    scheme = parsed.scheme or "https"
    bare = path == "" or path == "/"
    if not bare:
        return u
    if netloc == "api.openai.com" or netloc.endswith("codeagent.cloud"):
        host = parsed.netloc or netloc
        return f"{scheme}://{host}/v1"
    return u


# 节点「尺寸」下拉文案 -> Images API 的 `size`（含 auto、具体 WxH）
_UI_SIZE_LABEL_TO_API: Dict[str, str] = {
    "自动（auto）": "auto",
    "1024x1024 - 1K（1:1方图）": "1024x1024",
    "1536x1024 - 1.5K（3:2横图）": "1536x1024",
    "1024x1536 - 1.5K（2:3竖图）": "1024x1536",
    "2048x2048 - 2K（1:1方图）": "2048x2048",
    "2880x2880 - 3K（1:1方图）": "2880x2880",
    "3840x2160 - 4K（16:9横图）": "3840x2160",
    "2160x3840 - 4K（9:16竖图）": "2160x3840",
}


def _resolve_images_api_size(ui_choice: str) -> str:
    """将界面上的尺寸选项解析为 API 使用的 size 字符串。"""
    k = (ui_choice or "").strip()
    if k in _UI_SIZE_LABEL_TO_API:
        return _UI_SIZE_LABEL_TO_API[k]
    return k


# 节点「质量」下拉文案 -> Images API 的 quality（None 表示不传）；须与 INPUT_TYPES 一致
_UI_QUALITY_LABEL_TO_API: Dict[str, Optional[str]] = {
    "自动（auto）": None,
    "低（low）": "low",
    "低（low，最快）": "low",
    "中（medium）": "medium",
    "高（high）": "high",
    "高（high，最慢）": "high",
}


def _resolve_images_api_quality(ui_choice: str) -> Optional[str]:
    """将界面上的质量选项解析为 API 的 quality；仅认当前 INPUT_TYPES 中的文案。"""
    k = (ui_choice or "").strip()
    return _UI_QUALITY_LABEL_TO_API.get(k)


def _failed_run_outputs(exc: BaseException, req_preview: str) -> Tuple[torch.Tensor, str, str, str]:
    """出错时仍返回四路输出，便于从 request 查看等价请求。"""
    msg = f"{type(exc).__name__}: {exc}"
    req = (req_preview or "").strip() or "# （未能生成 request 预览）"
    detail = f"{msg}\n\n{traceback.format_exc()}"
    return (_blank_image(), msg, req, detail)


def _tensor_to_png_bytes(image: torch.Tensor) -> bytes:
    """Encode first batch image as PNG bytes."""
    tensor = image[0].clamp(0, 1)
    np_img = (tensor * 255).byte().cpu().numpy()
    pil_img = Image.fromarray(np_img)

    buffer = io.BytesIO()
    pil_img.save(buffer, format="PNG")
    return buffer.getvalue()


def _tensor_to_image_data_uri(image: torch.Tensor) -> str:
    """OpenAI vision message: image_url url can be data:image/png;base64,..."""
    png = _tensor_to_png_bytes(image)
    b64 = base64.b64encode(png).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _blank_image() -> torch.Tensor:
    return torch.zeros((1, 64, 64, 3), dtype=torch.float32)


def _passthrough_or_blank(images: Any) -> torch.Tensor:
    if images is not None and isinstance(images, torch.Tensor) and images.numel() > 0:
        return images[0:1].clamp(0, 1).contiguous()
    return _blank_image()


def _collect_optional_images(
    *slots: Optional[torch.Tensor],
) -> List[torch.Tensor]:
    """按槽位顺序收集非空 IMAGE（每槽取 batch 首张）。"""
    out: List[torch.Tensor] = []
    for t in slots:
        if t is not None and isinstance(t, torch.Tensor) and t.numel() > 0:
            out.append(t[0:1].clamp(0, 1).contiguous())
    return out


def _response_to_raw_string(resp: Any) -> str:
    if resp is None:
        return ""
    if isinstance(resp, str):
        return resp
    if isinstance(resp, dict):
        return json.dumps(resp, ensure_ascii=False, indent=2)
    return str(resp)


def _content_from_message_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        pieces: List[str] = []
        for part in content:
            if isinstance(part, dict):
                t = part.get("text")
                if isinstance(t, str):
                    pieces.append(t)
            elif isinstance(part, str):
                pieces.append(part)
        return "\n".join(pieces)
    return ""


def _extract_text_from_choice(choice: Any) -> str:
    if choice is None:
        return ""
    if isinstance(choice, dict):
        msg = choice.get("message")
        if isinstance(msg, str):
            return msg
        if isinstance(msg, dict):
            return _content_from_message_content(msg.get("content"))
        return ""
    msg = getattr(choice, "message", None)
    if msg is None:
        return ""
    content = getattr(msg, "content", "")
    return _content_from_message_content(content)


def _extract_text_from_completion(response: Any) -> str:
    """兼容网关返回 str / dict。"""
    if response is None:
        return ""
    if isinstance(response, str):
        s = response.strip()
        if s.startswith("{"):
            try:
                return _extract_text_from_completion(json.loads(s))
            except json.JSONDecodeError:
                pass
        return s

    if isinstance(response, dict):
        err = response.get("error")
        if isinstance(err, dict):
            em = err.get("message") or str(err)
            raise RuntimeError(f"API error: {em}")
        choices = response.get("choices") or []
        if choices:
            return _extract_text_from_choice(choices[0])
        for key in ("output_text", "text", "content", "message"):
            v = response.get(key)
            if isinstance(v, str) and v.strip():
                return v
        raise RuntimeError(f"Unexpected API response (no choices): {response!r}")

    return ""


def _ensure_images_dict(resp: Any) -> Dict[str, Any]:
    if isinstance(resp, str):
        s = resp.strip()
        if s.startswith("{"):
            try:
                return json.loads(s)
            except json.JSONDecodeError:
                pass
        raise RuntimeError(
            f"Images API returned non-JSON string (prefix): {s[:300]!r}..."
        )

    if isinstance(resp, dict):
        return resp

    raise RuntimeError(f"Unexpected images API response type: {type(resp)!r}")


def _first_image_fields(d: Dict[str, Any]) -> Tuple[Optional[str], Optional[str], str]:
    data = d.get("data") or []
    if not data:
        raise RuntimeError(f"No image entry in response: {d!r}")
    item = data[0]
    if isinstance(item, dict):
        b64 = item.get("b64_json")
        url = item.get("url")
        rp = item.get("revised_prompt") or ""
        if isinstance(rp, str):
            return b64, url, rp
        return b64, url, ""
    b64 = getattr(item, "b64_json", None)
    url = getattr(item, "url", None)
    rp = getattr(item, "revised_prompt", None) or ""
    return b64, url, rp if isinstance(rp, str) else ""


def _shorten_for_curl_preview(obj: Any, max_uri: int = 120) -> Any:
    """缩短 data:image...base64，避免 request 输出过长。"""
    if isinstance(obj, str):
        if obj.startswith("data:image") and len(obj) > max_uri:
            return (
                obj[:max_uri]
                + f"...<省略 {len(obj) - max_uri} 字符>"
            )
        return obj
    if isinstance(obj, dict):
        return {k: _shorten_for_curl_preview(v, max_uri) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_shorten_for_curl_preview(x, max_uri) for x in obj]
    return obj


def _curl_json_post(base_url: str, path: str, payload: Dict[str, Any]) -> str:
    """生成 Bash 下可用的 curl 预览（-d 使用 shlex.quote）。"""
    root = base_url.rstrip("/")
    p = path.strip("/")
    full = f"{root}/{p}"
    safe = _shorten_for_curl_preview(payload)
    body = json.dumps(safe, ensure_ascii=False, separators=(",", ":"))
    lines = [
        "curl -sS \\",
        f"  {shlex.quote(full)} \\",
        '  -H "Authorization: Bearer <API_KEY>" \\',
        '  -H "Content-Type: application/json" \\',
        f"  -d {shlex.quote(body)}",
    ]
    return "\n".join(lines)

def _curl_images_edit_hint(
    base_url: str, model: str, prompt: str, size: str, num_input_images: int = 1
) -> str:
    """multipart 预览；多图时与官方示例一致使用多个 image[] 字段。"""
    root = base_url.rstrip("/")
    full = f"{root}/images/edits"
    pr = shlex.quote(prompt or "")
    n = max(1, int(num_input_images))
    lines: List[str] = [
        "curl -sS \\",
        f"  {shlex.quote(full)} \\",
        '  -H "Authorization: Bearer <API_KEY>" \\',
        f'  -F "model={model}" \\',
        f"  -F prompt={pr} \\",
        '  -F "n=1" \\',
        f'  -F "size={size}" \\',
    ]
    for i in range(n):
        if i < n - 1:
            lines.append(f'  -F "image[]=@image{i + 1}.png" \\')
        else:
            lines.append(f'  -F "image[]=@image{i + 1}.png"')
    return "\n".join(lines)

def _decode_image_tensor(b64: Optional[str], url: Optional[str]) -> torch.Tensor:
    if b64:
        raw = base64.b64decode(b64)
        pil = Image.open(io.BytesIO(raw)).convert("RGB")
    elif url:
        req = urllib.request.Request(url, headers={"User-Agent": "ComfyUI-Xin-Openai/1.0"})
        with urllib.request.urlopen(req, timeout=120) as r:
            raw = r.read()
        pil = Image.open(io.BytesIO(raw)).convert("RGB")
    else:
        raise RuntimeError("Image response has neither b64_json nor url.")

    arr = np.asarray(pil).astype(np.float32) / 255.0
    t = torch.from_numpy(arr)
    return t.unsqueeze(0)


class OpenAPIImage:
    """
    OpenAI 兼容节点。
    - 模式为图像生成：官方 Images API（与其它兼容 `/v1/images/*` 的网关）
    - 模式为多模态对话：官方 Chat Completions（多模态图+文，与其它兼容 `/v1/chat/completions` 的网关）
    参考图使用可选槽 参考图1～参考图10（最多 10 张）；多模态对话多张图依次写入消息；
    图像生成走 images.edit 时按顺序上传全部参考图（multipart，与 test.py 一致）。
    随机种支持 ComfyUI「生成后控制」（与 KSampler 相同，仅影响排队后的随机种数值，未传给 API）。
    """

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "提示词": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "一只卡通海獭，扁平插画，白底",
                    },
                ),
                "随机种": (
                    "INT",
                    {
                        "default": random.randint(0, _SEED_INT_MAX),
                        "min": 0,
                        "max": _SEED_INT_MAX,
                        "control_after_generate": True,
                        "tooltip": "随机种（最多 16 位十进制；未传给 OpenAI API）。下方「生成后控制」由 ComfyUI 在排队后自动改随机种。",
                    },
                ),
                "API模式": (
                    ["图像生成", "多模态对话"],
                    {"default": "图像生成"},
                ),
                "接口地址": (
                    "STRING",
                    {
                        "default": "https://codeagent.cloud/v1",
                        "placeholder": "请输入模型服务商的API地址",
                    },
                ),
                "密钥": (
                    "STRING",
                    {
                        "default": "",
                        "placeholder": "请输入模型服务商的API密钥",
                    },
                ),
                "模型": (
                    "STRING",
                    {
                        "default": "gpt-image-2",
                        "placeholder": "请输入模型服务商的模型名称,例如：gpt-image-2",
                    },
                ),
                "尺寸": (
                    [
                        "自动（auto）",
                        "1024x1024 - 1K（1:1方图）",
                        "1536x1024 - 1.5K（3:2横图）",
                        "1024x1536 - 1.5K（2:3竖图）",
                        "2048x2048 - 2K（1:1方图）",
                        "2880x2880 - 3K（1:1方图）",
                        "3840x2160 - 4K（16:9横图）",
                        "2160x3840 - 4K（9:16竖图）",
                    ],
                    {"default": "自动（auto）"},
                ),
            },
            "optional": {
                "参考图1": ("IMAGE",),
                "参考图2": ("IMAGE",),
                "参考图3": ("IMAGE",),
                "参考图4": ("IMAGE",),
                "参考图5": ("IMAGE",),
                "参考图6": ("IMAGE",),
                "参考图7": ("IMAGE",),
                "参考图8": ("IMAGE",),
                "参考图9": ("IMAGE",),
                "参考图10": ("IMAGE",),
                "质量": (
                    [
                        "低（low，最快）",
                        "自动（auto）",
                        "中（medium）",
                        "高（high，最慢）",
                    ],
                    {"default": "低（low，最快）"},
                ),
            },
        }

    @classmethod
    def VALIDATE_INPUTS(cls, 密钥):
        """排队前校验：无密钥且无环境变量时失败，前端可对「密钥」控件高亮（红框）。"""
        if (密钥 or "").strip():
            return True
        if (os.getenv("OPENAI_API_KEY") or "").strip() or (os.getenv("ARK_API_KEY") or "").strip():
            return True
        return "请填写「密钥」，或设置环境变量 OPENAI_API_KEY / ARK_API_KEY"

    RETURN_TYPES = ("IMAGE", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("图片", "文本", "请求", "响应")
    OUTPUT_IS_LIST = (False, False, False, False)
    FUNCTION = "run"
    CATEGORY = "ComfyUI-Xin-Openai"

    def run(
        self,
        提示词: str,
        API模式: str,
        接口地址: str,
        密钥: str,
        模型: str,
        尺寸: str,
        随机种: int = 0,
        参考图1: Optional[torch.Tensor] = None,
        参考图2: Optional[torch.Tensor] = None,
        参考图3: Optional[torch.Tensor] = None,
        参考图4: Optional[torch.Tensor] = None,
        参考图5: Optional[torch.Tensor] = None,
        参考图6: Optional[torch.Tensor] = None,
        参考图7: Optional[torch.Tensor] = None,
        参考图8: Optional[torch.Tensor] = None,
        参考图9: Optional[torch.Tensor] = None,
        参考图10: Optional[torch.Tensor] = None,
        质量: str = "自动（auto）",
    ):
        prompt = 提示词
        api_mode = _coerce_api_mode(API模式)
        base_url = 接口地址
        api_key = 密钥
        model = 模型
        size = 尺寸
        quality = 质量
        try:
            _sn = 0 if 随机种 is None else int(随机种)
        except (TypeError, ValueError):
            _sn = 0
        _ = max(0, min(_SEED_INT_MAX, _sn))

        ref_images = _collect_optional_images(
            参考图1,
            参考图2,
            参考图3,
            参考图4,
            参考图5,
            参考图6,
            参考图7,
            参考图8,
            参考图9,
            参考图10,
        )
        key = (api_key or "").strip() or os.getenv("OPENAI_API_KEY") or os.getenv(
            "ARK_API_KEY"
        )
        if not key:
            return _failed_run_outputs(
                RuntimeError(
                    "缺少 API Key：填写「密钥」或设置环境变量 OPENAI_API_KEY / ARK_API_KEY。"
                ),
                "# 未发送请求：缺少 API Key。",
            )

        url = _normalize_base_url((base_url or "").strip())
        if not url:
            return _failed_run_outputs(
                RuntimeError("接口地址不能为空。"),
                "# 未发送请求：接口地址为空。",
            )

        mid = (model or "").strip()
        if not mid:
            return _failed_run_outputs(
                RuntimeError("模型不能为空。"),
                "# 未发送请求：模型为空。",
            )

        total_started = _now_ms()
        _log(
            "run started "
            f"mode={api_mode} base_url={url} model={mid} "
            f"size={size} quality={quality} refs={len(ref_images)} "
            f"prompt_chars={len(prompt or '')} key={_mask_key(key)}"
        )
        try:
            if api_mode == "chat_completions":
                result = self._run_chat(url, key, prompt, mid, ref_images)
            else:
                result = self._run_images(
                    url, key, prompt, mid, size, ref_images, quality
                )
            _log(f"run finished total={_elapsed(total_started)}")
            return result
        except Exception as e:
            _log(f"run failed total={_elapsed(total_started)}: {type(e).__name__}: {e}")
            return _failed_run_outputs(e, "")

    def _run_chat(
        self,
        base_url: str,
        api_key: str,
        prompt: str,
        model_id: str,
        ref_images: List[torch.Tensor],
    ) -> Tuple[torch.Tensor, str, str, str]:
        ml = (model_id or "").strip().lower()
        if "gpt-image" in ml:
            return _failed_run_outputs(
                RuntimeError(
                    "gpt-image-* 只能用于 api_mode=images（images.generate），不能用于 chat_completions。"
                ),
                "# chat/completions 未发送：不应使用 gpt-image-* 模型。",
            )

        has_img = len(ref_images) > 0
        content: List[Dict[str, Any]] = []
        for img_tensor in ref_images:
            data_uri = _tensor_to_image_data_uri(img_tensor)
            content.append({"type": "image_url", "image_url": {"url": data_uri}})
        content.append({"type": "text", "text": prompt or ""})
        if not has_img and not (prompt or "").strip():
            return _failed_run_outputs(
                RuntimeError(
                    "chat 模式需要填写「提示词」，或连接「参考图1」～「参考图10」至少一张图。"
                ),
                "# chat/completions 未发送：缺少文本提示词与参考图。",
            )

        payload = {"model": model_id, "messages": [{"role": "user", "content": content}]}
        req_preview = _curl_json_post(base_url, "chat/completions", payload)

        try:
            data = _call_with_transient_retry(
                lambda: _http_post_json(
                    base_url,
                    api_key,
                    "chat/completions",
                    payload,
                ),
                label=f"chat.completions {_join_api(base_url, 'chat/completions')}",
            )
            raw = _response_to_raw_string(data)
            text = _extract_text_from_completion(data)
            out_img = _passthrough_or_blank(ref_images[0] if has_img else None)
            return (out_img, text, req_preview, raw)
        except Exception as e:
            return _failed_run_outputs(e, req_preview)

    def _run_images(
        self,
        base_url: str,
        api_key: str,
        prompt: str,
        mid: str,
        size: str,
        ref_images: List[torch.Tensor],
        quality: str,
    ) -> Tuple[torch.Tensor, str, str, str]:
        use_edit = len(ref_images) > 0

        api_size = _resolve_images_api_size(size)
        gen_kw: Dict[str, Any] = {
            "model": mid,
            "prompt": prompt or "",
            "n": 1,
            "size": api_size,
        }
        q = (quality or "").strip()
        api_q = _resolve_images_api_quality(q)
        if api_q is not None:
            gen_kw["quality"] = api_q

        _log(
            f"images mode={'edit' if use_edit else 'generate'} normalized_size={api_size} "
            f"api_quality={api_q or '<omitted>'} ref_count={len(ref_images)}"
        )

        if use_edit:
            req_preview = _curl_images_edit_hint(
                base_url, mid, prompt or "", api_size, len(ref_images)
            )
            png_blobs: List[Tuple[str, bytes]] = []
            for idx, t in enumerate(ref_images):
                encode_started = _now_ms()
                png = _tensor_to_png_bytes(t)
                _log(f"edit input image{idx + 1}: tensor_shape={tuple(t.shape)} png_bytes={len(png)} encoded_in={_elapsed(encode_started)}")
                png_blobs.append((f"image{idx + 1}.png", png))
            fields: Dict[str, str] = {
                "model": mid,
                "prompt": prompt or "",
                "n": "1",
                "size": api_size,
            }
            if api_q is not None:
                fields["quality"] = api_q
            try:
                data = _call_with_transient_retry(
                    lambda: _http_post_images_edit(
                        base_url, api_key, fields, png_blobs
                    ),
                    label=f"images.edit {_join_api(base_url, 'images/edits')}",
                )
                raw = _response_to_raw_string(data)
                d = _ensure_images_dict(data)
                _log(f"edit response parsed entries={len(d.get('data') or [])} raw_chars={len(raw or '')}")
                b64, img_url, revised = _first_image_fields(d)
                _log(f"edit response image source={'b64' if b64 else 'url' if img_url else 'none'} revised_chars={len(revised or '')}")
                decode_started = _now_ms()
                out_image = _decode_image_tensor(b64, img_url)
                _log(f"edit image decoded shape={tuple(out_image.shape)} in {_elapsed(decode_started)}")
                text_out = revised if revised else ""
                return (out_image, text_out, req_preview, raw)
            except Exception as e:
                return _failed_run_outputs(e, req_preview)
        else:
            # 快路径：gpt-image-2 兼容接口通常不支持/不需要 response_format。
            # 旧逻辑会先发一次带 response_format 的请求，失败后再发第二次，等于多等一个失败请求。
            prefer_no_response_format = "gpt-image" in (mid or "").lower()
            if prefer_no_response_format:
                req_preview = _curl_json_post(
                    base_url, "images/generations", _shorten_for_curl_preview(dict(gen_kw))
                )
                request_variants = [dict(gen_kw)]
            else:
                gen_kw_try = dict(gen_kw)
                gen_kw_try["response_format"] = "b64_json"
                body_try = _shorten_for_curl_preview(gen_kw_try)
                body_fallback = _shorten_for_curl_preview(dict(gen_kw))
                req_preview = "\n\n".join(
                    [
                        "# ① 首次尝试带 response_format=b64_json",
                        _curl_json_post(base_url, "images/generations", body_try),
                        "# ② 仅当明确不支持 response_format 时，才第二次请求（无 response_format）",
                        _curl_json_post(base_url, "images/generations", body_fallback),
                    ]
                )
                request_variants = [gen_kw_try, dict(gen_kw)]
            try:
                try:
                    data = _call_with_transient_retry(
                        lambda p=request_variants[0]: _http_post_json(
                            base_url, api_key, "images/generations", p
                        ),
                        label=f"images.generate {_join_api(base_url, 'images/generations')}",
                    )
                except Exception as first_exc:
                    if len(request_variants) < 2 or not _should_retry_without_response_format(first_exc):
                        raise
                    data = _call_with_transient_retry(
                        lambda p=request_variants[1]: _http_post_json(
                            base_url, api_key, "images/generations", p
                        ),
                        label=f"images.generate fallback {_join_api(base_url, 'images/generations')}",
                    )
                raw = _response_to_raw_string(data)
                d = _ensure_images_dict(data)
                _log(f"generate response parsed entries={len(d.get('data') or [])} raw_chars={len(raw or '')}")
                b64, img_url, revised = _first_image_fields(d)
                _log(f"generate response image source={'b64' if b64 else 'url' if img_url else 'none'} revised_chars={len(revised or '')}")
                decode_started = _now_ms()
                out_image = _decode_image_tensor(b64, img_url)
                _log(f"generate image decoded shape={tuple(out_image.shape)} in {_elapsed(decode_started)}")
                text_out = revised if revised else ""
                return (out_image, text_out, req_preview, raw)
            except Exception as e:
                return _failed_run_outputs(e, req_preview)


NODE_CLASS_MAPPINGS = {
    "OpenAPIImage": OpenAPIImage,
    "OpenAPIVisionChat": OpenAPIImage,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "OpenAPIImage": "Xin OpenAI - Image/Chat",
    "OpenAPIVisionChat": "Xin OpenAI - Image/Chat",
}
