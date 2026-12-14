"""Раздел «Документы»: PDF → Marker → проверка DeepSeek → Markdown.

Marker работает в отдельном окружении (envs/marker, см. setup_marker.bat) и
запускается подпроцессом: его зависимости (torch, pillow<11 и др.) не должны
мешать окружению Whisper. Проверка — текстовые запросы к DeepSeek API:
у API нет зрения, поэтому модель сверяет вывод Marker с текстовым слоем PDF
и ищет внутренние несоответствия (обрывы LaTeX, потерянные цифры, ломаные
таблицы), но картинку страницы она не видит.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import re
import subprocess
import shutil
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from app import pdfplan
from app.config import HOME_DIR, KEYS_FILE, PROXY_FILE, ROOT_DIR, load_proxy, proxy_label
from app.gpulock import GPU_LOCK

log = logging.getLogger(__name__)

DOCS_DIR = HOME_DIR / "docs"
SETTINGS_FILE = HOME_DIR / "docs_settings.json"
MARKER_PY = ROOT_DIR / "envs" / "marker" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
WORKER = Path(__file__).with_name("marker_worker.py")

API_BASE = os.environ.get("DOCS_DEEPSEEK_URL", "https://api.deepseek.com")
MODEL = os.environ.get("DOCS_DEEPSEEK_MODEL", "deepseek-flash")  # deepseek-chat отключается DeepSeek
VLM_URL = os.environ.get("DOCS_VLM_URL", "https://openrouter.ai/api/v1")
VLM_MODEL = os.environ.get("DOCS_VLM_MODEL", "qwen/qwen3.8-flash")
VLM_NAME = os.environ.get("DOCS_VLM_NAME", "Qwen3.8 Flash")
VLM_DPI = int(os.environ.get("DOCS_VLM_DPI", "200"))
VLM_PRICE = (float(os.environ.get("DOCS_VLM_PRICE_IN", "0.15")), float(os.environ.get("DOCS_VLM_PRICE_OUT", "0.47")))  # $ за 1M токенов
# DeepSeek со зрением (deepseek-flash принимает картинки; напрямую, без прокси). Цена — пиковая (верхняя оценка)
DSV_URL = os.environ.get("DOCS_DSV_URL", API_BASE)
DSV_MODEL = os.environ.get("DOCS_DSV_MODEL", "deepseek-flash")
DSV_NAME = os.environ.get("DOCS_DSV_NAME", "DeepSeek Flash")
DSV_PRICE = (float(os.environ.get("DOCS_DSV_PRICE_IN", "0.30")), float(os.environ.get("DOCS_DSV_PRICE_OUT", "1.20")))
VISION_ENGINES = ("qwen", "deepseek_vl", "custom")  # способы проверки по картинке страницы
PAGE_RE = re.compile(r"^\{(\d+)\}-{20,}\s*$", re.M)
NUM_RE = re.compile(r"\d+(?:[.,]\d+)?")
KINDS = {"stats": "stats.json", "md": "doc.md", "checked": "doc.checked.md", "issues": "issues.json", "brief": "brief.json",
         "plan": "plan.json", "report": "run_report.json", "analysis": "analysis.json"}

_queue: asyncio.Queue[str] = asyncio.Queue()
_check_queue: asyncio.Queue[str] = asyncio.Queue()   # документы, у которых Marker закончил, а проверка ещё идёт
_worker: asyncio.Task | None = None
_check_worker: asyncio.Task | None = None
_state: dict[str, dict[str, Any]] = {}


# --- состояние -------------------------------------------------------------


def _dir(doc_id: str) -> Path:
    return DOCS_DIR / doc_id


def _save(doc_id: str) -> None:
    (_dir(doc_id) / "state.json").write_text(json.dumps(_state[doc_id], ensure_ascii=False), encoding="utf-8")


def set_state(doc_id: str, **kw: Any) -> None:
    _state[doc_id].update(kw)
    _save(doc_id)


def load_all() -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    for f in DOCS_DIR.glob("*/state.json"):
        try:
            st = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if st.get("status") in ("queued", "running"):
            st["status"], st["error"] = "failed", "Сервис был перезапущен во время обработки"
        _state[f.parent.name] = st


def snapshot(doc_id: str) -> dict[str, Any] | None:
    st = _state.get(doc_id)
    if st is None:
        return None
    d = _dir(doc_id)
    files = [k for k, n in KINDS.items() if (d / n).is_file()]
    if "md" in files:
        files.append("bundle")
    return {**st, "files": files}


def list_docs() -> list[dict[str, Any]]:
    docs = [snapshot(i) for i in _state]
    return sorted(docs, key=lambda x: x["created"], reverse=True)


_LINK_RE = re.compile(r"(!\[[^\]]*\]\()(?!https?:|data:|images/)([^)\s]+)(\))")


def bundle(doc_id: str) -> Path | None:
    """Архив для переноса: md-файлы, JSON и папка images/ со ссылками, исправленными на images/…"""
    if doc_id not in _state:
        return None
    import zipfile

    d = _dir(doc_id)
    if not (d / KINDS["md"]).is_file():
        return None
    stem = Path(_state[doc_id]["filename"]).stem
    out = d / "bundle.zip"
    imgs = sorted((d / "images").glob("*")) if (d / "images").is_dir() else []
    tmp = out.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for kind, name in KINDS.items():
            f = d / name
            if not f.is_file():
                continue
            arc = f"{stem}.md" if kind == "md" else f"{stem}.{kind}{f.suffix}"
            if f.suffix == ".md":
                text = _LINK_RE.sub(r"\1images/\2\3", f.read_text(encoding="utf-8"))
                z.writestr(arc, text)
            else:
                z.write(f, arc)
        for im in imgs:
            if im.is_file():
                z.write(im, f"images/{im.name}")
    tmp.replace(out)
    return out


def artifact(doc_id: str, kind: str) -> Path | None:
    if kind == "bundle":
        return bundle(doc_id)
    name = KINDS.get(kind)
    return _dir(doc_id) / name if name and doc_id in _state else None


def create(doc_id: str, filename: str, size: int, opts: dict[str, Any]) -> None:
    _state[doc_id] = {
        "id": doc_id, "filename": filename, "size": size, "opts": opts,
        "status": "queued", "stage": "В очереди", "progress": 0.0,
        "error": "", "created": time.time(), "summary": None,
    }
    _save(doc_id)


def enqueue(doc_id: str) -> None:
    set_state(doc_id, status="queued", stage="В очереди", progress=0.0, error="")
    _queue.put_nowait(doc_id)


def remove(doc_id: str) -> None:
    d = _dir(doc_id)
    if d.is_dir():
        shutil.rmtree(d, ignore_errors=True)
    _state.pop(doc_id, None)


# --- ключ DeepSeek ---------------------------------------------------------


# Порядок поиска ключа: переменная окружения → файл keys.env (вне папки проекта) → старый
# docs_settings.json (миграция: при первом обращении ключи переносятся в keys.env).
ENV_NAMES = {"deepseek": "DEEPSEEK_API_KEY", "openrouter": "OPENROUTER_API_KEY"}
_LEGACY = {"deepseek": "deepseek_key", "openrouter": "openrouter_key"}
_keys_lock = threading.Lock()


def _read_env_file() -> dict[str, str]:
    out: dict[str, str] = {}
    try:
        text = KEYS_FILE.read_text(encoding="utf-8-sig")
    except OSError:
        return out
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        k = k.strip().removeprefix("export ").strip()
        v = v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
            v = v[1:-1]
        if k:
            out[k] = v
    return out


def _write_env_file(name: str, value: str) -> None:
    """Меняет одну строку NAME=…, остальные строки и комментарии сохраняются."""
    try:
        lines = KEYS_FILE.read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        lines = ["# API-ключи LocalNotes (KEY=value). Хранится вне папки проекта."]
    kept = [ln for ln in lines if ln.strip().removeprefix("export ").split("=", 1)[0].strip() != name]
    if value:
        kept.append(f"{name}={value}")
    KEYS_FILE.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(KEYS_FILE.parent, 0o700)
    except OSError:
        pass
    tmp = KEYS_FILE.with_name(KEYS_FILE.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)  # права до записи ключа, не после
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write("\n".join(kept) + "\n")
    os.replace(tmp, KEYS_FILE)
    try:
        os.chmod(KEYS_FILE, 0o600)
    except OSError:
        pass


def _legacy() -> dict[str, Any]:
    try:
        data = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def migrate_legacy_keys() -> list[str]:
    """Переносит ключи из старого docs_settings.json в keys.env и удаляет его. → список перенесённых."""
    with _keys_lock:
        data = _legacy()
        if not data and not SETTINGS_FILE.is_file():
            return []
        have = _read_env_file()
        moved = []
        for prov, old in _LEGACY.items():
            if data.get(old) and not have.get(ENV_NAMES[prov]):
                _write_env_file(ENV_NAMES[prov], str(data[old]))
                moved.append(prov)
        SETTINGS_FILE.unlink(missing_ok=True)
        if moved:
            log.info("Ключи (%s) перенесены из %s в %s", ", ".join(moved), SETTINGS_FILE, KEYS_FILE)
        return moved


def _get(provider: str) -> tuple[str, str]:
    """→ (ключ, источник: env | file | '')."""
    name = ENV_NAMES[provider]
    env = os.environ.get(name, "").strip()
    if env:
        return env, "env"
    if SETTINGS_FILE.is_file():
        migrate_legacy_keys()
    val = _read_env_file().get(name, "").strip()
    return (val, "file") if val else ("", "")


def _set(provider: str, key: str) -> None:
    with _keys_lock:
        _write_env_file(ENV_NAMES[provider], key)


def get_key() -> str:
    return _get("deepseek")[0]


def set_key(key: str) -> None:
    _set("deepseek", key)


def get_or_key() -> str:
    return _get("openrouter")[0]


def set_or_key(key: str) -> None:
    _set("openrouter", key)


def key_sources() -> dict[str, Any]:
    return {"deepseek": _get("deepseek")[1], "openrouter": _get("openrouter")[1], "keys_file": str(KEYS_FILE)}


def _env_or_file(name: str) -> tuple[str, str]:
    env = os.environ.get(name, "").strip()
    if env:
        return env, "env"
    val = _read_env_file().get(name, "").strip()
    return (val, "file") if val else ("", "")


def _normalize_base_url(raw: str) -> str:
    url = raw.strip().rstrip("/")
    if url.endswith("/chat/completions"):
        url = url[:-len("/chat/completions")].rstrip("/")
    return url


def get_custom_vlm() -> dict[str, Any]:
    """Настройки произвольного OpenAI-совместимого VLM API (GigaChat Omni, SGLang, Cloud.ru, Ollama и др.)."""
    url, url_src = _env_or_file("DOCS_CUSTOM_URL")
    model, model_src = _env_or_file("DOCS_CUSTOM_MODEL")
    key, key_src = _env_or_file("DOCS_CUSTOM_API_KEY")
    name, _ = _env_or_file("DOCS_CUSTOM_NAME")
    url = _normalize_base_url(url)
    display = name or (model.rsplit("/", 1)[-1] if model else "Свой API")
    return {
        "url": url,
        "model": model,
        "key": key,
        "name": display,
        "configured": bool(url and model),
        "has_key": bool(key),
        "from_env": url_src == "env" or model_src == "env",
        "key_source": key_src,
    }


def set_custom_vlm(url: str, model: str, key: str | None = None, name: str = "") -> None:
    """Сохраняет настройки произвольного OpenAI-совместимого API в keys.env.

    key=None сохраняет ранее записанный ключ; key='' удаляет его.
    """
    clean_url = _normalize_base_url(url)
    clean_model = model.strip()
    clean_name = name.strip()
    if clean_url and not clean_url.startswith(("http://", "https://")):
        raise ValueError("URL должен начинаться с http:// или https://")
    with _keys_lock:
        _write_env_file("DOCS_CUSTOM_URL", clean_url)
        _write_env_file("DOCS_CUSTOM_MODEL", clean_model)
        _write_env_file("DOCS_CUSTOM_NAME", clean_name)
        if key is not None:
            _write_env_file("DOCS_CUSTOM_API_KEY", key.strip())


def custom_vlm_public() -> dict[str, Any]:
    """Безопасное представление настроек custom VLM для браузера (без API-ключа)."""
    c = get_custom_vlm()
    return {
        "configured": c["configured"],
        "url": c["url"],
        "model": c["model"],
        "name": c["name"],
        "has_key": c["has_key"],
        "from_env": c["from_env"],
    }


def marker_ready() -> bool:
    return MARKER_PY.is_file()


# --- DeepSeek --------------------------------------------------------------


def chat(key: str, system: str, user: str, max_tokens: int = 4096) -> dict[str, Any]:
    body = json.dumps({
        "model": MODEL, "temperature": 0, "max_tokens": max_tokens,
        "response_format": {"type": "json_object"}, "thinking": {"type": "disabled"},
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    }).encode()
    req = urllib.request.Request(
        f"{API_BASE}/chat/completions", data=body, method="POST",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
    )
    last: Exception | None = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                data = json.loads(r.read())
            return _json_from(data["choices"][0]["message"]["content"])
        except urllib.error.HTTPError as e:
            if e.code in (401, 402, 403):  # ключ/баланс — повторять бессмысленно
                raise RuntimeError(f"DeepSeek отклонил запрос (HTTP {e.code}): проверь ключ и баланс") from e
            last = e
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError) as e:
            last = e
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"DeepSeek не ответил: {last}")


BRIEF_SYS = (
    "Ты помогаешь проверять распознанный научный документ. По началу текста составь краткую справку. "
    'Ответ — JSON: {"language":str,"domain":str,"symbols":[обозначения и единицы, которые ожидаются],'
    '"notes":str (особенности: сканы, колонки, типы таблиц)}.'
)

CHECK_SYS = (
    "Ты проверяешь результат автоматического распознавания (OCR) одной страницы научного PDF. "
    "Даны: MARKDOWN — вывод распознавателя и LAYER — текстовый слой страницы из PDF (может быть пустым "
    "или испорченным у сканов). Картинки страницы у тебя нет. Ищи: оборванный или невалидный LaTeX, "
    "формулу, потерявшую множитель/индекс по сравнению с LAYER, потерянные или лишние цифры, склеенные "
    "значения со сносками, неровную таблицу (разное число столбцов), мусорные символы, смесь кириллицы "
    "и латиницы внутри одного слова. ПРАВИЛА: не выдумывай числа, не улучшай стиль, не исправляй "
    "содержание; исправляй только то, что подтверждается LAYER или очевидно по структуре "
    "(скобки LaTeX, число столбцов). Если не уверен — оставь как есть и пометь confidence=low. "
    'Ответ — JSON: {"issues":[{"kind":"formula|table|number|text|ocr","where":"краткая цитата",'
    '"problem":str,"fix":str,"confidence":"high|low"}],"corrected_markdown":str} — '
    "corrected_markdown вся страница целиком с исправлениями high-confidence; без проблем — тот же MARKDOWN."
)


def split_pages(md: str) -> list[str]:
    parts = PAGE_RE.split(md)
    if len(parts) < 3:
        return [md]
    # parts: [до первой метки, номер, текст, номер, текст…]
    pages = {int(parts[i]): parts[i + 1].strip("\n") for i in range(1, len(parts) - 1, 2)}
    return [pages[k] for k in sorted(pages)]


def nums(s: str) -> list[str]:
    return [n.replace(",", ".") for n in NUM_RE.findall(s)]


def guard(orig: str, fixed: str, layer: str) -> tuple[str, list[str]]:
    """Отклоняет правки, добавившие числа, которых нет ни в выводе, ни в слое PDF."""
    known = set(nums(orig)) | set(nums(layer))
    new = [n for n in nums(fixed) if n not in known]
    if new:
        return orig, sorted(set(new))
    return fixed, []


def check_page(key: str, brief: dict, md: str, layer: str) -> dict[str, Any]:
    user = (f"СПРАВКА: {json.dumps(brief, ensure_ascii=False)}\n\nMARKDOWN:\n{md[:12000]}\n\n"
            f"LAYER:\n{layer[:8000] or '(пусто)'}")
    res = chat(key, CHECK_SYS, user, max_tokens=8000)
    fixed = res.get("corrected_markdown")
    issues = res.get("issues") if isinstance(res.get("issues"), list) else []
    rejected: list[str] = []
    if isinstance(fixed, str) and fixed.strip() and fixed.strip() != md.strip():
        fixed, rejected = guard(md, fixed, layer)
    else:
        fixed = md
    return {"issues": issues, "markdown": fixed, "rejected_numbers": rejected}



# --- проверка по картинке страницы (Qwen через OpenRouter) ------------------

VLM_SYS = (
    "Ты проверяешь результат автоматического распознавания (OCR) одной страницы научного PDF по её КАРТИНКЕ. "
    "Даны: изображение страницы, MARKDOWN — вывод распознавателя и LAYER — текстовый слой PDF (может быть "
    "пустым или испорченным у сканов). Источник истины — картинка. Ищи: формулу, искажённую по сравнению с "
    "картинкой (потерян множитель, индекс, знак, степень), оборванный или невалидный LaTeX, потерянные, "
    "лишние или неверные цифры, таблицу с неверным числом строк или столбцов или со сдвинутыми ячейками, "
    "потерянные подписи и сноски, мусорные символы, смесь кириллицы и латиницы внутри слова. "
    "ПРАВИЛА: меняй только то, в чём уверен по картинке; не переписывай текст, не улучшай стиль, не "
    "переводи, не пересчитывай; не удаляй и не добавляй ссылки на рисунки ![](…); не выдумывай значения, "
    "которых не видно. Если не уверен — оставь как есть и пометь confidence=low. "
    'Ответ — JSON без пояснений: {"issues":[{"kind":"formula|table|number|text|ocr","where":"краткая цитата",'
    '"problem":str,"fix":str,"confidence":"high|low"}],"corrected_markdown":str} — corrected_markdown вся '
    "страница целиком с исправлениями high-confidence; без проблем — тот же MARKDOWN."
)

_usage_lock = threading.Lock()


# Команды LaTeX, начинающиеся с b/f/n/r/t: без удвоения обратной косой json.loads превращает \theta в «табуляция+heta»
_TEX_CMDS = frozenset(
    "beta bar begin boldsymbol bf bmod binom big bigg bullet backslash because bot breve bigl bigr "
    "frac forall flat fbox frown "
    "nu nabla neq ne not notin newline nolimits nmid ni norm nearrow "
    "rho right rm rightarrow rangle rceil rfloor rightharpoonup ref "
    "theta tau times text textbf textit textrm texttt tag tilde tan tanh to top tfrac tiny therefore triangle tt thinspace".split())
_ESC_RE = re.compile(r'\\(?:(\\)|(u[0-9a-fA-F]{4})|(["/])|([bfnrt])([A-Za-z]*)|(.))', re.S)


def fix_json_escapes(raw: str) -> str:
    """Чинит обратные косые черты LaTeX в JSON-тексте модели.

    Модели пишут «\\theta», «\\frac», «\\alpha» одной косой. Некорректные escape (\\a, \\p, \\m…) ломают разбор,
    а допустимые (\\t, \\b, \\f, \\n, \\r) молча портят формулу. Одиночную косую удваиваем, если за ней нет настоящего
    JSON-escape; \\t/\\b/\\f/\\n/\\r с последующими буквами считаем LaTeX, только если слово — известная команда.
    Уже удвоенные («\\\\theta»), \\uXXXX, \\" и \\/ не трогаем.
    """
    def fix(m: re.Match[str]) -> str:
        if m.group(1) or m.group(2) or m.group(3):
            return m.group(0)
        if m.group(4):
            return "\\" + m.group(0) if (m.group(5) and m.group(4) + m.group(5) in _TEX_CMDS) else m.group(0)
        return "\\" + m.group(0)
    return _ESC_RE.sub(fix, raw)


def _json_from(text: str) -> dict[str, Any]:
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    t = fix_json_escapes(t)
    try:
        return json.loads(t)
    except ValueError:
        a, b = t.find("{"), t.rfind("}")
        if a >= 0 and b > a:
            return json.loads(t[a:b + 1])
        raise


def _opener(url: str) -> urllib.request.OpenerDirector | None:
    """Прокси из proxy.env — только для обращений к OpenRouter (DeepSeek идёт напрямую)."""
    if not (urllib.parse.urlparse(url).hostname or "").endswith("openrouter.ai"):
        return None
    proxy = load_proxy()
    if not proxy:
        return None
    return urllib.request.build_opener(urllib.request.ProxyHandler({"http": proxy, "https": proxy}))


def _route(url: str) -> str:
    """Как пойдёт запрос: через прокси или напрямую (для сообщений об ошибках и логов; без логина и пароля)."""
    if not (urllib.parse.urlparse(url).hostname or "").endswith("openrouter.ai"):
        return "напрямую"
    try:
        lab = proxy_label()
        if load_proxy():
            return f"через прокси {lab}"
    except RuntimeError as e:
        return f"прокси не настроен: {e}"
    return f"НАПРЯМУЮ: файл прокси {PROXY_FILE} не найден"


def vlm_cfg(engine: str | None) -> dict[str, Any] | None:
    """Параметры способа проверки по картинке (None — проверка без картинки, DeepSeek по тексту)."""
    if engine == "qwen":
        return {"url": VLM_URL, "model": VLM_MODEL, "name": VLM_NAME, "price": VLM_PRICE, "key": get_or_key,
                "no_think": os.environ.get("DOCS_VLM_REASONING", "off") != "on", "who": "OpenRouter",
                "think_field": "reasoning", "allow_empty_key": False, "configured": True}
    if engine == "deepseek_vl":
        return {"url": DSV_URL, "model": DSV_MODEL, "name": DSV_NAME + " (картинка)", "price": DSV_PRICE, "key": get_key,
                "no_think": True, "who": "DeepSeek", "think_field": "thinking",
                "allow_empty_key": False, "configured": True}
    if engine == "custom":
        c = get_custom_vlm()
        return {"url": c["url"], "model": c["model"], "name": c["name"], "price": None,
                "key": lambda: get_custom_vlm()["key"], "no_think": False, "who": c["name"],
                "think_field": "", "allow_empty_key": True, "configured": c["configured"]}
    return None


def provider_cfg(provider: str) -> dict[str, Any]:
    """Единая конфигурация LLM/VLM-провайдера (deepseek | deepseek_vl | qwen | custom)."""
    if provider == "deepseek":
        return {"url": API_BASE, "model": MODEL, "name": "DeepSeek", "price": None, "key": get_key,
                "no_think": True, "who": "DeepSeek", "think_field": "thinking",
                "allow_empty_key": False, "configured": True, "vision": False}
    cfg = vlm_cfg(provider)
    if cfg is None:
        raise ValueError(f"Неизвестный провайдер: {provider}")
    return {**cfg, "vision": True}


def check_provider_ready(provider: str) -> None:
    """Проверяет, что выбранный провайдер настроен (URL/модель и ключ, если нужен)."""
    cfg = provider_cfg(provider)
    if not cfg.get("configured"):
        raise RuntimeError(f"Провайдер «{cfg['name']}» не настроен: укажи URL и имя модели на странице «Документы»")
    if not cfg.get("allow_empty_key") and not cfg["key"]():
        raise RuntimeError(f"Для «{cfg['name']}» не задан ключ {cfg['who']} API")


def chat_completion(
    provider: str,
    system: str,
    user_content: str | list[dict[str, Any]],
    *,
    max_tokens: int = 8000,
    json_mode: bool = False,
    usage: dict[str, int] | None = None,
    timeout: int = 240,
) -> str:
    """Универсальный OpenAI-совместимый /chat/completions для текста и мультимодальных запросов."""
    cfg = provider_cfg(provider)
    if not cfg.get("configured"):
        raise RuntimeError(f"Провайдер «{cfg['name']}» не настроен: укажи URL и модель")
    key = cfg["key"]()
    if not key and not cfg.get("allow_empty_key"):
        raise RuntimeError(f"Для «{cfg['name']}» не задан ключ {cfg['who']} API")

    url, name = cfg["url"], cfg["name"]
    body: dict[str, Any] = {
        "model": cfg["model"],
        "temperature": 0.2 if not json_mode else 0,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user_content},
        ],
    }
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    think_field = cfg.get("think_field") or ""
    if cfg.get("no_think") and think_field:
        body[think_field] = {"type": "disabled"} if think_field == "thinking" else {"enabled": False}

    headers = {"Content-Type": "application/json", "X-Title": "LocalNotes"}
    if key:
        headers["Authorization"] = f"Bearer {key}"

    last: Exception | None = None
    opener = _opener(url)
    for attempt in range(4):
        req = urllib.request.Request(
            f"{url}/chat/completions", data=json.dumps(body).encode(), method="POST", headers=headers
        )
        try:
            with (opener.open(req, timeout=timeout) if opener else urllib.request.urlopen(req, timeout=timeout)) as r:
                data = json.loads(r.read())
            if usage is not None:
                u = data.get("usage") or {}
                with _usage_lock:
                    usage["in"] = usage.get("in", 0) + int(u.get("prompt_tokens", 0) or 0)
                    usage["out"] = usage.get("out", 0) + int(u.get("completion_tokens", 0) or 0)
            ch = data["choices"][0]
            content = (ch["message"].get("content") or "").strip()
            if not content:
                raise RuntimeError(
                    f"{name}: пустой ответ (finish_reason={ch.get('finish_reason')}); "
                    "возможно, токены ушли на рассуждения или не хватило max_tokens"
                )
            return content
        except urllib.error.HTTPError as e:
            if e.code == 407:
                raise RuntimeError("прокси требует авторизации или отклонил логин: проверь PROXY_USER и PROXY_PASS в файле прокси") from e
            if e.code in (401, 402, 403):
                raise RuntimeError(f"{name} отклонил запрос (HTTP {e.code}): проверь ключ {cfg['who']} и баланс") from e
            if e.code == 400 and "response_format" in body:
                body.pop("response_format")
                continue
            if e.code == 400 and think_field and think_field in body:
                body.pop(think_field)
                continue
            last = e
            wait = int(e.headers.get("Retry-After", "0") or 0) if e.code == 429 else 0
            time.sleep(min(max(wait, 4 * (attempt + 1) ** 2), 60))
            continue
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError, TypeError) as e:
            last = e
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"{name} не ответил ({_route(url)}): {last}")


def vlm_chat(key: str, system: str, text: str, png: bytes, usage: dict[str, int], max_tokens: int = 8000,
             cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Запрос к модели со зрением (OpenAI-совместимый /chat/completions). Токены копятся в usage."""
    cfg = cfg or vlm_cfg("qwen")
    assert cfg is not None
    url, name = cfg["url"], cfg["name"]
    img = "data:image/png;base64," + base64.b64encode(png).decode()
    body: dict[str, Any] = {
        "model": cfg["model"], "temperature": 0, "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": [{"type": "image_url", "image_url": {"url": img}},
                                                  {"type": "text", "text": text}]}],
    }
    think_field = cfg.get("think_field") or ""
    if cfg.get("no_think") and think_field:  # иначе все токены уходят на рассуждения и content пуст
        body[think_field] = {"type": "disabled"} if think_field == "thinking" else {"enabled": False}
    headers = {"Content-Type": "application/json", "X-Title": "LocalNotes"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    last: Exception | None = None
    opener = _opener(url)
    for attempt in range(4):
        req = urllib.request.Request(f"{url}/chat/completions", data=json.dumps(body).encode(), method="POST", headers=headers)
        try:
            with (opener.open(req, timeout=240) if opener else urllib.request.urlopen(req, timeout=240)) as r:
                data = json.loads(r.read())
            u = data.get("usage") or {}
            with _usage_lock:
                usage["in"] = usage.get("in", 0) + int(u.get("prompt_tokens", 0) or 0)
                usage["out"] = usage.get("out", 0) + int(u.get("completion_tokens", 0) or 0)
            ch = data["choices"][0]
            if not (ch["message"].get("content") or "").strip():
                raise RuntimeError(f"{name}: пустой ответ (finish_reason={ch.get('finish_reason')}); "
                                   "возможно, токены ушли на рассуждения или не хватило max_tokens")
            return _json_from(ch["message"]["content"])
        except urllib.error.HTTPError as e:
            if e.code == 407:
                raise RuntimeError("прокси требует авторизации или отклонил логин: проверь PROXY_USER и PROXY_PASS в файле прокси") from e
            if e.code in (401, 402, 403):
                raise RuntimeError(f"{name} отклонил запрос (HTTP {e.code}): проверь ключ {cfg['who']} и баланс") from e
            if e.code == 400 and "response_format" in body:
                body.pop("response_format")  # модель/провайдер без JSON-режима
                continue
            if e.code == 400 and think_field and think_field in body:
                body.pop(think_field)  # модель/провайдер без параметра отключения рассуждений
                continue
            last = e
            wait = int(e.headers.get("Retry-After", "0") or 0) if e.code == 429 else 0
            time.sleep(min(max(wait, 4 * (attempt + 1) ** 2), 60))
            continue
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError, TypeError) as e:
            last = e
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"{name} не ответил ({_route(url)}): {last}")


def guard_vlm(orig: str, fixed: str, layer: str, layer_q: float | None) -> tuple[str, list[str], list[str], str]:
    """Защита от порчи страницы. → (текст, отклонённые числа, принятые новые числа, причина отклонения страницы).

    Страница отклоняется целиком, если модель заметно укоротила/раздула текст или изменила набор ссылок на рисунки.
    Числа, которых нет ни в выводе Marker, ни в слое, допустимы только когда слоя нет или он плохой (скан),
    не более трёх на страницу; они попадают в замечания для ручной проверки.
    """
    if len(fixed) < 0.7 * len(orig) or len(fixed) > 1.3 * len(orig) + 50:
        return orig, [], [], "длина правки сильно отличается от исходной"
    if sorted(IMG_RE.findall(fixed)) != sorted(IMG_RE.findall(orig)):
        return orig, [], [], "изменился набор ссылок на рисунки"
    known = set(nums(orig)) | set(nums(layer))
    new = sorted({n for n in nums(fixed) if n not in known})
    if not new:
        return fixed, [], [], ""
    if (layer_q is None or layer_q < 0.85) and len(new) <= 3:
        return fixed, [], new, ""
    return orig, new, [], ""


def check_page_vlm(key: str, md: str, layer: str, png: bytes, usage: dict[str, int], cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    if len(md) > 16000:
        return {"issues": [], "markdown": md, "rejected_numbers": [], "accepted_numbers": [], "skipped": "страница слишком длинная"}
    user = f"MARKDOWN:\n{md}\n\nLAYER:\n{layer[:8000] or '(пусто)'}"
    res = vlm_chat(key, VLM_SYS, user, png, usage, cfg=cfg)
    fixed = res.get("corrected_markdown")
    issues = res.get("issues") if isinstance(res.get("issues"), list) else []
    rejected: list[str] = []
    accepted: list[str] = []
    reason = ""
    if isinstance(fixed, str) and fixed.strip() and fixed.strip() != md.strip():
        fixed, rejected, accepted, reason = guard_vlm(md, fixed.strip("\n"), layer, pdfplan.layer_quality(layer))
    else:
        fixed = md
    return {"issues": issues, "markdown": fixed, "rejected_numbers": rejected, "accepted_numbers": accepted, "skipped": reason}


def render_pages(doc_id: str, out: Path) -> None:
    """PNG страниц через pymupdf из окружения Marker (в основном сервисе pymupdf может не быть)."""
    r = subprocess.run([str(MARKER_PY), str(Path(__file__).with_name("pdfplan.py")), "render", "--pdf", str(_dir(doc_id) / "source.pdf"),
                        "--out", str(out), "--dpi", str(VLM_DPI)], capture_output=True, text=True, timeout=900)
    if r.returncode != 0:
        raise RuntimeError(f"не удалось получить картинки страниц: {(r.stderr or r.stdout)[-300:]}")



# --- статистика ------------------------------------------------------------

MATH_RE = re.compile(r"\$\$(.+?)\$\$|<math[^>]*>(.+?)</math>|(?<![\\$])\$([^$\n]+?)\$", re.S)
IMG_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
WORD_RE = re.compile(r"[^\W\d_]{4,}", re.U)
CYR, LAT = re.compile("[а-яёА-ЯЁ]"), re.compile("[a-zA-Z]")


def _balanced(f: str) -> bool:
    depth = 0
    for ch in f.replace("\\{", "").replace("\\}", ""):
        depth += (ch == "{") - (ch == "}")
        if depth < 0:
            return False
    return depth == 0 and f.count("\\left") == f.count("\\right")


def _tables(md: str) -> tuple[int, int]:
    """(число таблиц, число строк с неверным числом столбцов)."""
    tables = ragged = 0
    block: list[int] = []
    for line in md.split("\n") + [""]:
        st = line.strip()
        if st.startswith("|"):
            block.append(len(st.strip("|").split("|")))
        elif block:
            tables += 1
            ragged += sum(1 for n in block if n != block[0])
            block = []
    return tables, ragged


def page_stats(md: str, layer: str) -> dict[str, Any]:
    formulas = [next(g for g in m.groups() if g is not None) for m in MATH_RE.finditer(md)]
    tables, ragged = _tables(md)
    words = WORD_RE.findall(md)
    mixed = [w for w in words if CYR.search(w) and LAT.search(w)]
    st: dict[str, Any] = {
        "chars": len(md.strip()), "words": len(words),
        "formulas": len(formulas), "formulas_bad": sum(1 for f in formulas if not _balanced(f)),
        "tables": tables, "ragged_rows": ragged,
        "figures": len(IMG_RE.findall(md)),
        "headings": len(re.findall(r"^#{1,6} ", md, re.M)),
        "mixed_words": len(mixed), "mixed_examples": mixed[:3],
        "layer_chars": len(layer.strip()), "layer_word_recall": None, "layer_num_precision": None,
    }
    if len(layer.strip()) >= 200:
        lw = set(w.lower() for w in WORD_RE.findall(layer))
        mw = set(w.lower() for w in words)
        if lw:
            st["layer_word_recall"] = round(len(lw & mw) / len(lw), 3)
        mn, ln = nums(md), set(nums(layer))
        if mn:
            st["layer_num_precision"] = round(sum(1 for n in mn if n in ln) / len(mn), 3)
    flags = []
    if st["formulas_bad"]: flags.append("формула с несбалансированными скобками")
    if st["ragged_rows"]: flags.append("таблица: строки с разным числом столбцов")
    if st["mixed_words"]: flags.append("слова из кириллицы и латиницы")
    if st["layer_chars"] > 200 and st["chars"] < 0.3 * st["layer_chars"]: flags.append("вывод намного короче текстового слоя")
    if st["layer_word_recall"] is not None and st["layer_word_recall"] < 0.8: flags.append("мало слов слоя найдено в выводе")
    if st["layer_num_precision"] is not None and st["layer_num_precision"] < 0.85: flags.append("числа вывода отсутствуют в слое")
    st["flags"] = flags
    return st


def read_page_meta(d: Path) -> list[dict[str, Any]]:
    """page_stats из метаданных Marker: способ получения текста и состав блоков по страницам."""
    try:
        raw = json.loads((d / "meta.json").read_text(encoding="utf-8")).get("page_stats") or []
    except (OSError, ValueError, AttributeError):
        return []
    out = []
    for x in raw:
        if not isinstance(x, dict):
            out.append({}); continue
        bc = x.get("block_counts") or []
        blocks = {str(a): int(b) for a, b in bc if isinstance(bc, list)} if all(isinstance(t, (list, tuple)) and len(t) == 2 for t in bc) else {}
        out.append({"method": x.get("text_extraction_method"), "blocks": blocks})
    return out


def doc_stats(pages: list[str], layer: list[str], timings: dict[str, float],
              meta: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    per = [page_stats(p, layer[i] if i < len(layer) else "") for i, p in enumerate(pages)]
    meta = meta or []
    for i, x in enumerate(per):
        mi = meta[i] if i < len(meta) else {}
        x["method"], x["blocks"] = mi.get("method"), mi.get("blocks", {})
    tot = lambda k: sum(x[k] for x in per)  # noqa: E731
    rec = [x["layer_word_recall"] for x in per if x["layer_word_recall"] is not None]
    prec = [x["layer_num_precision"] for x in per if x["layer_num_precision"] is not None]
    total = {
        "pages": len(per), "chars": tot("chars"), "words": tot("words"), "formulas": tot("formulas"),
        "formulas_bad": tot("formulas_bad"), "tables": tot("tables"), "ragged_rows": tot("ragged_rows"),
        "figures": tot("figures"), "headings": tot("headings"), "mixed_words": tot("mixed_words"),
        "pages_with_layer": sum(1 for x in per if x["layer_chars"] > 200),
        "pages_flagged": sum(1 for x in per if x["flags"]),
        "layer_word_recall": round(sum(rec) / len(rec), 3) if rec else None,
        "layer_num_precision": round(sum(prec) / len(prec), 3) if prec else None,
    }
    methods: dict[str, int] = {}
    blocks: dict[str, int] = {}
    for x in per:
        if x.get("method"):
            methods[x["method"]] = methods.get(x["method"], 0) + 1
        for k, v in x.get("blocks", {}).items():
            blocks[k] = blocks.get(k, 0) + v
    total["methods"], total["blocks"] = methods, blocks
    return {"total": total, "pages": per, "timings": {k: round(v, 1) for k, v in timings.items()}}


# --- пайплайн --------------------------------------------------------------


STEP_RU = {
    "recognizing layout": "Раскладка страницы", "running ocr error detection": "Проверка текстового слоя",
    "detecting bboxes": "Поиск строк текста", "recognizing text": "OCR текста",
    "recognizing tables": "Структура таблиц", "recognizing equations": "Формулы (LaTeX)",
    "texify": "Формулы (LaTeX)",
}
# ориентировочный порядок этапов, нужен только для общей полосы прогресса
STEP_ORDER = ["Раскладка страницы", "Проверка текстового слоя", "Поиск строк текста", "OCR текста",
              "Структура таблиц", "Формулы (LaTeX)"]
BAR_RE = re.compile(r"^\s*(?P<name>[^:|]+?):\s+(?P<pct>\d+)%\|.*?\|\s*(?P<n>\d+)/(?P<total>\d+)\s*\[(?P<el>[\d:]+)<(?P<eta>[\d:?]+)")
DL_RE = re.compile(r"^Downloading (?P<what>.+?) model to .*?:\s+(?P<pct>\d+)%\|")


def _secs(t: str) -> float | None:
    try:
        parts = [int(x) for x in t.split(":")]
    except ValueError:
        return None
    return float(sum(v * 60 ** i for i, v in enumerate(reversed(parts))))


def analyze_pdf(doc_id: str, opts: dict[str, Any]) -> None:
    """Анализ страниц (без видеокарты): пишет analysis.json и plan.json. Ошибка не фатальна."""
    d = _dir(doc_id)
    cmd = [str(MARKER_PY), str(Path(__file__).with_name("pdfplan.py")), "analyze", "--pdf", str(d / "source.pdf"),
           "--out", str(d / "analysis.json"), "--plan", str(d / "plan.json")]
    if opts.get("force_ocr"):
        cmd.append("--force-ocr")
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=600)
    if r.returncode != 0:
        (d / "plan.json").unlink(missing_ok=True)
        raise RuntimeError((r.stderr or r.stdout or "").strip()[-500:])


def run_marker(doc_id: str, opts: dict[str, Any], on_stage, on_live) -> dict[str, Any]:
    """Запускает Marker, разбирает его индикаторы tqdm. Возвращает тайминги и сводку по этапам."""
    d = _dir(doc_id)
    cmd = [str(MARKER_PY), str(WORKER), "--pdf", str(d / "source.pdf"), "--out", str(d)]
    if opts.get("force_ocr"):
        cmd.append("--force-ocr")
    if opts.get("langs"):
        cmd += ["--langs", opts["langs"]]
    if opts.get("plan") in ("auto", "custom") and (d / "plan.json").is_file():
        cmd += ["--plan", str(d / "plan.json")]
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    t_wait = time.time()
    if not GPU_LOCK.acquire(blocking=False):
        on_stage("wait Жду видеокарту: идёт распознавание речи")
        GPU_LOCK.acquire()
    t_wait = time.time() - t_wait
    steps: dict[str, dict[str, float]] = {}
    marks: dict[str, float] = {}
    best = 0.0
    last_push = 0.0
    last_done: tuple | None = None
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                encoding="utf-8", errors="replace", env=env)
        tail: list[str] = []
        assert proc.stdout
        for line in proc.stdout:
            line = line.rstrip()
            if line.startswith("@@ "):
                key = line[3:].split()[0]
                if key != "done":
                    marks.setdefault(key, time.time())
                else:
                    marks[key] = time.time()
                on_stage(line[3:])
                continue
            if not line:
                continue
            m = DL_RE.match(line)
            if m:
                if time.time() - last_push > 1:
                    on_live({"title": f"Скачиваю модель: {m['what']}", "pct": int(m["pct"])}); last_push = time.time()
                continue
            m = BAR_RE.match(line)
            if m:
                raw = m["name"].strip()
                name = STEP_RU.get(raw.lower(), raw)
                n, total = int(m["n"]), int(m["total"])
                done_key = (name, total, _secs(m["el"]))
                if total and n == total and done_key != last_done:  # tqdm печатает финальную строку дважды
                    last_done = done_key
                    st = steps.setdefault(name, {"bars": 0, "items": 0, "seconds": 0.0})
                    st["bars"] += 1; st["items"] += total; st["seconds"] += _secs(m["el"]) or 0.0
                if name in STEP_ORDER and total:
                    best = max(best, (STEP_ORDER.index(name) + n / total) / len(STEP_ORDER))
                if time.time() - last_push > 0.8 or n == total:
                    on_live({"title": name, "n": n, "total": total, "pct": int(m["pct"]),
                             "elapsed": _secs(m["el"]), "eta": _secs(m["eta"]), "overall": round(best, 3)})
                    last_push = time.time()
                continue
            tail = (tail + [line])[-8:]
        if proc.wait() != 0:
            raise RuntimeError("Marker завершился с ошибкой:\n" + "\n".join(tail))
    finally:
        GPU_LOCK.release()
    if not (d / "doc.md").is_file():
        raise RuntimeError("Marker не создал doc.md")
    end = time.time()
    t_models = marks.get("convert", end) - marks.get("models", end)
    t_convert = marks.get("done", end) - marks.get("convert", end)
    return {"wait": t_wait, "load_models": t_models, "convert": t_convert, "layer": marks.get("models", end) - marks.get("layer", end),
            "steps": {k: {**v, "seconds": round(v["seconds"], 1)} for k, v in steps.items()}}


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


ROUTE_RU = {"marker": "Marker", "retry-ocr": "повтор: OCR", "retry-layer": "повтор: текстовый слой",
            "layer-fallback": "откат на текстовый слой", "collapsed": "повтор схлопнут", "skipped": "пропущена"}


def _plan_info(d: Path, opts: dict[str, Any], note: str) -> dict[str, Any]:
    rep = _read_json(d / "run_report.json") or {}
    analysis = _read_json(d / "analysis.json") or {}
    classes: dict[str, int] = {}
    for p in analysis.get("pages", []):
        classes[p["class"]] = classes.get(p["class"], 0) + 1
    return {"mode": opts.get("plan", "off"), "segments": rep.get("segments", []), "classes": classes,
            "warnings": rep.get("warnings", []), "note": note}


def _apply_report(stats: dict[str, Any], d: Path) -> None:
    """Добавляет в страницы класс, режим и путь обработки; считает повторы Marker."""
    rep = (_read_json(d / "run_report.json") or {}).get("pages", [])
    cls = {p["page"]: p for p in (_read_json(d / "analysis.json") or {}).get("pages", [])}
    loops = unresolved = 0
    for i, x in enumerate(stats["pages"]):
        r = rep[i] if i < len(rep) else {}
        c = cls.get(i + 1, {})
        x["class"], x["config"] = c.get("class"), r.get("config")
        x["route"] = ROUTE_RU.get(r.get("final", ""), "")
        if r.get("attempts") and r["attempts"][0].get("loops"):
            loops += 1
            if r.get("final") in ("layer-fallback", "collapsed"):
                unresolved += 1
            x["flags"].append(f"Marker зациклился ({x['route']})")
        if c.get("table_like"):
            x["table_like"] = True
        if c.get("dpi") and c["dpi"] < 120:
            x["flags"].append(f"низкое разрешение скана ({c['dpi']} dpi)")
    stats["total"]["loops"], stats["total"]["loops_unresolved"] = loops, unresolved
    stats["total"]["pages_flagged"] = sum(1 for x in stats["pages"] if x["flags"])


def process(doc_id: str, loop: asyncio.AbstractEventLoop) -> None:
    d = _dir(doc_id)
    opts = _state[doc_id]["opts"]

    def stage(text: str, progress: float | None = None) -> None:
        upd: dict[str, Any] = {"stage": text}
        if progress is not None:
            upd["progress"] = progress
        set_state(doc_id, **upd)

    if not marker_ready():
        raise RuntimeError("Окружение Marker не установлено: запусти setup_marker.bat (Windows) или ./setup_marker.sh (Linux)")
    if opts.get("check"):
        check_provider_ready(opts.get("check_engine") or "deepseek")
    set_state(doc_id, status="running")
    t_start = time.time()
    stage("Marker: запуск", 0.02)
    labels = {"layer": "Читаю текстовый слой", "models": "Marker: загружаю модели (первый раз — до 10 минут)",
              "convert": "Marker: распознаю", "done": "Marker: готово", "wait": "Жду видеокарту"}
    base = {"layer": .05, "models": .1, "convert": .15, "done": .6}

    def on_stage(text: str) -> None:
        key, _, rest = text.partition(" ")
        set_state(doc_id, live=None)
        if key in ("segment", "retry", "merge"):
            stage("Marker: " + rest, None)
            return
        stage(labels.get(key, text) if key != "wait" else rest, base.get(key))

    def on_live(live: dict[str, Any]) -> None:
        upd: dict[str, Any] = {"live": live}
        if "overall" in live:
            upd["progress"] = round(0.15 + 0.45 * live["overall"], 3)
        set_state(doc_id, **upd)

    plan_note = ""
    if opts.get("plan") != "auto":
        (d / "analysis.json").unlink(missing_ok=True)
    if opts.get("plan") == "auto":
        stage("Анализ страниц PDF", 0.03)
        try:
            analyze_pdf(doc_id, opts)
        except Exception as e:  # noqa: BLE001
            log.warning("Анализ PDF не удался: %s", e)
            plan_note = f"Анализ страниц не удался, запуск без плана: {str(e)[:200]}"
    run_info = run_marker(doc_id, opts, on_stage, on_live)
    set_state(doc_id, live=None)
    t_marker = time.time() - t_start
    (d / "_stage1.json").write_text(json.dumps({"t_start": t_start, "t_marker": t_marker, "run_info": run_info, "plan_note": plan_note},
                                               ensure_ascii=False, default=str), encoding="utf-8")
    if opts.get("check"):
        # Marker свободен: следующий документ начнёт распознаваться, пока эта проверка идёт в отдельном потоке
        _c = vlm_cfg(opts.get("check_engine"))
        engine = _c["name"] if _c else "DeepSeek"
        stage(f"Marker готов — в очереди на проверку {engine}", 0.6)
        loop.call_soon_threadsafe(_check_queue.put_nowait, doc_id)
        return
    _finish(doc_id)


def _finish(doc_id: str) -> None:
    """Вторая часть обработки: проверка DeepSeek/Qwen (если включена), статистика, итог. Marker и видеокарту не занимает."""
    d = _dir(doc_id)
    opts = _state[doc_id]["opts"]
    s1 = _read_json(d / "_stage1.json") or {}
    t_start = float(s1.get("t_start", time.time()))
    t_marker = float(s1.get("t_marker", 0.0))
    run_info = s1.get("run_info") or {}
    plan_note = s1.get("plan_note", "")
    t_check0 = time.time()

    def stage(text: str, progress: float | None = None) -> None:
        upd: dict[str, Any] = {"stage": text}
        if progress is not None:
            upd["progress"] = progress
        set_state(doc_id, **upd)

    md = (d / "doc.md").read_text(encoding="utf-8")
    pages = split_pages(md)
    layer = json.loads((d / "layer.json").read_text(encoding="utf-8")) if (d / "layer.json").is_file() else []
    summary: dict[str, Any] = {"pages": len(pages), "checked": False}
    meta_pages = read_page_meta(d)

    all_issues: list[dict[str, Any]] = []
    cfg = vlm_cfg(opts.get("check_engine"))
    vlm = cfg is not None
    engine_name = cfg["name"] if cfg else "DeepSeek"
    key = (cfg["key"]() if cfg else get_key()) if opts.get("check") else ""
    run_check = False
    if opts.get("check"):
        check_provider_ready(opts.get("check_engine") or "deepseek")
        run_check = True
    usage: dict[str, int] = {}
    pages_dir = d / "_pages"
    if run_check:
        brief: dict[str, Any] = {}
        if vlm:
            stage("Готовлю картинки страниц", 0.61)
            shutil.rmtree(pages_dir, ignore_errors=True)
            render_pages(doc_id, pages_dir)
        elif opts.get("brief", True):
            stage("DeepSeek: справка о документе", 0.62)
            head = "\n\n".join(pages[:3])[:6000]
            try:
                brief = chat(key, BRIEF_SYS, head, 1000)
            except RuntimeError as e:
                if "отклонил" in str(e):
                    raise
                log.warning("Справка не получена: %s", e)
            (d / "brief.json").write_text(json.dumps(brief, ensure_ascii=False, indent=1), encoding="utf-8")

        results: list[dict[str, Any] | None] = [None] * len(pages)
        failed: list[int] = []
        fail_reasons: dict[int, str] = {}
        log.info("Проверка документа %s: %s, страниц %d, модель %s, маршрут: %s", doc_id, engine_name, len(pages),
                 cfg["model"] if cfg else MODEL, _route(cfg["url"]) if cfg else "не используется")

        def one(i: int) -> None:
            lay = layer[i] if i < len(layer) else ""
            try:
                if vlm:
                    png = (pages_dir / f"p{i + 1:03d}.png").read_bytes()
                    results[i] = check_page_vlm(key, pages[i], lay, png, usage, cfg)
                else:
                    results[i] = check_page(key, brief, pages[i], lay)
                log.info("Страница %s проверена (%s), токенов всего: вход %s, выход %s", i + 1, engine_name,
                         usage.get("in", 0), usage.get("out", 0))
            except (RuntimeError, OSError) as e:
                if "отклонил" in str(e):
                    raise
                log.warning("Проверка страницы %s (%s) не удалась: %s", i + 1, engine_name, e)
                failed.append(i + 1)
                fail_reasons[i + 1] = str(e)[:300]

        done = 0
        with ThreadPoolExecutor(max_workers=int(opts.get("parallel", 4))) as pool:
            for fut in [pool.submit(one, i) for i in range(len(pages))]:
                fut.result()
                done += 1
                stage(f"{engine_name}: проверено страниц {done} из {len(pages)}", 0.65 + 0.33 * done / len(pages))

        for pg in sorted(fail_reasons):
            all_issues.append({"page": pg, "kind": "check_failed", "confidence": "high",
                               "problem": f"страница НЕ проверена {engine_name}: {fail_reasons[pg]}", "where": "", "fix": ""})
        out_pages, rejected = [], 0
        for i, r in enumerate(results):
            if r is None:
                out_pages.append(pages[i])
                continue
            out_pages.append(r["markdown"])
            for it in r["issues"]:
                if isinstance(it, dict):
                    all_issues.append({"page": i + 1, **it})
            if r["rejected_numbers"]:
                rejected += 1
                all_issues.append({"page": i + 1, "kind": "number", "confidence": "low",
                                   "problem": f"{engine_name} предложил числа, которых нет ни в выводе Marker, ни в текстовом слое; правка страницы отклонена",
                                   "where": ", ".join(r["rejected_numbers"][:10]), "fix": ""})
            if r.get("accepted_numbers"):
                all_issues.append({"page": i + 1, "kind": "number", "confidence": "low",
                                   "problem": "число исправлено по картинке страницы (в тексте и слое его не было): проверь вручную",
                                   "where": ", ".join(r["accepted_numbers"]), "fix": ""})
            if r.get("skipped"):
                if r["skipped"] != "страница слишком длинная":
                    rejected += 1
                all_issues.append({"page": i + 1, "kind": "text", "confidence": "low",
                                   "problem": f"правка страницы не применена: {r['skipped']}", "where": "", "fix": ""})
        shutil.rmtree(pages_dir, ignore_errors=True)
        (d / "doc.checked.md").write_text("\n\n".join(f"<!-- страница {i + 1} -->\n{p}" for i, p in enumerate(out_pages)), encoding="utf-8")
        (d / "issues.json").write_text(json.dumps(all_issues, ensure_ascii=False, indent=1), encoding="utf-8")
        t_check = time.time() - t_check0
        summary.update(checked=True, issues=len(all_issues), high=sum(1 for x in all_issues if x.get("confidence") == "high"),
                       failed_pages=failed, rejected_pages=rejected)
    n_imgs = len(list((d / "images").glob("*"))) if (d / "images").is_dir() else 0
    timings = {"marker": t_marker, "check": locals().get("t_check", 0.0), "total": time.time() - t_start}
    stats = doc_stats(pages, layer, timings, meta_pages)
    stats["marker"] = run_info
    stats["plan"] = _plan_info(d, opts, plan_note)
    _apply_report(stats, d)
    stats["page_meta"] = bool(meta_pages)
    stats["total"]["image_files"] = n_imgs
    stats["total"]["sec_per_page"] = round(t_marker / max(len(pages), 1), 1)
    stats["total"]["split_by_page"] = len(pages) > 1 or bool(PAGE_RE.search(md))
    if run_check:
        price = cfg["price"] if cfg else None
        cost = round((usage.get("in", 0) * price[0] + usage.get("out", 0) * price[1]) / 1e6, 4) if price else None
        stats["check"] = {"engine": engine_name, "model": cfg["model"] if cfg else MODEL,
                          "tokens_in": usage.get("in", 0), "tokens_out": usage.get("out", 0),
                          "cost_usd": cost,
                          "issues": summary.get("issues", 0), "high": summary.get("high", 0),
                          "rejected_pages": summary.get("rejected_pages", 0), "failed_pages": summary.get("failed_pages", []),
                          "by_kind": {k: sum(1 for x in all_issues if x.get("kind") == k) for k in {x.get("kind") for x in all_issues}}}
    (d / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    summary.update(flagged=stats["total"]["pages_flagged"], formulas=stats["total"]["formulas"], tables=stats["total"]["tables"])
    nfail = len(summary.get("failed_pages") or [])
    if run_check and nfail:
        first = next((x["problem"] for x in all_issues if x.get("kind") == "check_failed"), "")
        summary["check_error"] = first
        stage_txt = (f"Готово, но проверка {engine_name} НЕ выполнена ни на одной странице: {first}" if nfail >= len(pages)
                     else f"Готово, но {nfail} из {len(pages)} страниц не проверены {engine_name}")
    else:
        stage_txt = "Готово"
    set_state(doc_id, status="done", stage=stage_txt, progress=1.0, summary=summary)
    (d / "_stage1.json").unlink(missing_ok=True)


async def _loop() -> None:
    loop = asyncio.get_running_loop()
    while True:
        doc_id = await _queue.get()
        if doc_id not in _state:
            continue
        try:
            await asyncio.to_thread(process, doc_id, loop)
        except Exception as exc:  # noqa: BLE001
            log.exception("Документ %s", doc_id)
            set_state(doc_id, status="failed", stage="Ошибка", error=str(exc))


async def _check_loop() -> None:
    while True:
        doc_id = await _check_queue.get()
        if doc_id not in _state:
            continue
        try:
            await asyncio.to_thread(_finish, doc_id)
        except Exception as exc:  # noqa: BLE001
            log.exception("Проверка документа %s", doc_id)
            set_state(doc_id, status="failed", stage="Ошибка проверки (результат Marker сохранён)", error=str(exc))


async def start_worker() -> None:
    global _worker, _check_worker
    load_all()
    try:
        migrate_legacy_keys()
    except OSError as e:
        log.warning("Не удалось перенести ключи в %s: %s", KEYS_FILE, e)
    _worker = asyncio.create_task(_loop())
    _check_worker = asyncio.create_task(_check_loop())


async def stop_worker() -> None:
    for t in (_worker, _check_worker):
        if t:
            t.cancel()
