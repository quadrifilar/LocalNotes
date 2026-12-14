"""Умные конспекты видео (расшифровка + опционально слайды) через LLM / VLM.

Поддерживает те же провайдеры и ключи, что и раздел «Документы»:
  - deepseek      — DeepSeek по тексту расшифровки
  - deepseek_vl   — DeepSeek Flash по тексту + картинкам слайдов
  - qwen          — Qwen3.8 Flash через OpenRouter по тексту + картинкам слайдов
  - custom        — свой OpenAI-совместимый API (GigaChat 3.5 Omni, SGLang, Cloud.ru, Ollama)
"""

from __future__ import annotations

import base64
import html
import io
import logging
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from app import docs, notes

log = logging.getLogger(__name__)

VALID_PROVIDERS = ("deepseek", "deepseek_vl", "qwen", "custom")

PRESETS: dict[str, dict[str, str]] = {
    "lecture": {
        "label": "Конспект лекции",
        "prompt": (
            "Ты составляешь структурированный конспект лекции на русском языке по расшифровке речи "
            "(и изображениям слайдов, если они приложены). Требования:\n"
            "1. Выдели логические темы заголовками `##` и `###`, в начале добавь краткое оглавление и 3–5 главных выводов.\n"
            "2. Для каждой темы приведи ключевые тезисы, определения, термины, формулы (в LaTeX `$…$` / `$$…$$`) и важные числа.\n"
            "3. К каждому разделу и ключевому тезису ставь таймкод вида `[ММ:СС]` или `[Ч:ММ:СС]` из исходной расшифровки.\n"
            "4. Если приложены слайды: обязательно перенеси важные формулы, схемы, таблицы и точное написание терминов со слайдов "
            "(исправляя возможные опечатки распознавания речи по тексту слайдов).\n"
            "5. Не выдумывай факты, которых нет в расшифровке или на слайдах. Отвечай чистым Markdown без вводных фраз."
        ),
    },
    "brief": {
        "label": "Краткое содержание",
        "prompt": (
            "Ты делаешь сжатое резюме видео на русском языке по расшифровке речи (и слайдам, если приложены). Требования:\n"
            "1. Сначала 1 абзац — главная мысль видео.\n"
            "2. Затем 10–15 чётких маркированных пунктов с основными идеями, фактами и выводами, каждый с таймкодом `[ММ:СС]`.\n"
            "3. В конце — блок «Ключевые термины и выводы со слайдов» (если есть важная конкретика).\n"
            "4. Без воды и выдуманных фактов. Отвечай чистым Markdown."
        ),
    },
    "howto": {
        "label": "Пошаговая инструкция",
        "prompt": (
            "Ты превращаешь туториал/демонстрацию в пошаговую инструкцию на русском языке по расшифровке (и слайдам/экрану, если приложены). Требования:\n"
            "1. Начни со списка требований / предусловий.\n"
            "2. Разбей процесс на пронумерованные шаги с таймкодами `[ММ:СС]`, точными командами/параметрами в блоках кода и ожидаемым результатом.\n"
            "3. Отдельно выдели предупреждения, частые ошибки и обходные пути, о которых упоминает автор.\n"
            "4. Не придумывай команды, которых не было в материале. Отвечай чистым Markdown."
        ),
    },
    "quotes": {
        "label": "Тезисы и цитаты",
        "prompt": (
            "Ты выделяешь ключевые утверждения спикера и подтверждающие дословные (или максимально близкие) цитаты на русском языке. Требования:\n"
            "1. Сгруппируй материал по темам (`##`).\n"
            "2. Под каждой темой приведи сформулированный тезис, под ним цитату через `>` и таймкод `[ММ:СС]`.\n"
            "3. Если на слайдах приведены подтверждающие цифры/графики — кратко укажи их.\n"
            "4. Отвечай чистым Markdown без вводных фраз."
        ),
    },
}

MERGE_PROMPT = (
    "Ниже даны последовательные части конспекта одного длинного видео. Объедини их в единый, "
    "связный, хорошо структурированный документ в Markdown на русском языке:\n"
    "- сделай общее краткое оглавление и 3–5 главных итогов в самом начале;\n"
    "- убери дублирование на стыках частей, сохранив все важные детали, формулы, термины, команды и таймкоды `[ММ:СС]`;\n"
    "- сохрани единый стиль заголовков (`##`, `###`). Отвечай чистым Markdown без пояснений."
)

TEXT_CHUNK_CHARS = 35_000
TEXT_SINGLE_LIMIT = 45_000
SLIDE_BATCH_SIZE = 6
SLIDE_MAX_WIDTH = 1024

ProgressCallback = Callable[[float], None]


def _format_segments(segments: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for seg in segments:
        text = str(seg.get("text") or "").strip()
        if not text:
            continue
        lines.append(f"[{notes.tc(float(seg.get('start') or 0.0))}] {text}")
    return "\n".join(lines)


def _chunk_segments(segments: list[dict[str, Any]], max_chars: int = TEXT_CHUNK_CHARS) -> list[list[dict[str, Any]]]:
    chunks: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    size = 0
    for seg in segments:
        line_len = len(str(seg.get("text") or "")) + 12
        if cur and size + line_len > max_chars:
            chunks.append(cur)
            # небольшой перехлёст для связности на стыке
            overlap = cur[-3:]
            cur = list(overlap)
            size = sum(len(str(s.get("text") or "")) + 12 for s in cur)
        cur.append(seg)
        size += line_len
    if cur:
        chunks.append(cur)
    return chunks


def _encode_slide_jpeg(path: Path) -> str:
    """Сжимает слайд до разумного размера для VLM и возвращает data URL."""
    from PIL import Image

    with Image.open(path) as img:
        rgb = img.convert("RGB")
        if rgb.width > SLIDE_MAX_WIDTH:
            h = max(1, int(round(rgb.height * SLIDE_MAX_WIDTH / rgb.width)))
            rgb = rgb.resize((SLIDE_MAX_WIDTH, h), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=78, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _group_segments_by_slides(transcript: dict[str, Any], slides: list[dict[str, Any]]) -> list[dict[str, Any]]:
    bounds = [float(s["start"]) for s in slides]
    buckets: list[list[dict[str, Any]]] = [[] for _ in slides]
    for seg in transcript.get("segments", []):
        start = float(seg.get("start") or 0.0)
        k = 0
        for i, b in enumerate(bounds):
            if start + 0.01 >= b:
                k = i
        buckets[k].append(seg)
    return [{**s, "segments": b} for s, b in zip(slides, buckets)]


def _summarize_with_slides(
    provider: str,
    preset_prompt: str,
    title: str,
    transcript: dict[str, Any],
    slides: list[dict[str, Any]],
    slides_dir: Path,
    usage: dict[str, int],
    on_progress: ProgressCallback | None,
) -> str:
    grouped = _group_segments_by_slides(transcript, slides)
    batches = [grouped[i:i + SLIDE_BATCH_SIZE] for i in range(0, len(grouped), SLIDE_BATCH_SIZE)]
    partials: list[str] = []
    total_steps = len(batches) + (1 if len(batches) > 1 else 0)

    for idx, batch in enumerate(batches):
        parts: list[dict[str, Any]] = [
            {"type": "text", "text": f"Видео: «{title}». Часть {idx + 1} из {len(batches)}. "
                                     f"Ниже даны изображения слайдов и расшифровка речи к каждому слайду."}
        ]
        for s in batch:
            img_path = slides_dir / s["file"]
            tc_range = f"{notes.tc(float(s['start']))}–{notes.tc(float(s['end']))}"
            seg_text = _format_segments(s["segments"]) or "(речь отсутствует)"
            parts.append({"type": "text", "text": f"\n### Слайд {s['index']} [{tc_range}]\nРасшифровка:\n{seg_text}"})
            if img_path.is_file():
                try:
                    parts.append({"type": "image_url", "image_url": {"url": _encode_slide_jpeg(img_path)}})
                except OSError as exc:
                    log.warning("Не удалось закодировать слайд %s: %s", img_path, exc)

        chunk_md = docs.chat_completion(
            provider, preset_prompt, parts, max_tokens=6000, usage=usage
        )
        partials.append(chunk_md)
        if on_progress:
            on_progress(min((idx + 1) / total_steps, 0.95))

    if len(partials) == 1:
        return partials[0]

    combined = "\n\n---\n\n".join(f"<!-- Часть {i + 1} -->\n{p}" for i, p in enumerate(partials))
    merged = docs.chat_completion(
        provider, MERGE_PROMPT, f"Видео: «{title}»\n\n{combined}", max_tokens=8000, usage=usage
    )
    if on_progress:
        on_progress(1.0)
    return merged


def _summarize_text(
    provider: str,
    preset_prompt: str,
    title: str,
    transcript: dict[str, Any],
    usage: dict[str, int],
    on_progress: ProgressCallback | None,
) -> str:
    segments = transcript.get("segments") or []
    full_text = _format_segments(segments)
    if not full_text.strip():
        raise RuntimeError("В расшифровке нет текста — конспект составлять не из чего")

    if len(full_text) <= TEXT_SINGLE_LIMIT:
        res = docs.chat_completion(
            provider, preset_prompt, f"Видео: «{title}»\n\nРасшифровка с таймкодами:\n{full_text}",
            max_tokens=8000, usage=usage,
        )
        if on_progress:
            on_progress(1.0)
        return res

    chunks = _chunk_segments(segments)
    partials: list[str] = []
    total_steps = len(chunks) + 1
    for idx, ch in enumerate(chunks):
        text = _format_segments(ch)
        prompt = f"Видео: «{title}». Фрагмент {idx + 1} из {len(chunks)}.\n\nРасшифровка:\n{text}"
        partials.append(docs.chat_completion(provider, preset_prompt, prompt, max_tokens=6000, usage=usage))
        if on_progress:
            on_progress(min((idx + 1) / total_steps, 0.95))

    combined = "\n\n---\n\n".join(f"<!-- Часть {i + 1} -->\n{p}" for i, p in enumerate(partials))
    merged = docs.chat_completion(
        provider, MERGE_PROMPT, f"Видео: «{title}»\n\n{combined}", max_tokens=8000, usage=usage
    )
    if on_progress:
        on_progress(1.0)
    return merged


# --- Рендер Markdown → самодостаточный HTML ---------------------------------


def _inline_md(text: str) -> str:
    escaped = html.escape(text)
    escaped = re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)
    escaped = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", escaped)
    escaped = re.sub(r"\[(\d{1,2}:\d{2}(?::\d{2})?)\]", r"<span class='tc'>[\1]</span>", escaped)
    return escaped


def _md_to_html(md_text: str) -> str:
    out: list[str] = []
    in_code = False
    code_lines: list[str] = []
    list_tag: str | None = None

    def close_list() -> None:
        nonlocal list_tag
        if list_tag:
            out.append(f"</{list_tag}>")
            list_tag = None

    for raw in md_text.splitlines():
        line = raw.rstrip()
        if line.strip().startswith("```"):
            close_list()
            if in_code:
                out.append(f"<pre><code>{html.escape(chr(10).join(code_lines))}</code></pre>")
                code_lines, in_code = [], False
            else:
                in_code = True
            continue
        if in_code:
            code_lines.append(line)
            continue

        stripped = line.strip()
        if not stripped:
            close_list()
            continue
        if stripped in ("---", "***", "___"):
            close_list()
            out.append("<hr>")
            continue
        m = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        if m:
            close_list()
            lvl = len(m.group(1))
            out.append(f"<h{lvl}>{_inline_md(m.group(2))}</h{lvl}>")
            continue
        if stripped.startswith("> "):
            close_list()
            out.append(f"<blockquote>{_inline_md(stripped[2:])}</blockquote>")
            continue
        m_ul = re.match(r"^[-*•]\s+(.*)$", stripped)
        if m_ul:
            if list_tag != "ul":
                close_list()
                list_tag = "ul"
                out.append("<ul>")
            out.append(f"<li>{_inline_md(m_ul.group(1))}</li>")
            continue
        m_ol = re.match(r"^\d+\.\s+(.*)$", stripped)
        if m_ol:
            if list_tag != "ol":
                close_list()
                list_tag = "ol"
                out.append("<ol>")
            out.append(f"<li>{_inline_md(m_ol.group(1))}</li>")
            continue
        close_list()
        out.append(f"<p>{_inline_md(stripped)}</p>")

    close_list()
    if in_code and code_lines:
        out.append(f"<pre><code>{html.escape(chr(10).join(code_lines))}</code></pre>")
    return "\n".join(out)


def write_summary(
    stem: str,
    transcript: dict[str, Any],
    target: Path,
    *,
    provider: str = "deepseek",
    preset: str = "lecture",
    slides: list[dict[str, Any]] | None = None,
    slides_dir: Path | None = None,
    title: str | None = None,
    on_progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Генерирует <stem>.summary.md и <stem>.summary.html. Возвращает сводку по токенам и файлам."""
    if provider not in VALID_PROVIDERS:
        raise ValueError(f"Неизвестный провайдер конспекта: {provider}")
    if preset not in PRESETS:
        raise ValueError(f"Неизвестный формат конспекта: {preset}")

    docs.check_provider_ready(provider)
    cfg = docs.provider_cfg(provider)
    title = title or (stem if stem != "transcript" else "Конспект")
    dur = float(transcript.get("duration") or 0.0)
    usage: dict[str, int] = {}

    has_slide_imgs = bool(
        cfg.get("vision")
        and slides
        and slides_dir
        and any((slides_dir / s["file"]).is_file() for s in slides)
    )
    if has_slide_imgs and slides and slides_dir:
        body_md = _summarize_with_slides(
            provider, PRESETS[preset]["prompt"], title, transcript, slides, slides_dir, usage, on_progress
        )
    else:
        body_md = _summarize_text(
            provider, PRESETS[preset]["prompt"], title, transcript, usage, on_progress
        )

    meta = (
        f"Длительность {notes.tc(dur)} · формат: {PRESETS[preset]['label']} · "
        f"модель: {cfg['name']} ({cfg['model']})"
        + (f" · со слайдами ({len(slides)})" if has_slide_imgs and slides else "")
    )
    full_md = f"# {title}\n\n*{meta}*\n\n{body_md.strip()}\n"
    md_path = target / f"{stem}.summary.md"
    md_path.write_text(full_md, encoding="utf-8")

    # Самодостаточный HTML (+ компактная галерея слайдов внизу, если они есть)
    gallery = ""
    if slides and slides_dir:
        thumbs = []
        for s in slides:
            img_path = slides_dir / s["file"]
            if img_path.is_file():
                data_url = _encode_slide_jpeg(img_path)
                thumbs.append(
                    f"<figure><img alt='Слайд {s['index']}' src='{data_url}'>"
                    f"<figcaption>Слайд {s['index']} · {notes.tc(float(s['start']))}</figcaption></figure>"
                )
        if thumbs:
            gallery = f"<section class='gallery'><h2>Слайды презентации</h2><div class='grid'>{''.join(thumbs)}</div></section>"

    css = (
        "body{font:16px/1.65 system-ui,sans-serif;max-width:58rem;margin:2rem auto;padding:0 1rem;color:#222}"
        "h1,h2,h3{line-height:1.3}h2{margin-top:2rem;border-bottom:1px solid #e2e2dd;padding-bottom:.3rem}"
        "code{background:#f2f2ee;padding:1px 5px;border-radius:4px;font-size:.9em}"
        "pre{background:#f2f2ee;padding:12px 14px;border-radius:8px;overflow:auto}pre code{background:none;padding:0}"
        "blockquote{margin:1rem 0;padding:.4rem 1rem;border-left:3px solid #b4552d;color:#444;background:#faf8f6}"
        ".tc{color:#b4552d;font-family:ui-monospace,monospace;font-size:.88em;font-weight:600}"
        ".meta{color:#666;font-size:.92em;margin-top:-.5rem}"
        ".grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:12px;margin-top:12px}"
        "figure{margin:0;border:1px solid #ddd;border-radius:8px;overflow:hidden;background:#fff}"
        "figure img{display:block;width:100%;height:auto}figcaption{padding:6px 10px;font-size:12.5px;color:#666}"
        "@media(prefers-color-scheme:dark){body{background:#17171a;color:#ececea}"
        "h2{border-color:#33333a}code,pre{background:#232329}blockquote{background:#221f1e;color:#ccc}"
        ".tc{color:#d97a4e}figure{background:#1f1f23;border-color:#33333a}figcaption,.meta{color:#9a9a94}}"
    )
    html_body = _md_to_html(body_md)
    html_doc = (
        f"<!doctype html><html lang='ru'><meta charset='utf-8'>"
        f"<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>{html.escape(title)} — AI-конспект</title><style>{css}</style>"
        f"<body><h1>{html.escape(title)}</h1><p class='meta'>{html.escape(meta)}</p>"
        f"{html_body}{gallery}</body></html>"
    )
    html_path = target / f"{stem}.summary.html"
    html_path.write_text(html_doc, encoding="utf-8")

    return {
        "md": md_path,
        "html": html_path,
        "provider": provider,
        "model": cfg["model"],
        "preset": preset,
        "used_slides": has_slide_imgs,
        "tokens_in": usage.get("in", 0),
        "tokens_out": usage.get("out", 0),
    }
