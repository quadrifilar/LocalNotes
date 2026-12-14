"""Сборка конспекта: слайды + текст выступления, который к ним относится."""

from __future__ import annotations

import base64
import html
import json
import zipfile
from pathlib import Path
from urllib.parse import quote


def tc(t: float) -> str:
    t = int(max(t, 0))
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def _paragraphs(segments: list[dict]) -> list[str]:
    paras: list[str] = []
    cur: list[str] = []
    size = 0
    prev_end = None
    for seg in segments:
        text = seg["text"].strip()
        if not text:
            continue
        gap = seg["start"] - prev_end if prev_end is not None else 0.0
        if cur and (gap >= 2.0 or (size > 600 and cur[-1].endswith((".", "!", "?", "…")))):
            paras.append(" ".join(cur)); cur, size = [], 0
        cur.append(text); size += len(text); prev_end = seg["end"]
    if cur:
        paras.append(" ".join(cur))
    return paras


def group(transcript: dict, slides: list[dict]) -> list[dict]:
    """Реплики по слайдам: реплика относится к слайду, на чьём отрезке она началась."""
    bounds = [s["start"] for s in slides]
    buckets: list[list[dict]] = [[] for _ in slides]
    for seg in transcript["segments"]:
        k = 0
        for i, b in enumerate(bounds):
            if seg["start"] + 0.01 >= b:
                k = i
        buckets[k].append(seg)
    return [{**s, "paragraphs": _paragraphs(b)} for s, b in zip(slides, buckets)]


def write_all(
    stem: str,
    transcript: dict,
    slides: list[dict],
    target: Path,
    slides_dir: Path,
    *,
    title: str | None = None,
) -> list[Path]:
    """Пишет stem.md, stem.html (картинки внутри), stem.slides.pdf, .slides.zip, .slides.json."""
    title = title or (stem if stem != "transcript" else "Конспект")
    dur = transcript.get("duration") or 0
    secs = group(transcript, slides) if slides else [{"start": 0.0, "end": dur, "paragraphs": _paragraphs(transcript["segments"]), "index": 0}]
    head = f"Длительность {tc(dur)} · слайдов: {len(slides)} · язык: {transcript.get('language') or '—'}"
    rel = quote(slides_dir.name)
    written: list[Path] = []

    md = [f"# {title}", "", f"*{head}*", ""]
    if slides:
        md += ["## Содержание", ""] + [f"{s['index']}. {tc(s['start'])}" for s in secs] + [""]
    for s in secs:
        if slides:
            md += [f"## Слайд {s['index']} · {tc(s['start'])}", "", f"![Слайд {s['index']}]({rel}/{s['file']})", ""]
        md += [p + "\n" for p in s["paragraphs"]] or [""]
    p = target / f"{stem}.md"; p.write_text("\n".join(md), encoding="utf-8"); written.append(p)

    parts = [f"<h1>{html.escape(title)}</h1><p class=m>{html.escape(head)}</p>"]
    if slides:
        parts.append("<nav><b>Содержание:</b> " + " · ".join(f"<a href='#s{s['index']}'>{s['index']} ({tc(s['start'])})</a>" for s in secs) + "</nav>")
    for s in secs:
        if slides:
            img = base64.b64encode((slides_dir / s["file"]).read_bytes()).decode()
            parts.append(f"<section id='s{s['index']}'><h2>Слайд {s['index']} <small>{tc(s['start'])}</small></h2><img alt='' src='data:image/jpeg;base64,{img}'>")
        else:
            parts.append("<section>")
        parts += [f"<p>{html.escape(x)}</p>" for x in s["paragraphs"]] + ["</section>"]
    css = ("body{font:16px/1.6 system-ui,sans-serif;max-width:60rem;margin:2rem auto;padding:0 1rem;color:#222}"
           "img{max-width:100%;border:1px solid #ccc;border-radius:6px}small{color:#777;font-weight:400}.m{color:#666}"
           "section{margin:2rem 0;padding-top:1rem;border-top:1px solid #ddd}nav{line-height:2}"
           "@media(prefers-color-scheme:dark){body{background:#17171a;color:#ececea}img{border-color:#444}}")
    p = target / f"{stem}.html"
    p.write_text(f"<!doctype html><html lang='ru'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>{html.escape(title)}</title><style>{css}</style><body>{''.join(parts)}</body></html>", encoding="utf-8")
    written.append(p)

    if slides:
        from PIL import Image
        imgs = [Image.open(slides_dir / s["file"]).convert("RGB") for s in slides]
        p = target / f"{stem}.slides.pdf"
        imgs[0].save(p, save_all=True, append_images=imgs[1:], resolution=100.0); written.append(p)
        for im in imgs:
            im.close()
        p = target / f"{stem}.slides.zip"
        with zipfile.ZipFile(p, "w", zipfile.ZIP_STORED) as z:
            for s in slides:
                z.write(slides_dir / s["file"], s["file"])
        written.append(p)
        p = target / f"{stem}.slides.json"
        p.write_text(json.dumps([{k: s[k] for k in ("index", "file", "start", "end")} for s in slides], ensure_ascii=False, indent=1), encoding="utf-8")
        written.append(p)
    return written
