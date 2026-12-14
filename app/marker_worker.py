"""Запускается ОТДЕЛЬНЫМ python из окружения envs/marker (там torch + marker-pdf 1.x).

    python marker_worker.py --pdf in.pdf --out DIR [--force-ocr] [--langs en,ru] [--plan plan.json]

Пишет в DIR: doc.md (с разметкой страниц), layer.json (текстовый слой PDF по страницам,
для сверки), meta.json (метаданные Marker по страницам), images/*, run_report.json
(как обработана каждая страница: параметры, повторы, откаты). Строки stdout вида
`@@ stage текст` читает сервис.

Без плана документ идёт одним сегментом. С планом страницы группируются по параметрам, а
для каждой страницы работает защита от зацикливания Marker: страница с повтором
распознаётся ещё раз другим способом, а если не помогло — берётся текстовый слой
(если он нормальный) или повтор схлопывается.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pdfplan  # noqa: E402

PAGE_RE = re.compile(r"^\{(\d+)\}-{20,}\s*$", re.M)


def say(stage: str, text: str = "") -> None:
    print(f"@@ {stage} {text}", flush=True)


def text_layer(pdf: Path) -> list[str]:
    try:
        import pymupdf
    except ImportError:
        return []
    with pymupdf.open(pdf) as d:
        return [p.get_text() for p in d]


def split_pages(text: str, wanted: list[int]) -> tuple[dict[int, str], str]:
    """Страницы вывода Marker → {индекс страницы: текст}. Номера в метках не используем: k-я метка = k-я запрошенная страница."""
    parts = PAGE_RE.split(text)
    if len(parts) < 3:
        if len(wanted) == 1:
            return {wanted[0]: text.strip("\n")}, ""
        return {}, "нет меток страниц"
    chunks = [parts[i + 1].strip("\n") for i in range(1, len(parts) - 1, 2)]
    warn = "" if len(chunks) == len(wanted) else f"получено страниц {len(chunks)} вместо {len(wanted)}"
    return dict(zip(wanted, chunks)), warn


def label_of(cfg: dict[str, Any]) -> str:
    return ("OCR" if cfg.get("force_ocr") else "слой") + ("+перезапись" if cfg.get("strip_existing_ocr") else "")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--force-ocr", action="store_true")
    ap.add_argument("--langs", default="")
    ap.add_argument("--plan", default="")
    a = ap.parse_args()
    pdf, out = Path(a.pdf), Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)

    say("layer", "читаю текстовый слой")
    layer = text_layer(pdf)
    n_pages = len(layer)
    (out / "layer.json").write_text(json.dumps(layer, ensure_ascii=False), encoding="utf-8")

    plan = json.loads(Path(a.plan).read_text(encoding="utf-8")) if a.plan and Path(a.plan).is_file() else None
    guard = bool(plan.get("repeat_guard", True)) if plan else True
    if n_pages:
        segments = pdfplan.load_plan(plan, n_pages, a.force_ocr)
    else:  # слой не прочитан (нет pymupdf) — запускаем документ целиком, как раньше
        segments = [{"pages": None, "force_ocr": a.force_ocr, "strip_existing_ocr": False, "skip": False, "reason": ""}]

    say("models", "загружаю модели Marker")
    from marker.converters.pdf import PdfConverter
    from marker.models import create_model_dict
    from marker.output import text_from_rendered

    models = create_model_dict()
    saved_images: set[str] = set()

    def convert(pages: list[int] | None, cfg: dict[str, Any]):
        config: dict[str, Any] = {"output_format": "markdown", "paginate_output": True}
        if cfg.get("force_ocr"):
            config["force_ocr"] = True
        if cfg.get("strip_existing_ocr"):
            config["strip_existing_ocr"] = True
        if a.langs:
            config["languages"] = a.langs
        if pages is not None:
            config["page_range"] = list(pages)
        rendered = PdfConverter(artifact_dict=models, config=config)(str(pdf))
        text, _, images = text_from_rendered(rendered)
        for name, img in (images or {}).items():
            safe = Path(name).name
            if safe in saved_images:
                continue
            try:
                img.save(out / "images" / safe)
                saved_images.add(safe)
            except Exception as exc:  # noqa: BLE001
                print(f"не сохранён рисунок {safe}: {exc}", file=sys.stderr)
        meta = (getattr(rendered, "metadata", {}) or {}).get("page_stats") or []
        return text, meta

    result: dict[int, str] = {}
    meta_by_page: dict[int, Any] = {}
    report: dict[int, dict[str, Any]] = {}
    warnings: list[str] = []
    todo = [s for s in segments if not s["skip"]]
    for s in segments:
        if s["skip"]:
            for p in s["pages"] or []:
                result[p] = ""
                report[p] = {"config": "skip", "attempts": [], "final": "skipped", "reason": s["reason"]}

    for n, seg in enumerate(todo, 1):
        pages = seg["pages"]
        label = label_of(seg)
        say("segment", f"часть {n} из {len(todo)}: {len(pages) if pages is not None else 'все'} стр., режим {label}")
        text, meta = convert(pages, seg)
        if pages is None:
            count = max(len(PAGE_RE.findall(text)), 1)
            chunks, warn = split_pages(text, list(range(count)))
            pages = sorted(chunks)
        else:
            chunks, warn = split_pages(text, pages)
        if warn:
            warnings.append(f"часть {n}: {warn}")
        for k, p in enumerate(pages):
            result[p] = chunks.get(p, "")
            if k < len(meta):
                meta_by_page[p] = meta[k]
            report[p] = {"config": label, "attempts": [{"config": label, "loops": pdfplan.find_loops(result[p])}],
                         "final": "marker", "reason": seg["reason"]}

    # --- защита от зацикливания -------------------------------------------
    if guard:
        bad = [p for p, r in report.items() if r["attempts"] and r["attempts"][0]["loops"]]
        if bad:
            say("retry", f"повторы Marker на {len(bad)} стр.: пробую другой режим")
        for was_ocr in (True, False):
            group = [p for p in bad if report[p]["attempts"][-1]["loops"] and (("OCR" in report[p]["config"]) == was_ocr)]
            if not group:
                continue
            cfg = {"force_ocr": not was_ocr, "strip_existing_ocr": not was_ocr}
            if not cfg["force_ocr"] and not any(p < len(layer) and layer[p].strip() for p in group):
                continue  # слоя нет — смысла перезапускать без OCR нет
            say("retry", f"повторный запуск {len(group)} стр.: режим {label_of(cfg)}")
            try:
                text, meta = convert(group, cfg)
            except Exception as exc:  # noqa: BLE001
                warnings.append(f"повторный запуск {group}: {exc}")
                continue
            chunks, warn = split_pages(text, group)
            if warn:
                warnings.append(f"повтор: {warn}")
            for k, p in enumerate(group):
                new = chunks.get(p, "")
                loops = pdfplan.find_loops(new)
                report[p]["attempts"].append({"config": label_of(cfg), "loops": loops})
                if new and not loops:
                    result[p] = new
                    report[p]["final"] = "retry-ocr" if cfg["force_ocr"] else "retry-layer"
                    if k < len(meta):
                        meta_by_page[p] = meta[k]
        for p in bad:
            if report[p]["final"] != "marker":
                continue
            collapsed, k = pdfplan.collapse_loops(result[p])
            lay = layer[p] if p < len(layer) else ""
            q = pdfplan.layer_quality(lay)
            # слой нужен, только если повтор занял большую часть страницы; иначе схлопывание сохраняет таблицы и формулы
            if len(collapsed) < 0.5 * len(result[p]) and q is not None and q >= 0.9:
                result[p] = lay.strip()
                report[p]["final"] = "layer-fallback"
                meta_by_page[p] = {"text_extraction_method": "layer-fallback"}
            else:
                result[p] = collapsed
                report[p]["final"] = "collapsed"
                report[p]["collapsed"] = k

    say("merge", "собираю документ")
    total = max(result) + 1 if result else 0
    md = "".join(f"\n\n{{{p}}}{'-' * 48}\n\n{result.get(p, '')}" for p in range(total)).lstrip("\n")
    (out / "doc.md").write_text(md, encoding="utf-8")
    try:
        stats = [meta_by_page.get(p, {}) for p in range(total)]
        (out / "meta.json").write_text(json.dumps({"page_stats": stats}, ensure_ascii=False, default=str), encoding="utf-8")
    except Exception as exc:  # noqa: BLE001
        print(f"метаданные не сохранены: {exc}", file=sys.stderr)
    seg_info = [{"pages": pdfplan._compress([p + 1 for p in s["pages"]]) if s["pages"] is not None else "все",
                 "force_ocr": s["force_ocr"], "strip_existing_ocr": s["strip_existing_ocr"],
                 "skip": s["skip"], "reason": s["reason"]} for s in segments]
    (out / "run_report.json").write_text(json.dumps(
        {"pages": [{"page": p + 1, **report.get(p, {})} for p in range(total)], "warnings": warnings, "segments": seg_info},
        ensure_ascii=False, indent=1), encoding="utf-8")
    say("done", f"{len(md)} знаков")
    return 0


if __name__ == "__main__":
    sys.exit(main())
