"""Анализ PDF и план запуска Marker по страницам. Без тяжёлых зависимостей.

pymupdf импортируется только внутри analyze(), поэтому модуль можно импортировать и
в основном сервисе (проверка plan.json), и в окружении envs/marker (анализ и запуск).

Формат plan.json (номера страниц с единицы):

    {"version": 1,
     "segments": [
        {"pages": "1-3,7", "force_ocr": false, "reason": "цифровой текст"},
        {"pages": "4-6", "force_ocr": true, "strip_existing_ocr": true, "reason": "скан, слой плохой"},
        {"pages": "8", "skip": true, "reason": "пустая страница"}],
     "repeat_guard": true}

Страницы, не попавшие ни в один сегмент, обрабатываются с параметрами "default"
(по умолчанию — как без плана).

CLI:  python pdfplan.py analyze --pdf in.pdf --out analysis.json --plan plan.json [--force-ocr]
      python pdfplan.py render --pdf in.pdf --out DIR [--dpi 200]     # DIR/p001.png, p002.png, …
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import zlib
from pathlib import Path
from typing import Any

ALLOWED = {"force_ocr", "strip_existing_ocr", "skip"}
_VOWELS = re.compile(r"[aeiouyаеёиоуыэюя]", re.I)
_WORD = re.compile(r"[^\W\d_]+", re.U)
_LOOP = re.compile(r"(.{8,200}?)\1{3,}", re.S)


# --- страницы --------------------------------------------------------------


def parse_pages(spec: Any, n_pages: int) -> list[int]:
    """'1-3,7' или [1,2,3] (с единицы) → отсортированные индексы с нуля."""
    if isinstance(spec, list):
        parts = [str(x) for x in spec]
    elif isinstance(spec, (int, str)):
        parts = [p for p in str(spec).replace(" ", "").split(",") if p]
    else:
        raise ValueError("pages: нужна строка вида '1-3,7' или список номеров")
    out: set[int] = set()
    for p in parts:
        m = re.fullmatch(r"(\d+)(?:-(\d+))?", p)
        if not m:
            raise ValueError(f"pages: не понимаю '{p}'")
        a = int(m[1]); b = int(m[2] or a)
        if a < 1 or b < a:
            raise ValueError(f"pages: неверный диапазон '{p}'")
        if n_pages and b > n_pages:
            raise ValueError(f"pages: страницы {p} нет в документе ({n_pages} стр.)")
        out.update(range(a - 1, b))
    return sorted(out)


def load_plan(plan: dict[str, Any] | None, n_pages: int, default_force: bool = False) -> list[dict[str, Any]]:
    """Нормализует план в список сегментов [{pages:[idx…], force_ocr, strip_existing_ocr, skip, reason}].

    Страницы вне сегментов попадают в сегмент по умолчанию. Один сегмент на каждую уникальную комбинацию
    параметров (страницы в нём могут быть не подряд).
    """
    if plan is not None and not isinstance(plan, dict):
        raise ValueError("plan: ожидался JSON-объект")
    default = {"force_ocr": default_force, "strip_existing_ocr": False, "skip": False}
    if plan and isinstance(plan.get("default"), dict):
        default.update({k: bool(v) for k, v in plan["default"].items() if k in ALLOWED})
    assigned: dict[int, dict[str, Any]] = {}
    for seg in (plan or {}).get("segments", []) or []:
        if not isinstance(seg, dict):
            raise ValueError("segments: элемент должен быть объектом")
        cfg = {**default, **{k: bool(v) for k, v in seg.items() if k in ALLOWED}}
        cfg["reason"] = str(seg.get("reason", ""))[:300]
        for i in parse_pages(seg.get("pages"), n_pages):
            assigned[i] = cfg
    groups: dict[tuple, dict[str, Any]] = {}
    for i in range(n_pages):
        cfg = assigned.get(i) or {**default, "reason": ""}
        key = (cfg["force_ocr"], cfg["strip_existing_ocr"], cfg["skip"])
        g = groups.setdefault(key, {"pages": [], "force_ocr": key[0], "strip_existing_ocr": key[1],
                                    "skip": key[2], "reason": cfg["reason"]})
        g["pages"].append(i)
    return list(groups.values())


def validate_plan(plan: Any) -> None:
    """Проверка плана без знания числа страниц (на загрузке)."""
    if not isinstance(plan, dict):
        raise ValueError("plan: ожидался JSON-объект")
    load_plan(plan, 0)


# --- повторы Marker --------------------------------------------------------


def _real(m: re.Match) -> bool:
    """Повтор считается зацикливанием, если в повторяемом куске есть буквы/цифры и он длинный.
    Ряды из тире, точек, подчёркиваний (линейки, выносные точки таблиц) — не повтор."""
    return len(m.group(0)) >= 120 and len(re.findall(r"\w", m.group(1))) >= 4


def find_loops(text: str) -> int:
    """Сколько зацикленных фрагментов в тексте страницы (строки таблиц не считаем)."""
    body = "\n".join(l for l in text.splitlines() if not l.lstrip().startswith("|"))
    n = sum(1 for m in _LOOP.finditer(body) if _real(m))
    if n == 0 and len(body) > 1500:
        # запасной признак: текст почти целиком сжимается
        raw = body.encode("utf-8", "ignore")
        if raw and len(zlib.compress(raw)) / len(raw) < 0.08:
            n = 1
    return n


def collapse_loops(text: str) -> tuple[str, int]:
    out, n = [], 0
    for line in text.splitlines():
        if line.lstrip().startswith("|"):
            out.append(line); continue
        k = 0

        def sub(m: re.Match) -> str:
            nonlocal k
            if _real(m):
                k += 1
                return m.group(1)
            return m.group(0)

        out.append(_LOOP.sub(sub, line))
        n += k
    return "\n".join(out), n


# --- анализ ----------------------------------------------------------------


def layer_quality(text: str) -> float | None:
    """Доля «похожих на слова» токенов в текстовом слое (0…1); None, если слоя почти нет."""
    words = [w for w in _WORD.findall(text) if len(w) >= 3]
    if len(words) < 15:
        return None
    ok = 0
    for w in words:
        if not _VOWELS.search(w):
            continue
        if re.search(r"[bcdfghjklmnpqrstvwxzбвгджзйклмнпрстфхцчшщ]{5,}", w, re.I):
            continue
        if re.search(r"[a-zа-я][A-ZА-Я]", w):  # заглавная в середине слова
            continue
        ok += 1
    return round(ok / len(words), 3)


def analyze(pdf: Path, default_force: bool = False) -> dict[str, Any]:
    import pymupdf

    pages: list[dict[str, Any]] = []
    with pymupdf.open(pdf) as doc:
        for idx, p in enumerate(doc):
            area = max(p.rect.width * p.rect.height, 1.0)
            text = p.get_text()
            chars = len(text.strip())
            try:
                infos = p.get_image_info()
            except Exception:  # noqa: BLE001
                infos = []
            img_frac, dpi = 0.0, None
            for im in infos:
                x0, y0, x1, y1 = im["bbox"]
                frac = max(0.0, (x1 - x0) * (y1 - y0)) / area
                if frac > img_frac:
                    img_frac = frac
                    w_in = (x1 - x0) / 72.0
                    dpi = round(im.get("width", 0) / w_in) if w_in > 0 and im.get("width") else None
            try:
                draws = p.get_drawings()
            except Exception:  # noqa: BLE001
                draws = []
            hv = 0
            for dr in draws[:3000]:
                for it in dr.get("items", []):
                    if it[0] == "l":
                        a, b = it[1], it[2]
                        if abs(a.x - b.x) < 0.5 or abs(a.y - b.y) < 0.5:
                            hv += 1
                    elif it[0] == "re":
                        hv += 2
            q = layer_quality(text)
            if chars < 5 and img_frac < 0.05 and len(draws) < 5:
                cls = "blank"
            elif img_frac >= 0.6:
                cls = "scan"
            elif chars < 100 and (img_frac >= 0.2 or len(draws) >= 30):
                cls = "figure"
            else:
                cls = "digital"
            pages.append({"page": idx + 1, "class": cls, "chars": chars, "layer_quality": q,
                          "image_fraction": round(img_frac, 2), "dpi": dpi, "drawings": len(draws),
                          "ruling_lines": hv, "table_like": hv >= 12})
    return {"pages": pages, "plan": build_plan(pages, default_force)}


def _route(pg: dict[str, Any], default_force: bool) -> dict[str, Any]:
    cls, q = pg["class"], pg["layer_quality"]
    if cls == "blank":
        return {"skip": True, "reason": "пустая страница"}
    if default_force:
        return {"force_ocr": True, "reason": "force OCR включён пользователем"}
    if cls == "digital":
        if q is not None and q < 0.7:
            return {"force_ocr": True, "strip_existing_ocr": True,
                    "reason": "цифровой текст, но слой испорчен"}
        return {"force_ocr": False, "reason": "цифровой текст: берём текстовый слой"}
    if cls == "scan":
        if q is not None and q >= 0.85 and pg["chars"] >= 200:
            return {"force_ocr": False, "reason": "скан с хорошим слоем распознавания"}
        return {"force_ocr": True, "strip_existing_ocr": True,
                "reason": "скан: слоя нет или он плохой — распознаю заново"}
    return {"force_ocr": False, "reason": "рисунок/график: распознавание текста почти не нужно"}


def build_plan(pages: list[dict[str, Any]], default_force: bool = False) -> dict[str, Any]:
    groups: dict[tuple, dict[str, Any]] = {}
    for pg in pages:
        r = _route(pg, default_force)
        key = (bool(r.get("force_ocr")), bool(r.get("strip_existing_ocr")), bool(r.get("skip")))
        g = groups.setdefault(key, {"pages": [], "force_ocr": key[0], "strip_existing_ocr": key[1],
                                    "skip": key[2], "reason": r["reason"]})
        g["pages"].append(pg["page"])
        if r["reason"] != g["reason"] and "; " not in g["reason"]:
            g["reason"] += "; и др."
    segs = []
    for g in groups.values():
        g["pages"] = _compress(g["pages"])
        segs.append(g)
    return {"version": 1, "repeat_guard": True, "segments": segs}


def render(pdf: Path, out: Path, dpi: int = 200) -> int:
    """Страницы PDF → PNG (p001.png …) для проверки по картинке. Возвращает число страниц."""
    import pymupdf

    out.mkdir(parents=True, exist_ok=True)
    with pymupdf.open(pdf) as doc:
        for i, p in enumerate(doc):
            p.get_pixmap(dpi=dpi, alpha=False).save(out / f"p{i + 1:03d}.png")
        return len(doc)


def _compress(nums: list[int]) -> str:
    out, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        out.append(str(nums[i]) if i == j else f"{nums[i]}-{nums[j]}")
        i = j + 1
    return ",".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyze")
    a.add_argument("--pdf", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--plan", required=True)
    a.add_argument("--force-ocr", action="store_true")
    r = sub.add_parser("render")
    r.add_argument("--pdf", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--dpi", type=int, default=200)
    args = ap.parse_args()
    if args.cmd == "render":
        print(render(Path(args.pdf), Path(args.out), args.dpi))
        return 0
    res = analyze(Path(args.pdf), args.force_ocr)
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    Path(args.plan).write_text(json.dumps(res["plan"], ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
