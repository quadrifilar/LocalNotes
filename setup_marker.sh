#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

mkdir -p envs
PYEXE="envs/marker/bin/python"
UVEXE="bin/uv"
export UV_PYTHON_INSTALL_DIR="$(pwd)/envs/python"

ensure_uv() {
    if [ -x "$UVEXE" ]; then
        return 0
    fi
    local os arch target url tmp
    os="$(uname -s)"
    arch="$(uname -m)"
    case "${os}:${arch}" in
        Linux:x86_64|Linux:amd64)   target="x86_64-unknown-linux-musl" ;;
        Linux:aarch64|Linux:arm64)  target="aarch64-unknown-linux-musl" ;;
        Darwin:arm64|Darwin:aarch64) target="aarch64-apple-darwin" ;;
        Darwin:x86_64)              target="x86_64-apple-darwin" ;;
        *) echo "Автоустановка Python не поддерживается для ${os}/${arch}." >&2; return 1 ;;
    esac
    url="https://github.com/astral-sh/uv/releases/latest/download/uv-${target}.tar.gz"
    echo "Скачиваю uv (${target})..."
    tmp="$(mktemp -d)"
    trap 'rm -rf "$tmp"' RETURN
    if command -v curl >/dev/null 2>&1; then
        curl -fsSL "$url" -o "$tmp/uv.tar.gz"
    elif command -v wget >/dev/null 2>&1; then
        wget -qO "$tmp/uv.tar.gz" "$url"
    else
        echo "Нужен curl или wget для скачивания uv." >&2
        return 1
    fi
    tar -xzf "$tmp/uv.tar.gz" -C "$tmp"
    local found
    found="$(find "$tmp" -type f -name uv | head -n 1)"
    if [ -z "$found" ]; then
        echo "Не найден бинарник uv в архиве." >&2
        return 1
    fi
    mkdir -p bin
    cp "$found" "$UVEXE"
    chmod +x "$UVEXE"
}

find_marker_python() {
    local cand
    for cand in python3.11 python3.12 python3.10 python3; do
        if command -v "$cand" >/dev/null 2>&1 && \
           "$cand" -c "import sys; raise SystemExit(0 if (3, 10) <= sys.version_info < (3, 13) else 1)" >/dev/null 2>&1; then
            echo "$cand"
            return 0
        fi
    done
    return 1
}

if [ ! -x "$PYEXE" ]; then
    if SYS_PY="$(find_marker_python)"; then
        "$SYS_PY" -m venv envs/marker 2>/dev/null || rm -rf envs/marker
    fi
    if [ ! -x "$PYEXE" ]; then
        echo "=== Python 3.10–3.12 (с venv) не найден — скачиваю портативный Python 3.11 через uv ==="
        ensure_uv
        "$UVEXE" venv --python 3.11 --seed envs/marker
    fi
fi

"$PYEXE" -m pip install --upgrade pip setuptools wheel

if command -v nvidia-smi >/dev/null 2>&1; then
    "$PYEXE" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
else
    "$PYEXE" -m pip install torch torchvision
fi

"$PYEXE" -m pip install "marker-pdf>=1.8,<2" pymupdf

echo
echo "Готово. Перезапусти ./run.sh. Модели Marker (~3 ГБ) скачаются при первом документе."
