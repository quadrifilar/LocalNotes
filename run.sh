#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

VENV=".venv"
PYEXE="$VENV/bin/python"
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

find_sys_python() {
    local cand
    for cand in python3.12 python3.11 python3; do
        if command -v "$cand" >/dev/null 2>&1 && \
           "$cand" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)" >/dev/null 2>&1; then
            echo "$cand"
            return 0
        fi
    done
    return 1
}

if [ ! -x "$PYEXE" ]; then
    echo "=== Первый запуск: готовлю окружение Python ==="
    if SYS_PY="$(find_sys_python)"; then
        "$SYS_PY" -m venv "$VENV" 2>/dev/null || rm -rf "$VENV"
    fi
    if [ ! -x "$PYEXE" ]; then
        echo "=== Подходящий Python 3.11+ (с venv) не найден — скачиваю портативный Python через uv ==="
        ensure_uv
        "$UVEXE" venv --python 3.11 --seed "$VENV"
    fi
    "$PYEXE" -m pip install --upgrade pip
    echo
    echo "=== Ставлю зависимости (~1 ГБ с CUDA-рантаймом на Linux x86_64) ==="
    "$PYEXE" -m pip install -r requirements.txt
fi

if [ "${1:-}" = "--update" ]; then
    echo "=== Обновляю зависимости ==="
    "$PYEXE" -m pip install --upgrade -r requirements.txt
fi

"$PYEXE" -m app.bootstrap || echo "Предупреждение: не удалось автоматически подготовить ffmpeg."

PORT="${LOCALNOTES_PORT:-8420}"
HOST="${LOCALNOTES_HOST:-127.0.0.1}"

echo
echo "=== Запускаю LocalNotes на http://${HOST}:${PORT} ==="
echo

exec "$PYEXE" -m app.main
