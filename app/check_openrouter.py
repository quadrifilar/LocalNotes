"""Диагностика связи с OpenRouter: python -m app.check_openrouter
Показывает, через что пойдёт запрос (прокси или напрямую), и делает два запроса: список моделей (ключ не нужен)
и проверку ключа. Ключ и логин/пароль прокси не печатаются."""
from __future__ import annotations

import json
import socket
import ssl
import urllib.error
import urllib.request

from app import docs
from app.config import KEYS_FILE, PROXY_FILE


def _get(url: str, headers: dict[str, str]) -> str:
    opener = docs._opener(url)
    req = urllib.request.Request(url, headers=headers)
    try:
        with (opener.open(req, timeout=30) if opener else urllib.request.urlopen(req, timeout=30)) as r:
            return f"HTTP {r.status}, {len(r.read())} байт"
    except urllib.error.HTTPError as e:
        return f"HTTP {e.code}: {e.read()[:200].decode('utf-8', 'replace')}"
    except Exception as e:  # noqa: BLE001 — диагностика
        return f"ОШИБКА: {type(e).__name__}: {e}"


def _probe_proxy() -> None:
    """Определяет тип прокси по первым байтам ответа: HTTP CONNECT, SOCKS5 или HTTPS-прокси (логин и пароль не используются и не печатаются)."""
    from urllib.parse import urlparse

    from app.config import load_proxy

    try:
        url = load_proxy()
    except RuntimeError as e:
        print("   прокси:", e)
        return
    if not url:
        return
    u = urlparse(url)
    host, port = u.hostname, u.port
    print(f"4) тип прокси {host}:{port}:")

    def talk(label: str, payload: bytes, tls: bool = False) -> None:
        try:
            raw = socket.create_connection((host, port), timeout=15)
            sock = ssl.create_default_context().wrap_socket(raw, server_hostname=host) if tls else raw
            sock.settimeout(15)
            sock.sendall(payload)
            data = sock.recv(200)
            sock.close()
            print(f"   {label}: ответ {data[:80]!r}" if data else f"   {label}: соединение закрыто без ответа")
        except Exception as e:  # noqa: BLE001
            print(f"   {label}: {type(e).__name__}: {str(e)[:100]}")

    talk("HTTP CONNECT", b"CONNECT openrouter.ai:443 HTTP/1.1\r\nHost: openrouter.ai:443\r\n\r\n")
    talk("SOCKS5", b"\x05\x02\x00\x02")
    talk("HTTPS-прокси (TLS до прокси)", b"CONNECT openrouter.ai:443 HTTP/1.1\r\nHost: openrouter.ai:443\r\n\r\n", tls=True)
    print("   Ответ вида HTTP/1.1 200 или 407 — обычный HTTP-прокси; b'\\x05\\x00' или b'\\x05\\x02' — это SOCKS5 (сервис пока его не поддерживает).")


def _probe_auth() -> None:
    """CONNECT с логином и паролем из proxy.env: печатает только строку статуса прокси (логин и пароль не показываются)."""
    import base64
    from urllib.parse import unquote, urlparse

    from app.config import load_proxy

    try:
        url = load_proxy()
    except RuntimeError:
        return
    if not url:
        return
    u = urlparse(url)
    user, pw = unquote(u.username or ""), unquote(u.password or "")
    print(f"5) CONNECT с логином из файла: логин {'задан, длина ' + str(len(user)) if user else 'НЕ ЗАДАН'}, пароль {'задан, длина ' + str(len(pw)) if pw else 'НЕ ЗАДАН'}")
    if not user:
        print("   в proxy.env нет PROXY_USER — прокси требует авторизацию (407)")
        return
    auth = base64.b64encode(f"{user}:{pw}".encode()).decode()
    req = f"CONNECT openrouter.ai:443 HTTP/1.1\r\nHost: openrouter.ai:443\r\nProxy-Authorization: Basic {auth}\r\n\r\n".encode()
    try:
        sock = socket.create_connection((u.hostname, u.port), timeout=20)
        sock.settimeout(20)
        sock.sendall(req)
        data = sock.recv(300)
        first = data.split(b"\r\n", 1)[0].decode("latin-1") if data else "(пустой ответ, соединение закрыто)"
        print("   ответ прокси:", first)
        if first.split(" ")[1:2] == ["200"]:
            tls = ssl.create_default_context().wrap_socket(sock, server_hostname="openrouter.ai")
            tls.sendall(b"GET /api/v1/models HTTP/1.1\r\nHost: openrouter.ai\r\nConnection: close\r\n\r\n")
            print("   через туннель до OpenRouter:", tls.recv(100).split(b"\r\n", 1)[0].decode("latin-1"))
        sock.close()
    except Exception as e:  # noqa: BLE001
        print("   ошибка:", type(e).__name__, str(e)[:120])


def _probe_hosts() -> None:
    """Через тот же прокси (с логином) пробует TLS-соединение с несколькими сайтами: работает ли туннель вообще и блокируется ли именно OpenRouter."""
    import base64
    from urllib.parse import unquote, urlparse

    from app.config import load_proxy

    try:
        url = load_proxy()
    except RuntimeError:
        return
    if not url:
        return
    u = urlparse(url)
    auth = base64.b64encode(f"{unquote(u.username or '')}:{unquote(u.password or '')}".encode()).decode()
    print("6) туннель через прокси к разным сайтам (TLS-рукопожатие):")
    for host in ("openrouter.ai", "api.deepseek.com", "dashscope.aliyuncs.com", "api.anthropic.com", "example.com"):
        try:
            sock = socket.create_connection((u.hostname, u.port), timeout=20)
            sock.settimeout(25)
            sock.sendall(f"CONNECT {host}:443 HTTP/1.1\r\nHost: {host}:443\r\nProxy-Authorization: Basic {auth}\r\n\r\n".encode())
            first = sock.recv(300).split(b"\r\n", 1)[0].decode("latin-1")
            if " 200" not in first:
                print(f"   {host}: прокси ответил «{first}»")
                continue
            tls = ssl.create_default_context().wrap_socket(sock, server_hostname=host)
            print(f"   {host}: OK, {tls.version()}")
            tls.close()
        except Exception as e:  # noqa: BLE001
            print(f"   {host}: {type(e).__name__}: {str(e)[:90]}")


def main() -> None:
    base = docs.VLM_URL
    print(f"Файл прокси: {PROXY_FILE} ({'есть' if PROXY_FILE.is_file() else 'НЕТ'})")
    print(f"Файл ключей: {KEYS_FILE} ({'есть' if KEYS_FILE.is_file() else 'НЕТ'})")
    print(f"Маршрут: {docs._route(base)}")
    print(f"Модель: {docs.VLM_MODEL}")
    print("1) список моделей (без ключа):", _get(f"{base}/models", {}))
    key = docs.get_or_key()
    if key:
        print(f"2) проверка ключа (длина {len(key)}):", _get(f"{base}/key", {"Authorization": f"Bearer {key}"}))
    else:
        print("2) ключ OpenRouter не найден (OPENROUTER_API_KEY в keys.env)")
    _probe_proxy()
    _probe_auth()
    _probe_hosts()


if __name__ == "__main__":
    main()
