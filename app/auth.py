"""API 认证与会话（R5-P1-01 / R5-P1-02）。

两种身份模式：
  1) 外部 API 客户端：``Authorization: Bearer <API_AUTH_TOKEN>``；
  2) 浏览器网页：``POST /api/auth/login`` 用同一 token 换取服务端会话
     （HttpOnly + SameSite=Strict Cookie），之后 ``/api/*`` 请求凭 Cookie 通过；
     服务端长期 token 绝不写入前端源码。

安全约束（与 ``app/server.py`` 启动校验配合）：
  - 非 loopback 监听必须启用 ``API_AUTH_ENABLED`` 且 ``API_AUTH_TOKEN`` 非空，否则拒绝启动；
  - 会话为随机不可猜 token，存内存 + TTL；Cookie ``HttpOnly + SameSite=Strict``（HTTPS 可选 Secure）；
  - 写操作(POST/PUT/DELETE/PATCH)额外校验同源 Origin/Referer（CSRF 辅助，配合 SameSite）。
"""
from __future__ import annotations

import os
import secrets
import threading
import time
from urllib.parse import urlparse

SESSION_COOKIE = "qsession"
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1", "::"}
API_EXEMPT_PREFIX = "/api/auth/"


def _truthy(v) -> bool:
    return str(v).strip().lower() in ("1", "true", "on", "yes")


def auth_enabled() -> bool:
    return _truthy(os.getenv("API_AUTH_ENABLED", "0"))


def auth_token() -> str:
    return (os.getenv("API_AUTH_TOKEN", "") or "").strip()


def session_ttl() -> int:
    try:
        return int(os.getenv("API_SESSION_TTL", "86400"))
    except (TypeError, ValueError):
        return 86400


def cookie_secure() -> bool:
    return _truthy(os.getenv("API_AUTH_COOKIE_SECURE", "0"))


def validate_startup_config(host, enabled=None, token=None):
    """R5-P1-01：启动安全校验。返回 (ok: bool, reason: str)。

    - 非 loopback 监听：必须启用认证且 token 非空；
    - 启用认证：token 必须非空。
    """
    enabled = auth_enabled() if enabled is None else bool(enabled)
    token = auth_token() if token is None else str(token or "").strip()
    h = (host or "").strip()
    is_loopback = h in LOOPBACK_HOSTS
    if not is_loopback:
        if not enabled:
            return False, "非本机监听(HOST=%s)必须启用 API_AUTH_ENABLED=1" % h
        if not token:
            return False, "非本机监听启用认证时必须设置非空 API_AUTH_TOKEN"
    if enabled and not token:
        return False, "API_AUTH_ENABLED=1 时必须设置非空 API_AUTH_TOKEN"
    return True, "ok"


class SessionStore:
    """内存会话存储（随机 sid -> 过期时间戳）。"""

    def __init__(self, ttl=None):
        self._d = {}
        self._lock = threading.Lock()
        self._ttl = int(ttl if ttl is not None else session_ttl())

    def create(self) -> str:
        sid = secrets.token_urlsafe(32)
        with self._lock:
            self._d[sid] = time.time() + self._ttl
        return sid

    def valid(self, sid) -> bool:
        if not sid:
            return False
        now = time.time()
        with self._lock:
            exp = self._d.get(sid)
            if exp is None:
                return False
            if exp < now:
                self._d.pop(sid, None)
                return False
            return True

    def revoke(self, sid) -> None:
        with self._lock:
            self._d.pop(sid, None)

    def clear(self) -> None:
        with self._lock:
            self._d.clear()


SESSIONS = SessionStore()


def check_token(supplied) -> bool:
    tok = auth_token()
    if not tok or not supplied:
        return False
    return secrets.compare_digest(str(supplied), tok)


def _bearer_ok(request) -> bool:
    authz = request.headers.get("Authorization", "")
    scheme, _, supplied = authz.partition(" ")
    if scheme.lower() != "bearer" or not supplied:
        return False
    return check_token(supplied)


def request_authenticated(request) -> bool:
    """认证是否通过（Bearer 或 有效会话 Cookie）。"""
    if _bearer_ok(request):
        return True
    return SESSIONS.valid(request.cookies.get(SESSION_COOKIE))


def is_exempt_path(path: str) -> bool:
    """认证端点与健康检查不被 Bearer 中间件拦截（登录本身必须可达）。"""
    return path.startswith(API_EXEMPT_PREFIX) or path == "/api/health"


def same_origin(request) -> bool:
    """写操作同源校验（CSRF 辅助）。未带 Origin/Referer 时放行（curl/测试），
    带了但与 Host 不符则拒绝。"""
    origin = request.headers.get("origin") or request.headers.get("referer")
    if not origin:
        return True
    try:
        o = urlparse(origin)
        host = request.headers.get("host", "")
        return o.netloc == host or (o.hostname in LOOPBACK_HOSTS)
    except Exception:
        return False
