#!/usr/bin/env bash
# InStock · A股智能分析系统 — 启动脚本
# R5-P1-01：统一受控启动入口 app/server.py；默认监听 127.0.0.1（不暴露外网）。
#            非 loopback 监听必须启用 API_AUTH_ENABLED=1 且 API_AUTH_TOKEN 非空（由 server.py 强制校验）。
set -e
cd "$(dirname "$0")"

PORT="${1:-${PORT:-8080}}"
HOST="${HOST:-127.0.0.1}"

# 端口占用检查（占用则自动换端口）
if command -v ss >/dev/null 2>&1; then
  if ss -tlnp 2>/dev/null | grep -q ":${PORT} "; then
    echo "端口 ${PORT} 已被占用，尝试 8081/8082…"
    for p in 8081 8082 8083 8090; do
      if ! ss -tlnp 2>/dev/null | grep -q ":${p} "; then PORT=$p; break; fi
    done
  fi
fi

echo "启动 InStock 于 http://${HOST}:${PORT}"
exec python3 -m app.server --host "${HOST}" --port "${PORT}"
