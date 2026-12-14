#!/usr/bin/env bash
# InStock · A股智能分析系统 — 启动脚本
# P1-04：默认监听 127.0.0.1（不暴露到外网）；HOST 环境变量可覆盖（如 HOST=0.0.0.0）
set -e
cd "$(dirname "$0")"

PORT="${1:-8080}"
HOST="${HOST:-127.0.0.1}"
API_AUTH_ENABLED="${API_AUTH_ENABLED:-0}"
API_AUTH_TOKEN="${API_AUTH_TOKEN:-}"
case "$HOST" in
  127.0.0.1|localhost|::1) ;;
  *)
    if [ "$API_AUTH_ENABLED" != "1" ] && [ "$API_AUTH_ENABLED" != "true" ] && [ "$API_AUTH_ENABLED" != "on" ] && [ "$API_AUTH_ENABLED" != "yes" ]; then
      echo "拒绝启动：非本机 HOST=$HOST 且未启用 API_AUTH_ENABLED=1" >&2
      exit 1
    fi
    if [ -z "$API_AUTH_TOKEN" ]; then
      echo "拒绝启动：API_AUTH_ENABLED=1 时必须设置高熵 API_AUTH_TOKEN" >&2
      exit 1
    fi
    ;;
esac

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
exec python3 -m uvicorn app.main:app --host "${HOST}" --port "${PORT}" --workers 1
