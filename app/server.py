"""统一受控启动入口（R5-P1-01）。

唯一官方启动方式::

    python -m app.server [--host H] [--port P] [--check-only]

把「实际监听 Host 的安全校验」与「uvicorn 启动」整合在一起，避免此前 README 中
``uvicorn app.main:app --host 0.0.0.0`` 直接绕过认证安全边界（该校验此前只查 HOST 环境变量）。

规则：非 loopback 监听必须启用 ``API_AUTH_ENABLED=1`` 且 ``API_AUTH_TOKEN`` 非空，否则拒绝启动。
"""
from __future__ import annotations

import argparse
import os
import sys

# 保证 `python -m app.server` 在任意 cwd 下都能 import 到 app 包
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import auth  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="InStock 受控启动入口（内置监听地址安全校验）")
    p.add_argument("--host", default=os.getenv("HOST", "127.0.0.1"),
                   help="监听地址，默认 127.0.0.1（仅本机）")
    p.add_argument("--port", type=int, default=int(os.getenv("PORT", "8080")),
                   help="监听端口，默认 8080")
    p.add_argument("--check-only", action="store_true",
                   help="只执行启动安全校验后退出（供集成测试/自检使用）")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    ok, reason = auth.validate_startup_config(args.host)
    if not ok:
        sys.stderr.write("拒绝启动：%s\n" % reason)
        return 2
    if args.check_only:
        sys.stdout.write("启动校验通过：host=%s port=%s auth_enabled=%s\n"
                         % (args.host, args.port, auth.auth_enabled()))
        return 0
    import uvicorn
    uvicorn.run("app.main:app", host=args.host, port=args.port, workers=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
