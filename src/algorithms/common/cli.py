"""支持 VS Code 直接点击运行（零命令行参数）的 CLI 参数解析与模式校验模块。

设计目标：
- 每个可独立运行的 `.py` 文件顶部都有一个直观的中文运行配置区（如 `RUN_MODE`、`DEVICE`、`SCENARIO`）；
- 在 VS Code 中直接点击 ▶️（不传命令行参数）时，自动按顶部配置区构造参数并打印生效配置；
- 若用户在终端显式传入命令行参数（如 `python xxx.py --device cuda`），则命令行参数优先生效。
"""

from __future__ import annotations

import sys
from typing import Sequence

VALID_RUN_MODES = ("smoke", "formal")


def validate_run_mode(mode: str, *, script_name: str) -> str:
    """校验脚本顶部 ``RUN_MODE`` 配置是否合法（仅允许 ``'smoke'`` 或 ``'formal'``）。"""

    normalized = str(mode).strip().lower()
    if normalized not in VALID_RUN_MODES:
        raise ValueError(
            f"{script_name} 顶部的 RUN_MODE={mode!r} 无效，"
            f"仅支持 'smoke'（快速调试）或 'formal'（正式全量实验）。"
        )
    return normalized


def resolve_cli_argv(
    argv: list[str] | None,
    *,
    default_args: Sequence[str] | None = None,
    default_debug_args: Sequence[str] | None = None,
    script_name: str,
    mode: str | None = None,
) -> list[str]:
    """返回最终传递给 ``argparse`` 的命令行参数列表。

    规则：
    1. 若调用方显式传入 ``argv``（例如单元测试直接调用 ``main([...])``），原样返回；
    2. 若终端命令行传入了参数（``len(sys.argv) > 1``），原样返回 ``sys.argv[1:]``；
    3. 若在 VS Code 中无参直接点击 ▶️ 运行，则使用脚本顶部配置区生成的 ``default_args``，
       并在控制台明确打印当前直跑模式与生效参数，避免误跑或路径混淆。
    """

    if argv is not None:
        return list(argv)
    if len(sys.argv) > 1:
        return sys.argv[1:]

    chosen = default_args if default_args is not None else default_debug_args
    if chosen is None:
        chosen = ()
    joined = " ".join(chosen) if chosen else "(默认内置路径)"
    mode_tag = f"[{mode}]" if mode else ""
    print(
        f"[直跑模式]{mode_tag} {script_name} 未传入命令行参数，按文件顶部配置启动: {joined}",
        flush=True,
    )
    return list(chosen)
