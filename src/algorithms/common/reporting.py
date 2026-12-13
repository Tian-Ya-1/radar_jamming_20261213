"""实验报告、文件哈希、CSV/JSON 读写与博弈交叉对战表导出工具。"""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Mapping, Sequence


def file_sha256(path: str | Path) -> str:
    """以 1 MiB 分块流式计算文件的 SHA-256 十六进制摘要（用于审计与防篡改校验）。"""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_sha(revision: str = "HEAD") -> str:
    """获取当前仓库指定 revision 的 Git Commit SHA；不可用时返回 ``'unknown'``。"""

    try:
        return subprocess.check_output(
            ["git", "rev-parse", revision],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def canonical_digest(payload: object) -> str:
    """对任意可 JSON 序列化的结构按规范排序后计算 SHA-256 摘要（用于比较矩阵/策略一致性）。"""

    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def read_csv_rows(path: str | Path, *, encoding: str = "utf-8") -> list[dict[str, str]]:
    """读取 CSV 文件为字典列表；文件不存在时直接抛出 ``FileNotFoundError``。"""

    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)
    with source.open("r", encoding=encoding, newline="") as stream:
        return [dict(row) for row in csv.DictReader(stream)]


def write_csv(path: str | Path, rows: Sequence[Mapping[str, object]]) -> None:
    """将字典序列写出为 UTF-8 CSV 文件，按字段首次出现顺序保留列序；拒绝写出空表。"""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    records = list(rows)
    if not records:
        raise ValueError(f"refusing to write empty CSV: {destination}")

    # 按所有行中字段首次出现的顺序汇总表头，避免不同记录缺列报错
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in records:
        for key in row:
            name = str(key)
            if name not in seen:
                seen.add(name)
                fieldnames.append(name)

    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def write_crossplay_csv(
    path: str | Path,
    rows: Sequence[Mapping[str, object]],
    *,
    left_key: str = "jammer",
) -> None:
    """写出第7章博弈交叉对战表 CSV，自动将动作频率字典序列化为规范 JSON 字符串。"""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        left_key,
        "radar",
        "jammer_mean_return",
        "radar_mean_return",
        "success_rate",
        "mean_episode_length",
        "mean_resource_used",
        "jammer_action_frequencies",
        "radar_action_frequencies",
    ]
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            encoded = dict(row)
            encoded["jammer_action_frequencies"] = json.dumps(
                encoded["jammer_action_frequencies"], sort_keys=True
            )
            encoded["radar_action_frequencies"] = json.dumps(
                encoded["radar_action_frequencies"], sort_keys=True
            )
            writer.writerow(encoded)


def _json_safe(value: object) -> object:
    """将实验元数据清洗为轻量、可 JSON 序列化的结构（自动剥离模型权重与大张量）。

    说明：训练函数返回的 checkpoint 元信息有时会嵌套模型/优化器 state_dict。
    manifest.json 仅应保留标量指标与溯源哈希，避免把庞大的权重矩阵写进 JSON。
    """

    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        cleaned: dict[str, object] = {}
        for key, nested in value.items():
            name = str(key)
            if name.endswith("_state_dict"):
                continue
            cleaned[name] = _json_safe(nested)
        return cleaned
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]

    # 处理 PyTorch 张量（通过鸭子类型识别，避免底层工具强依赖 torch 导入）
    detach = getattr(value, "detach", None)
    cpu = getattr(value, "cpu", None)
    if callable(detach) and callable(cpu):
        tensor = detach().cpu()
        numel = getattr(tensor, "numel", None)
        if callable(numel) and int(numel()) == 1:
            return tensor.item()
        shape = getattr(tensor, "shape", ())
        return {"tensor_shape": [int(dim) for dim in shape]}

    # 处理 NumPy 标量/数组及类似对象
    item = getattr(value, "item", None)
    shape = getattr(value, "shape", None)
    if callable(item) and (shape is None or tuple(shape) == ()):
        try:
            return item()
        except (TypeError, ValueError):
            pass
    if shape is not None:
        return {"array_shape": [int(dim) for dim in shape]}

    return str(value)


def read_json(path: str | Path) -> dict[str, object]:
    """读取 UTF-8 JSON 文件并解析为字典；文件不存在时抛出 ``FileNotFoundError``。"""

    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)
    return json.loads(source.read_text(encoding="utf-8"))


def write_json(
    path: str | Path,
    payload: object,
    *,
    sort_keys: bool = False,
) -> None:
    """将对象清洗后写出为格式化的 UTF-8 JSON 文件。"""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(
            _json_safe(payload),
            ensure_ascii=False,
            indent=2,
            sort_keys=sort_keys,
        )
        + "\n",
        encoding="utf-8",
    )
