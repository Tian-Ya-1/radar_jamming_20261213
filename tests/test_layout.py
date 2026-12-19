"""仓库目录结构、模块导入规范、VS Code 单文件直跑配置与纯 Python 公共工具单元测试。

本测试文件不依赖 PyTorch / NumPy / Gymnasium 等重型科学计算库，
可在任何标准 Python 3.12 环境中直接运行 ``pytest tests/test_layout.py``。
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
EXPECTED_PROTOCOLS = {
    "formal_mdp.yaml",
    "formal_pomdp.yaml",
    "ppo.yaml",
    "lstm_ppo.yaml",
    "hybrid_ppo.yaml",
    "hierarchical_ppo.yaml",
    "time_q.yaml",
    "qmix.yaml",
    "mappo.yaml",
}
EXPECTED_ALGORITHM_SUBPACKAGES = {
    "common",
    "agents",
    "trainers",
    "game",
    "pipelines",
    "plotting",
}
RUNNABLE_SCRIPTS = (
    "src/algorithms/trainers/tabular_q_trainer.py",
    "src/algorithms/trainers/dqn_trainer.py",
    "src/algorithms/trainers/ppo_trainer.py",
    "src/algorithms/trainers/lstm_ppo_trainer.py",
    "src/algorithms/trainers/hybrid_ppo_trainer.py",
    "src/algorithms/trainers/hierarchical_ppo_trainer.py",
    "src/algorithms/trainers/time_q_trainer.py",
    "src/algorithms/trainers/qmix_trainer.py",
    "src/algorithms/trainers/mappo_trainer.py",
    "src/algorithms/pipelines/formal_suite.py",
    "src/algorithms/game/selfplay.py",
    "src/algorithms/game/psro.py",
    "src/algorithms/game/psro_continuation.py",
    "src/algorithms/game/final_a.py",
    "src/algorithms/game/psro_final_audit.py",
    "src/algorithms/game/dual_selfplay.py",
    "src/algorithms/game/dual_psro.py",
    "src/algorithms/game/dual_psro_continuation.py",
    "src/algorithms/game/dual_psro_final_audit.py",
    "src/algorithms/game/team_selfplay.py",
    "src/algorithms/game/team_psro.py",
    "src/algorithms/game/team_psro_final_audit.py",
    "src/algorithms/game/general_sum_psro.py",
    "src/algorithms/plotting/result_plots.py",
    "src/algorithms/plotting/dual_game_plots.py",
    "src/algorithms/plotting/team_game_plots.py",
    "src/algorithms/plotting/general_sum_plots.py",
    "src/algorithms/plotting/training_plots.py",
    "src/algorithms/plotting/loss_plots.py",
)


def test_repository_layout_is_simple() -> None:
    """校验顶层目录整洁，已移除 run.py 及历史冗余目录，仅保留单文件直跑结构。"""

    assert not (ROOT / "run.py").exists()
    assert (ROOT / "protocols").is_dir()
    assert (ROOT / "src" / "radar_jamming_env").is_dir()
    assert (ROOT / "src" / "algorithms").is_dir()
    for obsolete in (
        "analysis",
        "experiments",
        "configs",
        "reports",
        "artifacts",
        "archives",
        "docs",
        ".github",
    ):
        assert not (ROOT / obsolete).exists(), obsolete


def test_protocol_set_is_exact() -> None:
    """校验冻结协议文件集合与论文实验完全一致。"""

    actual = {path.name for path in (ROOT / "protocols").glob("*.yaml")}
    assert actual == EXPECTED_PROTOCOLS


def test_algorithm_subpackage_layout_is_clean() -> None:
    """校验 ``src/algorithms`` 下仅包含 6 个清晰子包，且无动态模块别名或旧命名。"""

    alg_root = ROOT / "src" / "algorithms"
    top_py = {path.name for path in alg_root.glob("*.py")}
    assert top_py == {"__init__.py"}

    subdirs = {
        path.name
        for path in alg_root.iterdir()
        if path.is_dir() and not path.name.startswith("__")
    }
    assert subdirs == EXPECTED_ALGORITHM_SUBPACKAGES

    # 禁止 sys.modules 动态映射与历史 run_*.py 命名
    init_text = (alg_root / "__init__.py").read_text(encoding="utf-8")
    assert "sys.modules" not in init_text
    assert "_alias" not in init_text
    for py_file in alg_root.rglob("*.py"):
        assert not py_file.name.startswith("run_"), py_file


def test_algorithms_have_zero_relative_imports() -> None:
    """校验 ``src/algorithms`` 内所有模块均采用绝对导入，杜绝相对导入导致的直跑报错。"""

    alg_root = ROOT / "src" / "algorithms"
    relative_imports: list[str] = []
    for py_file in sorted(alg_root.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level > 0:
                relative_imports.append(
                    f"{py_file.relative_to(ROOT)}:{node.lineno} (level={node.level})"
                )
    assert not relative_imports, f"发现相对导入: {relative_imports}"


def test_runnable_scripts_have_direct_run_bootstrap_and_top_config() -> None:
    """校验全部 18 个可独立运行脚本均具备直跑路径引导、顶部中文配置区与 ``__main__`` 入口。"""

    for rel_path in RUNNABLE_SCRIPTS:
        text = (ROOT / rel_path).read_text(encoding="utf-8")
        assert 'if __package__ in (None, ""):' in text, rel_path
        assert 'if __name__ == "__main__":' in text, rel_path
        assert "直接运行配置（VS Code 点击" in text, rel_path


def test_common_pure_python_utilities(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """测试公共模块中不依赖 PyTorch/NumPy 的去重工具函数与直跑模式校验。"""

    from algorithms.common.cli import resolve_cli_argv, validate_run_mode
    from algorithms.common.config import exact_keys, linear_epsilon_decay
    from algorithms.common.constants import (
        FROZEN_ENVIRONMENT_COMMIT,
        SINGLE_RADAR_GAME_ENV_ID,
    )
    from algorithms.common.reporting import (
        canonical_digest,
        read_csv_rows,
        read_json,
        write_crossplay_csv,
        write_json,
    )

    # 1. 冻结常量校验
    assert len(FROZEN_ENVIRONMENT_COMMIT) == 40
    assert SINGLE_RADAR_GAME_ENV_ID == "SingleRadarGameEnv:thesis_mdp:phase1-ae71c611"

    # 2. 直跑模式校验与 CLI 参数解析（无参按顶部配置启动，显式传参原样保留）
    assert validate_run_mode("smoke", script_name="demo.py") == "smoke"
    assert validate_run_mode("FORMAL", script_name="demo.py") == "formal"
    with pytest.raises(ValueError):
        validate_run_mode("invalid", script_name="demo.py")

    monkeypatch.setattr(sys, "argv", ["demo.py"])
    assert resolve_cli_argv(
        None, default_args=("--smoke",), script_name="demo.py", mode="smoke"
    ) == ["--smoke"]
    assert resolve_cli_argv(
        [], default_args=("--smoke",), script_name="demo.py", mode="smoke"
    ) == []
    assert resolve_cli_argv(
        ["--canonical"], default_args=("--smoke",), script_name="demo.py", mode="smoke"
    ) == ["--canonical"]

    # 3. 配置键严格匹配校验
    exact_keys({"a": 1, "b": 2}, {"a", "b"}, "测试配置")
    with pytest.raises(ValueError):
        exact_keys({"a": 1}, {"a", "b"}, "缺失键测试")
    with pytest.raises(ValueError):
        exact_keys({"a": 1, "b": 2, "c": 3}, {"a", "b"}, "多余键测试")

    # 4. 线性 epsilon 退火公式边界校验
    assert linear_epsilon_decay(0, start=1.0, end=0.1, decay_horizon=10) == pytest.approx(1.0)
    assert linear_epsilon_decay(5, start=1.0, end=0.1, decay_horizon=10) == pytest.approx(0.55)
    assert linear_epsilon_decay(10, start=1.0, end=0.1, decay_horizon=10) == pytest.approx(0.1)
    assert linear_epsilon_decay(99, start=1.0, end=0.1, decay_horizon=10) == pytest.approx(0.1)

    # 5. JSON 规范摘要与读写一致性
    d1 = canonical_digest({"b": 2, "a": 1})
    d2 = canonical_digest({"a": 1, "b": 2})
    assert d1 == d2 and len(d1) == 64

    json_file = tmp_path / "sample.json"
    write_json(json_file, {"z": 1, "a": [2, 3]}, sort_keys=True)
    assert read_json(json_file) == {"a": [2, 3], "z": 1}

    # 6. 交叉对战 CSV 写出与回读（兼容 jammer 与 method 两种左列键名）
    csv_file = tmp_path / "crossplay.csv"
    write_crossplay_csv(
        csv_file,
        [
            {
                "jammer": "J1",
                "radar": "R1",
                "jammer_mean_return": 1.25,
                "radar_mean_return": -1.25,
                "success_rate": 0.5,
                "mean_episode_length": 12.0,
                "mean_resource_used": 3.0,
                "jammer_action_frequencies": {"0": 0.5, "1": 0.5},
                "radar_action_frequencies": {"0": 1.0},
            }
        ],
    )
    rows = read_csv_rows(csv_file)
    assert len(rows) == 1
    assert rows[0]["jammer"] == "J1"
    assert rows[0]["radar"] == "R1"
    assert rows[0]["jammer_action_frequencies"] == '{"0": 0.5, "1": 0.5}'


def test_validation_progress_loss_formatting(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """校验区间平均损失统计（含跳过预热零值与回溯截断）及终端验证进度格式化输出。"""

    from algorithms.common.callbacks import (
        ValidationEvent,
        interval_log_means,
        mean_metrics,
        print_validation_progress,
    )

    # 1. 回溯到上一条 validation 记录为止，跳过预热 0 损失行
    logs = [
        {"record_type": "step", "loss": 9.0, "td_abs_mean": 9.0},
        {"record_type": "validation", "loss": 9.0, "td_abs_mean": 9.0},
        {"record_type": "step", "loss": 0.0, "td_abs_mean": 0.0},
        {"record_type": "step", "loss": 0.02, "td_abs_mean": 0.10},
        {"record_type": "step", "loss": 0.04, "td_abs_mean": 0.20},
        {"record_type": "episode", "loss": 99.0, "td_abs_mean": 99.0},
    ]
    dqn_metrics = interval_log_means(
        logs,
        record_type="step",
        keys=("loss", "td_abs_mean"),
        skip_zero_key="loss",
    )
    assert len(dqn_metrics) == 2
    assert dqn_metrics[0][0] == "loss" and dqn_metrics[0][1] == pytest.approx(0.03)
    assert dqn_metrics[1][0] == "td_abs_mean" and dqn_metrics[1][1] == pytest.approx(0.15)

    # 2. PPO/MAPPO 均值统计自动忽略 NaN
    ppo_metrics = mean_metrics(
        [
            {"loss": -0.01, "policy_loss": -0.02, "value_loss": 0.04},
            {"loss": 0.03, "policy_loss": 0.00, "value_loss": float("nan")},
        ],
        ("loss", "policy_loss", "value_loss"),
    )
    assert dict(ppo_metrics)["loss"] == pytest.approx(0.01)
    assert dict(ppo_metrics)["policy_loss"] == pytest.approx(-0.01)
    assert dict(ppo_metrics)["value_loss"] == pytest.approx(0.04)

    # 3. 终端进度行格式校验（含 loss 与无 loss 两种情况）
    print_validation_progress(
        ValidationEvent(
            family="MDP",
            algorithm="DQN",
            step=10000,
            total_steps=250000,
            mean_return=0.551039,
            success_rate=0.805,
            train_metrics=dqn_metrics,
        )
    )
    out = capsys.readouterr().out.strip()
    assert "[MDP][DQN] 10000/250000" in out
    assert "| loss=0.030000 td_abs=0.150000" in out

    print_validation_progress(
        ValidationEvent(
            family="MDP",
            algorithm="TABULAR_Q",
            step=5000,
            total_steps=15000,
            mean_return=0.1,
            success_rate=0.5,
        )
    )
    out_no_loss = capsys.readouterr().out.strip()
    assert "|" not in out_no_loss


def test_centralized_budgets_are_consistent() -> None:
    """校验 budgets.py 中训练预算常量、联动调度参数及线性学习率衰减的一致性。"""

    from algorithms.common import budgets

    assert budgets.SINGLE_DEEP_TOTAL_STEPS == 150_000
    assert budgets.SINGLE_DEEP_EVALUATION_INTERVAL == 5_000
    assert budgets.SINGLE_DQN_LEARNING_STARTS < budgets.SINGLE_DEEP_EVALUATION_INTERVAL
    assert budgets.SINGLE_DQN_EPSILON_DECAY_STEPS < budgets.SINGLE_DEEP_TOTAL_STEPS
    assert budgets.TABULAR_Q_BUDGET_STEPS == (5_000, 10_000, 15_000)
    assert budgets.TIME_Q_TRAIN_EPISODES == 25_000
    assert budgets.TIME_Q_VALIDATION_INTERVAL_EPISODES == 2_500
    assert budgets.DUAL_QMIX_TOTAL_STEPS == 50_000
    assert budgets.DUAL_QMIX_LEARNING_STARTS < budgets.DUAL_QMIX_VALIDATION_INTERVAL_STEPS
    assert budgets.DUAL_MAPPO_TOTAL_STEPS == 50_000
    assert budgets.GAME_SELFPLAY_TOTAL_STEPS == 30_000
    assert budgets.GAME_SELFPLAY_EVALUATION_INTERVAL == 5_000
    assert budgets.DUAL_GAME_TOTAL_STEPS == 75_000
    assert budgets.DUAL_GAME_EVALUATION_INTERVAL == 5_000
    assert budgets.DUAL_GAME_META_EPISODES == 800
    assert budgets.TEAM_GAME_TOTAL_STEPS == 75_000
    assert budgets.TEAM_GAME_EVALUATION_INTERVAL == 5_000
    assert budgets.TEAM_GAME_META_EPISODES == 800
    assert budgets.TEAM_GAME_AUDIT_PROBE_TOTAL_STEPS == 100_000

    from algorithms.common.config import linear_lr_schedule

    assert linear_lr_schedule(3e-4, 0.0) == pytest.approx(3e-4)
    assert linear_lr_schedule(3e-4, 0.5) == pytest.approx(2.25e-4)
    assert linear_lr_schedule(3e-4, 1.0) == pytest.approx(1.5e-4)
    assert linear_lr_schedule(3e-4, 2.0) == pytest.approx(1.5e-4)

    from algorithms.common.config import visit_count_lr_schedule

    assert visit_count_lr_schedule(0.10, 1) == pytest.approx(0.10)
    assert visit_count_lr_schedule(0.10, 101) == pytest.approx(0.05)
    assert visit_count_lr_schedule(0.10, 100_000) == pytest.approx(0.002)

