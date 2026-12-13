import gymnasium as gym
from gymnasium.utils.env_checker import check_env

import radar_jamming_env  # noqa: F401 - registers RadarJamming-v0


def _check_registered_scenario(scenario: str) -> None:
    env = gym.make(
        "RadarJamming-v0",
        scenario=scenario,
        disable_env_checker=True,
    )
    check_env(env.unwrapped)
    env.close()


def test_gymnasium_check_env_baseline() -> None:
    _check_registered_scenario("baseline")


def test_gymnasium_check_env_partial_observation() -> None:
    _check_registered_scenario("thesis_main")
