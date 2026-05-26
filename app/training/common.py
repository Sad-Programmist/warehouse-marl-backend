import random
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch


def set_global_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)




def resolve_training_device(device: str) -> str:
    resolved_device = str(device or "cpu")

    if resolved_device.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"

    return resolved_device

def _mean(values: List[float]) -> Optional[float]:
    if not values:
        return None
    return float(sum(values) / len(values))


def _last(values: List[float]) -> Optional[float]:
    if not values:
        return None
    return float(values[-1])


def _max(values: List[float]) -> Optional[float]:
    if not values:
        return None
    return float(max(values))


def _min(values: List[float]) -> Optional[float]:
    if not values:
        return None
    return float(min(values))


def build_training_summary(
    algorithm: str,
    episodes_completed: int,
    episode_rewards: List[float],
    episode_completed_orders: List[float],
    episode_collisions: List[float],
    losses: List[float],
    final_epsilon: float,
    evaluation_config: Dict,
    evaluation_summary: Optional[Dict] = None,
    stopped_early: bool = False,
) -> Dict:
    summary = {
        "algorithm": algorithm,
        "episodes_completed": int(episodes_completed),

        "mean_episode_reward": _mean(episode_rewards),
        "last_episode_reward": _last(episode_rewards),
        "best_episode_reward": _max(episode_rewards),

        "mean_completed_orders": _mean(episode_completed_orders),
        "last_completed_orders": _last(episode_completed_orders),
        "best_completed_orders": _max(episode_completed_orders),

        "mean_collisions": _mean(episode_collisions),
        "last_collisions": _last(episode_collisions),
        "min_collisions": _min(episode_collisions),

        "mean_loss": _mean(losses),
        "last_loss": _last(losses),

        "final_epsilon": float(final_epsilon),
        "evaluation_config": evaluation_config or {},
        "stopped_early": bool(stopped_early),
    }

    if evaluation_summary is not None:
        summary["evaluation"] = evaluation_summary

    return summary


def run_policy_evaluation(
    env,
    num_eval_episodes: int,
    action_selector: Callable[[Dict[str, List[float]], Optional[List[float]]], Dict[str, str]],
) -> Tuple[List[float], List[float], List[float]]:
    eval_rewards: List[float] = []
    eval_completed_orders: List[float] = []
    eval_collisions: List[float] = []

    if num_eval_episodes <= 0:
        return eval_rewards, eval_completed_orders, eval_collisions

    for _ in range(num_eval_episodes):
        reset_result = env.reset_for_rl()
        observations = reset_result["observations"]
        global_state = reset_result.get("global_state")

        done = False
        episode_reward_sum = 0.0

        while not done:
            action_strings = action_selector(observations, global_state)
            step_result = env.step_with_actions(action_strings)

            rewards = step_result["rewards"]
            episode_reward_sum += float(sum(rewards.values()))

            observations = step_result["observations"]
            global_state = step_result.get("global_state")
            done = bool(step_result["done"])

        final_state = env.render_state()

        eval_rewards.append(float(episode_reward_sum))
        eval_completed_orders.append(float(final_state.get("completed_orders", 0)))
        eval_collisions.append(float(final_state.get("collisions_total", 0)))

    return eval_rewards, eval_completed_orders, eval_collisions


def build_evaluation_summary(
    evaluation_config: Dict,
    episode_rewards: List[float],
    completed_orders: List[float],
    collisions: List[float],
) -> Dict:
    return {
        "num_eval_episodes_requested": int((evaluation_config or {}).get("num_eval_episodes", len(episode_rewards))),
        "num_eval_episodes_completed": len(episode_rewards),
        "deterministic": bool((evaluation_config or {}).get("deterministic", True)),
        "benchmark_scenarios": (evaluation_config or {}).get("benchmark_scenarios", []),

        "mean_episode_reward": _mean(episode_rewards),
        "last_episode_reward": _last(episode_rewards),
        "best_episode_reward": _max(episode_rewards),

        "mean_completed_orders": _mean(completed_orders),
        "last_completed_orders": _last(completed_orders),
        "best_completed_orders": _max(completed_orders),

        "mean_collisions": _mean(collisions),
        "last_collisions": _last(collisions),
        "min_collisions": _min(collisions),
    }