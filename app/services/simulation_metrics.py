from typing import Any, Dict, List


class SimulationMetricsCollector:
    def __init__(self, max_points: int = 3000) -> None:
        self.max_points = max_points
        self.reset()

    def reset(self) -> None:
        self.latest_summary = {
            "current_step": 0,
            "active_orders": 0,
            "completed_orders": 0,
            "collisions_total": 0,
            "total_reward": 0.0,
            "num_agents": 0,
            "mean_agent_reward": 0.0,
        }

        self.time_series = {
            "active_orders": [],
            "completed_orders": [],
            "collisions_total": [],
            "total_reward": [],
            "mean_agent_reward": [],
        }

    def _append_point(self, metric_name: str, point: Dict[str, float]) -> None:
        points = self.time_series[metric_name]
        points.append(point)

        if len(points) > self.max_points:
            del points[0 : len(points) - self.max_points]

    def record_state(self, state: Dict[str, Any]) -> None:
        step = int(state.get("step", 0))
        active_orders = len(state.get("active_orders", []))
        completed_orders = int(state.get("completed_orders", 0))
        collisions_total = int(state.get("collisions_total", 0))
        total_reward = float(state.get("total_reward", 0.0))
        num_agents = len(state.get("agents", []))
        mean_agent_reward = total_reward / num_agents if num_agents > 0 else 0.0

        self.latest_summary = {
            "current_step": step,
            "active_orders": active_orders,
            "completed_orders": completed_orders,
            "collisions_total": collisions_total,
            "total_reward": total_reward,
            "num_agents": num_agents,
            "mean_agent_reward": mean_agent_reward,
        }

        self._append_point("active_orders", {"x": step, "y": active_orders})
        self._append_point("completed_orders", {"x": step, "y": completed_orders})
        self._append_point("collisions_total", {"x": step, "y": collisions_total})
        self._append_point("total_reward", {"x": step, "y": total_reward})
        self._append_point("mean_agent_reward", {"x": step, "y": mean_agent_reward})

    def get_summary(self) -> Dict[str, Any]:
        return self.latest_summary

    def get_time_series(self) -> Dict[str, List[Dict[str, float]]]:
        return self.time_series
