import asyncio
from typing import Callable, Dict, List, Optional, Tuple

from app.services.simulation_metrics import SimulationMetricsCollector
from app.services.websocket_manager import SimulationWebSocketManager


ActionSelector = Callable[[Dict[str, List[float]], Optional[List[float]]], Dict[str, str]]


class SimulationRuntimeState:
    def __init__(self) -> None:
        self.env = None
        self.current_experiment_id: Optional[int] = None
        self.current_run_id: Optional[int] = None

        self.action_selector: Optional[ActionSelector] = None

        self.loop_task: Optional[asyncio.Task] = None
        self.is_playing: bool = False
        self.step_interval_seconds: float = 0.7

        self.metrics_collector = SimulationMetricsCollector()
        self.ws_manager = SimulationWebSocketManager()

    def set_env(
        self,
        env,
        experiment_id: Optional[int] = None,
        run_id: Optional[int] = None,
        action_selector: Optional[ActionSelector] = None,
    ) -> None:
        self.env = env
        self.current_experiment_id = experiment_id
        self.current_run_id = run_id
        self.action_selector = action_selector

    def get_env(self):
        return self.env

    def get_experiment_id(self) -> Optional[int]:
        return self.current_experiment_id

    def get_run_id(self) -> Optional[int]:
        return self.current_run_id

    def get_broadcast_target(self) -> Tuple[Optional[str], Optional[int]]:
        if self.current_run_id is not None:
            return "run", self.current_run_id

        if self.current_experiment_id is not None:
            return "experiment", self.current_experiment_id

        return None, None

    def _is_done(self) -> bool:
        if self.env is None:
            return False

        if hasattr(self.env, "is_done"):
            return bool(self.env.is_done())

        controller = getattr(self.env, "controller", None)

        if controller is None:
            return False

        step_count = int(getattr(controller, "step_count", 0))
        max_steps = int(getattr(controller, "max_steps_per_episode", 0))

        return max_steps > 0 and step_count >= max_steps

    def step(self) -> Tuple[dict, bool]:
        if self.env is None:
            raise RuntimeError("Simulation environment is not initialized")

        if self._is_done():
            return self.env.render_state(), True

        if self.action_selector is None:
            state = self.env.step()
            return state, self._is_done()

        observations = self.env.get_observations()
        global_state = self.env.get_global_state()

        action_strings = self.action_selector(observations, global_state)
        step_result = self.env.step_with_actions(action_strings)

        return step_result["state"], bool(step_result.get("done", False))

    async def stop_loop(self) -> None:
        self.is_playing = False

        if self.loop_task is not None and not self.loop_task.done():
            self.loop_task.cancel()

            try:
                await self.loop_task
            except asyncio.CancelledError:
                pass

        self.loop_task = None

    async def clear_env(self) -> None:
        await self.stop_loop()

        self.env = None
        self.current_experiment_id = None
        self.current_run_id = None
        self.action_selector = None
        self.metrics_collector.reset()


runtime = SimulationRuntimeState()