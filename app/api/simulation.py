import asyncio
import os
from typing import Optional

import torch
from fastapi import APIRouter, Depends, HTTPException, WebSocket, WebSocketDisconnect, status
from sqlalchemy.orm import Session

from app.algorithms.hybrid.agent import HybridAgent
from app.algorithms.hybrid.coordinator import HybridCoordinator
from app.algorithms.idqn.agent import IDQNAgent
from app.algorithms.mappo.agent import MAPPOAgent
from app.algorithms.qmix.agent import QMIXAgent
from app.api.deps import get_db, get_optional_current_user
from app.core.security import decode_access_token
from app.db.session import SessionLocal
from app.models.user import UserModel
from app.schemas.simulation import SimulationStateDTO
from app.schemas.simulation_monitoring import (
    SimulationControlResponseDTO,
    SimulationMetricsSummaryDTO,
    SimulationMetricsTimeSeriesDTO,
    SimulationPlayDTO,
)
from app.services import experiment_service
from app.services import map_service
from app.services import run_service
from app.services.simulation_runtime import runtime
from app.services.user_service import get_user_by_id
from app.simulation.warehouse_env import WarehouseEnv


router = APIRouter(tags=["run-simulation"])

SUPPORTED_CHECKPOINT_SIMULATION_ALGORITHMS = {"idqn", "qmix", "mappo", "hybrid"}


def _get_runtime_broadcast_target():
    target_type, target_id = runtime.get_broadcast_target()

    if target_type is None or target_id is None:
        raise HTTPException(status_code=404, detail="Нет активной симуляции")

    return target_type, target_id


def _get_websocket_current_user(websocket: WebSocket) -> Optional[UserModel]:
    token = websocket.query_params.get("token")

    if not token:
        authorization = websocket.headers.get("authorization")

        if authorization and authorization.lower().startswith("bearer "):
            token = authorization.split(" ", 1)[1].strip()

    if not token:
        return None

    user_id = decode_access_token(token)

    if user_id is None:
        return None

    try:
        user_id_int = int(user_id)
    except ValueError:
        return None

    db = SessionLocal()
    try:
        user = get_user_by_id(db, user_id_int)

        if user is None or not user.is_active:
            return None

        return user
    finally:
        db.close()


def _ensure_run_access(
    db: Session,
    run_id: int,
    current_user: Optional[UserModel],
):
    return run_service.get_available_run_by_id(
        db,
        run_id,
        current_user,
    )


def _ensure_runtime_for_run(
    run_id: int,
    db: Optional[Session] = None,
    current_user: Optional[UserModel] = None,
):
    env = runtime.get_env()

    if env is None:
        raise HTTPException(status_code=404, detail="Нет активной симуляции запуска")

    current_run_id = runtime.get_run_id()

    if current_run_id != run_id:
        raise HTTPException(
            status_code=409,
            detail="Активная симуляция относится к другому запуску",
        )

    if db is not None:
        _ensure_run_access(db, run_id, current_user)

    return env


def _validate_checkpoint_path(db_run) -> str:
    checkpoint_path = db_run.best_checkpoint_path

    if not checkpoint_path:
        raise HTTPException(
            status_code=400,
            detail="У выбранного запуска нет сохраненной контрольной точки",
        )

    if not os.path.exists(checkpoint_path):
        raise HTTPException(
            status_code=400,
            detail=f"Файл контрольной точки не найден: {checkpoint_path}",
        )

    return checkpoint_path


def _get_device_for_inference(training_config: dict) -> str:
    device = str((training_config or {}).get("device", "cpu"))

    if device.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"

    return device


def _get_initial_dimensions(initial_observations: dict, initial_global_state):
    if not initial_observations:
        raise HTTPException(
            status_code=400,
            detail="Не удалось построить наблюдения для агентов",
        )

    observation_dim = len(next(iter(initial_observations.values())))
    state_dim = len(initial_global_state or [])

    return observation_dim, state_dim


def _build_idqn_action_selector(
    db_run,
    db_experiment,
    initial_observations: dict,
    initial_global_state=None,
    env=None,
):
    checkpoint_path = _validate_checkpoint_path(db_run)

    algorithm_config = db_experiment.algorithm_config or {}
    algo_params = algorithm_config.get("params", {}) or {}

    hidden_dim = int(algo_params.get("hidden_dim", 128))
    learning_rate = float(algo_params.get("learning_rate", 0.0005))
    gamma = float(algo_params.get("gamma", 0.99))
    batch_size = int(algo_params.get("batch_size", 64))
    buffer_size = int(algo_params.get("buffer_size", 50000))
    target_update_interval = int(algo_params.get("target_update_interval", 500))

    training_config = db_run.training_config or {}
    device = _get_device_for_inference(training_config)

    observation_dim, _ = _get_initial_dimensions(
        initial_observations=initial_observations,
        initial_global_state=initial_global_state,
    )

    agent = IDQNAgent(
        observation_dim=observation_dim,
        hidden_dim=hidden_dim,
        learning_rate=learning_rate,
        gamma=gamma,
        buffer_size=buffer_size,
        batch_size=batch_size,
        target_update_interval=target_update_interval,
        device=device,
        seed=int(db_run.seed),
    )

    agent.load(checkpoint_path)
    agent.q_network.eval()
    agent.target_network.eval()

    def action_selector(observations, global_state=None):
        return agent.select_action_strings(observations, epsilon=0.0)

    return action_selector


def _build_qmix_action_selector(
    db_run,
    db_experiment,
    initial_observations: dict,
    initial_global_state=None,
    env=None,
):
    checkpoint_path = _validate_checkpoint_path(db_run)

    algorithm_config = db_experiment.algorithm_config or {}
    algo_params = algorithm_config.get("params", {}) or {}

    hidden_dim = int(algo_params.get("hidden_dim", 128))
    mixer_embed_dim = int(algo_params.get("mixer_embed_dim", 32))
    learning_rate = float(algo_params.get("learning_rate", 0.0001))
    gamma = float(algo_params.get("gamma", 0.99))
    batch_size = int(algo_params.get("batch_size", 64))
    buffer_size = int(algo_params.get("buffer_size", 50000))
    target_update_interval = int(algo_params.get("target_update_interval", 1000))
    warmup_min_size = int(algo_params.get("warmup_min_size", 2000))
    grad_clip_norm = float(algo_params.get("grad_clip_norm", 10.0))

    env_config = db_experiment.env_config or {}
    num_agents = int(env_config.get("num_agents", 3))

    training_config = db_run.training_config or {}
    device = _get_device_for_inference(training_config)

    observation_dim, state_dim = _get_initial_dimensions(
        initial_observations=initial_observations,
        initial_global_state=initial_global_state,
    )

    agent = QMIXAgent(
        observation_dim=observation_dim,
        state_dim=state_dim,
        n_agents=num_agents,
        hidden_dim=hidden_dim,
        mixer_embed_dim=mixer_embed_dim,
        learning_rate=learning_rate,
        gamma=gamma,
        buffer_size=buffer_size,
        batch_size=batch_size,
        target_update_interval=target_update_interval,
        warmup_min_size=warmup_min_size,
        grad_clip_norm=grad_clip_norm,
        device=device,
        seed=int(db_run.seed),
    )

    agent.load(checkpoint_path)
    agent.agent_network.eval()
    agent.target_agent_network.eval()
    agent.mixer.eval()
    agent.target_mixer.eval()

    def action_selector(observations, global_state=None):
        action_indices = agent.select_action_indices(
            observations_dict=observations,
            epsilon=0.0,
        )
        return agent.action_indices_to_strings(action_indices)

    return action_selector


def _build_mappo_action_selector(
    db_run,
    db_experiment,
    initial_observations: dict,
    initial_global_state=None,
    env=None,
):
    checkpoint_path = _validate_checkpoint_path(db_run)

    algorithm_config = db_experiment.algorithm_config or {}
    algo_params = algorithm_config.get("params", {}) or {}

    hidden_dim = int(algo_params.get("hidden_dim", 128))
    learning_rate = float(algo_params.get("learning_rate", 0.0003))
    actor_learning_rate = float(algo_params.get("actor_learning_rate", learning_rate))
    critic_learning_rate = float(algo_params.get("critic_learning_rate", learning_rate))
    gamma = float(algo_params.get("gamma", 0.99))
    gae_lambda = float(algo_params.get("gae_lambda", 0.95))
    clip_epsilon = float(algo_params.get("clip_epsilon", 0.2))
    ppo_epochs = int(algo_params.get("ppo_epochs", 4))
    mini_batch_size = int(algo_params.get("mini_batch_size", 256))
    value_loss_coef = float(algo_params.get("value_loss_coef", 0.5))
    entropy_coef = float(algo_params.get("entropy_coef", 0.01))
    max_grad_norm = float(algo_params.get("max_grad_norm", 0.5))

    training_config = db_run.training_config or {}
    device = _get_device_for_inference(training_config)

    observation_dim, state_dim = _get_initial_dimensions(
        initial_observations=initial_observations,
        initial_global_state=initial_global_state,
    )

    agent = MAPPOAgent(
        observation_dim=observation_dim,
        state_dim=state_dim,
        hidden_dim=hidden_dim,
        actor_learning_rate=actor_learning_rate,
        critic_learning_rate=critic_learning_rate,
        gamma=gamma,
        gae_lambda=gae_lambda,
        clip_epsilon=clip_epsilon,
        ppo_epochs=ppo_epochs,
        mini_batch_size=mini_batch_size,
        value_loss_coef=value_loss_coef,
        entropy_coef=entropy_coef,
        max_grad_norm=max_grad_norm,
        device=device,
        seed=int(db_run.seed),
    )

    agent.load(checkpoint_path)
    agent.actor.eval()
    agent.critic.eval()

    def action_selector(observations, global_state=None):
        return agent.select_action_strings(
            observations_dict=observations,
            global_state=global_state,
            deterministic=True,
        )

    return action_selector


def _build_hybrid_action_selector(
    db_run,
    db_experiment,
    initial_observations: dict,
    initial_global_state=None,
    env=None,
):
    if env is None:
        raise HTTPException(
            status_code=400,
            detail="Для HYBRID-симуляции требуется окружение",
        )

    checkpoint_path = _validate_checkpoint_path(db_run)

    algorithm_config = db_experiment.algorithm_config or {}
    algo_params = algorithm_config.get("params", {}) or {}

    hidden_dim = int(algo_params.get("hidden_dim", 128))
    learning_rate = float(algo_params.get("learning_rate", 0.0003))
    gamma = float(algo_params.get("gamma", 0.99))
    batch_size = int(algo_params.get("batch_size", 64))
    buffer_size = int(algo_params.get("buffer_size", 50000))
    target_update_interval = int(algo_params.get("target_update_interval", 1000))
    grad_clip_norm = float(algo_params.get("grad_clip_norm", 10.0))
    imitation_coef = float(algo_params.get("imitation_coef", 0.2))
    td_loss_coef = float(algo_params.get("td_loss_coef", 1.0))

    force_pick_drop = bool(algo_params.get("force_pick_drop", True))
    follow_assigned_path = bool(algo_params.get("follow_assigned_path", True))
    override_wait_action = bool(algo_params.get("override_wait_action", True))
    override_regressive_moves = bool(algo_params.get("override_regressive_moves", True))
    resolve_conflicts_before_step = bool(algo_params.get("resolve_conflicts_before_step", True))

    training_config = db_run.training_config or {}
    device = _get_device_for_inference(training_config)

    observation_dim, _ = _get_initial_dimensions(
        initial_observations=initial_observations,
        initial_global_state=initial_global_state,
    )

    agent = HybridAgent(
        observation_dim=observation_dim,
        hidden_dim=hidden_dim,
        learning_rate=learning_rate,
        gamma=gamma,
        buffer_size=buffer_size,
        batch_size=batch_size,
        target_update_interval=target_update_interval,
        grad_clip_norm=grad_clip_norm,
        imitation_coef=imitation_coef,
        td_loss_coef=td_loss_coef,
        device=device,
        seed=int(db_run.seed),
    )

    coordinator = HybridCoordinator(
        grid_manager=env.grid_manager,
        order_dispatcher=env.order_dispatcher,
        force_pick_drop=force_pick_drop,
        follow_assigned_path=follow_assigned_path,
        override_wait_action=override_wait_action,
        override_regressive_moves=override_regressive_moves,
        resolve_conflicts_before_step=resolve_conflicts_before_step,
    )

    agent.load(checkpoint_path)
    agent.q_network.eval()
    agent.target_network.eval()

    def action_selector(observations, global_state=None):
        action_masks, _, _ = coordinator.build_coordination_signals(env.controller.agents)

        action_indices = agent.select_action_indices(
            observations=observations,
            action_masks=action_masks,
            epsilon=0.0,
            deterministic=True,
        )

        return agent.action_indices_to_strings(action_indices)

    return action_selector


def _build_checkpoint_action_selector(
    db_run,
    db_experiment,
    initial_observations: dict,
    initial_global_state=None,
    env=None,
):
    algorithm_name = str(db_experiment.algorithm_name or "").lower()

    if algorithm_name == "idqn":
        return _build_idqn_action_selector(
            db_run=db_run,
            db_experiment=db_experiment,
            initial_observations=initial_observations,
            initial_global_state=initial_global_state,
            env=env,
        )

    if algorithm_name == "qmix":
        return _build_qmix_action_selector(
            db_run=db_run,
            db_experiment=db_experiment,
            initial_observations=initial_observations,
            initial_global_state=initial_global_state,
            env=env,
        )

    if algorithm_name == "mappo":
        return _build_mappo_action_selector(
            db_run=db_run,
            db_experiment=db_experiment,
            initial_observations=initial_observations,
            initial_global_state=initial_global_state,
            env=env,
        )

    if algorithm_name == "hybrid":
        return _build_hybrid_action_selector(
            db_run=db_run,
            db_experiment=db_experiment,
            initial_observations=initial_observations,
            initial_global_state=initial_global_state,
            env=env,
        )

    raise HTTPException(
        status_code=400,
        detail="Симуляция по контрольной точке поддерживается только для IDQN, QMIX, MAPPO и HYBRID",
    )


async def _broadcast_state_and_metrics(state: dict) -> None:
    runtime.metrics_collector.record_state(state)
    target_type, target_id = _get_runtime_broadcast_target()

    await runtime.ws_manager.broadcast_json(
        {
            "event": "simulation_tick",
            "data": state,
        },
        target_type=target_type,
        target_id=target_id,
    )

    await runtime.ws_manager.broadcast_json(
        {
            "event": "metrics_update",
            "data": runtime.metrics_collector.get_summary(),
        },
        target_type=target_type,
        target_id=target_id,
    )


async def _broadcast_status(
    is_playing: bool,
    message: str,
    target_type: Optional[str] = None,
    target_id: Optional[int] = None,
) -> None:
    if target_type is None or target_id is None:
        target_type, target_id = _get_runtime_broadcast_target()

    await runtime.ws_manager.broadcast_json(
        {
            "event": "simulation_status",
            "data": {
                "is_playing": is_playing,
                "message": message,
            },
        },
        target_type=target_type,
        target_id=target_id,
    )


async def _step_runtime_and_broadcast() -> dict:
    state, done = runtime.step()
    await _broadcast_state_and_metrics(state)

    if done:
        await runtime.stop_loop()
        await _broadcast_status(
            is_playing=False,
            message="Симуляция завершена: достигнут лимит шагов",
        )

    return state


async def _simulation_loop(run_id: int) -> None:
    reached_done = False

    try:
        while runtime.is_playing and runtime.get_env() is not None:
            if runtime.get_run_id() != run_id:
                break

            state, done = runtime.step()
            await _broadcast_state_and_metrics(state)

            if done:
                reached_done = True
                break

            await asyncio.sleep(runtime.step_interval_seconds)

    except asyncio.CancelledError:
        pass
    finally:
        runtime.is_playing = False
        runtime.loop_task = None

        await runtime.ws_manager.broadcast_json(
            {
                "event": "simulation_status",
                "data": {
                    "is_playing": False,
                    "message": (
                        "Симуляция завершена: достигнут лимит шагов"
                        if reached_done
                        else "Симуляция поставлена на паузу"
                    ),
                },
            },
            target_type="run",
            target_id=run_id,
        )


@router.post(
    "/runs/{run_id}/simulation/start",
    response_model=SimulationStateDTO,
    status_code=status.HTTP_200_OK,
)
async def start_run_simulation(
    run_id: int,
    db: Session = Depends(get_db),
    current_user: Optional[UserModel] = Depends(get_optional_current_user),
):
    db_run = run_service.get_available_run_by_id(
        db,
        run_id,
        current_user,
    )

    if db_run.status != "completed":
        raise HTTPException(
            status_code=400,
            detail="Симуляцию можно запустить только для завершенного запуска",
        )

    db_experiment = experiment_service.get_available_experiment_by_id(
        db,
        db_run.experiment_id,
        current_user,
    )

    algorithm_name = str(db_experiment.algorithm_name or "").lower()

    if algorithm_name not in SUPPORTED_CHECKPOINT_SIMULATION_ALGORITHMS:
        raise HTTPException(
            status_code=400,
            detail="Симуляция по контрольной точке поддерживается только для IDQN, QMIX, MAPPO и HYBRID",
        )

    warehouse_map = map_service.get_available_map_by_id(
        db,
        db_experiment.map_id,
        current_user,
    )

    env_config = db_experiment.env_config or {}
    num_agents = int(env_config.get("num_agents", 2))
    max_steps_per_episode = int(env_config.get("max_steps_per_episode", 500))

    await runtime.stop_loop()

    env = WarehouseEnv(
        warehouse_map_model=warehouse_map,
        num_agents=num_agents,
        max_steps_per_episode=max_steps_per_episode,
        env_config=env_config,
    )

    initial = env.reset_for_rl()
    state = initial["state"]
    observations = initial["observations"]
    global_state = initial.get("global_state")

    action_selector = _build_checkpoint_action_selector(
        db_run=db_run,
        db_experiment=db_experiment,
        initial_observations=observations,
        initial_global_state=global_state,
        env=env,
    )

    runtime.set_env(
        env,
        experiment_id=db_experiment.id,
        run_id=run_id,
        action_selector=action_selector,
    )
    runtime.metrics_collector.reset()
    runtime.metrics_collector.record_state(state)

    await runtime.ws_manager.broadcast_json(
        {
            "event": "simulation_started",
            "data": state,
        },
        target_type="run",
        target_id=run_id,
    )

    await runtime.ws_manager.broadcast_json(
        {
            "event": "metrics_update",
            "data": runtime.metrics_collector.get_summary(),
        },
        target_type="run",
        target_id=run_id,
    )

    await _broadcast_status(
        is_playing=False,
        message="Симуляция обученного запуска запущена",
        target_type="run",
        target_id=run_id,
    )

    return state


@router.post(
    "/runs/{run_id}/simulation/step",
    response_model=SimulationStateDTO,
)
async def step_run_simulation(
    run_id: int,
    db: Session = Depends(get_db),
    current_user: Optional[UserModel] = Depends(get_optional_current_user),
):
    _ensure_runtime_for_run(run_id, db, current_user)
    return await _step_runtime_and_broadcast()


@router.post(
    "/runs/{run_id}/simulation/play",
    response_model=SimulationControlResponseDTO,
)
async def play_run_simulation(
    run_id: int,
    payload: SimulationPlayDTO,
    db: Session = Depends(get_db),
    current_user: Optional[UserModel] = Depends(get_optional_current_user),
):
    _ensure_runtime_for_run(run_id, db, current_user)

    if runtime.is_playing:
        return SimulationControlResponseDTO(
            message="Симуляция уже воспроизводится",
            is_playing=True,
        )

    runtime.step_interval_seconds = payload.step_interval_seconds
    runtime.is_playing = True
    runtime.loop_task = asyncio.create_task(_simulation_loop(run_id=run_id))

    await _broadcast_status(
        is_playing=True,
        message="Воспроизведение симуляции запущено",
    )

    return SimulationControlResponseDTO(
        message="Воспроизведение симуляции запущено",
        is_playing=True,
    )


@router.post(
    "/runs/{run_id}/simulation/pause",
    response_model=SimulationControlResponseDTO,
)
async def pause_run_simulation(
    run_id: int,
    db: Session = Depends(get_db),
    current_user: Optional[UserModel] = Depends(get_optional_current_user),
):
    _ensure_runtime_for_run(run_id, db, current_user)

    await runtime.stop_loop()
    await _broadcast_status(
        is_playing=False,
        message="Симуляция поставлена на паузу",
    )

    return SimulationControlResponseDTO(
        message="Симуляция поставлена на паузу",
        is_playing=False,
    )


@router.post(
    "/runs/{run_id}/simulation/stop",
    response_model=SimulationControlResponseDTO,
)
async def stop_run_simulation(
    run_id: int,
    db: Session = Depends(get_db),
    current_user: Optional[UserModel] = Depends(get_optional_current_user),
):
    _ensure_runtime_for_run(run_id, db, current_user)

    await runtime.clear_env()

    await runtime.ws_manager.broadcast_json(
        {
            "event": "simulation_cleared",
            "data": {
                "message": "Симуляция очищена",
            },
        },
        target_type="run",
        target_id=run_id,
    )

    return SimulationControlResponseDTO(
        message="Симуляция очищена",
        is_playing=False,
    )


@router.get(
    "/runs/{run_id}/simulation/state",
    response_model=SimulationStateDTO,
)
def get_run_simulation_state(
    run_id: int,
    db: Session = Depends(get_db),
    current_user: Optional[UserModel] = Depends(get_optional_current_user),
):
    env = _ensure_runtime_for_run(run_id, db, current_user)
    return env.render_state()


@router.get(
    "/runs/{run_id}/simulation/metrics/summary",
    response_model=SimulationMetricsSummaryDTO,
)
def get_run_simulation_metrics_summary(
    run_id: int,
    db: Session = Depends(get_db),
    current_user: Optional[UserModel] = Depends(get_optional_current_user),
):
    _ensure_runtime_for_run(run_id, db, current_user)
    return runtime.metrics_collector.get_summary()


@router.get(
    "/runs/{run_id}/simulation/metrics/timeseries",
    response_model=SimulationMetricsTimeSeriesDTO,
)
def get_run_simulation_metrics_timeseries(
    run_id: int,
    db: Session = Depends(get_db),
    current_user: Optional[UserModel] = Depends(get_optional_current_user),
):
    _ensure_runtime_for_run(run_id, db, current_user)
    return runtime.metrics_collector.get_time_series()


@router.websocket("/runs/{run_id}/simulation/ws")
async def run_simulation_websocket(websocket: WebSocket, run_id: int):
    current_user = _get_websocket_current_user(websocket)
    db = SessionLocal()

    try:
        _ensure_run_access(db, run_id, current_user)
    except HTTPException:
        await websocket.close(code=1008)
        db.close()
        return
    finally:
        db.close()

    await runtime.ws_manager.connect(websocket, target_type="run", target_id=run_id)

    try:
        env = runtime.get_env()

        if env is not None and runtime.get_run_id() == run_id:
            await websocket.send_json(
                {
                    "event": "simulation_tick",
                    "data": env.render_state(),
                }
            )
            await websocket.send_json(
                {
                    "event": "metrics_update",
                    "data": runtime.metrics_collector.get_summary(),
                }
            )

        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        runtime.ws_manager.disconnect(websocket)
    except Exception:
        runtime.ws_manager.disconnect(websocket)
