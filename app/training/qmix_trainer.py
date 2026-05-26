import os
from datetime import datetime, timezone
from typing import Dict, List

from app.core.config import settings
from app.algorithms.qmix.agent import QMIXAgent
from app.db.session import SessionLocal
from app.models.experiment import ExperimentModel
from app.models.run import RunModel
from app.models.warehouse_map import WarehouseMapModel
from app.services import run_metrics_service
from app.services.training_runtime import training_runtime
from app.simulation.warehouse_env import WarehouseEnv
from app.training.common import (
    build_evaluation_summary,
    build_training_summary,
    run_policy_evaluation,
    resolve_training_device,
    set_global_seeds,
)


class QMIXTrainer:
    def __init__(self, run_id: int):
        self.run_id = run_id
        self.checkpoint_dir = settings.CHECKPOINTS_DIR
        os.makedirs(self.checkpoint_dir, exist_ok=True)

    def _epsilon_for_step(
        self,
        step_index: int,
        epsilon_start: float,
        epsilon_end: float,
        epsilon_decay_steps: int,
    ) -> float:
        if epsilon_decay_steps <= 0:
            return epsilon_end

        fraction = min(1.0, float(step_index) / float(epsilon_decay_steps))
        return epsilon_start + fraction * (epsilon_end - epsilon_start)

    def _load_run_and_experiment(self, db):
        db_run = db.query(RunModel).filter(RunModel.id == self.run_id).first()
        if db_run is None:
            raise ValueError("Run not found")

        db_experiment = (
            db.query(ExperimentModel)
            .filter(ExperimentModel.id == db_run.experiment_id)
            .first()
        )
        if db_experiment is None:
            raise ValueError("Experiment not found")

        return db_run, db_experiment

    def _mark_run_started(self, db, db_run):
        db_run.status = "running"
        db_run.started_at = datetime.now(timezone.utc)
        db_run.finished_at = None
        db_run.error_message = None
        db.commit()
        db.refresh(db_run)

    def _update_run_progress(self, db, db_run, episode_index: int, step_index: int):
        db_run.current_episode = episode_index
        db_run.current_step = step_index
        db.commit()

    def _mark_run_completed(self, db, db_run, summary_json: Dict, checkpoint_path: str):
        db_run.status = "completed"
        db_run.summary_json = summary_json
        db_run.best_checkpoint_path = checkpoint_path
        db_run.finished_at = datetime.now(timezone.utc)
        db.commit()
        db.refresh(db_run)

    def _mark_run_failed(self, db, db_run, error_message: str):
        db_run.status = "failed"
        db_run.error_message = error_message
        db_run.finished_at = datetime.now(timezone.utc)
        db.commit()
        db.refresh(db_run)

    def _mark_run_stopped(self, db, db_run, summary_json: Dict):
        db_run.status = "stopped"
        db_run.summary_json = summary_json
        db_run.finished_at = datetime.now(timezone.utc)
        db.commit()
        db.refresh(db_run)

    def train(self):
        db = SessionLocal()

        try:
            db_run, db_experiment = self._load_run_and_experiment(db)

            if db_experiment.algorithm_name != "qmix":
                raise ValueError("Experiment algorithm is not qmix")

            self._mark_run_started(db, db_run)
            run_metrics_service.clear_run_metrics(db, db_run.id)

            env_config = db_experiment.env_config or {}
            algorithm_config = db_experiment.algorithm_config or {}
            training_config = db_run.training_config or {}
            evaluation_config = db_run.evaluation_config or {}

            run_seed = int(db_run.seed)

            num_agents = int(env_config.get("num_agents", 3))
            max_steps_per_episode = int(env_config.get("max_steps_per_episode", 500))

            algo_params = algorithm_config.get("params", {})
            hidden_dim = int(algo_params.get("hidden_dim", 128))
            mixer_embed_dim = int(algo_params.get("mixer_embed_dim", 32))
            learning_rate = float(algo_params.get("learning_rate", 0.0001))
            gamma = float(algo_params.get("gamma", 0.99))
            batch_size = int(algo_params.get("batch_size", 64))
            buffer_size = int(algo_params.get("buffer_size", 50000))
            target_update_interval = int(algo_params.get("target_update_interval", 1000))
            epsilon_start = float(algo_params.get("epsilon_start", 1.0))
            epsilon_end = float(algo_params.get("epsilon_end", 0.05))
            epsilon_decay_steps = int(algo_params.get("epsilon_decay_steps", 30000))

            # новые стабилизирующие параметры
            warmup_min_size = int(algo_params.get("warmup_min_size", 2000))
            grad_clip_norm = float(algo_params.get("grad_clip_norm", 10.0))
            team_reward_mode = str(algo_params.get("team_reward_mode", "mean")).lower()
            team_reward_clip = algo_params.get("team_reward_clip", None)

            num_episodes = int(training_config.get("num_episodes", 100))
            device = resolve_training_device(str(training_config.get("device", "cpu")))

            set_global_seeds(run_seed)

            map_model = (
                db.query(WarehouseMapModel)
                .filter(WarehouseMapModel.id == db_experiment.map_id)
                .first()
            )
            if map_model is None:
                raise ValueError("Map not found")

            env = WarehouseEnv(
                warehouse_map_model=map_model,
                num_agents=num_agents,
                max_steps_per_episode=max_steps_per_episode,
                env_config=env_config,
            )

            initial = env.reset_for_rl()
            observation_dim = len(next(iter(initial["observations"].values())))
            state_dim = len(initial["global_state"])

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
                seed=run_seed,
            )

            episode_rewards: List[float] = []
            episode_completed_orders: List[float] = []
            episode_collisions: List[float] = []
            losses: List[float] = []

            checkpoint_path = os.path.join(self.checkpoint_dir, "run_{}_qmix.pt".format(self.run_id))
            global_step = 0

            for episode_index in range(1, num_episodes + 1):
                if training_runtime.stop_event.is_set():
                    final_epsilon = self._epsilon_for_step(
                        global_step,
                        epsilon_start=epsilon_start,
                        epsilon_end=epsilon_end,
                        epsilon_decay_steps=epsilon_decay_steps,
                    )
                    summary_json = build_training_summary(
                        algorithm="qmix",
                        episodes_completed=episode_index - 1,
                        episode_rewards=episode_rewards,
                        episode_completed_orders=episode_completed_orders,
                        episode_collisions=episode_collisions,
                        losses=losses,
                        final_epsilon=final_epsilon,
                        evaluation_config=evaluation_config,
                        evaluation_summary=None,
                        stopped_early=True,
                    )
                    self._mark_run_stopped(db, db_run, summary_json)
                    training_runtime.finish("Training stopped")
                    return

                reset_result = env.reset_for_rl()
                observations = reset_result["observations"]
                global_state = reset_result["global_state"]

                done = False
                episode_reward_sum = 0.0
                episode_losses: List[float] = []

                while not done:
                    if training_runtime.stop_event.is_set():
                        final_epsilon = self._epsilon_for_step(
                            global_step,
                            epsilon_start=epsilon_start,
                            epsilon_end=epsilon_end,
                            epsilon_decay_steps=epsilon_decay_steps,
                        )
                        summary_json = build_training_summary(
                            algorithm="qmix",
                            episodes_completed=episode_index - 1,
                            episode_rewards=episode_rewards,
                            episode_completed_orders=episode_completed_orders,
                            episode_collisions=episode_collisions,
                            losses=losses,
                            final_epsilon=final_epsilon,
                            evaluation_config=evaluation_config,
                            evaluation_summary=None,
                            stopped_early=True,
                        )
                        self._mark_run_stopped(db, db_run, summary_json)
                        training_runtime.finish("Training stopped")
                        return

                    epsilon = self._epsilon_for_step(
                        global_step,
                        epsilon_start=epsilon_start,
                        epsilon_end=epsilon_end,
                        epsilon_decay_steps=epsilon_decay_steps,
                    )

                    action_indices = agent.select_action_indices(observations, epsilon)
                    action_strings = agent.action_indices_to_strings(action_indices)

                    step_result = env.step_with_actions(action_strings)

                    next_observations = step_result["observations"]
                    next_global_state = step_result["global_state"]
                    rewards = step_result["rewards"]
                    done = bool(step_result["done"])

                    reward_values = [float(value) for value in rewards.values()]

                    if team_reward_mode == "sum":
                        team_reward = float(sum(reward_values))
                    else:
                        # default: mean — стабильнее для QMIX в нашей задаче
                        team_reward = float(sum(reward_values) / len(reward_values)) if reward_values else 0.0

                    if team_reward_clip is not None:
                        clip_value = float(team_reward_clip)
                        if team_reward > clip_value:
                            team_reward = clip_value
                        elif team_reward < -clip_value:
                            team_reward = -clip_value

                    agent.store_transition(
                        observations_dict=observations,
                        global_state=global_state,
                        action_indices=action_indices,
                        team_reward=team_reward,
                        next_observations_dict=next_observations,
                        next_global_state=next_global_state,
                        done=done,
                    )

                    observations = next_observations
                    global_state = next_global_state

                    loss = agent.update()
                    if loss is not None:
                        episode_losses.append(float(loss))
                        losses.append(float(loss))

                    # Для summary и графиков оставляем реальную суммарную награду эпизода
                    episode_reward_sum += float(sum(reward_values))

                    global_step += 1
                    self._update_run_progress(db, db_run, episode_index, global_step)
                    training_runtime.update_progress(
                        current_episode=episode_index,
                        current_step=global_step,
                        message="Training QMIX",
                    )

                final_state = env.render_state()

                episode_completed = float(final_state.get("completed_orders", 0))
                episode_collision_count = float(final_state.get("collisions_total", 0))
                episode_loss_mean = (
                    sum(episode_losses) / len(episode_losses)
                    if episode_losses
                    else 0.0
                )
                episode_epsilon = self._epsilon_for_step(
                    global_step,
                    epsilon_start=epsilon_start,
                    epsilon_end=epsilon_end,
                    epsilon_decay_steps=epsilon_decay_steps,
                )

                episode_rewards.append(episode_reward_sum)
                episode_completed_orders.append(episode_completed)
                episode_collisions.append(episode_collision_count)

                run_metrics_service.add_metric_points(
                    db,
                    db_run.id,
                    [
                        {"metric_name": "episode_reward", "x": episode_index, "y": episode_reward_sum},
                        {"metric_name": "loss", "x": episode_index, "y": episode_loss_mean},
                        {"metric_name": "epsilon", "x": episode_index, "y": episode_epsilon},
                        {"metric_name": "completed_orders", "x": episode_index, "y": episode_completed},
                        {"metric_name": "collisions", "x": episode_index, "y": episode_collision_count},
                    ],
                )

            agent.save(checkpoint_path)

            set_global_seeds(run_seed + 1)
            eval_env = WarehouseEnv(
                warehouse_map_model=map_model,
                num_agents=num_agents,
                max_steps_per_episode=max_steps_per_episode,
                env_config=env_config,
            )

            deterministic = bool(evaluation_config.get("deterministic", True))
            eval_epsilon = 0.0 if deterministic else epsilon_end
            num_eval_episodes = int(evaluation_config.get("num_eval_episodes", 5))

            eval_rewards, eval_completed_orders, eval_collisions = run_policy_evaluation(
                env=eval_env,
                num_eval_episodes=num_eval_episodes,
                action_selector=lambda observations, global_state: agent.action_indices_to_strings(
                    agent.select_action_indices(observations, eval_epsilon)
                ),
            )

            evaluation_summary = build_evaluation_summary(
                evaluation_config=evaluation_config,
                episode_rewards=eval_rewards,
                completed_orders=eval_completed_orders,
                collisions=eval_collisions,
            )

            final_epsilon = self._epsilon_for_step(
                global_step,
                epsilon_start=epsilon_start,
                epsilon_end=epsilon_end,
                epsilon_decay_steps=epsilon_decay_steps,
            )

            summary_json = build_training_summary(
                algorithm="qmix",
                episodes_completed=num_episodes,
                episode_rewards=episode_rewards,
                episode_completed_orders=episode_completed_orders,
                episode_collisions=episode_collisions,
                losses=losses,
                final_epsilon=final_epsilon,
                evaluation_config=evaluation_config,
                evaluation_summary=evaluation_summary,
                stopped_early=False,
            )

            self._mark_run_completed(db, db_run, summary_json, checkpoint_path)
            training_runtime.finish("Training completed")

        except Exception as exc:
            try:
                db_run = db.query(RunModel).filter(RunModel.id == self.run_id).first()
                if db_run is not None:
                    self._mark_run_failed(db, db_run, str(exc))
            except Exception:
                pass

            training_runtime.finish("Training failed: {}".format(str(exc)))
            raise

        finally:
            db.close()