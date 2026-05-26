import os
from datetime import datetime, timezone
from typing import Dict, List

from app.core.config import settings
from app.algorithms.mappo.agent import MAPPOAgent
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


class MAPPOTrainer:
    def __init__(self, run_id: int):
        self.run_id = run_id
        self.checkpoint_dir = settings.CHECKPOINTS_DIR
        os.makedirs(self.checkpoint_dir, exist_ok=True)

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

            if db_experiment.algorithm_name != "mappo":
                raise ValueError("Experiment algorithm is not mappo")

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
            rollout_episodes = int(algo_params.get("rollout_episodes", 5))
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
                seed=run_seed,
            )

            episode_rewards: List[float] = []
            episode_completed_orders: List[float] = []
            episode_collisions: List[float] = []
            losses: List[float] = []

            checkpoint_path = os.path.join(self.checkpoint_dir, "run_{}_mappo.pt".format(self.run_id))
            global_step = 0
            episodes_since_update = 0

            for episode_index in range(1, num_episodes + 1):
                if training_runtime.stop_event.is_set():
                    summary_json = build_training_summary(
                        algorithm="mappo",
                        episodes_completed=episode_index - 1,
                        episode_rewards=episode_rewards,
                        episode_completed_orders=episode_completed_orders,
                        episode_collisions=episode_collisions,
                        losses=losses,
                        final_epsilon=0.0,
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

                while not done:
                    if training_runtime.stop_event.is_set():
                        summary_json = build_training_summary(
                            algorithm="mappo",
                            episodes_completed=episode_index - 1,
                            episode_rewards=episode_rewards,
                            episode_completed_orders=episode_completed_orders,
                            episode_collisions=episode_collisions,
                            losses=losses,
                            final_epsilon=0.0,
                            evaluation_config=evaluation_config,
                            evaluation_summary=None,
                            stopped_early=True,
                        )
                        self._mark_run_stopped(db, db_run, summary_json)
                        training_runtime.finish("Training stopped")
                        return

                    action_indices, action_strings, action_log_probs, state_value = agent.select_actions(
                        observations_dict=observations,
                        global_state=global_state,
                        deterministic=False,
                    )

                    step_result = env.step_with_actions(action_strings)

                    next_observations = step_result["observations"]
                    next_global_state = step_result["global_state"]
                    rewards = step_result["rewards"]
                    done = bool(step_result["done"])

                    reward_values = [float(value) for value in rewards.values()]
                    if team_reward_mode == "sum":
                        team_reward = float(sum(reward_values))
                    else:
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
                        action_log_probs=action_log_probs,
                        reward=team_reward,
                        done=done,
                        value=state_value,
                    )

                    observations = next_observations
                    global_state = next_global_state

                    episode_reward_sum += float(sum(reward_values))

                    global_step += 1
                    self._update_run_progress(db, db_run, episode_index, global_step)
                    training_runtime.update_progress(
                        current_episode=episode_index,
                        current_step=global_step,
                        message="Training MAPPO",
                    )

                episodes_since_update += 1
                if episodes_since_update >= rollout_episodes or episode_index == num_episodes:
                    loss = agent.update(last_value=0.0)
                    if loss is not None:
                        losses.append(float(loss))
                    episodes_since_update = 0

                final_state = env.render_state()

                episode_completed = float(final_state.get("completed_orders", 0))
                episode_collision_count = float(final_state.get("collisions_total", 0))

                episode_rewards.append(episode_reward_sum)
                episode_completed_orders.append(episode_completed)
                episode_collisions.append(episode_collision_count)

                run_metrics_service.add_metric_points(
                    db,
                    db_run.id,
                    [
                        {"metric_name": "episode_reward", "x": episode_index, "y": episode_reward_sum},
                        {"metric_name": "loss", "x": episode_index, "y": float(losses[-1]) if losses else 0.0},
                        {"metric_name": "epsilon", "x": episode_index, "y": 0.0},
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
            num_eval_episodes = int(evaluation_config.get("num_eval_episodes", 5))

            eval_rewards, eval_completed_orders, eval_collisions = run_policy_evaluation(
                env=eval_env,
                num_eval_episodes=num_eval_episodes,
                action_selector=lambda observations, global_state: agent.select_action_strings(
                    observations_dict=observations,
                    global_state=global_state,
                    deterministic=deterministic,
                ),
            )

            evaluation_summary = build_evaluation_summary(
                evaluation_config=evaluation_config,
                episode_rewards=eval_rewards,
                completed_orders=eval_completed_orders,
                collisions=eval_collisions,
            )

            summary_json = build_training_summary(
                algorithm="mappo",
                episodes_completed=num_episodes,
                episode_rewards=episode_rewards,
                episode_completed_orders=episode_completed_orders,
                episode_collisions=episode_collisions,
                losses=losses,
                final_epsilon=0.0,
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