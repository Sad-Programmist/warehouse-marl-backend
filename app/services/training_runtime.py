import threading
from typing import Optional


class TrainingRuntimeState:
    def __init__(self):
        self._lock = threading.Lock()

        self.thread: Optional[threading.Thread] = None
        self.stop_event = threading.Event()

        self.is_training: bool = False
        self.algorithm: Optional[str] = None
        self.run_id: Optional[int] = None
        self.current_episode: int = 0
        self.current_step: int = 0
        self.message: str = ""

    def start(self, algorithm: str, run_id: int) -> bool:
        with self._lock:
            if self.is_training:
                return False

            self.stop_event.clear()
            self.is_training = True
            self.algorithm = algorithm
            self.run_id = run_id
            self.current_episode = 0
            self.current_step = 0
            self.message = "Training started"

            return True

    def set_thread(self, thread: threading.Thread) -> None:
        with self._lock:
            self.thread = thread

    def update_progress(self, current_episode: int, current_step: int, message: str = "") -> None:
        with self._lock:
            self.current_episode = current_episode
            self.current_step = current_step

            if message:
                self.message = message

    def request_stop(self) -> None:
        with self._lock:
            self.stop_event.set()
            self.message = "Stop requested"

    def finish(self, message: str = "Training finished") -> None:
        with self._lock:
            self.is_training = False
            self.algorithm = None
            self.run_id = None
            self.thread = None
            self.stop_event.clear()
            self.message = message

    def status_dict(self):
        with self._lock:
            return {
                "is_training": self.is_training,
                "algorithm": self.algorithm,
                "run_id": self.run_id,
                "current_episode": self.current_episode,
                "current_step": self.current_step,
                "message": self.message,
            }


training_runtime = TrainingRuntimeState()