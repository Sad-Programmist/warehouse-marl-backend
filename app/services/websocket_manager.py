from typing import Dict, List, Optional, Tuple

from fastapi import WebSocket


ConnectionTarget = Tuple[str, int]


class SimulationWebSocketManager:
    def __init__(self) -> None:
        self.active_connections: Dict[ConnectionTarget, List[WebSocket]] = {}

    async def connect(self, websocket: WebSocket, target_type: str, target_id: int) -> None:
        await websocket.accept()

        key = (target_type, target_id)
        self.active_connections.setdefault(key, []).append(websocket)

    def disconnect(self, websocket: WebSocket) -> None:
        empty_keys = []

        for key, connections in self.active_connections.items():
            if websocket in connections:
                connections.remove(websocket)

            if not connections:
                empty_keys.append(key)

        for key in empty_keys:
            self.active_connections.pop(key, None)

    async def broadcast_json(
        self,
        payload: dict,
        target_type: Optional[str] = None,
        target_id: Optional[int] = None,
    ) -> None:
        if target_type is None or target_id is None:
            targets = list(self.active_connections.keys())
        else:
            targets = [(target_type, target_id)]

        disconnected = []

        for key in targets:
            for websocket in list(self.active_connections.get(key, [])):
                try:
                    await websocket.send_json(payload)
                except Exception:
                    disconnected.append(websocket)

        for websocket in disconnected:
            self.disconnect(websocket)
