class Actions:
    UP = "up"
    DOWN = "down"
    LEFT = "left"
    RIGHT = "right"
    PICK = "pick"
    DROP = "drop"
    WAIT = "wait"

    ALL = [UP, DOWN, LEFT, RIGHT, PICK, DROP, WAIT]

    MOVE_DELTAS = {
        UP: (0, -1),
        DOWN: (0, 1),
        LEFT: (-1, 0),
        RIGHT: (1, 0),
    }