ACTION_TO_INDEX = {
    "up": 0,
    "down": 1,
    "left": 2,
    "right": 3,
    "pick": 4,
    "drop": 5,
    "wait": 6,
}

INDEX_TO_ACTION = {index: action for action, index in ACTION_TO_INDEX.items()}

NUM_ACTIONS = len(ACTION_TO_INDEX)