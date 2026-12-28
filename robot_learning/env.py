from dataclasses import dataclass
import numpy as np

SIZE = 10
# Commands are local to the robot. Embodiment 1 rotates its local XY axes 90 degrees.
MOVES = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]], dtype=np.int16)
ACTIONS = ("east", "south", "west", "north", "close", "open")
COLORS = np.array([[231, 63, 63], [55, 119, 239], [36, 185, 108], [242, 188, 45], [236, 236, 236]], dtype=np.uint8)
LANGUAGE = tuple(f"Move the {c} block to the {t} target." for c in ("red", "blue") for t in ("green", "yellow"))

@dataclass
class Tabletop:
    embodiment: int = 0

    def reset(self, rng, task=None):
        self.task = int(rng.integers(4) if task is None else task)
        self.obj, self.goal = divmod(self.task, 2)
        points = rng.choice(SIZE * SIZE, size=5, replace=False)
        coords = np.array([(p % SIZE, p // SIZE) for p in points], dtype=np.int16)
        self.blocks = coords[:2].copy()
        self.targets = coords[2:4].copy()
        self.agent = coords[4].copy()
        self.holding = -1
        self.success = False
        return self.observe()

    def camera(self):
        # Five semantic marker positions within each 6x6 tile prevent overlap occlusion.
        image = np.full((SIZE * 6, SIZE * 6, 3), 24, dtype=np.uint8)
        for i, (x, y) in enumerate(np.vstack([self.blocks, self.targets, self.agent])):
            ox, oy = [(0,0),(2,0),(0,2),(2,2),(4,4)][i]
            image[y*6+oy:y*6+oy+2, x*6+ox:x*6+ox+2] = COLORS[i]
        return image

    def observe(self):
        return {"image": self.camera(), "instruction": LANGUAGE[self.task],
                "holding": self.holding, "embodiment": self.embodiment}

    def world_move(self, action):
        return MOVES[(action + self.embodiment) % 4]

    def step(self, action):
        action = int(action)
        if not 0 <= action < len(ACTIONS):
            raise ValueError("invalid action")
        if self.success:
            raise RuntimeError("episode is terminated")
        if action < 4:
            self.agent = np.clip(self.agent + self.world_move(action), 0, SIZE-1)
            if self.holding >= 0:
                self.blocks[self.holding] = self.agent
        elif action == 4 and self.holding == -1:
            for i, xy in enumerate(self.blocks):
                if np.array_equal(xy, self.agent):
                    self.holding = i
                    break
        elif action == 5 and self.holding >= 0:
            dropped = self.holding
            self.holding = -1
            self.success = dropped == self.obj and np.array_equal(self.agent, self.targets[self.goal])
        return self.observe(), self.success

    def expert(self):
        destination = self.targets[self.goal] if self.holding == self.obj else self.blocks[self.obj]
        d = destination - self.agent
        if not np.any(d):
            return 5 if self.holding == self.obj else 4
        # Horizontal first; translate world direction into embodiment-local command.
        direction = 0 if d[0] > 0 else 2 if d[0] < 0 else 1 if d[1] > 0 else 3
        return (direction - self.embodiment) % 4

def extract_features(obs):
    """Image marker extraction + language tokens + gripper state + embodiment token.

    There is no privileged simulator state in this function. The color marker detector
    is deliberately task-specific; this is not a learned vision encoder.
    """
    img = obs["image"]
    xy = []
    for color in COLORS:
        yy, xx = np.where(np.all(img == color, axis=2))
        if not len(xx):
            raise ValueError("missing camera marker")
        xy.append(np.array([xx[0]//6, yy[0]//6], dtype=np.float32))
    obj, goal = divmod(LANGUAGE.index(obs["instruction"]), 2)
    agent = xy[4]
    delta_obj = (xy[obj]-agent)/(SIZE-1)
    delta_goal = (xy[2+goal]-agent)/(SIZE-1)
    held = float(obs["holding"]==obj)
    active = delta_goal if held else delta_obj
    # Active relative displacement is a deterministic inductive bias, not a policy label.
    return np.concatenate([delta_obj, delta_goal, active, [held, float(obs["holding"]>=0)],
                           np.eye(4,dtype=np.float32)[obj*2+goal],
                           np.eye(2,dtype=np.float32)[obs["embodiment"]]]).astype(np.float32)
