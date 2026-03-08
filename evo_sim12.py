# evo_sim11.py  (C option: role-split population + comms log + social<->coordination + anti-spam)
import random
import json
import math
from dataclasses import dataclass, asdict, field
from typing import Dict, List, Tuple, Optional

# ============================================================
# CONFIG
# ============================================================

N_AGENTS = 200

ROLES = ["scout", "gatherer", "builder", "caregiver", "coordinator"]

# Action space (keep small and interpretable)
ACTIONS = [
    "water", "food", "rest", "warmth", "shade", "heal",
    "explore", "gather", "craft", "build",
    "communicate", "socialize"
]

# World resources (nodes = environment availability, stock = communal storage)
DEFAULT_WORLD_NODES = {"water": 220, "food": 200, "wood": 180, "stone": 170, "cave": 130}
DEFAULT_WORLD_STOCK = {"wood": 0, "stone": 0, "food": 0, "water": 0}

# Communal build costs
COMMUNAL_FIRE_COST = {"wood": 35, "stone": 10}
COMMUNAL_SHELTER_COST = {"wood": 70, "stone": 35}   # cave may reduce later
COMMUNAL_STORAGE_COST = {"wood": 55, "stone": 25}

# Decay / spoilage
DECAY_NO_STORAGE_FOOD = 0.12
DECAY_NO_STORAGE_WATER = 0.07
DECAY_WITH_STORAGE_FOOD = 0.03
DECAY_WITH_STORAGE_WATER = 0.015

# Social dynamics
SOCIAL_DECAY = 0.06
SOCIAL_GAIN_SOCIALIZE = 0.22
SOCIAL_GAIN_COMM = 0.07
SOCIAL_MORALE_BOOST = 3
SOCIAL_MORALE_PENALTY = 2

# Injury/danger
BASE_DANGER = 0.10

# Collapse detection
COLLAPSE_ALPHA = 0.25

# Anti-degeneracy (spam)
REPEAT_STREAK_PENALTY = 0.40   # penalty applied to score multiplier after streak threshold
REPEAT_STREAK_THRESHOLD = 3

# Need gating (prevents "heal spam" or "communicate spam")
HEAL_HEALTH_THRESHOLD = 65
COMM_COOLDOWN = 2  # at least X days between high-impact communications per agent

# Evolution
GENERATIONS = 45
POP_SIZE = 80
ELITE_K = 10
EVAL_DAYS = 140
MASTER_SEED = 7

# Champion run
CHAMP_DAYS = 220
CHAMP_SEED = 7

# Fitness weights (tune scientifically, keep interpretable)
FIT_ALIVE_DAYS = 1.0
FIT_TECH = 120.0
FIT_NEED_SEVERITY = 0.35
FIT_EXTINCTION = 550.0
FIT_COLLAPSE = 35.0
FIT_BOARD_USE = 0.20
FIT_REPEAT_SPAM = 0.25

# ============================================================
# STATE
# ============================================================

@dataclass
class AgentState:
    id: int
    role: str
    day: int = 0

    health: int = 100
    energy: int = 70
    hunger: int = 30  # 0 good, 120 death
    thirst: int = 30  # 0 good, 120 death
    temperature: float = 20.0
    morale: int = 50

    wood: int = 0
    stone: int = 0
    food_store: int = 0
    water_store: int = 0

    known_water: int = 0
    known_food: int = 0
    known_cave: int = 0
    known_wood: int = 0
    known_stone: int = 0

    has_tool: bool = False

    social_sat: float = 0.45  # 0..1
    alive: bool = True

    # anti-spam
    last_action: Optional[str] = None
    streak: int = 0
    last_comm_day: int = -999


@dataclass
class EnvState:
    season: int = 0
    day_temp_base: float = 18.0
    night_cold: float = -8.0
    danger_level: float = BASE_DANGER
    discovery_bias: float = 1.0


@dataclass
class WorldState:
    day: int = 0
    env: EnvState = field(default_factory=EnvState)

    stock: Dict[str, int] = field(default_factory=lambda: dict(DEFAULT_WORLD_STOCK))
    nodes: Dict[str, int] = field(default_factory=lambda: dict(DEFAULT_WORLD_NODES))

    communal_fire: bool = False
    communal_shelter: bool = False
    communal_storage: bool = False

    first_build_day: Dict[str, Optional[int]] = field(default_factory=lambda: {
        "communal_fire": None,
        "communal_shelter": None,
        "communal_storage": None,
    })

    # numeric "message board" (signals)
    msg_board: Dict[str, float] = field(default_factory=lambda: {
        "need_water": 0.0,
        "need_food": 0.0,
        "need_help": 0.0,
        "found_water": 0.0,
        "found_food": 0.0,
        "found_wood": 0.0,
        "found_stone": 0.0,
        "call_build": 0.0,
        "call_explore": 0.0,
        "call_gather": 0.0,
    })


# ============================================================
# HELPERS
# ============================================================

def _clip01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)

def _clamp_int(x: int, lo: int, hi: int) -> int:
    return lo if x < lo else (hi if x > hi else x)

def _role_onehot(role: str) -> List[float]:
    return [1.0 if role == r else 0.0 for r in ROLES]

def _soft_decay_board(board: Dict[str, float], k: float = 0.60):
    # Decay old signals each day so spamming doesn't accumulate forever
    for key in list(board.keys()):
        board[key] *= k
        if abs(board[key]) < 1e-6:
            board[key] = 0.0


# ============================================================
# ROLE-SPLIT: bias/mask to encourage division of labor (C option)
# ============================================================

# Multipliers applied to brain scores before argmax (soft preference)
ROLE_ACTION_BIAS: Dict[str, Dict[str, float]] = {
    "scout": {
        "explore": 1.55, "communicate": 1.20, "gather": 0.85, "build": 0.70, "craft": 0.85
    },
    "gatherer": {
        "gather": 1.55, "communicate": 1.05, "explore": 0.85, "build": 0.80, "craft": 1.10
    },
    "builder": {
        "build": 1.70, "craft": 1.10, "gather": 1.05, "communicate": 1.10, "explore": 0.70
    },
    "caregiver": {
        "heal": 1.60, "rest": 1.15, "communicate": 1.05, "gather": 0.85, "explore": 0.70
    },
    "coordinator": {
        "communicate": 1.60, "socialize": 1.25, "build": 1.05, "explore": 1.05, "gather": 1.05
    },
}

# Hard-ish gating (not absolute ban; we apply strong penalty multiplier)
ROLE_ACTION_MASK: Dict[str, Dict[str, float]] = {
    "scout": {"build": 0.55},
    "gatherer": {"build": 0.75},
    "builder": {"explore": 0.55},
    "caregiver": {"build": 0.70, "explore": 0.60},
    "coordinator": {},  # can do all
}


# ============================================================
# FEATURES (Brain input)
# ============================================================

def featurize(agent: AgentState, world: WorldState, alive_ratio: float) -> List[float]:
    def n(x, lo, hi):
        if hi == lo:
            return 0.0
        return (x - lo) / (hi - lo)

    eps = 1e-6
    alive_est = N_AGENTS * alive_ratio + eps
    food_pc = world.stock["food"] / alive_est
    water_pc = world.stock["water"] / alive_est

    # normalize board to [0..1] via tanh-ish squashing
    def s(v: float, scale: float = 50.0) -> float:
        return _clip01(0.5 + 0.5 * math.tanh(v / scale))

    feats = [
        1.0,
        n(agent.health, 0, 100),
        n(agent.energy, 0, 100),
        n(agent.hunger, 0, 120),
        n(agent.thirst, 0, 120),
        n(agent.temperature, -20, 45),
        n(agent.morale, 0, 100),

        n(agent.wood, 0, 12),
        n(agent.stone, 0, 12),
        n(agent.food_store, 0, 10),
        n(agent.water_store, 0, 10),

        1.0 if agent.has_tool else 0.0,

        n(agent.known_water, 0, 12),
        n(agent.known_food, 0, 12),
        n(agent.known_cave, 0, 8),
        n(agent.known_wood, 0, 12),
        n(agent.known_stone, 0, 12),

        _clip01(agent.social_sat),
        _clip01(alive_ratio),

        _clip01(food_pc / 3.0),
        _clip01(water_pc / 3.0),

        1.0 if world.communal_fire else 0.0,
        1.0 if world.communal_shelter else 0.0,
        1.0 if world.communal_storage else 0.0,

        n(world.env.season, 0, 3),

        # Message board signals (squashed)
        s(world.msg_board["need_water"]),
        s(world.msg_board["need_food"]),
        s(world.msg_board["call_build"]),
        s(world.msg_board["call_explore"]),
        s(world.msg_board["call_gather"]),
        s(world.msg_board["found_water"]),
        s(world.msg_board["found_food"]),
        s(world.msg_board["found_wood"]),
        s(world.msg_board["found_stone"]),
    ]

    feats.extend(_role_onehot(agent.role))
    return feats


# Initialize feature dim safely
FEATURE_DIM = len(featurize(AgentState(id=0, role="scout"), WorldState(), 1.0))


# ============================================================
# LINEAR BRAIN
# ============================================================

class LinearBrain:
    def __init__(self, W: List[List[float]]):
        self.W = W  # shape: [len(ACTIONS)][FEATURE_DIM]

    def scores(self, x: List[float]) -> List[float]:
        out = []
        for i in range(len(ACTIONS)):
            s = 0.0
            wi = self.W[i]
            for j in range(FEATURE_DIM):
                s += wi[j] * x[j]
            out.append(s)
        return out

    def act(self, agent: AgentState, world: WorldState, alive_ratio: float) -> Tuple[str, List[float], List[float]]:
        x = featurize(agent, world, alive_ratio)
        sc = self.scores(x)

        # --- role bias & mask (C option) ---
        bias = ROLE_ACTION_BIAS.get(agent.role, {})
        mask = ROLE_ACTION_MASK.get(agent.role, {})

        # --- anti-spam ---
        def spam_mult(action: str) -> float:
            if agent.last_action == action and agent.streak >= REPEAT_STREAK_THRESHOLD:
                return 1.0 - REPEAT_STREAK_PENALTY
            return 1.0

        # --- need gating ---
        def gate_mult(action: str) -> float:
            # discourage heal when healthy
            if action == "heal" and agent.health >= HEAL_HEALTH_THRESHOLD:
                return 0.35
            # discourage communicate too frequently
            if action == "communicate":
                if (agent.day - agent.last_comm_day) < COMM_COOLDOWN:
                    return 0.35
            return 1.0

        best_i = 0
        best_v = -1e18
        for i, base in enumerate(sc):
            a = ACTIONS[i]
            m = 1.0
            m *= bias.get(a, 1.0)
            m *= mask.get(a, 1.0)
            m *= spam_mult(a)
            m *= gate_mult(a)
            v = base * m
            if v > best_v:
                best_v = v
                best_i = i

        return ACTIONS[best_i], [float(s) for s in sc], [float(v) for v in x]


def random_brain(rng: random.Random, sigma: float = 0.45) -> LinearBrain:
    W = []
    for _ in range(len(ACTIONS)):
        W.append([rng.gauss(0, sigma) for _ in range(FEATURE_DIM)])
    return LinearBrain(W)


def mutate(br: LinearBrain, rng: random.Random, rate: float = 0.10, sigma: float = 0.25) -> LinearBrain:
    newW = []
    for i in range(len(ACTIONS)):
        row = []
        for j in range(FEATURE_DIM):
            w = br.W[i][j]
            if rng.random() < rate:
                w += rng.gauss(0, sigma)
            row.append(w)
        newW.append(row)
    return LinearBrain(newW)


def crossover(a: LinearBrain, b: LinearBrain, rng: random.Random) -> LinearBrain:
    W = []
    for i in range(len(ACTIONS)):
        row = []
        for j in range(FEATURE_DIM):
            row.append(a.W[i][j] if rng.random() < 0.5 else b.W[i][j])
        W.append(row)
    return LinearBrain(W)


# ============================================================
# WORLD SIM
# ============================================================

class EvoWorld:
    def __init__(self, seed: int = 7):
        self.rng = random.Random(seed)
        self.world = WorldState()
        self.agents: List[AgentState] = []
        self.reset()

    def reset(self):
        self.world = WorldState()
        self.world.nodes = dict(DEFAULT_WORLD_NODES)
        self.world.stock = dict(DEFAULT_WORLD_STOCK)

        # distribute roles evenly
        per_role = N_AGENTS // len(ROLES)
        roles = []
        for r in ROLES:
            roles.extend([r] * per_role)
        # if N_AGENTS not divisible, fill remainder
        while len(roles) < N_AGENTS:
            roles.append(self.rng.choice(ROLES))
        self.rng.shuffle(roles)

        self.agents = [AgentState(id=i, role=roles[i]) for i in range(N_AGENTS)]
        self._seasonal_update()

    def alive_agents(self) -> List[AgentState]:
        return [a for a in self.agents if a.alive]

    def _seasonal_update(self):
        d = self.world.day
        self.world.env.season = (d // 75) % 4
        if self.world.env.season == 0:
            self.world.env.day_temp_base = 18; self.world.env.night_cold = -2
        elif self.world.env.season == 1:
            self.world.env.day_temp_base = 28; self.world.env.night_cold = 10
        elif self.world.env.season == 2:
            self.world.env.day_temp_base = 16; self.world.env.night_cold = -4
        else:
            self.world.env.day_temp_base = 6; self.world.env.night_cold = -12

        self.world.env.danger_level = 0.12 if self.world.env.season == 3 else BASE_DANGER

    def _world_decay(self):
        if self.world.communal_storage:
            fdec = DECAY_WITH_STORAGE_FOOD
            wdec = DECAY_WITH_STORAGE_WATER
        else:
            fdec = DECAY_NO_STORAGE_FOOD
            wdec = DECAY_NO_STORAGE_WATER

        if self.world.stock["food"] > 0:
            lost = max(0, int(self.world.stock["food"] * fdec))
            self.world.stock["food"] -= lost
        if self.world.stock["water"] > 0:
            lost = max(0, int(self.world.stock["water"] * wdec))
            self.world.stock["water"] -= lost

        for k in self.world.stock:
            self.world.stock[k] = max(0, self.world.stock[k])

    def _apply_daily_needs(self, a: AgentState):
        a.hunger += 5
        a.thirst += 6
        a.energy -= 4

        # social decay
        a.social_sat = max(0.0, a.social_sat - SOCIAL_DECAY)

        # temperature dynamics
        day_variation = self.rng.uniform(-3, 3)
        target_temp = self.world.env.day_temp_base + day_variation
        reg_penalty = 1.0 + (0.5 if a.energy < 20 else 0.0)

        if self.world.communal_shelter:
            target_temp = (a.temperature * 0.6) + (target_temp * 0.4)
        a.temperature += (target_temp - a.temperature) * (0.35 / reg_penalty)

        night_hit = self.world.env.night_cold
        if self.world.communal_fire:
            night_hit += 7
        if self.world.communal_shelter:
            night_hit += 5
        a.temperature += (night_hit - a.temperature) * 0.15

        # penalties
        if a.temperature < 0:
            a.health -= 3; a.morale -= 2; a.energy -= 2
        if a.temperature > 38:
            a.health -= 2; a.morale -= 1; a.thirst += 2

        if a.hunger >= 90:
            a.health -= 2; a.morale -= 2
        if a.thirst >= 90:
            a.health -= 3; a.morale -= 3

        if a.social_sat < 0.25:
            a.morale -= SOCIAL_MORALE_PENALTY
        elif a.social_sat > 0.70:
            a.morale += SOCIAL_MORALE_BOOST

        # clamp
        a.energy = _clamp_int(a.energy, 0, 100)
        a.health = _clamp_int(a.health, 0, 100)
        a.morale = _clamp_int(a.morale, 0, 100)
        a.hunger = max(0, a.hunger)
        a.thirst = max(0, a.thirst)

    def _death_check(self, a: AgentState):
        if a.health <= 0 or a.hunger >= 120 or a.thirst >= 120:
            a.alive = False

    def _maybe_build_communal(self, which: str, events: List[str]) -> bool:
        if which == "communal_fire":
            if self.world.communal_fire:
                return False
            cost = COMMUNAL_FIRE_COST
        elif which == "communal_shelter":
            if self.world.communal_shelter:
                return False
            cost = COMMUNAL_SHELTER_COST
        elif which == "communal_storage":
            if self.world.communal_storage:
                return False
            cost = COMMUNAL_STORAGE_COST
        else:
            return False

        if self.world.stock["wood"] >= cost["wood"] and self.world.stock["stone"] >= cost["stone"]:
            self.world.stock["wood"] -= cost["wood"]
            self.world.stock["stone"] -= cost["stone"]
            setattr(self.world, which, True)
            if self.world.first_build_day.get(which) is None:
                self.world.first_build_day[which] = self.world.day
            events.append(f"built_{which}")
            return True

        events.append(f"build_failed_{which}")
        return False

    # ========================================================
    # MAIN per-agent action step
    # ========================================================
    def step_agent(
        self,
        a: AgentState,
        action: str,
        msg_out: Optional[object] = None
    ) -> Tuple[float, Dict]:
        info = {"action": action, "events": []}
        reward_debug = 0.0

        if not a.alive:
            return reward_debug, info

        # update streak
        if a.last_action == action:
            a.streak += 1
        else:
            a.last_action = action
            a.streak = 1

        # helpers
        def comm_strength() -> float:
            # comm effectiveness depends on social satisfaction
            return 0.4 + 0.6 * _clip01(a.social_sat)

        def post_msg(msg_type: str, value: float, content: str):
            # numeric board
            self.world.msg_board[msg_type] = self.world.msg_board.get(msg_type, 0.0) + value
            # log (text) to messages_log.jsonl
            if msg_out is not None:
                msg_out.write(json.dumps({
                    "day": self.world.day,
                    "agent_id": a.id,
                    "role": a.role,
                    "type": msg_type,
                    "value": float(value),
                    "content": content,
                    "social_sat": float(a.social_sat),
                }, ensure_ascii=False) + "\n")

        # --- action handlers ---
        if action == "water":
            if a.water_store > 0:
                a.water_store -= 1
                a.thirst -= 35
                a.energy -= 2
            else:
                if self.world.stock["water"] > 0:
                    self.world.stock["water"] -= 1
                    a.thirst -= 30
                    a.energy -= 3
                    info["events"].append("took_communal_water")
                else:
                    a.energy -= 2
                    a.morale -= 1
                    # ask for water
                    post_msg("need_water", 1.2 * comm_strength(), "Need water urgently!")

        elif action == "food":
            if a.food_store > 0:
                a.food_store -= 1
                a.hunger -= 35
                a.energy -= 3
            else:
                if self.world.stock["food"] > 0:
                    self.world.stock["food"] -= 1
                    a.hunger -= 30
                    a.energy -= 4
                    info["events"].append("took_communal_food")
                else:
                    a.energy -= 2
                    a.morale -= 1
                    post_msg("need_food", 1.1 * comm_strength(), "Need food urgently!")

        elif action == "rest":
            gain = 26 + (6 if self.world.communal_shelter else 0) + (4 if self.world.communal_fire else 0)
            a.energy += gain
            a.hunger += 3
            a.thirst += 3
            a.morale += 1

        elif action == "warmth":
            a.temperature += 4
            a.energy -= 2

        elif action == "shade":
            a.temperature -= 4
            a.energy -= 2

        elif action == "heal":
            # gate: if too healthy, reduced impact
            if a.health >= HEAL_HEALTH_THRESHOLD:
                a.energy -= 4
                a.morale -= 1
                info["events"].append("heal_wasted")
            else:
                if a.energy >= 10:
                    a.health += 10
                    a.energy -= 8
                else:
                    a.health += 4
                    a.energy -= 2
                info["events"].append("healed")

        elif action == "socialize":
            a.energy -= 3
            a.hunger += 1
            a.thirst += 1
            a.social_sat = min(1.0, a.social_sat + SOCIAL_GAIN_SOCIALIZE)
            a.morale += 2
            info["events"].append("socialized")
            # light coordination boost
            post_msg("need_help", 0.35 * comm_strength(), "Group check-in / morale boost.")

        elif action == "communicate":
            # cooldown marking
            a.last_comm_day = a.day

            a.energy -= 2
            a.hunger += 1
            a.thirst += 1
            a.social_sat = min(1.0, a.social_sat + SOCIAL_GAIN_COMM)

            # role-aware messaging
            cs = comm_strength()

            # urgent needs first
            if a.thirst > 75:
                post_msg("need_water", 2.2 * cs, "I am dehydrated. Need water supply.")
            if a.hunger > 75:
                post_msg("need_food", 1.9 * cs, "I am starving. Need food supply.")

            # scouts push exploration calls & discoveries
            if a.role == "scout":
                post_msg("call_explore", 1.4 * cs, "Scouting: request more exploration.")
                # share if knows something
                if a.known_water > 0:
                    post_msg("found_water", 0.9 * cs, "Found potential water area.")
                if a.known_food > 0:
                    post_msg("found_food", 0.8 * cs, "Found potential food patch.")
                if a.known_wood > 0:
                    post_msg("found_wood", 0.7 * cs, "Found wood area.")
                if a.known_stone > 0:
                    post_msg("found_stone", 0.7 * cs, "Found stone area.")

            # gatherers push gather calls when board signals show need
            elif a.role == "gatherer":
                post_msg("call_gather", 1.2 * cs, "Gathering: request coordinated harvesting.")

            # builders push build calls if stock is sufficient-ish
            elif a.role == "builder":
                post_msg("call_build", 1.6 * cs, "Builders: request resources for communal structures.")

            # coordinators aggregate and broadcast
            elif a.role == "coordinator":
                # broadcast based on board state (meta)
                nw = self.world.msg_board["need_water"]
                nf = self.world.msg_board["need_food"]
                if nw > nf:
                    post_msg("call_gather", 1.5 * cs, "Priority: water gathering & distribution.")
                else:
                    post_msg("call_gather", 1.5 * cs, "Priority: food gathering & distribution.")
                post_msg("call_build", 0.9 * cs, "If resources allow, start communal build.")

            info["events"].append("communicated")

        elif action == "explore":
            a.energy -= 9
            a.hunger += 2
            a.thirst += 2

            injury_chance = self.world.env.danger_level + (0.06 if a.energy < 25 else 0.0)
            if self.rng.random() < injury_chance:
                dmg = self.rng.randint(4, 12)
                a.health -= dmg
                a.morale -= 3
                info["events"].append(f"injury_{dmg}")

            # discoveries increase personal "known" and slightly expand world nodes
            disc_roll = self.rng.random() * self.world.env.discovery_bias
            found = "nothing"
            if disc_roll < 0.22:
                a.known_water += 1
                self.world.nodes["water"] += 1
                found = "water_source"
            elif disc_roll < 0.44:
                a.known_food += 1
                self.world.nodes["food"] += 1
                found = "food_patch"
            elif disc_roll < 0.60:
                a.known_wood += 1
                self.world.nodes["wood"] += 1
                found = "wood_area"
            elif disc_roll < 0.75:
                a.known_stone += 1
                self.world.nodes["stone"] += 1
                found = "stone_area"
            elif disc_roll < 0.82:
                a.known_cave += 1
                self.world.nodes["cave"] += 1
                found = "cave"
            info["events"].append(f"found_{found}")

            # scouts announce discoveries more
            if found != "nothing":
                if found == "water_source":
                    self.world.msg_board["found_water"] += 1.0 * comm_strength()
                elif found == "food_patch":
                    self.world.msg_board["found_food"] += 0.9 * comm_strength()
                elif found == "wood_area":
                    self.world.msg_board["found_wood"] += 0.8 * comm_strength()
                elif found == "stone_area":
                    self.world.msg_board["found_stone"] += 0.8 * comm_strength()

        elif action == "gather":
            a.energy -= 6
            a.hunger += 1
            a.thirst += 1

            if a.known_wood + a.known_stone + a.known_food + a.known_water == 0:
                info["events"].append("no_known_sources")
                # if gatherer, ask scouts to explore
                if a.role in ("gatherer", "builder"):
                    self.world.msg_board["call_explore"] += 0.7 * comm_strength()
            else:
                # choose based on needs + board signals
                pool = []
                # board-weighted urgency
                need_w = self.world.msg_board["need_water"]
                need_f = self.world.msg_board["need_food"]
                call_g = self.world.msg_board["call_gather"]

                if (a.thirst > 60 or need_w > 10) and a.known_water > 0 and self.world.nodes["water"] > 0:
                    pool += ["water"] * (5 + int(min(3, need_w / 20)))
                if (a.hunger > 60 or need_f > 10) and a.known_food > 0 and self.world.nodes["food"] > 0:
                    pool += ["food"] * (5 + int(min(3, need_f / 20)))
                if a.known_wood > 0 and self.world.nodes["wood"] > 0:
                    pool += ["wood"] * (2 + int(min(2, call_g / 40)))
                if a.known_stone > 0 and self.world.nodes["stone"] > 0:
                    pool += ["stone"] * (2 + int(min(2, call_g / 40)))

                choice = self.rng.choice(pool) if pool else "wood"
                tool_bonus = 1 if a.has_tool else 0

                # harvest from world nodes
                def harvest(res: str, base_min: int, base_max: int):
                    if self.world.nodes.get(res, 0) <= 0:
                        return 0
                    amt = self.rng.randint(base_min, base_max) + tool_bonus
                    # nodes consumption (soft)
                    self.world.nodes[res] = max(0, self.world.nodes[res] - max(1, amt // 2))
                    return amt

                if choice == "water":
                    amt = harvest("water", 1, 2)
                    a.water_store += amt
                    info["events"].append(f"gathered_water_{amt}")
                elif choice == "food":
                    amt = harvest("food", 1, 2)
                    a.food_store += amt
                    info["events"].append(f"gathered_food_{amt}")
                elif choice == "wood":
                    amt = harvest("wood", 1, 2)
                    a.wood += amt
                    info["events"].append(f"gathered_wood_{amt}")
                else:
                    amt = harvest("stone", 1, 2)
                    a.stone += amt
                    info["events"].append(f"gathered_stone_{amt}")

                # injury chance
                injury_chance = 0.06 if not a.has_tool else 0.03
                if self.rng.random() < injury_chance:
                    dmg = self.rng.randint(2, 8)
                    a.health -= dmg
                    info["events"].append(f"gather_injury_{dmg}")

                # donate excess to communal stock (encourages civilization)
                donate_food = max(0, a.food_store - 2)
                donate_water = max(0, a.water_store - 2)
                donate_wood = max(0, a.wood - 3)
                donate_stone = max(0, a.stone - 3)

                if donate_food:
                    a.food_store -= donate_food
                    self.world.stock["food"] += donate_food
                    info["events"].append(f"donated_food_{donate_food}")
                if donate_water:
                    a.water_store -= donate_water
                    self.world.stock["water"] += donate_water
                    info["events"].append(f"donated_water_{donate_water}")
                if donate_wood:
                    a.wood -= donate_wood
                    self.world.stock["wood"] += donate_wood
                    info["events"].append(f"donated_wood_{donate_wood}")
                if donate_stone:
                    a.stone -= donate_stone
                    self.world.stock["stone"] += donate_stone
                    info["events"].append(f"donated_stone_{donate_stone}")

        elif action == "craft":
            a.energy -= 5
            if (not a.has_tool) and a.wood >= 2 and a.stone >= 1:
                a.wood -= 2
                a.stone -= 1
                a.has_tool = True
                a.morale += 2
                info["events"].append("crafted_tool")
            else:
                # builders convert private mats into communal stock (organization)
                conv_wood = min(a.wood, 2)
                conv_stone = min(a.stone, 2)
                if conv_wood or conv_stone:
                    a.wood -= conv_wood
                    a.stone -= conv_stone
                    self.world.stock["wood"] += conv_wood
                    self.world.stock["stone"] += conv_stone
                    info["events"].append(f"organized_to_communal_{conv_wood}_{conv_stone}")
                else:
                    info["events"].append("craft_failed")

        elif action == "build":
            a.energy -= 7
            # prioritize communal progression
            if not self.world.communal_fire:
                self._maybe_build_communal("communal_fire", info["events"])
            elif not self.world.communal_shelter:
                # cave-assisted shortcut: if caves exist, reduce cost
                cave_bonus = 15 if self.world.nodes.get("cave", 0) > 110 else 0
                if cave_bonus:
                    # temporarily lower cost by making stock requirement easier
                    need_w = max(0, COMMUNAL_SHELTER_COST["wood"] - cave_bonus)
                    need_s = max(0, COMMUNAL_SHELTER_COST["stone"] - cave_bonus // 2)
                    if self.world.stock["wood"] >= need_w and self.world.stock["stone"] >= need_s:
                        self.world.stock["wood"] -= need_w
                        self.world.stock["stone"] -= need_s
                        self.world.communal_shelter = True
                        if self.world.first_build_day["communal_shelter"] is None:
                            self.world.first_build_day["communal_shelter"] = self.world.day
                        info["events"].append("built_communal_shelter_via_cave_bonus")
                    else:
                        info["events"].append("build_failed_communal_shelter")
                else:
                    self._maybe_build_communal("communal_shelter", info["events"])
            elif not self.world.communal_storage:
                self._maybe_build_communal("communal_storage", info["events"])
            else:
                info["events"].append("nothing_to_build")

        else:
            info["events"].append("unknown_action")

        # clamp
        a.hunger = max(0, a.hunger)
        a.thirst = max(0, a.thirst)
        a.health = _clamp_int(a.health, 0, 100)
        a.energy = _clamp_int(a.energy, 0, 100)
        a.morale = _clamp_int(a.morale, 0, 100)

        # daily needs + death
        self._apply_daily_needs(a)
        self._death_check(a)

        a.day += 1
        return reward_debug, info

    def step_day(self):
        self._seasonal_update()
        self._world_decay()
        _soft_decay_board(self.world.msg_board, k=0.62)  # important for anti-spam
        self.world.day += 1


# ============================================================
# FITNESS / EVALUATION
# ============================================================

def evaluate_population(
    brain: LinearBrain,
    days: int,
    seed: int,
    sim_log_path: Optional[str] = None,
    msg_log_path: Optional[str] = None,
) -> Tuple[float, Dict]:
    sim = EvoWorld(seed=seed)
    sim.reset()

    total_alive_days = 0.0
    need_severity_sum = 0.0
    collapse_events = 0
    repeat_spam_sum = 0.0
    board_use_sum = 0.0

    prev_alive = N_AGENTS

    # tech tracking
    built_any = {"communal_fire": 0, "communal_shelter": 0, "communal_storage": 0}

    # logs
    fout = open(sim_log_path, "w", encoding="utf-8") if sim_log_path else None
    mout = open(msg_log_path, "w", encoding="utf-8") if msg_log_path else None

    for _t in range(days):
        alive_list = sim.alive_agents()
        alive = len(alive_list)
        alive_ratio = alive / float(N_AGENTS)

        total_alive_days += alive

        if sim.world.day > 0 and prev_alive > 0:
            drop = prev_alive - alive
            if (drop / float(prev_alive)) >= COLLAPSE_ALPHA:
                collapse_events += 1
        prev_alive = alive

        if alive == 0:
            break

        # need severity (population mean)
        avg_h = sum(a.hunger for a in alive_list) / alive
        avg_t = sum(a.thirst for a in alive_list) / alive
        need_severity_sum += (avg_h / 120.0) + (avg_t / 120.0)

        # board use proxy: strong signals should correspond to productive actions; we count signal magnitude
        board_mag = (
            abs(sim.world.msg_board["need_water"]) +
            abs(sim.world.msg_board["need_food"]) +
            abs(sim.world.msg_board["call_build"]) +
            abs(sim.world.msg_board["call_explore"]) +
            abs(sim.world.msg_board["call_gather"])
        )
        board_use_sum += min(50.0, board_mag)  # cap

        # per-day action counts
        action_counts = {k: 0 for k in ACTIONS}
        role_counts = {r: 0 for r in ROLES}
        role_action_counts = {r: {k: 0 for k in ACTIONS} for r in ROLES}

        for a in alive_list:
            role_counts[a.role] += 1

            act, scores, x = brain.act(a, sim.world, alive_ratio)
            action_counts[act] += 1
            role_action_counts[a.role][act] += 1

            # repeat spam metric
            if a.last_action == act and a.streak >= REPEAT_STREAK_THRESHOLD:
                repeat_spam_sum += 1.0

            r, info = sim.step_agent(a, act, msg_out=mout)

            built_any["communal_fire"] = 1 if sim.world.communal_fire else built_any["communal_fire"]
            built_any["communal_shelter"] = 1 if sim.world.communal_shelter else built_any["communal_shelter"]
            built_any["communal_storage"] = 1 if sim.world.communal_storage else built_any["communal_storage"]

            if fout:
                fout.write(json.dumps({
                    "day": sim.world.day,
                    "agent_id": a.id,
                    "role": a.role,
                    "action": act,
                    "info": info,
                    "agent_state": asdict(a),
                    "world_state": {
                        "stock": dict(sim.world.stock),
                        "nodes": dict(sim.world.nodes),
                        "built": {
                            "communal_fire": sim.world.communal_fire,
                            "communal_shelter": sim.world.communal_shelter,
                            "communal_storage": sim.world.communal_storage,
                        },
                        "first_build_day": dict(sim.world.first_build_day),
                        "season": sim.world.env.season,
                        "msg_board": dict(sim.world.msg_board),
                    },
                    "brain_scores": scores,
                    "brain_input": x,
                }, ensure_ascii=False) + "\n")

        sim.step_day()

        if fout:
            fout.write(json.dumps({
                "day": sim.world.day,
                "type": "day_summary",
                "alive": len(sim.alive_agents()),
                "action_counts": {k: v for k, v in action_counts.items() if v > 0},
                "role_counts": role_counts,
                "role_action_counts": {r: {k: v for k, v in role_action_counts[r].items() if v > 0} for r in ROLES},
                "world_stock": dict(sim.world.stock),
                "world_nodes": dict(sim.world.nodes),
                "built": {
                    "communal_fire": sim.world.communal_fire,
                    "communal_shelter": sim.world.communal_shelter,
                    "communal_storage": sim.world.communal_storage,
                },
                "first_build_day": dict(sim.world.first_build_day),
                "msg_board": dict(sim.world.msg_board),
            }, ensure_ascii=False) + "\n")

    if fout:
        fout.close()
    if mout:
        mout.close()

    final_alive = len(sim.alive_agents())
    extinct = (final_alive == 0)

    tech_score = 0
    tech_score += 1 if sim.world.communal_fire else 0
    tech_score += 2 if sim.world.communal_shelter else 0
    tech_score += 2 if sim.world.communal_storage else 0

    fitness = 0.0
    fitness += FIT_ALIVE_DAYS * total_alive_days
    fitness += FIT_TECH * tech_score
    fitness -= FIT_NEED_SEVERITY * need_severity_sum
    fitness -= FIT_COLLAPSE * collapse_events
    fitness += FIT_BOARD_USE * (board_use_sum / max(1.0, sim.world.day))
    fitness -= FIT_REPEAT_SPAM * (repeat_spam_sum / max(1.0, sim.world.day))
    if extinct:
        fitness -= FIT_EXTINCTION

    summary = {
        "fitness": fitness,
        "days_ran": sim.world.day,
        "final_alive": final_alive,
        "built": dict(built_any),
        "first_build_day": dict(sim.world.first_build_day),
        "collapse_events": collapse_events,
        "fitness_terms": {
            "total_alive_days": total_alive_days,
            "need_severity_sum": round(need_severity_sum, 3),
            "repeat_spam_sum": round(repeat_spam_sum, 1),
            "board_use_avg": round(board_use_sum / max(1.0, sim.world.day), 3),
            "tech_score": tech_score,
        },
        "world_stock": dict(sim.world.stock),
        "world_nodes": dict(sim.world.nodes),
    }
    return fitness, summary


# ============================================================
# EVOLUTION
# ============================================================

def evolve(
    generations: int = GENERATIONS,
    pop_size: int = POP_SIZE,
    elite_k: int = ELITE_K,
    eval_days: int = EVAL_DAYS,
    master_seed: int = MASTER_SEED,
    log_path: str = "evo_evolution_log.jsonl",
    champion_path: str = "champion_brain.json",
):
    rng = random.Random(master_seed)
    pop = [random_brain(rng) for _ in range(pop_size)]

    with open(log_path, "w", encoding="utf-8") as f:
        for gen in range(generations):
            scored = []
            # multiple seeds reduces "luck" sensitivity
            for br in pop:
                seed = rng.randint(0, 10**9)
                fit, summ = evaluate_population(br, days=eval_days, seed=seed, sim_log_path=None, msg_log_path=None)
                scored.append((fit, br, summ))

            scored.sort(key=lambda x: x[0], reverse=True)
            best_fit, best_brain, best_sum = scored[0]

            f.write(json.dumps({
                "generation": gen,
                "best_fitness": best_fit,
                "best_summary": best_sum,
                "elite_fitnesses": [scored[i][0] for i in range(min(elite_k, len(scored)))],
            }, ensure_ascii=False) + "\n")

            print(
                f"[GEN {gen}] best_fit={best_fit:.2f} "
                f"alive={best_sum['final_alive']}/{N_AGENTS} "
                f"built={best_sum['built']} first_build={best_sum['first_build_day']}"
            )

            with open(champion_path, "w", encoding="utf-8") as cf:
                json.dump({"W": best_brain.W, "summary": best_sum}, cf, ensure_ascii=False, indent=2)

            elites = [scored[i][1] for i in range(min(elite_k, len(scored)))]
            next_pop = elites[:]
            while len(next_pop) < pop_size:
                p1 = rng.choice(elites)
                p2 = rng.choice(elites)
                child = crossover(p1, p2, rng)
                child = mutate(child, rng, rate=0.10, sigma=0.25)
                next_pop.append(child)
            pop = next_pop

    print("Evolution done.")
    print("Champion saved:", champion_path)
    print("Evolution log:", log_path)


def run_champion(
    champion_path: str = "champion_brain.json",
    days: int = CHAMP_DAYS,
    seed: int = CHAMP_SEED,
    sim_log_path: str = "champion_run.jsonl",
    msg_log_path: str = "messages_log.jsonl",
):
    with open(champion_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    brain = LinearBrain(data["W"])

    fit, summ = evaluate_population(
        brain,
        days=days,
        seed=seed,
        sim_log_path=sim_log_path,
        msg_log_path=msg_log_path,
    )

    print("=== CHAMPION SUMMARY ===")
    print("fitness:", round(fit, 2))
    print("days_ran:", summ["days_ran"])
    print("final_alive:", summ["final_alive"], "/", N_AGENTS)
    print("built:", summ["built"])
    print("first_build_day:", summ["first_build_day"])
    print("collapse_events:", summ["collapse_events"])
    print("fitness_terms:", summ["fitness_terms"])
    print("world_stock:", summ["world_stock"])
    print("world_nodes:", summ["world_nodes"])
    print("log_written:", sim_log_path)
    print("messages_written:", msg_log_path)


if __name__ == "__main__":
    evolve(
        generations=GENERATIONS,
        pop_size=POP_SIZE,
        elite_k=ELITE_K,
        eval_days=EVAL_DAYS,
        master_seed=MASTER_SEED,
        log_path="evo_evolution_log.jsonl",
        champion_path="champion_brain.json",
    )

    run_champion(
        champion_path="champion_brain.json",
        days=CHAMP_DAYS,
        seed=CHAMP_SEED,
        sim_log_path="champion_run.jsonl",
        msg_log_path="messages_log.jsonl",
    )