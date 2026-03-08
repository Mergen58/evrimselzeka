# evo_simC_v4.py  (Option C v4: multi-brain groups + robust survival overrides + node economy + message logging)
import random
import json
import math
from dataclasses import dataclass, asdict, field
from typing import Dict, List, Tuple, Optional

# =============================
# CONFIG (v4)
# =============================
ACTIONS = [
    "water", "food", "rest", "warmth", "shade", "heal",
    "explore", "gather", "craft", "build", "socialize", "message"
]

# Population + roles
N_AGENTS = 200
GROUP_NAMES = ["SCOUT", "GATHER", "BUILDER", "CARE"]
N_GROUPS = len(GROUP_NAMES)

# Bootstrap curriculum (very short; realism: initial scouting)
BOOTSTRAP_DAYS = 5
BOOTSTRAP_SCOUT_EXPLORE_FRAC = 0.65  # portion of SCOUT forced to explore early (unless critical needs)

# World resources: "nodes" represent discoverable capacity remaining in the environment
DEFAULT_WORLD_NODES = {
    "water": 220,
    "food": 200,
    "wood": 180,
    "stone": 170,
    "cave": 130,
}

# Shared stock = communal pool (donations + later consumption + building)
DEFAULT_WORLD_STOCK = {"wood": 0, "stone": 0, "food": 0, "water": 0}

# Social + messaging
SOCIAL_DECAY = 0.06
SOCIAL_GAIN = 0.22
SOCIAL_MORALE_BOOST = 2
SOCIAL_MORALE_PENALTY = 2

BOARD_DECAY = 0.60
MSG_COST_ENERGY = 2

# Message board keys (continuous coordination signals)
BOARD_KEYS = [
    "need_water", "need_food", "need_help",
    "found_water", "found_food", "found_wood", "found_stone",
    "call_build", "call_explore", "call_gather"
]

# Communal build costs (from world stock)
COMMUNAL_FIRE_COST = {"wood": 35, "stone": 10}
COMMUNAL_SHELTER_COST = {"wood": 60, "stone": 30}
COMMUNAL_STORAGE_COST = {"wood": 45, "stone": 20}

# Resource decay in stock (spoilage)
DECAY_NO_STORAGE_FOOD = 0.12
DECAY_NO_STORAGE_WATER = 0.07
DECAY_WITH_STORAGE_FOOD = 0.02
DECAY_WITH_STORAGE_WATER = 0.01

# Safety thresholds (hard overrides)
CRIT_THIRST = 90
CRIT_HUNGER = 90
CRIT_ENERGY = 15

# "Pre-critical" (blocks message/socialize if above)
RISKY_THIRST = 70
RISKY_HUNGER = 70
RISKY_ENERGY = 30

# Evolution params
GENERATIONS = 45
POP_SIZE = 90
ELITE_K = 12
EVAL_DAYS = 140
CHAMPION_RUN_DAYS = 220
MASTER_SEED = 7

# Outputs
EVOLUTION_LOG = "evo_evolution_log.jsonl"
CHAMPION_JSON = "champion_brain.json"
CHAMPION_RUN_LOG = "champion_run.jsonl"
MESSAGES_LOG = "messages_log.jsonl"

# Fitness weights (v4: survival dominates; board is small & saturating; punish degeneracy)
FIT_ALIVE_DAYS = 1.0
FIT_TECH = 350.0
FIT_NEED_SEVERITY = 0.60
FIT_COLLAPSE = 70.0
FIT_EXTINCTION = 1200.0

FIT_BOARD_SAT = 0.15     # saturating board benefit (small)
FIT_MSG_SPAM = 0.45      # penalty for message spam
FIT_IDLE_SPAM = 0.25     # penalty for repeated same action per-agent (degenerate collapse)

COLLAPSE_ALPHA = 0.25


# =============================
# STATE
# =============================
@dataclass
class AgentState:
    id: int
    group: int
    day: int = 0
    health: int = 100
    energy: int = 70
    hunger: int = 30
    thirst: int = 30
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
    social_sat: float = 0.45
    alive: bool = True

    # v4: degeneracy tracking
    last_action: str = ""
    same_action_streak: int = 0


@dataclass
class EnvState:
    season: int = 0
    day_temp_base: float = 18.0
    night_cold: float = -8.0
    danger_level: float = 0.10
    discovery_bias: float = 1.0


@dataclass
class WorldState:
    day: int = 0
    env: EnvState = field(default_factory=EnvState)

    nodes: Dict[str, int] = field(default_factory=lambda: dict(DEFAULT_WORLD_NODES))
    stock: Dict[str, int] = field(default_factory=lambda: dict(DEFAULT_WORLD_STOCK))

    communal_fire: bool = False
    communal_shelter: bool = False
    communal_storage: bool = False

    first_build_day: Dict[str, Optional[int]] = field(default_factory=lambda: {
        "communal_fire": None,
        "communal_shelter": None,
        "communal_storage": None,
    })

    msg_board: Dict[str, float] = field(default_factory=lambda: {k: 0.0 for k in BOARD_KEYS})


# =============================
# UTILS
# =============================
def _clip01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)

def _clamp_int(x: int, lo: int, hi: int) -> int:
    return lo if x < lo else (hi if x > hi else x)

def _softsign(x: float) -> float:
    return x / (1.0 + abs(x))

def _risk(agent: AgentState) -> float:
    # normalized survival risk in [0..1+] (used for gating & penalties)
    h = agent.hunger / 120.0
    t = agent.thirst / 120.0
    e = 1.0 - (agent.energy / 100.0)
    # hunger+thirst dominate, energy secondary
    return 0.50 * h + 0.50 * t + 0.20 * max(0.0, e)

def _can_self_drink(agent: AgentState) -> bool:
    return agent.water_store > 0

def _can_self_eat(agent: AgentState) -> bool:
    return agent.food_store > 0


# =============================
# FEATURES (Brain input)
# =============================
def featurize(agent: AgentState, world: WorldState, alive_ratio: float) -> List[float]:
    def n(x, lo, hi):
        if hi == lo:
            return 0.0
        return (x - lo) / (hi - lo)

    # per-cap communal stock signals
    alive_est = max(1.0, N_AGENTS * alive_ratio)
    food_pc = world.stock["food"] / alive_est
    water_pc = world.stock["water"] / alive_est

    # board signals -> [0,1]
    b = world.msg_board
    def b01(key, scale=50.0):
        return 0.5 + 0.5 * _softsign(b.get(key, 0.0) / scale)

    # environment remaining nodes -> [0,1]
    def node01(k, denom):
        return _clip01(world.nodes.get(k, 0) / float(max(1, denom)))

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

        n(agent.known_water, 0, 10),
        n(agent.known_food, 0, 10),
        n(agent.known_cave, 0, 6),
        n(agent.known_wood, 0, 10),
        n(agent.known_stone, 0, 10),

        _clip01(agent.social_sat),
        _clip01(alive_ratio),

        _clip01(food_pc / 3.0),
        _clip01(water_pc / 3.0),

        1.0 if world.communal_fire else 0.0,
        1.0 if world.communal_shelter else 0.0,
        1.0 if world.communal_storage else 0.0,

        n(world.env.season, 0, 3),

        # board signals
        b01("need_water"),
        b01("need_food"),
        b01("need_help"),
        b01("found_water"),
        b01("found_food"),
        b01("found_wood"),
        b01("found_stone"),
        b01("call_build"),
        b01("call_explore"),
        b01("call_gather"),

        # nodes remaining
        node01("water", DEFAULT_WORLD_NODES["water"]),
        node01("food", DEFAULT_WORLD_NODES["food"]),
        node01("wood", DEFAULT_WORLD_NODES["wood"]),
        node01("stone", DEFAULT_WORLD_NODES["stone"]),

        # group id scaled
        n(agent.group, 0, max(1, N_GROUPS - 1)),

        # survival risk signal
        _clip01(_risk(agent)),
    ]
    return feats

FEATURE_DIM = len(featurize(AgentState(id=0, group=0), WorldState(), 1.0))


# =============================
# BRAINS (Option C: GroupBrain)
# =============================
class LinearBrain:
    def __init__(self, W: List[List[float]]):
        self.W = W  # [len(ACTIONS)][FEATURE_DIM]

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
        best_i = 0
        best_v = sc[0]
        for i in range(1, len(sc)):
            if sc[i] > best_v:
                best_v = sc[i]
                best_i = i
        return ACTIONS[best_i], sc, x


class GroupBrain:
    def __init__(self, brains: List[LinearBrain]):
        self.brains = brains

    def act(self, agent: AgentState, world: WorldState, alive_ratio: float):
        return self.brains[agent.group].act(agent, world, alive_ratio)

    def to_json(self):
        return {"groups": [b.W for b in self.brains]}

    @staticmethod
    def from_json(d):
        return GroupBrain([LinearBrain(W) for W in d["groups"]])


def random_group_brain(rng: random.Random, sigma: float = 0.45) -> GroupBrain:
    brains = []
    for _ in range(N_GROUPS):
        W = [[rng.gauss(0, sigma) for _ in range(FEATURE_DIM)] for _ in range(len(ACTIONS))]
        brains.append(LinearBrain(W))
    return GroupBrain(brains)

def mutate_group(br: GroupBrain, rng: random.Random, rate: float = 0.10, sigma: float = 0.22) -> GroupBrain:
    new_brains = []
    for gb in br.brains:
        newW = []
        for i in range(len(ACTIONS)):
            row = []
            for j in range(FEATURE_DIM):
                w = gb.W[i][j]
                if rng.random() < rate:
                    w += rng.gauss(0, sigma)
                row.append(w)
            newW.append(row)
        new_brains.append(LinearBrain(newW))
    return GroupBrain(new_brains)

def crossover_group(a: GroupBrain, b: GroupBrain, rng: random.Random) -> GroupBrain:
    out = []
    for g in range(N_GROUPS):
        Wa = a.brains[g].W
        Wb = b.brains[g].W
        W = []
        for i in range(len(ACTIONS)):
            row = []
            for j in range(FEATURE_DIM):
                row.append(Wa[i][j] if rng.random() < 0.5 else Wb[i][j])
            W.append(row)
        out.append(LinearBrain(W))
    return GroupBrain(out)


# =============================
# WORLD SIM
# =============================
class EvoWorld:
    def __init__(self, seed: int = 7):
        self.rng = random.Random(seed)
        self.world = WorldState()
        self.agents: List[AgentState] = []
        self.reset()

    def reset(self):
        self.world = WorldState()
        self.agents = []
        # assign groups evenly
        for i in range(N_AGENTS):
            g = i % N_GROUPS
            self.agents.append(AgentState(id=i, group=g))
        self._seasonal_update()

    def _seasonal_update(self):
        d = self.world.day
        self.world.env.season = (d // 75) % 4
        if self.world.env.season == 0:
            self.world.env.day_temp_base = 18
            self.world.env.night_cold = -2
        elif self.world.env.season == 1:
            self.world.env.day_temp_base = 28
            self.world.env.night_cold = 10
        elif self.world.env.season == 2:
            self.world.env.day_temp_base = 16
            self.world.env.night_cold = -4
        else:
            self.world.env.day_temp_base = 6
            self.world.env.night_cold = -12
        self.world.env.danger_level = 0.12 if self.world.env.season == 3 else 0.10

    def alive_agents(self) -> List[AgentState]:
        return [a for a in self.agents if a.alive]

    def _apply_daily_needs(self, a: AgentState):
        a.hunger += 5
        a.thirst += 6
        a.energy -= 4

        a.social_sat = max(0.0, a.social_sat - SOCIAL_DECAY)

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

        if a.temperature < 0:
            a.health -= 3
            a.morale -= 2
            a.energy -= 2
        if a.temperature > 38:
            a.health -= 2
            a.morale -= 1
            a.thirst += 2

        if a.hunger >= 90:
            a.health -= 2
            a.morale -= 2
        if a.thirst >= 90:
            a.health -= 3
            a.morale -= 3

        if a.social_sat < 0.25:
            a.morale -= SOCIAL_MORALE_PENALTY
        elif a.social_sat > 0.70:
            a.morale += SOCIAL_MORALE_BOOST

        a.energy = _clamp_int(a.energy, 0, 100)
        a.health = _clamp_int(a.health, 0, 100)
        a.morale = _clamp_int(a.morale, 0, 100)

    def _death_check(self, a: AgentState):
        if a.health <= 0 or a.hunger >= 120 or a.thirst >= 120:
            a.alive = False

    def _world_decay(self):
        # board decay
        for k in list(self.world.msg_board.keys()):
            self.world.msg_board[k] *= BOARD_DECAY

        # food/water spoil in communal stock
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
            if self.world.stock[k] < 0:
                self.world.stock[k] = 0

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

    # ---------- v4: robust survival override chain ----------
    def survival_override(self, a: AgentState) -> Optional[str]:
        """
        Hard rule chain:
        - if thirst critical: try drink; if none available -> gather/explore water
        - if hunger critical: try eat; if none available -> gather/explore food
        - if energy critical: rest (unless thirst/hunger critical)
        """
        # thirst critical
        if a.thirst >= CRIT_THIRST:
            # if can drink now -> water
            if a.water_store > 0 or self.world.stock["water"] > 0:
                return "water"
            # if knows water source -> gather
            if a.known_water > 0 and self.world.nodes.get("water", 0) > 0:
                return "gather"
            # else explore to find it
            return "explore"

        # hunger critical
        if a.hunger >= CRIT_HUNGER:
            if a.food_store > 0 or self.world.stock["food"] > 0:
                return "food"
            if a.known_food > 0 and self.world.nodes.get("food", 0) > 0:
                return "gather"
            return "explore"

        # energy critical (only if not in critical hunger/thirst)
        if a.energy <= CRIT_ENERGY:
            return "rest"

        return None

    def risky_blocks(self, a: AgentState, proposed: str) -> Optional[str]:
        """
        When survival risk is building up, block non-essential actions that caused 'communicate spam'.
        """
        if proposed in ("message", "socialize"):
            if (a.thirst >= RISKY_THIRST) or (a.hunger >= RISKY_HUNGER) or (a.energy <= RISKY_ENERGY):
                # Choose a safe productive alternative
                if a.thirst >= RISKY_THIRST:
                    # if can drink, do it; else seek water
                    if a.water_store > 0 or self.world.stock["water"] > 0:
                        return "water"
                    return "gather" if (a.known_water > 0 and self.world.nodes.get("water", 0) > 0) else "explore"
                if a.hunger >= RISKY_HUNGER:
                    if a.food_store > 0 or self.world.stock["food"] > 0:
                        return "food"
                    return "gather" if (a.known_food > 0 and self.world.nodes.get("food", 0) > 0) else "explore"
                if a.energy <= RISKY_ENERGY:
                    return "rest"
        return None

    def bootstrap_override(self, a: AgentState) -> Optional[str]:
        """
        Very short initial scouting curriculum:
        - During first BOOTSTRAP_DAYS, a fraction of SCOUT agents explore (unless risky).
        This is not 'forcing civilization', it's ensuring environment discovery bootstrap.
        """
        if self.world.day >= BOOTSTRAP_DAYS:
            return None
        if a.group != 0:  # SCOUT only
            return None

        # don't override if risky (survival first)
        if a.thirst >= RISKY_THIRST or a.hunger >= RISKY_HUNGER or a.energy <= RISKY_ENERGY:
            return None

        # probabilistic forced explore
        if self.rng.random() < BOOTSTRAP_SCOUT_EXPLORE_FRAC:
            return "explore"
        return None

    # ---------- action logic ----------
    def step_agent(self, a: AgentState, action: str, msg_out: Optional[Dict] = None) -> Tuple[float, Dict]:
        info = {"action": action, "events": []}
        reward = 0.0

        if not a.alive:
            return reward, info

        # track degeneracy streak
        if action == a.last_action:
            a.same_action_streak += 1
        else:
            a.same_action_streak = 0
        a.last_action = action

        # actions
        if action == "water":
            if a.water_store > 0:
                a.water_store -= 1
                a.thirst -= 35
                a.energy -= 2
                reward += 0.2
            else:
                if self.world.stock["water"] > 0:
                    self.world.stock["water"] -= 1
                    a.thirst -= 30
                    a.energy -= 3
                    info["events"].append("took_communal_water")
                    reward += 0.15
                else:
                    a.energy -= 2
                    a.morale -= 1
                    self.world.msg_board["need_water"] += 3.0
                    reward -= 0.1

        elif action == "food":
            if a.food_store > 0:
                a.food_store -= 1
                a.hunger -= 35
                a.energy -= 3
                reward += 0.2
            else:
                if self.world.stock["food"] > 0:
                    self.world.stock["food"] -= 1
                    a.hunger -= 30
                    a.energy -= 4
                    info["events"].append("took_communal_food")
                    reward += 0.15
                else:
                    a.energy -= 2
                    a.morale -= 1
                    self.world.msg_board["need_food"] += 3.0
                    reward -= 0.1

        elif action == "rest":
            gain = 26 + (6 if self.world.communal_shelter else 0) + (4 if self.world.communal_fire else 0)
            a.energy += gain
            a.hunger += 3
            a.thirst += 3
            a.morale += 1
            reward += 0.05

        elif action == "warmth":
            a.temperature += 4
            a.energy -= 2

        elif action == "shade":
            a.temperature -= 4
            a.energy -= 2

        elif action == "heal":
            if a.energy >= 10:
                a.health += 9
                a.energy -= 8
                reward += 0.05
            else:
                a.health += 3
                a.energy -= 2

        elif action == "socialize":
            a.energy -= 3
            a.hunger += 1
            a.thirst += 1
            a.social_sat = min(1.0, a.social_sat + SOCIAL_GAIN)
            a.morale += 2
            info["events"].append("socialized")

        elif action == "message":
            # Energy cost + minimal survival drift
            a.energy -= MSG_COST_ENERGY
            a.hunger += 1
            a.thirst += 1

            # Message content is structured and tied to survival/roles
            msg_type = "status"
            payload = {}
            target = "board"

            if a.thirst > 70:
                msg_type = "need_water"
                payload = {"thirst": a.thirst}
                self.world.msg_board["need_water"] += 6.0
            elif a.hunger > 70:
                msg_type = "need_food"
                payload = {"hunger": a.hunger}
                self.world.msg_board["need_food"] += 6.0
            else:
                if a.group == 0:
                    msg_type = "call_explore"
                    self.world.msg_board["call_explore"] += 3.0
                elif a.group == 2:
                    msg_type = "call_build"
                    self.world.msg_board["call_build"] += 3.0
                elif a.group == 1:
                    msg_type = "call_gather"
                    self.world.msg_board["call_gather"] += 2.0
                else:
                    msg_type = "need_help"
                    self.world.msg_board["need_help"] += 1.5

            info["events"].append(f"msg_{msg_type}")
            if msg_out is not None:
                msg_out.update({
                    "msg_type": msg_type,
                    "payload": payload,
                    "target": target
                })

        elif action == "explore":
            a.energy -= 9
            a.hunger += 2
            a.thirst += 2

            # injury
            injury_chance = self.world.env.danger_level + (0.06 if a.energy < 25 else 0.0)
            if self.rng.random() < injury_chance:
                dmg = self.rng.randint(4, 12)
                a.health -= dmg
                a.morale -= 3
                info["events"].append(f"injury_{dmg}")
                self.world.msg_board["need_help"] += 1.0

            # discovery (uses remaining nodes as "discoverable abundance proxy")
            disc_roll = self.rng.random() * self.world.env.discovery_bias
            found = "nothing"
            if disc_roll < 0.20 and self.world.nodes.get("water", 0) > 0:
                a.known_water += 1
                found = "water_source"
                self.world.msg_board["found_water"] += 2.0
            elif disc_roll < 0.40 and self.world.nodes.get("food", 0) > 0:
                a.known_food += 1
                found = "food_patch"
                self.world.msg_board["found_food"] += 2.0
            elif disc_roll < 0.55 and self.world.nodes.get("wood", 0) > 0:
                a.known_wood += 1
                found = "wood_area"
                self.world.msg_board["found_wood"] += 1.5
            elif disc_roll < 0.70 and self.world.nodes.get("stone", 0) > 0:
                a.known_stone += 1
                found = "stone_area"
                self.world.msg_board["found_stone"] += 1.5
            elif disc_roll < 0.78 and self.world.nodes.get("cave", 0) > 0:
                a.known_cave += 1
                found = "cave"

            info["events"].append(f"found_{found}")
            reward += 0.08 if found != "nothing" else 0.0

        elif action == "gather":
            a.energy -= 6
            a.hunger += 1
            a.thirst += 1

            # choose resource guided by local needs + board
            pool = []
            need_water_bias = self.world.msg_board["need_water"] > self.world.msg_board["need_food"]

            if need_water_bias and a.known_water > 0 and self.world.nodes.get("water", 0) > 0:
                pool += ["water"] * 5
            if (not need_water_bias) and a.known_food > 0 and self.world.nodes.get("food", 0) > 0:
                pool += ["food"] * 5

            if a.thirst > 60 and a.known_water > 0 and self.world.nodes.get("water", 0) > 0:
                pool += ["water"] * 4
            if a.hunger > 60 and a.known_food > 0 and self.world.nodes.get("food", 0) > 0:
                pool += ["food"] * 4
            if a.known_wood > 0 and self.world.nodes.get("wood", 0) > 0:
                pool += ["wood"] * 2
            if a.known_stone > 0 and self.world.nodes.get("stone", 0) > 0:
                pool += ["stone"] * 2

            if not pool:
                info["events"].append("no_known_or_depleted_sources")
                # fallback: if nothing known, explore is the rational move next time
                self.world.msg_board["call_explore"] += 0.5
            else:
                choice = self.rng.choice(pool)
                tool_bonus = 1 if a.has_tool else 0

                # consume from world nodes (capacity)
                def take_node(k, base_amt):
                    avail = self.world.nodes.get(k, 0)
                    if avail <= 0:
                        return 0
                    got = min(avail, base_amt)
                    self.world.nodes[k] = avail - got
                    return got

                if choice == "water":
                    amt = take_node("water", 1 + tool_bonus)
                    if amt > 0:
                        a.water_store += amt
                        info["events"].append(f"gathered_water_{amt}")
                        reward += 0.08
                elif choice == "food":
                    amt = take_node("food", 1 + tool_bonus)
                    if amt > 0:
                        a.food_store += amt
                        info["events"].append(f"gathered_food_{amt}")
                        reward += 0.08
                elif choice == "wood":
                    amt = take_node("wood", self.rng.randint(1, 2) + tool_bonus)
                    if amt > 0:
                        a.wood += amt
                        info["events"].append(f"gathered_wood_{amt}")
                        reward += 0.05
                else:
                    amt = take_node("stone", self.rng.randint(1, 2) + tool_bonus)
                    if amt > 0:
                        a.stone += amt
                        info["events"].append(f"gathered_stone_{amt}")
                        reward += 0.05

                # donate excess to communal stock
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
                reward += 0.05
            else:
                # organize small materials to communal pool
                conv_wood = min(a.wood, 2)
                conv_stone = min(a.stone, 1)
                if conv_wood or conv_stone:
                    a.wood -= conv_wood
                    a.stone -= conv_stone
                    self.world.stock["wood"] += conv_wood
                    self.world.stock["stone"] += conv_stone
                    info["events"].append(f"organized_to_communal_{conv_wood}_{conv_stone}")
                    reward += 0.02
                else:
                    info["events"].append("craft_failed")

        elif action == "build":
            a.energy -= 7
            if not self.world.communal_fire:
                self._maybe_build_communal("communal_fire", info["events"])
            elif not self.world.communal_shelter:
                self._maybe_build_communal("communal_shelter", info["events"])
            elif not self.world.communal_storage:
                self._maybe_build_communal("communal_storage", info["events"])
            else:
                info["events"].append("nothing_to_build")

        else:
            info["events"].append("unknown_action")

        # clamps
        a.hunger = max(0, a.hunger)
        a.thirst = max(0, a.thirst)
        a.health = _clamp_int(a.health, 0, 100)
        a.energy = _clamp_int(a.energy, 0, 100)
        a.morale = _clamp_int(a.morale, 0, 100)

        # daily metabolism + death check
        self._apply_daily_needs(a)
        self._death_check(a)

        a.day += 1
        return reward, info

    def step_day(self):
        self._seasonal_update()
        self._world_decay()
        self.world.day += 1


# =============================
# FITNESS EVAL (v4)
# =============================
def evaluate_population(
    brain: GroupBrain,
    days: int,
    seed: int,
    sim_log_path: Optional[str] = None,
    msg_log_path: Optional[str] = None,
) -> Tuple[float, Dict]:
    sim = EvoWorld(seed=seed)
    sim.reset()

    fout = open(sim_log_path, "w", encoding="utf-8") if sim_log_path else None
    mout = open(msg_log_path, "w", encoding="utf-8") if msg_log_path else None

    total_alive_days = 0.0
    need_severity_sum = 0.0
    collapse_events = 0
    msg_count = 0
    repeat_spam_sum = 0.0

    prev_alive = N_AGENTS

    built_any = {"communal_fire": 0, "communal_shelter": 0, "communal_storage": 0}

    # board usage: saturating benefit, but spam penalized separately
    board_use_accum = 0.0

    for _t in range(days):
        alive_list = sim.alive_agents()
        alive = len(alive_list)
        alive_ratio = alive / float(N_AGENTS)

        total_alive_days += alive

        # collapse detection
        if sim.world.day > 0 and prev_alive > 0:
            drop = prev_alive - alive
            if drop / float(prev_alive) >= COLLAPSE_ALPHA:
                collapse_events += 1
        prev_alive = alive

        # need severity (avg hunger/thirst)
        if alive > 0:
            avg_h = sum(a.hunger for a in alive_list) / alive
            avg_t = sum(a.thirst for a in alive_list) / alive
            need_severity_sum += (avg_h / 120.0) + (avg_t / 120.0)

        # board magnitude (accumulate)
        board_mag = sum(abs(v) for v in sim.world.msg_board.values())
        board_use_accum += board_mag

        if alive == 0:
            if fout:
                fout.write(json.dumps({
                    "day": sim.world.day,
                    "type": "extinction",
                    "alive": 0,
                    "world": {
                        "nodes": dict(sim.world.nodes),
                        "stock": dict(sim.world.stock),
                        "built": {
                            "communal_fire": sim.world.communal_fire,
                            "communal_shelter": sim.world.communal_shelter,
                            "communal_storage": sim.world.communal_storage,
                        },
                        "first_build_day": dict(sim.world.first_build_day),
                        "msg_board": dict(sim.world.msg_board),
                    }
                }, ensure_ascii=False) + "\n")
            break

        action_counts = {k: 0 for k in ACTIONS}

        for a in alive_list:
            # brain proposes
            proposed, scores, x = brain.act(a, sim.world, alive_ratio)

            # v4: survival override chain (dominant)
            forced = sim.survival_override(a)
            act = forced if forced is not None else proposed

            # v4: risky block (prevents message/socialize degeneracy under risk)
            alt = sim.risky_blocks(a, act)
            if alt is not None:
                act = alt

            # v4: bootstrap scout explore
            boot = sim.bootstrap_override(a)
            if boot is not None:
                act = boot

            action_counts[act] += 1

            # repeat spam metric (if stuck doing same thing, punish)
            if a.same_action_streak >= 3:
                repeat_spam_sum += (a.same_action_streak - 2) * 0.5

            msg_out = {}
            r, info = sim.step_agent(a, act, msg_out=msg_out)

            # built flags
            built_any["communal_fire"] = 1 if sim.world.communal_fire else built_any["communal_fire"]
            built_any["communal_shelter"] = 1 if sim.world.communal_shelter else built_any["communal_shelter"]
            built_any["communal_storage"] = 1 if sim.world.communal_storage else built_any["communal_storage"]

            # logs
            if fout:
                fout.write(json.dumps({
                    "day": sim.world.day,
                    "agent_id": a.id,
                    "group": GROUP_NAMES[a.group],
                    "action": act,
                    "proposed": proposed,
                    "info": info,
                    "agent_state": asdict(a),
                    "world_state": {
                        "nodes": dict(sim.world.nodes),
                        "stock": dict(sim.world.stock),
                        "built": {
                            "communal_fire": sim.world.communal_fire,
                            "communal_shelter": sim.world.communal_shelter,
                            "communal_storage": sim.world.communal_storage,
                        },
                        "first_build_day": dict(sim.world.first_build_day),
                        "season": sim.world.env.season,
                        "msg_board": dict(sim.world.msg_board),
                    },
                    "brain_scores": [float(s) for s in scores],
                    "brain_input": [float(v) for v in x],
                }, ensure_ascii=False) + "\n")

            if mout and act == "message":
                msg_count += 1
                mout.write(json.dumps({
                    "day": sim.world.day,
                    "agent_id": a.id,
                    "group": GROUP_NAMES[a.group],
                    "msg_type": msg_out.get("msg_type"),
                    "payload": msg_out.get("payload", {}),
                    "target": msg_out.get("target", "board"),
                    "social_sat": float(a.social_sat),
                    "hunger": a.hunger,
                    "thirst": a.thirst,
                    "energy": a.energy,
                }, ensure_ascii=False) + "\n")

        # day summary
        if fout:
            fout.write(json.dumps({
                "day": sim.world.day + 1,
                "type": "day_summary",
                "alive": len(sim.alive_agents()),
                "action_counts": {k: v for k, v in action_counts.items() if v > 0},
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

        sim.step_day()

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

    # board benefit should saturate; prevents infinite gain by spamming message
    # use log1p to saturate
    board_benefit = math.log1p(max(0.0, board_use_accum / max(1.0, days)))

    # message spam penalty scaled by total_alive_days (so mass-spam is expensive)
    msg_spam_pen = (msg_count / max(1.0, total_alive_days)) * 1000.0

    fitness = 0.0
    fitness += FIT_ALIVE_DAYS * total_alive_days
    fitness += FIT_TECH * tech_score
    fitness -= FIT_NEED_SEVERITY * need_severity_sum
    fitness -= FIT_COLLAPSE * collapse_events

    fitness += FIT_BOARD_SAT * board_benefit
    fitness -= FIT_MSG_SPAM * msg_spam_pen
    fitness -= FIT_IDLE_SPAM * repeat_spam_sum

    if extinct:
        fitness -= FIT_EXTINCTION

    summary = {
        "fitness": fitness,
        "days_ran": sim.world.day,
        "final_alive": final_alive,
        "built": {
            "communal_fire": 1 if sim.world.communal_fire else 0,
            "communal_shelter": 1 if sim.world.communal_shelter else 0,
            "communal_storage": 1 if sim.world.communal_storage else 0,
        },
        "first_build_day": dict(sim.world.first_build_day),
        "collapse_events": collapse_events,
        "fitness_terms": {
            "total_alive_days": float(total_alive_days),
            "need_severity_sum": float(round(need_severity_sum, 6)),
            "board_benefit": float(round(board_benefit, 6)),
            "msg_count": int(msg_count),
            "msg_spam_pen": float(round(msg_spam_pen, 6)),
            "repeat_spam_sum": float(round(repeat_spam_sum, 6)),
            "tech_score": tech_score,
        },
        "world_stock": dict(sim.world.stock),
        "world_nodes": dict(sim.world.nodes),
    }
    return fitness, summary


# =============================
# EVOLUTION
# =============================
def evolve():
    rng = random.Random(MASTER_SEED)
    pop = [random_group_brain(rng) for _ in range(POP_SIZE)]

    with open(EVOLUTION_LOG, "w", encoding="utf-8") as f:
        for gen in range(GENERATIONS):
            scored = []
            for _i, br in enumerate(pop):
                seed = rng.randint(0, 10**9)
                fit, summ = evaluate_population(br, days=EVAL_DAYS, seed=seed, sim_log_path=None, msg_log_path=None)
                scored.append((fit, br, summ))

            scored.sort(key=lambda x: x[0], reverse=True)
            best_fit, best_brain, best_sum = scored[0]

            f.write(json.dumps({
                "generation": gen,
                "best_fitness": best_fit,
                "best_summary": best_sum,
                "elite_fitnesses": [scored[i][0] for i in range(min(ELITE_K, len(scored)))],
            }, ensure_ascii=False) + "\n")

            print(f"[GEN {gen}] best_fit={best_fit:.2f} alive={best_sum['final_alive']}/{N_AGENTS} "
                  f"built={best_sum['built']} first_build={best_sum['first_build_day']}")

            with open(CHAMPION_JSON, "w", encoding="utf-8") as cf:
                d = best_brain.to_json()
                d["summary"] = best_sum
                json.dump(d, cf, ensure_ascii=False, indent=2)

            elites = [scored[i][1] for i in range(ELITE_K)]
            next_pop = elites[:]
            while len(next_pop) < POP_SIZE:
                p1 = rng.choice(elites)
                p2 = rng.choice(elites)
                child = crossover_group(p1, p2, rng)
                child = mutate_group(child, rng, rate=0.10, sigma=0.22)
                next_pop.append(child)
            pop = next_pop

    print("Evolution done.")
    print("Champion saved:", CHAMPION_JSON)
    print("Evolution log:", EVOLUTION_LOG)


def run_champion():
    with open(CHAMPION_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)
    champ = GroupBrain.from_json(data)

    fit, summ = evaluate_population(
        champ,
        days=CHAMPION_RUN_DAYS,
        seed=MASTER_SEED,
        sim_log_path=CHAMPION_RUN_LOG,
        msg_log_path=MESSAGES_LOG,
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
    print("log_written:", CHAMPION_RUN_LOG)
    print("messages_written:", MESSAGES_LOG)


if __name__ == "__main__":
    evolve()
    run_champion()