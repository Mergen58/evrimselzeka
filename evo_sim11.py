# evo_sim11.py
# Multi-agent shared-world evolution with message logging + scientifically revised fitness
# Python 3.10+ (tested design for 3.11)

import random
import json
import math
from dataclasses import dataclass, asdict, field
from typing import Dict, List, Tuple, Optional

# -----------------------------
# Config
# -----------------------------
ACTIONS = [
    "water", "food", "rest", "warmth", "shade", "heal",
    "explore", "gather", "craft", "build", "socialize"
]

N_AGENTS = 200

# Renewable-ish world sources (nodes). Think: patches you can extract from over time.
DEFAULT_WORLD_NODES = {
    "water": 220,
    "food": 190,
    "wood": 180,
    "stone": 170,
    "cave": 120,
}

# Shared communal stockpile
DEFAULT_WORLD_STOCK = {"wood": 0, "stone": 0, "food": 0, "water": 0}

# Communal build costs
COMMUNAL_FIRE_COST = {"wood": 40, "stone": 10}
COMMUNAL_SHELTER_COST = {"wood": 80, "stone": 40}
COMMUNAL_STORAGE_COST = {"wood": 60, "stone": 30}

# Storage decay
DECAY_NO_STORAGE_FOOD = 0.10
DECAY_NO_STORAGE_WATER = 0.06
DECAY_WITH_STORAGE_FOOD = 0.02
DECAY_WITH_STORAGE_WATER = 0.01

# Social dynamics
SOCIAL_DECAY = 0.06
SOCIAL_GAIN = 0.22
SOCIAL_MORALE_BOOST = 3
SOCIAL_MORALE_PENALTY = 2

# Environment / risk
BASE_DANGER = 0.10

# -------- Fitness weights (scientific redesign) --------
W_LIFE_DAYS = 1.00        # F1: total alive-days
W_LOG_PER_CAP = 1.20      # F2: resource per capita log
W_COLLAPSE = 40.0         # F3: collapse events penalty
W_NEED_SEVERITY = 0.60    # baseline need stress penalty
W_HEAL_SPAM = 220.0       # F4: heal-spam penalty (critical fix)
W_ADAPTIVE = 35.0         # F5: adaptive response bonus

COLLAPSE_ALPHA = 0.25     # if >=25% die in a day => collapse
HEAL_SPAM_FRAC = 0.50     # heal fraction threshold
CRISIS_THIRST = 0.70      # avg thirst normalized (0..1) crisis threshold
CRISIS_HUNGER = 0.70

NEED_BOARD_DECAY = 0.60   # msg_board values decay per day

# Evolution config
GENERATIONS = 45
POP_SIZE = 90
ELITE_K = 12
EVAL_DAYS = 180  # per genome evaluation horizon (can raise later)
MASTER_SEED = 7

# Run champion (final test)
CHAMPION_RUN_DAYS = 260
CHAMPION_SEED = 7

# Output paths
EVOLUTION_LOG_PATH = "evo_evolution_log.jsonl"
CHAMPION_PATH = "champion_brain.json"
CHAMPION_RUN_LOG_PATH = "champion_run.jsonl"
MESSAGES_LOG_PATH = "messages_log.jsonl"


# -----------------------------
# Dataclasses
# -----------------------------
@dataclass
class AgentState:
    id: int
    day: int = 0
    health: int = 100
    energy: int = 70
    hunger: int = 30        # 0 good, 120 death
    thirst: int = 30        # 0 good, 120 death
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


@dataclass
class EnvState:
    season: int = 0               # 0..3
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

    # Shared broadcast board (continuous signals 0..~)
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
    })


# -----------------------------
# Helpers
# -----------------------------
def _clip01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)

def _clamp_int(x: int, lo: int, hi: int) -> int:
    return lo if x < lo else (hi if x > hi else x)

def _norm(x: float, lo: float, hi: float) -> float:
    if hi == lo:
        return 0.0
    return (x - lo) / (hi - lo)


# -----------------------------
# Features
# -----------------------------
def featurize(agent: AgentState, world: WorldState, alive_ratio: float) -> List[float]:
    eps = 1e-6
    alive_est = max(1.0, N_AGENTS * alive_ratio)
    food_pc = world.stock["food"] / (alive_est + eps)
    water_pc = world.stock["water"] / (alive_est + eps)

    mb = world.msg_board
    # Scale board: clamp to [0..1] with soft scaling
    def mb01(k: str, scale: float) -> float:
        return _clip01(mb.get(k, 0.0) / scale)

    feats = [
        1.0,
        _norm(agent.health, 0, 100),
        _norm(agent.energy, 0, 100),
        _norm(agent.hunger, 0, 120),
        _norm(agent.thirst, 0, 120),
        _norm(agent.temperature, -20, 45),
        _norm(agent.morale, 0, 100),

        _norm(agent.wood, 0, 12),
        _norm(agent.stone, 0, 12),
        _norm(agent.food_store, 0, 10),
        _norm(agent.water_store, 0, 10),

        1.0 if agent.has_tool else 0.0,

        _norm(agent.known_water, 0, 12),
        _norm(agent.known_food, 0, 12),
        _norm(agent.known_cave, 0, 8),
        _norm(agent.known_wood, 0, 12),
        _norm(agent.known_stone, 0, 12),

        _clip01(agent.social_sat),
        _clip01(alive_ratio),

        _clip01(food_pc / 3.0),
        _clip01(water_pc / 3.0),

        1.0 if world.communal_fire else 0.0,
        1.0 if world.communal_shelter else 0.0,
        1.0 if world.communal_storage else 0.0,

        _norm(world.env.season, 0, 3),

        # message board signals
        mb01("need_water", 120.0),
        mb01("need_food", 120.0),
        mb01("call_build", 60.0),
        mb01("call_explore", 60.0),
        mb01("found_water", 40.0),
        mb01("found_food", 40.0),
        mb01("found_wood", 40.0),
        mb01("found_stone", 40.0),
    ]
    return feats

# compute feature dim safely
_FEATURE_DIM = len(featurize(AgentState(id=0), WorldState(), 1.0))


# -----------------------------
# Linear Brain (Genome)
# -----------------------------
class LinearBrain:
    def __init__(self, W: List[List[float]]):
        self.W = W

    def scores(self, x: List[float]) -> List[float]:
        out = []
        for i in range(len(ACTIONS)):
            s = 0.0
            wi = self.W[i]
            for j in range(_FEATURE_DIM):
                s += wi[j] * x[j]
            out.append(s)
        return out

    def act(self, agent: AgentState, world: WorldState, alive_ratio: float) -> Tuple[str, List[float], List[float]]:
        x = featurize(agent, world, alive_ratio)
        sc = self.scores(x)
        best_i, best_v = 0, sc[0]
        for i in range(1, len(sc)):
            if sc[i] > best_v:
                best_v = sc[i]
                best_i = i
        return ACTIONS[best_i], sc, x


def random_brain(rng: random.Random, sigma: float = 0.42) -> LinearBrain:
    W = []
    for _ in range(len(ACTIONS)):
        W.append([rng.gauss(0.0, sigma) for _ in range(_FEATURE_DIM)])
    return LinearBrain(W)

def mutate(br: LinearBrain, rng: random.Random, rate: float = 0.10, sigma: float = 0.25) -> LinearBrain:
    newW = []
    for i in range(len(ACTIONS)):
        row = []
        for j in range(_FEATURE_DIM):
            w = br.W[i][j]
            if rng.random() < rate:
                w += rng.gauss(0.0, sigma)
            row.append(w)
        newW.append(row)
    return LinearBrain(newW)

def crossover(a: LinearBrain, b: LinearBrain, rng: random.Random) -> LinearBrain:
    W = []
    for i in range(len(ACTIONS)):
        row = []
        for j in range(_FEATURE_DIM):
            row.append(a.W[i][j] if rng.random() < 0.5 else b.W[i][j])
        W.append(row)
    return LinearBrain(W)


# -----------------------------
# World Simulator
# -----------------------------
class EvoWorld:
    def __init__(self, seed: int = 7):
        self.rng = random.Random(seed)
        self.world = WorldState()
        self.agents: List[AgentState] = [AgentState(id=i) for i in range(N_AGENTS)]
        self._seasonal_update()

    def reset(self):
        self.world = WorldState()
        self.agents = [AgentState(id=i) for i in range(N_AGENTS)]
        self._seasonal_update()

    def alive_agents(self) -> List[AgentState]:
        return [a for a in self.agents if a.alive]

    def _seasonal_update(self):
        d = self.world.day
        self.world.env.season = (d // 75) % 4

        if self.world.env.season == 0:  # spring
            self.world.env.day_temp_base = 18
            self.world.env.night_cold = -2
        elif self.world.env.season == 1:  # summer
            self.world.env.day_temp_base = 28
            self.world.env.night_cold = 10
        elif self.world.env.season == 2:  # autumn
            self.world.env.day_temp_base = 16
            self.world.env.night_cold = -4
        else:  # winter
            self.world.env.day_temp_base = 6
            self.world.env.night_cold = -12

        self.world.env.danger_level = 0.12 if self.world.env.season == 3 else 0.10

    def _apply_daily_needs(self, a: AgentState):
        a.hunger += 5
        a.thirst += 6
        a.energy -= 4

        # social decay
        a.social_sat = max(0.0, a.social_sat - SOCIAL_DECAY)

        # temperature drift
        day_variation = self.rng.uniform(-3, 3)
        target_temp = self.world.env.day_temp_base + day_variation
        reg_penalty = 1.0 + (0.5 if a.energy < 20 else 0.0)

        if self.world.communal_shelter:
            target_temp = (a.temperature * 0.6) + (target_temp * 0.4)

        a.temperature += (target_temp - a.temperature) * (0.35 / reg_penalty)

        # night hit
        night_hit = self.world.env.night_cold
        if self.world.communal_fire:
            night_hit += 7
        if self.world.communal_shelter:
            night_hit += 5
        a.temperature += (night_hit - a.temperature) * 0.15

        # penalties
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

        # social morale coupling
        if a.social_sat < 0.25:
            a.morale -= SOCIAL_MORALE_PENALTY
        elif a.social_sat > 0.70:
            a.morale += SOCIAL_MORALE_BOOST

        # clamp
        a.energy = _clamp_int(a.energy, 0, 100)
        a.health = _clamp_int(a.health, 0, 100)
        a.morale = _clamp_int(a.morale, 0, 100)

    def _death_check(self, a: AgentState):
        if a.health <= 0 or a.hunger >= 120 or a.thirst >= 120:
            a.alive = False

    def _world_decay(self):
        # decay board signals
        for k in list(self.world.msg_board.keys()):
            self.world.msg_board[k] *= NEED_BOARD_DECAY

        # stock decay (spoilage)
        if self.world.communal_storage:
            fdec, wdec = DECAY_WITH_STORAGE_FOOD, DECAY_WITH_STORAGE_WATER
        else:
            fdec, wdec = DECAY_NO_STORAGE_FOOD, DECAY_NO_STORAGE_WATER

        if self.world.stock["food"] > 0:
            lost = max(0, int(self.world.stock["food"] * fdec))
            self.world.stock["food"] -= lost
        if self.world.stock["water"] > 0:
            lost = max(0, int(self.world.stock["water"] * wdec))
            self.world.stock["water"] -= lost

        # clamp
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

    def _broadcast_need(self, a: AgentState, msg_events: List[dict]):
        # Soft continuous "need" signal (only if severe)
        need_w = max(0.0, float(a.thirst - 60))
        need_f = max(0.0, float(a.hunger - 60))
        need_h = max(0.0, float(60 - a.health))

        # add to board
        self.world.msg_board["need_water"] += need_w
        self.world.msg_board["need_food"] += need_f
        self.world.msg_board["need_help"] += need_h

        if need_w > 0 or need_f > 0 or need_h > 0:
            msg_events.append({
                "day": self.world.day,
                "agent_id": a.id,
                "type": "need_broadcast",
                "need_water": need_w,
                "need_food": need_f,
                "need_help": need_h,
            })

    def step_agent(self, a: AgentState, action: str, msg_events: List[dict]) -> Dict:
        info = {"action": action, "events": []}
        if not a.alive:
            return info

        # Always broadcast needs lightly (this is NOT forcing behavior, only creating signal)
        self._broadcast_need(a, msg_events)

        # ACTIONS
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
            # NOTE: heal doesn't solve thirst/hunger. This is where heal-spam becomes maladaptive.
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
            a.social_sat = min(1.0, a.social_sat + SOCIAL_GAIN)
            a.morale += 2
            info["events"].append("socialized")

            # coordination calls depend on personal state (again: not forcing, just signal)
            if a.thirst > 70:
                self.world.msg_board["call_explore"] += 1.0
            if a.hunger > 70:
                self.world.msg_board["call_explore"] += 1.0
            if (a.wood + a.stone) > 4:
                self.world.msg_board["call_build"] += 0.5

            msg_events.append({
                "day": self.world.day,
                "agent_id": a.id,
                "type": "chat",
                "content": {
                    "state_hint": {
                        "thirst": a.thirst,
                        "hunger": a.hunger,
                        "health": a.health,
                        "social_sat": round(a.social_sat, 3),
                    },
                    "board_push": {
                        "call_explore": float(self.world.msg_board["call_explore"]),
                        "call_build": float(self.world.msg_board["call_build"]),
                    }
                }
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

            # discovery (increases known counts)
            disc_roll = self.rng.random() * self.world.env.discovery_bias
            found = "nothing"
            if disc_roll < 0.20:
                a.known_water += 1
                found = "water_source"
                self.world.msg_board["found_water"] += 1.0
            elif disc_roll < 0.40:
                a.known_food += 1
                found = "food_patch"
                self.world.msg_board["found_food"] += 1.0
            elif disc_roll < 0.55:
                a.known_wood += 1
                found = "wood_area"
                self.world.msg_board["found_wood"] += 1.0
            elif disc_roll < 0.70:
                a.known_stone += 1
                found = "stone_area"
                self.world.msg_board["found_stone"] += 1.0
            elif disc_roll < 0.78:
                a.known_cave += 1
                found = "cave"

            info["events"].append(f"found_{found}")

        elif action == "gather":
            a.energy -= 6
            a.hunger += 1
            a.thirst += 1

            # if knows nothing, gathering is mostly wasted
            if a.known_wood + a.known_stone + a.known_food + a.known_water == 0:
                info["events"].append("no_known_sources")
            else:
                # choose what to gather based on personal need and knowledge
                pool = []
                if a.thirst > 60 and a.known_water > 0:
                    pool += ["water"] * 5
                if a.hunger > 60 and a.known_food > 0:
                    pool += ["food"] * 5
                if a.known_wood > 0:
                    pool += ["wood"] * 2
                if a.known_stone > 0:
                    pool += ["stone"] * 2
                choice = self.rng.choice(pool) if pool else "wood"

                tool_bonus = 1 if a.has_tool else 0

                # consume world nodes slowly (prevents instant "nodes=0" collapse)
                # each gather consumes at most 1 node from that type, if available
                if choice in self.world.nodes and self.world.nodes[choice] > 0:
                    self.world.nodes[choice] -= 1

                if choice == "water":
                    amt = 1 + tool_bonus
                    a.water_store += amt
                    info["events"].append(f"gathered_water_{amt}")
                elif choice == "food":
                    amt = 1 + tool_bonus
                    a.food_store += amt
                    info["events"].append(f"gathered_food_{amt}")
                elif choice == "wood":
                    amt = self.rng.randint(1, 2) + tool_bonus
                    a.wood += amt
                    info["events"].append(f"gathered_wood_{amt}")
                else:
                    amt = self.rng.randint(1, 2) + tool_bonus
                    a.stone += amt
                    info["events"].append(f"gathered_stone_{amt}")

                # injury
                injury_chance = 0.06 if not a.has_tool else 0.03
                if self.rng.random() < injury_chance:
                    dmg = self.rng.randint(2, 8)
                    a.health -= dmg
                    info["events"].append(f"gather_injury_{dmg}")

                # donate excess to communal stockpile (emergent coordination)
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
            # craft personal tool
            if (not a.has_tool) and a.wood >= 2 and a.stone >= 1:
                a.wood -= 2
                a.stone -= 1
                a.has_tool = True
                a.morale += 2
                info["events"].append("crafted_tool")
            else:
                # otherwise "organize" materials to communal
                conv_wood = min(a.wood, 2)
                conv_stone = min(a.stone, 1)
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

        # clamp / daily update
        a.hunger = max(0, a.hunger)
        a.thirst = max(0, a.thirst)
        a.health = _clamp_int(a.health, 0, 100)
        a.energy = _clamp_int(a.energy, 0, 100)
        a.morale = _clamp_int(a.morale, 0, 100)

        self._apply_daily_needs(a)
        self._death_check(a)
        a.day += 1
        return info

    def step_day(self):
        self._seasonal_update()
        self._world_decay()
        self.world.day += 1


# -----------------------------
# Evaluation (Fitness)
# -----------------------------
def evaluate_population(
    brain: LinearBrain,
    days: int,
    seed: int,
    log_path: Optional[str] = None,
    messages_path: Optional[str] = None
) -> Tuple[float, Dict]:
    sim = EvoWorld(seed=seed)
    sim.reset()

    # Metrics accumulators
    total_alive_days = 0.0
    total_log_percap = 0.0
    collapse_events = 0
    need_severity_sum = 0.0
    heal_spam_penalty = 0.0
    adaptive_bonus = 0.0

    prev_alive = N_AGENTS

    built_any = {"communal_fire": 0, "communal_shelter": 0, "communal_storage": 0}

    fout = open(log_path, "w", encoding="utf-8") if log_path else None
    fmsg = open(messages_path, "w", encoding="utf-8") if messages_path else None

    # For adaptive response measurement:
    # If need_water is high on day t, check water-gather/explore on day t+1
    prev_need_water_signal = 0.0
    prev_need_food_signal = 0.0

    for _t in range(days):
        alive_list = sim.alive_agents()
        alive = len(alive_list)
        alive_ratio = alive / float(N_AGENTS)

        total_alive_days += alive

        # collapse detection
        if sim.world.day > 0 and prev_alive > 0:
            drop = prev_alive - alive
            if (drop / float(prev_alive)) >= COLLAPSE_ALPHA:
                collapse_events += 1
        prev_alive = alive

        if alive == 0:
            if fout:
                fout.write(json.dumps({
                    "day": sim.world.day,
                    "alive": 0,
                    "event": "extinction",
                    "world": {
                        "stock": dict(sim.world.stock),
                        "nodes": dict(sim.world.nodes),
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

        # per-capita resource log
        eps = 1e-6
        food_pc = sim.world.stock["food"] / (alive + eps)
        water_pc = sim.world.stock["water"] / (alive + eps)
        total_log_percap += (math.log1p(max(0.0, food_pc)) + math.log1p(max(0.0, water_pc)))

        # need severity (avg hunger+thirst)
        avg_h = sum(a.hunger for a in alive_list) / alive
        avg_t = sum(a.thirst for a in alive_list) / alive
        need_severity_sum += (avg_h / 120.0) + (avg_t / 120.0)

        # count actions + track heal spam + adaptive response
        action_counts = {k: 0 for k in ACTIONS}
        water_work = 0   # water-oriented actions: gather/explore/water
        food_work = 0    # food-oriented actions: gather/explore/food
        heal_count = 0

        msg_events: List[dict] = []

        # ----- Agent steps -----
        for a in alive_list:
            act, scores, x = brain.act(a, sim.world, alive_ratio)
            action_counts[act] += 1
            if act == "heal":
                heal_count += 1
            if act in ("water", "explore", "gather"):
                water_work += 1
                food_work += 1

            info = sim.step_agent(a, act, msg_events)

            # built flags
            built_any["communal_fire"] = 1 if sim.world.communal_fire else built_any["communal_fire"]
            built_any["communal_shelter"] = 1 if sim.world.communal_shelter else built_any["communal_shelter"]
            built_any["communal_storage"] = 1 if sim.world.communal_storage else built_any["communal_storage"]

            # detailed log (optional)
            if fout:
                rec = {
                    "day": sim.world.day,
                    "agent_id": a.id,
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
                    "brain_scores": [float(s) for s in scores],
                    "brain_input": [float(v) for v in x],
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

        # ----- message log -----
        if fmsg:
            for ev in msg_events:
                fmsg.write(json.dumps(ev, ensure_ascii=False) + "\n")

        # ----- Heal-spam penalty (F4) -----
        # crisis if avg thirst/hunger high, and heal dominates action selection
        heal_frac = heal_count / float(max(1, alive))
        crisis_thirst = (avg_t / 120.0) >= CRISIS_THIRST
        crisis_hunger = (avg_h / 120.0) >= CRISIS_HUNGER
        if (crisis_thirst or crisis_hunger) and (heal_frac >= HEAL_SPAM_FRAC):
            # penalty scales with how badly they spam heal
            heal_spam_penalty += (heal_frac - HEAL_SPAM_FRAC)  # 0..0.5-ish

        # ----- Adaptive response bonus (F5) -----
        # If yesterday's need_water_signal was high, and today water_work is high, reward adaptivity
        # Similar for food.
        # Normalize water_work by alive.
        water_work_frac = water_work / float(max(1, alive))
        food_work_frac = food_work / float(max(1, alive))

        if prev_need_water_signal > 80.0:
            adaptive_bonus += max(0.0, water_work_frac - 0.30)  # reward above baseline
        if prev_need_food_signal > 80.0:
            adaptive_bonus += max(0.0, food_work_frac - 0.30)

        # update previous need signals from current msg_board
        prev_need_water_signal = float(sim.world.msg_board.get("need_water", 0.0))
        prev_need_food_signal = float(sim.world.msg_board.get("need_food", 0.0))

        # ----- day summary -----
        if fout:
            fout.write(json.dumps({
                "day": sim.world.day + 1,
                "type": "day_summary",
                "alive": len(sim.alive_agents()),
                "action_counts": {k: v for k, v in action_counts.items() if v > 0},
                "avg_hunger": avg_h,
                "avg_thirst": avg_t,
                "heal_frac": heal_frac,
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
    if fmsg:
        fmsg.close()

    final_alive = len(sim.alive_agents())
    extinct = (final_alive == 0)

    # ---- Fitness assembly ----
    fitness = 0.0
    fitness += W_LIFE_DAYS * total_alive_days
    fitness += W_LOG_PER_CAP * total_log_percap
    fitness -= W_COLLAPSE * collapse_events
    fitness -= W_NEED_SEVERITY * need_severity_sum
    fitness -= W_HEAL_SPAM * heal_spam_penalty
    fitness += W_ADAPTIVE * adaptive_bonus

    # extinction hard penalty (keep, but not astronomic)
    if extinct:
        fitness -= 600.0

    summary = {
        "fitness": fitness,
        "days_ran": sim.world.day,
        "final_alive": final_alive,
        "built": dict(built_any),
        "first_build_day": dict(sim.world.first_build_day),
        "world_stock": dict(sim.world.stock),
        "world_nodes": dict(sim.world.nodes),
        "collapse_events": collapse_events,
        "fitness_terms": {
            "total_alive_days": total_alive_days,
            "total_log_percap": total_log_percap,
            "need_severity_sum": need_severity_sum,
            "heal_spam_penalty": heal_spam_penalty,
            "adaptive_bonus": adaptive_bonus,
        }
    }
    return fitness, summary


# -----------------------------
# Evolution Runner
# -----------------------------
def evolve(
    generations: int = GENERATIONS,
    pop_size: int = POP_SIZE,
    elite_k: int = ELITE_K,
    eval_days: int = EVAL_DAYS,
    master_seed: int = MASTER_SEED,
    log_path: str = EVOLUTION_LOG_PATH,
    champion_path: str = CHAMPION_PATH,
):
    rng = random.Random(master_seed)
    pop = [random_brain(rng) for _ in range(pop_size)]

    with open(log_path, "w", encoding="utf-8") as f:
        for gen in range(generations):
            scored = []
            for _i, br in enumerate(pop):
                seed = rng.randint(0, 10**9)
                fit, summ = evaluate_population(
                    br, days=eval_days, seed=seed,
                    log_path=None, messages_path=None
                )
                scored.append((fit, br, summ))

            scored.sort(key=lambda x: x[0], reverse=True)
            best_fit, best_brain, best_sum = scored[0]

            record = {
                "generation": gen,
                "best_fitness": best_fit,
                "best_summary": best_sum,
                "elite_fitnesses": [scored[i][0] for i in range(min(elite_k, len(scored)))],
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

            print(
                f"[GEN {gen}] best_fit={best_fit:.2f} alive={best_sum['final_alive']}/{N_AGENTS} "
                f"collapse={best_sum['collapse_events']} "
                f"heal_spam={best_sum['fitness_terms']['heal_spam_penalty']:.3f} "
                f"adapt={best_sum['fitness_terms']['adaptive_bonus']:.3f} "
                f"built={best_sum['built']}"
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
    champion_path: str = CHAMPION_PATH,
    days: int = CHAMPION_RUN_DAYS,
    seed: int = CHAMPION_SEED,
    log_path: str = CHAMPION_RUN_LOG_PATH,
    messages_path: str = MESSAGES_LOG_PATH,
):
    with open(champion_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    brain = LinearBrain(data["W"])

    fit, summ = evaluate_population(
        brain,
        days=days,
        seed=seed,
        log_path=log_path,
        messages_path=messages_path
    )

    print("=== CHAMPION SUMMARY ===")
    print("fitness:", round(fit, 2))
    print("days_ran:", summ["days_ran"])
    print("final_alive:", summ["final_alive"], "/", N_AGENTS)
    print("built:", summ["built"])
    print("first_build_day:", summ["first_build_day"])
    print("collapse_events:", summ["collapse_events"])
    print("fitness_terms:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in summ["fitness_terms"].items()})
    print("world_stock:", summ["world_stock"])
    print("world_nodes:", summ["world_nodes"])
    print("log_written:", log_path)
    print("messages_written:", messages_path)


if __name__ == "__main__":
    evolve(
        generations=GENERATIONS,
        pop_size=POP_SIZE,
        elite_k=ELITE_K,
        eval_days=EVAL_DAYS,
        master_seed=MASTER_SEED,
        log_path=EVOLUTION_LOG_PATH,
        champion_path=CHAMPION_PATH,
    )

    run_champion(
        champion_path=CHAMPION_PATH,
        days=CHAMPION_RUN_DAYS,
        seed=CHAMPION_SEED,
        log_path=CHAMPION_RUN_LOG_PATH,
        messages_path=MESSAGES_LOG_PATH,
    )