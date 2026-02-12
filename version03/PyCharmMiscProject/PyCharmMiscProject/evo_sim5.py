# evo_sim4.py
# Multi-agent (N=200) single-world evolution with:
# - communicate -> role broadcast (coordination)
# - role-biased gather/build
# - fitness reshaped: extinction timing penalty + day30 alive bonus + communal build timing reward

import random
import json
import math
from dataclasses import dataclass, asdict, field
from typing import Dict, List, Tuple, Optional

# # -----------------------------
# Config
# -----------------------------
ACTIONS = [
    "water", "food", "rest", "warmth", "shade", "heal",
    "explore", "gather", "craft", "build", "communicate"
]

ROLES = ["none", "water", "food", "wood", "stone", "build", "explore"]

N_AGENTS = 200

DEFAULT_WORLD_NODES = {
    # "nodes" = keşfedilebilir bölge sayısı (tükenmesin diye sabit tutuyoruz)
    "water": 210,
    "food": 180,
    "wood": 170,
    "stone": 160,
    "cave": 110,
}

DEFAULT_WORLD_STOCK = {
    "wood": 0,
    "stone": 0,
    "food": 0,
    "water": 0,
}

# communal structure costs
COMMUNAL_FIRE_COST = {"wood": 20, "stone": 5}
COMMUNAL_SHELTER_COST = {"wood": 40, "stone": 20}
COMMUNAL_STORAGE_COST = {"wood": 30, "stone": 15}

# decay
DECAY_NO_STORAGE_FOOD = 0.10
DECAY_NO_STORAGE_WATER = 0.06
DECAY_WITH_STORAGE_FOOD = 0.02
DECAY_WITH_STORAGE_WATER = 0.01

# environment/social
COLLAPSE_ALPHA = 0.25
SOCIAL_DECAY = 0.07
SOCIAL_GAIN = 0.28
SOCIAL_MORALE_BOOST = 2
SOCIAL_MORALE_PENALTY = 2

# -------- Fitness weights (tuneable) --------
FIT_LIFE_DAYS = 1.0                   # sum alive per day
FIT_LOG_PER_CAP = 1.2                 # log1p(food_pc)+log1p(water_pc)
FIT_NEED_SEVERITY = 0.35              # avg hunger/thirst severity penalty
FIT_COLLAPSE = 40.0                   # collapse event penalty
FIT_EXTINCTION_BASE = 1200.0          # extinction penalty (base)
FIT_EXTINCTION_EARLY = 8.0            # extra per-day remaining penalty
FIT_DAY30_BONUS = 6.0                 # alive_day30 bonus per survivor
FIT_BUILD_BONUS = 220.0               # communal build bonus
FIT_BUILD_EARLY_BONUS = 3.0           # earlier is better: + (eval_days - day)*k

# Evolution params defaults
DEFAULT_GENERATIONS = 40
DEFAULT_POP_SIZE = 90
DEFAULT_ELITE_K = 12
DEFAULT_EVAL_DAYS = 160

# -----------------------------
# Agent / World State
# -----------------------------
@dataclass
class AgentState:
    id: int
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

    social_sat: float = 0.50  # 0..1
    role: str = "none"        # from ROLES
    alive: bool = True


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

    # bulletin board: role counts for current day (coordination)
    bulletin: Dict[str, int] = field(default_factory=lambda: {r: 0 for r in ROLES})


# -----------------------------
# Utilities
# -----------------------------
def _clip01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


def _clamp_int(x: int, lo: int, hi: int) -> int:
    return lo if x < lo else (hi if x > hi else x)


# -----------------------------
# Feature engineering
# -----------------------------
def featurize(agent: AgentState, world: WorldState, alive_ratio: float) -> List[float]:
    def n(x, lo, hi):
        if hi == lo:
            return 0.0
        return (x - lo) / (hi - lo)

    eps = 1e-6
    alive_est = max(1.0, N_AGENTS * alive_ratio)
    food_pc = world.stock["food"] / (alive_est + eps)
    water_pc = world.stock["water"] / (alive_est + eps)

    # bulletin (coordination signal)
    b = world.bulletin
    total_roles = sum(b.values()) + eps
    build_share = b["build"] / total_roles
    water_share = b["water"] / total_roles
    food_share = b["food"] / total_roles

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

        _clip01(build_share),
        _clip01(water_share),
        _clip01(food_share),
    ]
    return feats


FEATURE_DIM = len(featurize(AgentState(id=0), WorldState(), 1.0))


# -----------------------------
# Linear Brain (genome -> policy)
# -----------------------------
class LinearBrain:
    def __init__(self, W: List[List[float]]):
        self.W = W  # [len(ACTIONS)][FEATURE_DIM]

    def act(self, agent: AgentState, world: WorldState, alive_ratio: float) -> Tuple[str, List[float], List[float]]:
        x = featurize(agent, world, alive_ratio)
        scores = []
        for i in range(len(ACTIONS)):
            s = 0.0
            wi = self.W[i]
            for j in range(FEATURE_DIM):
                s += wi[j] * x[j]
            scores.append(s)

        best_i = 0
        best_v = scores[0]
        for i in range(1, len(scores)):
            if scores[i] > best_v:
                best_v = scores[i]
                best_i = i

        return ACTIONS[best_i], scores, x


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


# -----------------------------
# World dynamics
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

    def _seasonal_update(self):
        d = self.world.day
        self.world.env.season = (d // 75) % 4

        if self.world.env.season == 0:      # spring
            self.world.env.day_temp_base = 18
            self.world.env.night_cold = -2
        elif self.world.env.season == 1:    # summer
            self.world.env.day_temp_base = 28
            self.world.env.night_cold = 10
        elif self.world.env.season == 2:    # autumn
            self.world.env.day_temp_base = 16
            self.world.env.night_cold = -4
        else:                               # winter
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

    def _maybe_build_communal(self, which: str, day: int, events: List[str]) -> bool:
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
                self.world.first_build_day[which] = day
            events.append(f"built_{which}")
            return True

        events.append(f"build_failed_{which}")
        return False

    def step_agent(self, a: AgentState, action: str) -> Tuple[float, Dict]:
        info = {"action": action, "events": []}
        reward = 0.0

        if not a.alive:
            return reward, info

        # -------- survival urgent shortcuts (environment, not "forced tech")
        # If agent is at immediate risk, let the environment action resolve normally (brain may still choose)
        # --------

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
            if a.energy >= 10:
                a.health += 10
                a.energy -= 8
            else:
                a.health += 4
                a.energy -= 2

        elif action == "communicate":
            # Role broadcast: agent chooses a role based on current needs + world situation
            # (This is not "forcing tech"; it's coordination intent. Still costs time/energy.)
            a.energy -= 2
            a.hunger += 1
            a.thirst += 1
            a.social_sat = min(1.0, a.social_sat + SOCIAL_GAIN)
            a.morale += 1

            # pick role heuristic (lightweight, makes talk meaningful)
            # urgency: thirst/hunger > build > explore
            if a.thirst > 70:
                a.role = "water"
            elif a.hunger > 70:
                a.role = "food"
            elif (not self.world.communal_fire) or (not self.world.communal_shelter) or (not self.world.communal_storage):
                a.role = "build"
            else:
                # diversify exploration/wood/stone
                a.role = self.rng.choice(["explore", "wood", "stone"])
            info["events"].append(f"role_{a.role}")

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

            disc_roll = self.rng.random() * self.world.env.discovery_bias
            found = "nothing"
            if disc_roll < 0.20:
                a.known_water += 1
                found = "water_source"
            elif disc_roll < 0.40:
                a.known_food += 1
                found = "food_patch"
            elif disc_roll < 0.55:
                a.known_wood += 1
                found = "wood_area"
            elif disc_roll < 0.70:
                a.known_stone += 1
                found = "stone_area"
            elif disc_roll < 0.78:
                a.known_cave += 1
                found = "cave"
            info["events"].append(f"found_{found}")

        elif action == "gather":
            a.energy -= 6
            a.hunger += 1
            a.thirst += 1

            if a.known_wood + a.known_stone + a.known_food + a.known_water == 0:
                info["events"].append("no_known_sources")
            else:
                # Role-biased gathering: communication now matters
                # Build role -> prioritize wood/stone donation
                # Water/Food role -> prioritize consumables
                pool = []

                if a.role == "water":
                    if a.known_water > 0: pool += ["water"] * 6
                    if a.known_food > 0: pool += ["food"] * 2
                    if a.known_wood > 0: pool += ["wood"] * 1
                    if a.known_stone > 0: pool += ["stone"] * 1
                elif a.role == "food":
                    if a.known_food > 0: pool += ["food"] * 6
                    if a.known_water > 0: pool += ["water"] * 2
                    if a.known_wood > 0: pool += ["wood"] * 1
                    if a.known_stone > 0: pool += ["stone"] * 1
                elif a.role == "wood":
                    if a.known_wood > 0: pool += ["wood"] * 6
                    if a.known_stone > 0: pool += ["stone"] * 2
                    if a.known_food > 0: pool += ["food"] * 1
                    if a.known_water > 0: pool += ["water"] * 1
                elif a.role == "stone":
                    if a.known_stone > 0: pool += ["stone"] * 6
                    if a.known_wood > 0: pool += ["wood"] * 2
                    if a.known_food > 0: pool += ["food"] * 1
                    if a.known_water > 0: pool += ["water"] * 1
                elif a.role == "build":
                    if a.known_wood > 0: pool += ["wood"] * 4
                    if a.known_stone > 0: pool += ["stone"] * 4
                    if a.known_water > 0: pool += ["water"] * 1
                    if a.known_food > 0: pool += ["food"] * 1
                else:
                    # default: urgent needs
                    if a.thirst > 60 and a.known_water > 0: pool += ["water"] * 4
                    if a.hunger > 60 and a.known_food > 0: pool += ["food"] * 4
                    if a.known_wood > 0: pool += ["wood"] * 2
                    if a.known_stone > 0: pool += ["stone"] * 2

                choice = self.rng.choice(pool) if pool else "wood"

                tool_bonus = 1 if a.has_tool else 0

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

                injury_chance = 0.06 if not a.has_tool else 0.03
                if self.rng.random() < injury_chance:
                    dmg = self.rng.randint(2, 8)
                    a.health -= dmg
                    info["events"].append(f"gather_injury_{dmg}")

                # Donation policy (makes communal builds possible):
                # - if role is build/wood/stone: donate more materials
                # - otherwise donate modestly
                if a.role in ("build", "wood", "stone"):
                    donate_food = max(0, a.food_store - 1)
                    donate_water = max(0, a.water_store - 1)
                    donate_wood = max(0, a.wood - 1)
                    donate_stone = max(0, a.stone - 1)
                else:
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
                # convert some personal materials into communal organization (soft cooperation)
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

            # Role "build" makes build attempts more meaningful:
            # If not enough communal stock, builder tries to dump all personal materials
            if a.role == "build":
                if a.wood > 0:
                    self.world.stock["wood"] += a.wood
                    info["events"].append(f"builder_dump_wood_{a.wood}")
                    a.wood = 0
                if a.stone > 0:
                    self.world.stock["stone"] += a.stone
                    info["events"].append(f"builder_dump_stone_{a.stone}")
                    a.stone = 0

            if not self.world.communal_fire:
                self._maybe_build_communal("communal_fire", self.world.day, info["events"])
            elif not self.world.communal_shelter:
                built = self._maybe_build_communal("communal_shelter", self.world.day, info["events"])
                if (not built) and a.known_cave > 0 and self.world.stock["wood"] >= 30 and self.world.stock["stone"] >= 20:
                    self.world.stock["wood"] -= 30
                    self.world.stock["stone"] -= 20
                    self.world.communal_shelter = True
                    if self.world.first_build_day["communal_shelter"] is None:
                        self.world.first_build_day["communal_shelter"] = self.world.day
                    info["events"].append("built_communal_shelter_via_cave")
            elif not self.world.communal_storage:
                self._maybe_build_communal("communal_storage", self.world.day, info["events"])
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

        self._apply_daily_needs(a)
        self._death_check(a)

        a.day += 1
        return reward, info

    def step_day(self):
        self._seasonal_update()
        self._world_decay()
        self.world.day += 1
        # reset bulletin (new day)
        self.world.bulletin = {r: 0 for r in ROLES}


# -----------------------------
# Fitness + Simulation
# -----------------------------
def evaluate_population(
        brain: LinearBrain,
        days: int,
        seed: int,
        log_path: Optional[str] = None
) -> Tuple[float, Dict]:
    sim = EvoWorld(seed=seed)
    sim.reset()

    total_life_days = 0.0
    total_log_percap = 0.0
    need_severity_sum = 0.0
    collapse_events = 0

    alive_day30: Optional[int] = None
    extinction_day: Optional[int] = None

    prev_alive = N_AGENTS
    built_any = {"communal_fire": 0, "communal_shelter": 0, "communal_storage": 0}

    fout = open(log_path, "w", encoding="utf-8") if log_path else None

    for t in range(days):
        alive_list = sim.alive_agents()
        alive = len(alive_list)
        alive_ratio = alive / float(N_AGENTS)

        # record day30 alive
        if sim.world.day == 30 and alive_day30 is None:
            alive_day30 = alive

        # collapse detection
        total_life_days += alive
        if t > 0 and prev_alive > 0:
            drop = prev_alive - alive
            if drop / float(prev_alive) >= COLLAPSE_ALPHA:
                collapse_events += 1
        prev_alive = alive

        # per-cap stock utility
        eps = 1e-6
        food_pc = sim.world.stock["food"] / (alive + eps)
        water_pc = sim.world.stock["water"] / (alive + eps)
        total_log_percap += math.log1p(max(0.0, food_pc)) + math.log1p(max(0.0, water_pc))

        # need severity penalty
        if alive > 0:
            avg_h = sum(a.hunger for a in alive_list) / alive
            avg_t = sum(a.thirst for a in alive_list) / alive
            need_severity_sum += (avg_h / 120.0) + (avg_t / 120.0)

        if alive == 0:
            extinction_day = sim.world.day
            if fout:
                fout.write(json.dumps({
                    "type": "extinction",
                    "day": sim.world.day,
                    "world": {
                        "stock": dict(sim.world.stock),
                        "nodes": dict(sim.world.nodes),
                        "built": {
                            "communal_fire": sim.world.communal_fire,
                            "communal_shelter": sim.world.communal_shelter,
                            "communal_storage": sim.world.communal_storage,
                        },
                        "first_build_day": dict(sim.world.first_build_day),
                    }
                }, ensure_ascii=False) + "\n")
            break

        # ---------- bulletin build ----------
        # We let brain choose actions, but bulletin is filled as communicate actions happen.
        action_counts = {k: 0 for k in ACTIONS}
        role_counts = {r: 0 for r in ROLES}

        for a in alive_list:
            act, scores, x = brain.act(a, sim.world, alive_ratio)
            action_counts[act] += 1

            # if agent will communicate, we still step it (it sets role) and bulletin records it
            rwd, info = sim.step_agent(a, act)

            # update bulletin if role changed by communication
            if act == "communicate":
                role_counts[a.role] += 1
                sim.world.bulletin[a.role] += 1

            built_any["communal_fire"] = 1 if sim.world.communal_fire else built_any["communal_fire"]
            built_any["communal_shelter"] = 1 if sim.world.communal_shelter else built_any["communal_shelter"]
            built_any["communal_storage"] = 1 if sim.world.communal_storage else built_any["communal_storage"]

            if fout:
                rec = {
                    "type": "agent_step",
                    "day": sim.world.day,
                    "agent_id": a.id,
                    "action": act,
                    "info": info,
                    "agent_state": asdict(a),
                    "world_state": {
                        "stock": dict(sim.world.stock),
                        "built": {
                            "communal_fire": sim.world.communal_fire,
                            "communal_shelter": sim.world.communal_shelter,
                            "communal_storage": sim.world.communal_storage,
                        },
                        "first_build_day": dict(sim.world.first_build_day),
                        "season": sim.world.env.season,
                        "bulletin": dict(sim.world.bulletin),
                    },
                    "brain_scores": [float(s) for s in scores],
                    "brain_input": [float(v) for v in x],
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

        # day summary
        if fout:
            fout.write(json.dumps({
                "type": "day_summary",
                "day": sim.world.day,
                "alive": len(sim.alive_agents()),
                "action_counts": {k: v for k, v in action_counts.items() if v > 0},
                "role_counts": {k: v for k, v in role_counts.items() if v > 0},
                "world_stock": dict(sim.world.stock),
                "built": {
                    "communal_fire": sim.world.communal_fire,
                    "communal_shelter": sim.world.communal_shelter,
                    "communal_storage": sim.world.communal_storage,
                },
                "first_build_day": dict(sim.world.first_build_day),
                "bulletin": dict(sim.world.bulletin),
            }, ensure_ascii=False) + "\n")

        sim.step_day()

    if fout:
        fout.close()

    final_alive = len(sim.alive_agents())
    extinct = (final_alive == 0)

    # ---------- fitness ----------
    fitness = 0.0
    fitness += FIT_LIFE_DAYS * total_life_days
    fitness += FIT_LOG_PER_CAP * total_log_percap
    fitness -= FIT_NEED_SEVERITY * need_severity_sum
    fitness -= FIT_COLLAPSE * collapse_events

    # day30 bonus
    if alive_day30 is not None:
        fitness += FIT_DAY30_BONUS * alive_day30

    # communal build bonus (and earlier is better)
    build_bonus = 0.0
    for key, done in built_any.items():
        if done:
            build_bonus += FIT_BUILD_BONUS
            bd = sim.world.first_build_day.get(key)
            if bd is not None:
                build_bonus += FIT_BUILD_EARLY_BONUS * max(0, (days - bd))
    fitness += build_bonus

    # extinction penalties (early extinction much worse)
    if extinct:
        fitness -= FIT_EXTINCTION_BASE
        if extinction_day is None:
            extinction_day = sim.world.day
        remaining = max(0, days - extinction_day)
        fitness -= FIT_EXTINCTION_EARLY * remaining

    summary = {
        "fitness": fitness,
        "days_ran": sim.world.day,
        "final_alive": final_alive,
        "alive_day30": alive_day30,
        "built": dict(built_any),
        "first_build_day": dict(sim.world.first_build_day),
        "world_stock": dict(sim.world.stock),
        "world_nodes": dict(sim.world.nodes),
        "collapse_events": collapse_events,
        "extinction_day": extinction_day,
        "metrics": {
            "total_life_days": total_life_days,
            "total_log_percap": total_log_percap,
            "need_severity_sum": need_severity_sum,
            "build_bonus": build_bonus,
        }
    }
    return fitness, summary


# -----------------------------
# Evolution runner
# -----------------------------
def evolve(
        generations: int = DEFAULT_GENERATIONS,
        pop_size: int = DEFAULT_POP_SIZE,
        elite_k: int = DEFAULT_ELITE_K,
        eval_days: int = DEFAULT_EVAL_DAYS,
        master_seed: int = 7,
        log_path: str = "evo_evolution_log.jsonl",
        champion_path: str = "champion_brain.json",
):
    rng = random.Random(master_seed)
    pop = [random_brain(rng) for _ in range(pop_size)]

    with open(log_path, "w", encoding="utf-8") as f:
        for gen in range(generations):
            scored = []
            for _i, br in enumerate(pop):
                seed = rng.randint(0, 10**9)
                fit, summ = evaluate_population(br, days=eval_days, seed=seed, log_path=None)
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
                f"[GEN {gen}] best_fit={best_fit:.2f} "
                f"alive_final={best_sum['final_alive']}/{N_AGENTS} "
                f"alive_day30={best_sum['alive_day30']} "
                f"built={best_sum['built']} first_build={best_sum['first_build_day']} "
                f"ext_day={best_sum['extinction_day']}"
            )

            with open(champion_path, "w", encoding="utf-8") as cf:
                json.dump({"W": best_brain.W, "summary": best_sum}, cf, ensure_ascii=False, indent=2)

            elites = [scored[i][1] for i in range(min(elite_k, len(scored)))]
            next_pop = elites[:]
            while len(next_pop) < pop_size:
                p1 = rng.choice(elites)
                p2 = rng.choice(elites)
                child = crossover(p1, p2, rng)
                child = mutate(child, rng, rate=0.11, sigma=0.24)
                next_pop.append(child)
            pop = next_pop

    print("Evolution done.")
    print("Champion saved:", champion_path)
    print("Evolution log:", log_path)


def run_champion(
        champion_path: str = "champion_brain.json",
        days: int = 220,
        seed: int = 7,
        log_path: str = "champion_run.jsonl",
):
    with open(champion_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    brain = LinearBrain(data["W"])

    fit, summ = evaluate_population(brain, days=days, seed=seed, log_path=log_path)

    print("=== CHAMPION SUMMARY ===")
    print("fitness:", round(fit, 2))
    print("days_ran:", summ["days_ran"])
    print("alive_day30:", summ["alive_day30"])
    print("final_alive:", summ["final_alive"], "/", N_AGENTS)
    print("built:", summ["built"])
    print("first_build_day:", summ["first_build_day"])
    print("collapse_events:", summ["collapse_events"])
    print("extinction_day:", summ["extinction_day"])
    print("world_stock:", summ["world_stock"])
    print("world_nodes:", summ["world_nodes"])
    print("log_written:", log_path)


if __name__ == "__main__":
    evolve(
        generations=40,
        pop_size=90,
        elite_k=12,
        eval_days=160,
        master_seed=7,
        log_path="evo_evolution_log.jsonl",
        champion_path="champion_brain.json",
    )

    run_champion(
        champion_path="champion_brain.json",
        days=220,
        seed=7,
        log_path="champion_run.jsonl",
    )
