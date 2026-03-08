# evo_simC_v4.py  (Option C v4: multi-brain groups + message logging + survival-first gating)
import random
import json
import math
import time
from dataclasses import dataclass, asdict, field
from typing import Dict, List, Tuple, Optional

# -----------------------------
# Config
# -----------------------------
ACTIONS = [
    "water", "food", "rest", "warmth", "shade", "heal",
    "explore", "gather", "craft", "build", "socialize", "message"
]

# Population
N_AGENTS = 200
GROUP_NAMES = ["SCOUT", "GATHER", "BUILDER", "CARE"]
N_GROUPS = len(GROUP_NAMES)
N_REGIONS = N_GROUPS
REGION_NAMES = ["FOREST", "QUARRY", "FIELDS", "SPRINGS"]

# Shared stock
DEFAULT_WORLD_STOCK = {"wood": 0, "stone": 0, "food": 0, "water": 0}
INITIAL_WORLD_STOCK = {"wood": 0, "stone": 0, "food": 0, "water": 0}

# Region stock: each region has a dominant resource + baseline food/water
REGION_BASE_STOCK = {"wood": 20, "stone": 20, "food": 120, "water": 120}
REGION_DOMINANT = {
    0: "wood",   # SCOUT region
    1: "food",   # GATHER region
    2: "stone",  # BUILDER region
    3: "water",  # CARE region
}
REGION_DOMINANT_BONUS = 180
REGION_ANIMAL_BASE = 90
REGION_ANIMAL_FOOD_BONUS = 60
REGION_ANIMAL_CAP = 220
ANIMAL_REGEN_MIN = 1
ANIMAL_REGEN_MAX = 4

# Weather-driven water renewal (sustainable water cycle)
RAIN_CHANCE_BY_SEASON = {
    0: 0.18,  # mild season
    1: 0.10,  # hot/dry
    2: 0.22,  # wet season
    3: 0.14,  # cold
}
RAIN_REGION_WATER_MIN = 5
RAIN_REGION_WATER_MAX = 14
RAIN_WORLD_WATER_MIN = 1
RAIN_WORLD_WATER_MAX = 5
REGION_TRAVEL_CHANCE = 0.12
EMERGENCY_RELOCATE = True
EMERGENCY_MOVE_COST = 1

# Map (web visualization grid)
MAP_W = 80
MAP_H = 60
REGION_W = MAP_W // 2
REGION_H = MAP_H // 2

# Warmup + reflex settings
WARMUP_DAYS = 20
WARMUP_RISK_SCALE = 0.45
TARGET_WATER_STOCK = 120
TARGET_FOOD_STOCK = 120

# Social + messaging
SOCIAL_DECAY = 0.06
SOCIAL_GAIN = 0.22
SOCIAL_MORALE_BOOST = 2
SOCIAL_MORALE_PENALTY = 2

BOARD_DECAY = 0.60
MSG_COST_ENERGY = 2

# Communal build costs
COMMUNAL_FIRE_COST = {"wood": 28, "stone": 8}
COMMUNAL_SHELTER_COST = {"wood": 50, "stone": 24}
COMMUNAL_STORAGE_COST = {"wood": 36, "stone": 16}

# Resource decay
DECAY_NO_STORAGE_FOOD = 0.12
DECAY_NO_STORAGE_WATER = 0.07
DECAY_WITH_STORAGE_FOOD = 0.02
DECAY_WITH_STORAGE_WATER = 0.01

# Consumption / gathering balance (v6 tuning)
WATER_RELIEF_SELF = 28
WATER_RELIEF_REGION = 26
WATER_RELIEF_COMMUNAL = 24
FOOD_RELIEF_SELF = 28
FOOD_RELIEF_REGION = 26
FOOD_RELIEF_COMMUNAL = 24

GATHER_KNOWLEDGE_TH = 4
GATHER_DISCOVERY_CHANCE_NO_KNOWN = 0.45
KEEP_FOOD_RESERVE = 2
KEEP_WATER_RESERVE = 2
KEEP_WOOD_RESERVE = 3
KEEP_STONE_RESERVE = 3
DONATE_EXCESS_FRACTION = 0.50
LATE_DONATE_EXCESS_FRACTION = 0.30
LATE_KEEP_FOOD_BONUS = 2
LATE_KEEP_WATER_BONUS = 2

# --- Survival thresholds
CRIT_THIRST = 90
CRIT_HUNGER = 90
CRIT_ENERGY = 15
USE_HARD_OVERRIDE = False
ENFORCE_MIN_SURVIVAL_DAYS = False
HEAL_ACTIVE_HEALTH_TH = 65
HEAL_SUPPRESS_HEALTH_TH = 80

# Conditional priority triggers (consume > gather > others)
PRIORITY_STOCK_TH = 10
PRIORITY_THIRST_TH = 65
PRIORITY_HUNGER_TH = 65
WATER_URGENCY_THIRST = 75
FOOD_URGENCY_HUNGER = 75
BUILD_READINESS_MIN = 0.60
BUILD_CLOSE_READINESS_TH = 0.70
LATE_PHASE_DAY = 25
CONSUME_PRIORITY_DAY = 20
RESOURCE_HOLD_MISSING_TH = 0.20
RESOURCE_HOLD_BUILD_BONUS = 0.30
RESOURCE_HOLD_CRAFT_SUPPRESS = 0.65

# --- Soft survival shaping (NEW in v4)
# risk in [0,1] -> gate = 1-risk; high risk boosts survival actions and suppresses long-horizon actions
SOFT_RISK_ON = True
RISK_FOCUS_TH = 0.35          # risk above this => start heavily prioritizing survival
SURVIVAL_BOOST_K = 1.20       # how strongly to boost water/food/rest as risk increases
NON_SURVIVAL_SUPPRESS_K = 0.85 # how strongly to suppress build/explore/message as risk increases

# Fitness weights (v7: long-horizon survival objective)
SURVIVAL_TARGET_DAY = 200
FIT_ALIVE_TARGET = 5000.0
FIT_ALIVE_AUC = 2200.0

FIT_RISK_SUM = 900.0           # BIG penalty (rebalanced)
FIT_RISK_SPIKE = 1400.0        # penalty for sudden spikes (rebalanced)
FIT_EXTINCTION = 900.0
FIT_DAILY_DIEOFF = 450.0

FIT_TECH = 300.0               # still useful but gated by survival
FIT_BOARD_USE = 0.06           # small, gated
FIT_ROLE = 0.12                # role score, gated (reduced to avoid over-optimization)
FIT_COLLAPSE = 50.0

FIT_HEAL_SPAM = 0.25

GATE_MIN = 0.15                # keep some long-horizon reward even under high risk

COLLAPSE_ALPHA = 0.25

# Evolution params
GENERATIONS = 45
POP_SIZE = 90
ELITE_K = 12
EVAL_DAYS = 140
EVAL_MULTI_SEED_K = 3
CHAMPION_RUN_DAYS = 220
MASTER_SEED = 7

# Outputs
EVOLUTION_LOG = "evo_evolution_log.jsonl"
CHAMPION_JSON = "champion_brain.json"
CHAMPION_RUN_LOG = "champion_run.jsonl"
MESSAGES_LOG = "messages_log.jsonl"

# Visualization
VISUALIZE = False
VISUALIZE_DAY_SLEEP = 0.03
WEB_VIZ = True
WEB_VIZ_PATH = "viz_state.json"
WEB_VIZ_DAY_SLEEP = 0.08

# Run mode: "champion_only", "evolve_then_champion", "evolve_only"
RUN_MODE = "champion_only"


# -----------------------------
# Agent / World State
# -----------------------------
@dataclass
class AgentState:
    id: int
    group: int
    region: int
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


@dataclass
class EnvState:
    season: int = 0
    day_temp_base: float = 18.0
    night_cold: float = -8.0
    danger_level: float = 0.10
    discovery_bias: float = 1.0
    rain_today: bool = False


@dataclass
class WorldState:
    day: int = 0
    env: EnvState = field(default_factory=EnvState)
    stock: Dict[str, int] = field(default_factory=lambda: dict(INITIAL_WORLD_STOCK))
    region_stock: List[Dict[str, int]] = field(default_factory=list)
    agent_pos: Dict[int, Tuple[int, int]] = field(default_factory=dict)

    communal_fire: bool = False
    communal_shelter: bool = False
    communal_storage: bool = False

    first_build_day: Dict[str, Optional[int]] = field(default_factory=lambda: {
        "communal_fire": None,
        "communal_shelter": None,
        "communal_storage": None,
    })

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
# Utils
# -----------------------------
def _clip01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)

def _clamp_int(x: int, lo: int, hi: int) -> int:
    return lo if x < lo else (hi if x > hi else x)

def _softsign(x: float) -> float:
    return x / (1.0 + abs(x))

def _norm(x: float, lo: float, hi: float) -> float:
    if hi == lo:
        return 0.0
    return (x - lo) / (hi - lo)


# -----------------------------
# Survival risk model (NEW)
# -----------------------------
def agent_risk(a: AgentState) -> float:
    """
    Risk in [0,1]. 0=stable, 1=near-death.
    Conservative: thirst/hunger dominate; energy+health contribute.
    """
    r_thirst = _clip01(a.thirst / 120.0)
    r_hunger = _clip01(a.hunger / 120.0)
    r_energy = _clip01((20.0 - a.energy) / 20.0)  # energy <20 ramps risk
    r_health = _clip01((60.0 - a.health) / 60.0)  # health <60 ramps risk

    # Temperature stress (very rough)
    # below 0 or above 38 is harmful in your dynamics; push risk when out of comfort band.
    cold = _clip01((0.0 - a.temperature) / 20.0) if a.temperature < 0.0 else 0.0
    hot = _clip01((a.temperature - 38.0) / 12.0) if a.temperature > 38.0 else 0.0
    r_temp = _clip01(max(cold, hot))

    # Weighted max + blend
    r = max(0.55 * max(r_thirst, r_hunger), 0.25 * r_energy, 0.20 * r_health, 0.20 * r_temp)
    return _clip01(r)


# -----------------------------
# Features (Brain input)
# -----------------------------
def featurize(agent: AgentState, world: WorldState, alive_ratio: float) -> List[float]:
    eps = 1e-6
    alive_est = max(1.0, N_AGENTS * alive_ratio)
    food_pc = world.stock["food"] / (alive_est + eps)
    water_pc = world.stock["water"] / (alive_est + eps)

    b = world.msg_board
    def b01(key, scale=50.0):
        return 0.5 + 0.5 * _softsign(b.get(key, 0.0) / scale)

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

        _norm(agent.known_water, 0, 10),
        _norm(agent.known_food, 0, 10),
        _norm(agent.known_cave, 0, 6),
        _norm(agent.known_wood, 0, 10),
        _norm(agent.known_stone, 0, 10),

        _clip01(agent.social_sat),
        _clip01(alive_ratio),

        _clip01(food_pc / 3.0),
        _clip01(water_pc / 3.0),

        1.0 if world.communal_fire else 0.0,
        1.0 if world.communal_shelter else 0.0,
        1.0 if world.communal_storage else 0.0,

        _norm(world.env.season, 0, 3),

        b01("need_water"),
        b01("need_food"),
        b01("need_help"),
        b01("found_water"),
        b01("found_food"),
        b01("found_wood"),
        b01("found_stone"),
        b01("call_build"),
        b01("call_explore"),

        _norm(agent.group, 0, max(1, N_GROUPS - 1)),
        _norm(agent.region, 0, max(1, N_REGIONS - 1)),

        # NEW: local survival risk as an explicit feature
        agent_risk(agent),
    ]
    return feats

FEATURE_DIM = len(featurize(AgentState(id=0, group=0, region=0), WorldState(), 1.0))


# -----------------------------
# Brains (Option C: per group)
# -----------------------------
class LinearBrain:
    def __init__(self, W: List[List[float]]):
        self.W = W

    def scores(self, x: List[float]) -> List[float]:
        out = []
        for i in range(len(ACTIONS)):
            s = 0.0
            wi = self.W[i]
            for j in range(FEATURE_DIM):
                s += wi[j] * x[j]
            out.append(s)
        return out


class GroupBrain:
    def __init__(self, brains: List[LinearBrain]):
        self.brains = brains

    def act_raw(self, agent: AgentState, world: WorldState, alive_ratio: float) -> Tuple[str, List[float], List[float]]:
        x = featurize(agent, world, alive_ratio)
        sc = self.brains[agent.group].scores(x)
        return "", sc, x

    def act(self, agent: AgentState, world: WorldState, alive_ratio: float) -> Tuple[str, List[float], List[float]]:
        _, sc, x = self.act_raw(agent, world, alive_ratio)
        idx = {a: i for i, a in enumerate(ACTIONS)}

        # Score-space scaling for additive reflex modulation.
        # Keeps behavior stable even when raw logits are mostly negative.
        score_scale = sum(abs(v) for v in sc) / max(1, len(sc))
        score_scale = max(1.0, score_scale)

        def add_bias(action_name: str, unit_bias: float):
            sc[idx[action_name]] += unit_bias * score_scale

        # --- Soft survival shaping (NEW)
        if SOFT_RISK_ON:
            r = agent_risk(agent)
            pressure = max(0.0, (r - 0.10))

            # Additive boosts for survival actions.
            add_bias("water", 0.85 * SURVIVAL_BOOST_K * pressure)
            add_bias("food", 0.80 * SURVIVAL_BOOST_K * pressure)
            add_bias("rest", 0.70 * SURVIVAL_BOOST_K * pressure)

            # Additive suppression for long-horizon actions.
            suppress_u = NON_SURVIVAL_SUPPRESS_K * pressure
            add_bias("build", -0.75 * suppress_u)
            add_bias("explore", -0.60 * suppress_u)
            add_bias("message", -0.45 * suppress_u)
            add_bias("craft", -0.55 * suppress_u)

            # Near-critical extra penalty to non-survival actions.
            if r >= RISK_FOCUS_TH:
                p = (r - RISK_FOCUS_TH) / max(1e-6, (1.0 - RISK_FOCUS_TH))
                for a_name in ("warmth", "shade", "heal", "explore", "gather", "craft", "build", "socialize", "message"):
                    add_bias(a_name, -0.45 * p)

        # --- Warmup: boost gather/explore/socialize early to seed coordination
        if world.day < WARMUP_DAYS:
            for a_name in ("gather", "explore", "socialize", "message"):
                add_bias(a_name, 0.20)

        # --- Intrinsic motivation (soft, non-forcing)
        # low social satisfaction -> gently prefer socialize
        if agent.social_sat < 0.4:
            add_bias("socialize", 0.22)
        # global stock low -> nudge gather
        if world.stock["water"] < TARGET_WATER_STOCK or world.stock["food"] < TARGET_FOOD_STOCK:
            add_bias("gather", 0.22)
        # high need signals -> nudge message (coordination)
        if world.msg_board["need_water"] + world.msg_board["need_food"] > 30.0 and agent.energy > 15:
            add_bias("message", 0.15)

        # --- Human-like instinct/reflex layer (non-coercive)
        # No direct action forcing; only smooth score modulation.
        thirst_u = _clip01(agent.thirst / 120.0)
        hunger_u = _clip01(agent.hunger / 120.0)
        fatigue_u = _clip01((100.0 - agent.energy) / 100.0)
        heal_need_u = _clip01((HEAL_ACTIVE_HEALTH_TH - agent.health) / float(max(1, HEAL_ACTIVE_HEALTH_TH))) if agent.health < HEAL_ACTIVE_HEALTH_TH else 0.0
        cold_u = _clip01((8.0 - agent.temperature) / 18.0) if agent.temperature < 8.0 else 0.0
        heat_u = _clip01((agent.temperature - 34.0) / 14.0) if agent.temperature > 34.0 else 0.0
        risk_u = agent_risk(agent)

        # Homeostatic priorities
        add_bias("water", 1.05 * thirst_u)
        add_bias("food", 0.95 * hunger_u)
        add_bias("rest", 0.70 * fatigue_u)
        add_bias("heal", 0.80 * heal_need_u)
        if agent.health < 50:
            add_bias("heal", 0.20)
        if heal_need_u == 0.0:
            add_bias("heal", -0.55)
        if agent.health >= HEAL_SUPPRESS_HEALTH_TH:
            add_bias("heal", -0.55)
        elif agent.health >= HEAL_ACTIVE_HEALTH_TH:
            add_bias("heal", -0.25)
        # Adaptive low-dose heal return: allow a mild heal tendency in the
        # 55-65 health band when primary needs are not urgent.
        if 55 <= agent.health < HEAL_ACTIVE_HEALTH_TH and agent.hunger < 75 and agent.thirst < 75 and agent.energy > 20:
            add_bias("heal", 0.14)
        if agent.hunger >= 80 or agent.thirst >= 80:
            add_bias("heal", -0.20)
        if cold_u > 0:
            add_bias("warmth", 0.80 * cold_u)
        if heat_u > 0:
            add_bias("shade", 0.80 * heat_u)
        # If temperature is already comfortable, de-prioritize thermal actions.
        if cold_u == 0:
            add_bias("warmth", -0.40)
        if heat_u == 0:
            add_bias("shade", -0.55)
        # Cross-inhibit opposite thermal action when one side is clearly needed.
        if cold_u > 0:
            add_bias("shade", -0.25 * cold_u)
        if heat_u > 0:
            add_bias("warmth", -0.25 * heat_u)

        # Low-energy reflex: suppress costly actions, still not zeroing them.
        low_energy = _clip01((30.0 - agent.energy) / 30.0) if agent.energy < 30 else 0.0
        if low_energy > 0:
            add_bias("explore", -0.55 * low_energy)
            add_bias("build", -0.50 * low_energy)
            add_bias("craft", -0.45 * low_energy)
            add_bias("message", -0.35 * low_energy)
            add_bias("rest", 0.35 * low_energy)

        # Curiosity reflex under low risk + low known sources.
        known_total = agent.known_water + agent.known_food + agent.known_wood + agent.known_stone + agent.known_cave
        novelty_need = _clip01((3.0 - known_total) / 3.0) if known_total < 3 else 0.0
        if risk_u < 0.35 and novelty_need > 0:
            add_bias("explore", 0.40 * novelty_need)

        # Conditional ordering:
        # consume water/food > gather water/food > all other tasks
        # only when shortage/risk triggers are active.
        local_water = 0
        local_food = 0
        if world.region_stock and 0 <= agent.region < len(world.region_stock):
            local_water = int(world.region_stock[agent.region].get("water", 0))
            local_food = int(world.region_stock[agent.region].get("food", 0))

        consume_water_available = (agent.water_store > 0) or (local_water > 0) or (world.stock["water"] > 0)
        consume_food_available = (agent.food_store > 0) or (local_food > 0) or (world.stock["food"] > 0)

        water_priority_on = (world.stock["water"] < PRIORITY_STOCK_TH) or (agent.thirst >= PRIORITY_THIRST_TH)
        food_priority_on = (world.stock["food"] < PRIORITY_STOCK_TH) or (agent.hunger >= PRIORITY_HUNGER_TH)

        # Day>=20: prefer direct consumption over extra gathering when food/water
        # is already reachable, to reduce late-phase starvation/thirst cascades.
        if world.day >= CONSUME_PRIORITY_DAY:
            late_consume_u = _clip01((world.day - CONSUME_PRIORITY_DAY) / 24.0)
            if consume_water_available and agent.thirst >= 45:
                add_bias("water", 0.85 * late_consume_u + 0.40)
                add_bias("gather", -0.30 * late_consume_u - 0.10)
                add_bias("explore", -0.20 * late_consume_u)
            # Late phase, no reachable water: bias toward finding water instead
            # of repeatedly gathering non-water resources.
            if (not consume_water_available) and agent.thirst >= 60:
                add_bias("explore", 0.40 * late_consume_u + 0.20)
                add_bias("gather", -0.18 * late_consume_u)
            if consume_food_available and agent.hunger >= 45:
                add_bias("food", 0.95 * late_consume_u + 0.45)
                add_bias("gather", -0.35 * late_consume_u - 0.10)
                add_bias("explore", -0.22 * late_consume_u)
            if (consume_food_available and agent.hunger >= 60) or (consume_water_available and agent.thirst >= 60):
                add_bias("build", -0.25 * late_consume_u)
                add_bias("craft", -0.20 * late_consume_u)

        if water_priority_on or food_priority_on:
            # baseline suppression for unrelated tasks under urgent resource state
            for a_name in ("build", "craft", "message", "socialize"):
                add_bias(a_name, -0.40)
            if agent.energy < 35:
                add_bias("explore", -0.35)

        if water_priority_on:
            if consume_water_available:
                add_bias("water", 1.40)
                add_bias("gather", 0.35)
            else:
                add_bias("water", -0.55)
                add_bias("gather", 1.05)

            if food_priority_on:
                if consume_food_available:
                    add_bias("food", 1.35)
                    add_bias("gather", 0.30)
                else:
                    add_bias("food", -0.55)
                    add_bias("gather", 0.95)

        # Water-specific urgency tuning: prioritize drinking when thirst is high
        # and accessible water exists, otherwise prioritize gathering/search.
        local_water_access = local_water + int(world.stock["water"]) + int(agent.water_store)
        thirst_emergency_u = _clip01((agent.thirst - WATER_URGENCY_THIRST) / max(1.0, (120.0 - WATER_URGENCY_THIRST)))
        water_scarcity_u = _clip01((PRIORITY_STOCK_TH - float(local_water_access)) / max(1.0, float(PRIORITY_STOCK_TH)))
        if thirst_emergency_u > 0:
            if local_water_access > 0:
                add_bias("water", 0.90 * thirst_emergency_u + 0.35 * water_scarcity_u)
                add_bias("gather", 0.20 * thirst_emergency_u)
            else:
                add_bias("water", -0.45 * thirst_emergency_u)
                add_bias("gather", 0.85 * thirst_emergency_u + 0.35 * water_scarcity_u)
                add_bias("explore", 0.20 * thirst_emergency_u)

        # Food-specific urgency tuning (symmetry with water urgency).
        local_food_access = local_food + int(world.stock["food"]) + int(agent.food_store)
        hunger_emergency_u = _clip01((agent.hunger - FOOD_URGENCY_HUNGER) / max(1.0, (120.0 - FOOD_URGENCY_HUNGER)))
        food_scarcity_u = _clip01((PRIORITY_STOCK_TH - float(local_food_access)) / max(1.0, float(PRIORITY_STOCK_TH)))
        if hunger_emergency_u > 0:
            if local_food_access > 0:
                # Prefer direct consumption over gathering when food is reachable now.
                add_bias("food", 1.30 * hunger_emergency_u + 0.45 * food_scarcity_u + 0.20)
                add_bias("gather", 0.10 * hunger_emergency_u)
            else:
                add_bias("food", -0.45 * hunger_emergency_u)
                add_bias("gather", 0.85 * hunger_emergency_u + 0.35 * food_scarcity_u)
                add_bias("explore", 0.20 * hunger_emergency_u)
            add_bias("build", -0.20 * hunger_emergency_u)

        # Late-phase survival stabilization: hunger tends to become dominant after long runs.
        # Keep this soft (bias only), no forced actions.
        if world.day >= LATE_PHASE_DAY:
            late_u = _clip01((world.day - LATE_PHASE_DAY) / 20.0)
            if agent.hunger >= PRIORITY_HUNGER_TH:
                if consume_food_available:
                    add_bias("food", 1.05 * late_u + 0.55)
                    add_bias("gather", -0.30 * late_u)
                else:
                    add_bias("food", 0.95 * late_u + 0.45)
                    add_bias("gather", 0.35 * late_u + 0.15)
                add_bias("build", -0.30 * late_u)
            elif world.stock["food"] <= PRIORITY_STOCK_TH and local_food <= PRIORITY_STOCK_TH:
                add_bias("gather", 0.30 * late_u)
                add_bias("explore", 0.15 * late_u)

        # Build readiness: build should be preferred only when communal stock
        # is reasonably close to the next target's cost profile.
        next_cost = None
        if not world.communal_fire:
            next_cost = COMMUNAL_FIRE_COST
        elif not world.communal_shelter:
            next_cost = COMMUNAL_SHELTER_COST
        elif not world.communal_storage:
            next_cost = COMMUNAL_STORAGE_COST

        if next_cost is not None:
            wood_ratio = world.stock["wood"] / max(1.0, float(next_cost["wood"]))
            stone_ratio = world.stock["stone"] / max(1.0, float(next_cost["stone"]))
            readiness = min(wood_ratio, stone_ratio)
            survival_stable = (
                agent.hunger < 70 and agent.thirst < 70 and agent.energy > 25 and risk_u < 0.55
            )
            if readiness < BUILD_READINESS_MIN:
                suppress_u = _clip01((BUILD_READINESS_MIN - readiness) / max(1e-6, BUILD_READINESS_MIN))
                add_bias("build", -0.95 * suppress_u)
                add_bias("gather", 0.40 * suppress_u)
                if next_cost["wood"] > world.stock["wood"] or next_cost["stone"] > world.stock["stone"]:
                    add_bias("craft", -0.20 * suppress_u)
            elif readiness >= 1.0:
                boost_u = _clip01(readiness - 1.0)
                add_bias("build", 0.55 + 0.30 * boost_u)
            elif readiness >= 0.80 and survival_stable:
                close_u = _clip01((readiness - 0.80) / 0.20)
                add_bias("build", 0.35 + 0.30 * close_u)
                add_bias("gather", -0.10 * close_u)

            # If survival is stable and materials are close, push builders to close structures.
            if survival_stable and readiness >= 0.75:
                if agent.group == 2:  # BUILDER
                    add_bias("build", 0.30)
                add_bias("build", 0.12)
            # If fire exists but shelter is pending, gently support material readiness.
            # This avoids build spam while nudging gather toward closing deficits.
            if world.communal_fire and (not world.communal_shelter) and next_cost == COMMUNAL_SHELTER_COST:
                miss_wood = max(0, next_cost["wood"] - world.stock["wood"])
                miss_stone = max(0, next_cost["stone"] - world.stock["stone"])
                miss_u = _clip01((miss_wood / max(1.0, next_cost["wood"]) + miss_stone / max(1.0, next_cost["stone"])) * 0.5)
                if miss_u > 0:
                    add_bias("gather", 0.28 * miss_u)
                    add_bias("craft", 0.10 * miss_u)
                    if agent.group == 2:
                        add_bias("gather", 0.18 * miss_u)
                        add_bias("explore", -0.12 * miss_u)
                        add_bias("socialize", -0.08 * miss_u)

            # Builder support near closure: when readiness is close but incomplete,
            # prioritize short gather bursts over non-critical actions.
            if survival_stable and agent.group == 2 and BUILD_CLOSE_READINESS_TH <= readiness < 1.0:
                close_gap_u = _clip01((readiness - BUILD_CLOSE_READINESS_TH) / max(1e-6, (1.0 - BUILD_CLOSE_READINESS_TH)))
                add_bias("gather", 0.20 + 0.22 * close_gap_u)
                add_bias("explore", -0.18 * close_gap_u)
                add_bias("socialize", -0.12 * close_gap_u)

            # Resource-hold window: when target is close, avoid spending
            # wood/stone on non-build actions (especially craft) and close build.
            miss_wood_ratio = _clip01(max(0.0, (next_cost["wood"] - world.stock["wood"])) / max(1.0, float(next_cost["wood"])))
            miss_stone_ratio = _clip01(max(0.0, (next_cost["stone"] - world.stock["stone"])) / max(1.0, float(next_cost["stone"])))
            miss_close = max(miss_wood_ratio, miss_stone_ratio)
            if miss_close <= RESOURCE_HOLD_MISSING_TH and survival_stable:
                hold_u = _clip01((RESOURCE_HOLD_MISSING_TH - miss_close) / max(1e-6, RESOURCE_HOLD_MISSING_TH))
                add_bias("build", RESOURCE_HOLD_BUILD_BONUS + 0.20 * hold_u)
                add_bias("craft", -(RESOURCE_HOLD_CRAFT_SUPPRESS + 0.20 * hold_u))
                add_bias("explore", -0.20 * hold_u)
                if agent.group == 2:
                    add_bias("build", 0.22)

        # argmax
        best_i = 0
        best_v = sc[0]
        for i in range(1, len(sc)):
            if sc[i] > best_v:
                best_v = sc[i]
                best_i = i
        return ACTIONS[best_i], sc, x

    def to_json(self):
        return {"groups": [b.W for b in self.brains]}

    @staticmethod
    def from_json(d):
        return GroupBrain([LinearBrain(W) for W in d["groups"]])


def random_group_brain(rng: random.Random, sigma: float = 0.45) -> GroupBrain:
    brains = []
    for _g in range(N_GROUPS):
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


# -----------------------------
# World dynamics
# -----------------------------
class EvoWorld:
    def __init__(self, seed: int = 7):
        self.rng = random.Random(seed)
        self.world = WorldState()
        self.agents: List[AgentState] = []
        self.reset()

    def reset(self):
        self.world = WorldState()
        self.world.region_stock = []
        for r in range(N_REGIONS):
            rs = dict(REGION_BASE_STOCK)
            rs["animals"] = REGION_ANIMAL_BASE
            dom = REGION_DOMINANT.get(r)
            if dom:
                rs[dom] = rs.get(dom, 0) + REGION_DOMINANT_BONUS
                if dom == "food":
                    rs["animals"] += REGION_ANIMAL_FOOD_BONUS
            self.world.region_stock.append(rs)

        self.agents = [AgentState(id=i, group=(i % N_GROUPS), region=(i % N_REGIONS)) for i in range(N_AGENTS)]
        # init visualization positions inside each region
        self.world.agent_pos = {}
        for a in self.agents:
            rx = (a.region % 2) * REGION_W
            ry = (a.region // 2) * REGION_H
            x = self.rng.randint(rx, rx + REGION_W - 1)
            y = self.rng.randint(ry, ry + REGION_H - 1)
            self.world.agent_pos[a.id] = (x, y)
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
        self.world.env.rain_today = False
        for k in list(self.world.msg_board.keys()):
            self.world.msg_board[k] *= BOARD_DECAY

        if self.world.communal_storage:
            fdec = DECAY_WITH_STORAGE_FOOD
            wdec = DECAY_WITH_STORAGE_WATER
        else:
            fdec = DECAY_NO_STORAGE_FOOD
            wdec = DECAY_NO_STORAGE_WATER

        if self.world.stock["food"] > 0:
            self.world.stock["food"] -= max(0, int(self.world.stock["food"] * fdec))
        if self.world.stock["water"] > 0:
            self.world.stock["water"] -= max(0, int(self.world.stock["water"] * wdec))

        for k in self.world.stock:
            self.world.stock[k] = max(0, self.world.stock[k])

        # Rain replenishes water sources, preventing inevitable water exhaustion.
        rain_p = RAIN_CHANCE_BY_SEASON.get(self.world.env.season, 0.15)
        if self.rng.random() < rain_p:
            self.world.env.rain_today = True
            for rs in self.world.region_stock:
                rs["water"] = rs.get("water", 0) + self.rng.randint(RAIN_REGION_WATER_MIN, RAIN_REGION_WATER_MAX)
            self.world.stock["water"] += self.rng.randint(RAIN_WORLD_WATER_MIN, RAIN_WORLD_WATER_MAX)
            self.world.msg_board["found_water"] += 1.0

        # Wildlife regenerates daily (capped) to keep hunting sustainable.
        for rs in self.world.region_stock:
            cur = int(rs.get("animals", 0))
            regen = self.rng.randint(ANIMAL_REGEN_MIN, ANIMAL_REGEN_MAX)
            if self.world.env.season == 1:
                regen = max(0, regen - 1)
            elif self.world.env.season == 2:
                regen += 1
            rs["animals"] = min(REGION_ANIMAL_CAP, cur + regen)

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

    def safety_override(
        self,
        a: AgentState,
        thirst_th: int = CRIT_THIRST,
        hunger_th: int = CRIT_HUNGER,
        energy_th: int = CRIT_ENERGY,
    ) -> Optional[str]:
        if a.thirst >= thirst_th:
            return "water"
        if a.hunger >= hunger_th:
            return "food"
        if a.energy <= energy_th and (a.thirst < thirst_th and a.hunger < hunger_th):
            return "rest"
        return None

    def _region_resource(self, region: int, key: str) -> int:
        if not self.world.region_stock or region < 0 or region >= len(self.world.region_stock):
            return 0
        if key == "food":
            rs = self.world.region_stock[region]
            return int(rs.get("food", 0)) + int(rs.get("animals", 0))
        return int(self.world.region_stock[region].get(key, 0))

    def _best_region_for(self, key: str) -> Optional[int]:
        if not self.world.region_stock:
            return None
        best_i = None
        best_v = 0
        for i, rs in enumerate(self.world.region_stock):
            if key == "food":
                v = int(rs.get("food", 0)) + int(rs.get("animals", 0))
            else:
                v = int(rs.get(key, 0))
            if v > best_v:
                best_v = v
                best_i = i
        return best_i if best_v > 0 else None

    def _relocate_agent_to_region(self, a: AgentState, region: int, info: Dict, reason: str):
        if region == a.region:
            return
        a.region = region
        rx = (a.region % 2) * REGION_W
        ry = (a.region // 2) * REGION_H
        x = self.rng.randint(rx, rx + REGION_W - 1)
        y = self.rng.randint(ry, ry + REGION_H - 1)
        self.world.agent_pos[a.id] = (x, y)
        a.energy -= EMERGENCY_MOVE_COST
        info["events"].append(f"emergency_move_{reason}_{REGION_NAMES[region]}")

    def _emergency_relocate(self, a: AgentState, action: str, info: Dict):
        if not EMERGENCY_RELOCATE:
            return
        if not self.world.region_stock:
            return

        # If the chosen survival action cannot be satisfied locally or communally,
        # move to the richest region for that specific resource.
        if action == "water":
            local = self._region_resource(a.region, "water")
            if a.water_store <= 0 and local <= 0 and self.world.stock["water"] <= 0:
                r = self._best_region_for("water")
                if r is not None:
                    self._relocate_agent_to_region(a, r, info, "water")
        elif action == "food":
            local = self._region_resource(a.region, "food")
            if a.food_store <= 0 and local <= 0 and self.world.stock["food"] <= 0:
                r = self._best_region_for("food")
                if r is not None:
                    self._relocate_agent_to_region(a, r, info, "food")

        # Extra guard: near-critical needs while choosing non-survival actions.
        if action not in ("water", "food"):
            if a.thirst >= 80 and self._region_resource(a.region, "water") <= 0:
                r = self._best_region_for("water")
                if r is not None:
                    self._relocate_agent_to_region(a, r, info, "thirst")
            elif a.hunger >= 80 and self._region_resource(a.region, "food") <= 0:
                r = self._best_region_for("food")
                if r is not None:
                    self._relocate_agent_to_region(a, r, info, "hunger")

    def stock_reflex(self, a: AgentState) -> Optional[str]:
        # kept for compatibility; hard forcing removed in favor of soft shaping
        return None

    def step_agent(self, a: AgentState, action: str, msg_out: Optional[Dict] = None) -> Tuple[float, Dict]:
        info = {"action": action, "events": []}
        reward = 0.0
        if not a.alive:
            return reward, info

        self._emergency_relocate(a, action, info)

        if action == "water":
            if a.water_store > 0:
                a.water_store -= 1
                a.thirst -= WATER_RELIEF_SELF
                a.energy -= 2
            else:
                # prefer region stock, then communal stock
                if self.world.region_stock and self.world.region_stock[a.region].get("water", 0) > 0:
                    self.world.region_stock[a.region]["water"] -= 1
                    a.thirst -= WATER_RELIEF_REGION
                    a.energy -= 2
                    info["events"].append("took_region_water")
                elif self.world.stock["water"] > 0:
                    self.world.stock["water"] -= 1
                    a.thirst -= WATER_RELIEF_COMMUNAL
                    a.energy -= 3
                    info["events"].append("took_communal_water")
                else:
                    a.energy -= 2
                    a.morale -= 1
                    self.world.msg_board["need_water"] += 3.0

        elif action == "food":
            if a.food_store > 0:
                a.food_store -= 1
                a.hunger -= FOOD_RELIEF_SELF
                a.energy -= 3
            else:
                # prefer region stock, then communal stock
                if self.world.region_stock and self.world.region_stock[a.region].get("food", 0) > 0:
                    self.world.region_stock[a.region]["food"] -= 1
                    a.hunger -= FOOD_RELIEF_REGION
                    a.energy -= 3
                    info["events"].append("took_region_food")
                elif self.world.stock["food"] > 0:
                    self.world.stock["food"] -= 1
                    a.hunger -= FOOD_RELIEF_COMMUNAL
                    a.energy -= 4
                    info["events"].append("took_communal_food")
                else:
                    a.energy -= 2
                    a.morale -= 1
                    self.world.msg_board["need_food"] += 3.0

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
                a.health += 9
                a.energy -= 8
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
            a.energy -= MSG_COST_ENERGY
            a.hunger += 1
            a.thirst += 1
            a.morale += 1
            a.social_sat = min(1.0, a.social_sat + 0.03)

            msg_type = "status"
            payload = {}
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
                else:
                    msg_type = "need_help"
                    self.world.msg_board["need_help"] += 1.5

            info["events"].append(f"msg_{msg_type}")
            if msg_out is not None:
                msg_out.update({"msg_type": msg_type, "payload": payload})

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
                self.world.msg_board["need_help"] += 1.0

            disc_roll = self.rng.random() * self.world.env.discovery_bias
            found = "nothing"
            if disc_roll < 0.20:
                a.known_water += 1
                found = "water_source"
                self.world.msg_board["found_water"] += 2.0
            elif disc_roll < 0.40:
                a.known_food += 1
                found = "food_patch"
                self.world.msg_board["found_food"] += 2.0
            elif disc_roll < 0.55:
                a.known_wood += 1
                found = "wood_area"
                self.world.msg_board["found_wood"] += 1.5
            elif disc_roll < 0.70:
                a.known_stone += 1
                found = "stone_area"
                self.world.msg_board["found_stone"] += 1.5
            elif disc_roll < 0.78:
                a.known_cave += 1
                found = "cave"
            info["events"].append(f"found_{found}")

            # chance to travel to another region while exploring
            if self.rng.random() < REGION_TRAVEL_CHANCE and N_REGIONS > 1:
                new_region = self.rng.randrange(N_REGIONS)
                if new_region != a.region:
                    a.region = new_region
                    info["events"].append(f"moved_region_{REGION_NAMES[new_region]}")
                    # reposition inside new region for viz
                    rx = (a.region % 2) * REGION_W
                    ry = (a.region // 2) * REGION_H
                    x = self.rng.randint(rx, rx + REGION_W - 1)
                    y = self.rng.randint(ry, ry + REGION_H - 1)
                    self.world.agent_pos[a.id] = (x, y)

        elif action == "gather":
            a.energy -= 6
            a.hunger += 1
            a.thirst += 1

            if a.known_wood + a.known_stone + a.known_food + a.known_water == 0:
                # Human-like local probing: even with no explicit memory,
                # agents may discover and collect small amounts around them.
                if self.rng.random() < GATHER_DISCOVERY_CHANCE_NO_KNOWN:
                    dom = REGION_DOMINANT.get(a.region)
                    if dom in ("wood", "stone", "food", "water"):
                        if dom == "water" and self.world.region_stock[a.region].get("water", 0) > 0:
                            self.world.region_stock[a.region]["water"] -= 1
                            a.water_store += 1
                            a.known_water += 1
                            info["events"].append("found_and_gathered_water_1")
                        elif dom == "food":
                            if self.world.region_stock[a.region].get("food", 0) > 0:
                                self.world.region_stock[a.region]["food"] -= 1
                                a.food_store += 1
                                a.known_food += 1
                                info["events"].append("found_and_gathered_food_1")
                            elif self.world.region_stock[a.region].get("animals", 0) > 0:
                                self.world.region_stock[a.region]["animals"] -= 1
                                a.food_store += 1
                                a.known_food += 1
                                info["events"].append("found_and_hunted_animals_1")
                            else:
                                info["events"].append("no_known_sources")
                        elif dom == "wood" and self.world.region_stock[a.region].get("wood", 0) > 0:
                            self.world.region_stock[a.region]["wood"] -= 1
                            a.wood += 1
                            a.known_wood += 1
                            info["events"].append("found_and_gathered_wood_1")
                        elif dom == "stone" and self.world.region_stock[a.region].get("stone", 0) > 0:
                            self.world.region_stock[a.region]["stone"] -= 1
                            a.stone += 1
                            a.known_stone += 1
                            info["events"].append("found_and_gathered_stone_1")
                        else:
                            info["events"].append("no_known_sources")
                    else:
                        info["events"].append("no_known_sources")
                else:
                    info["events"].append("no_known_sources")
            else:
                pool = []
                if self.world.msg_board["need_water"] > self.world.msg_board["need_food"]:
                    if a.known_water > 0:
                        pool += ["water"] * 5
                else:
                    if a.known_food > 0:
                        pool += ["food"] * 5

                if a.thirst > 60 and a.known_water > 0:
                    pool += ["water"] * 4
                if a.hunger > 60 and a.known_food > 0:
                    pool += ["food"] * 4
                if self.world.day >= LATE_PHASE_DAY and a.hunger > PRIORITY_HUNGER_TH and a.known_food > 0:
                    # Late phase: push gather toward food to avoid hunger-led collapse.
                    pool += ["food"] * 6
                if a.known_wood > 0:
                    pool += ["wood"] * 2
                if a.known_stone > 0:
                    pool += ["stone"] * 2

                # Build-target-aware gather weighting:
                # when communal target is pending, bias gather pool toward missing
                # material (wood/stone), especially for BUILDER agents.
                next_cost = None
                if not self.world.communal_fire:
                    next_cost = COMMUNAL_FIRE_COST
                elif not self.world.communal_shelter:
                    next_cost = COMMUNAL_SHELTER_COST
                elif not self.world.communal_storage:
                    next_cost = COMMUNAL_STORAGE_COST
                if next_cost is not None:
                    miss_wood_ratio = _clip01(max(0.0, next_cost["wood"] - self.world.stock["wood"]) / max(1.0, float(next_cost["wood"])))
                    miss_stone_ratio = _clip01(max(0.0, next_cost["stone"] - self.world.stock["stone"]) / max(1.0, float(next_cost["stone"])))
                    if a.known_wood > 0 and miss_wood_ratio > 0:
                        wood_w = 1 + int(round(4.0 * miss_wood_ratio))
                        if a.group == 2:
                            wood_w += 2
                        pool += ["wood"] * max(1, wood_w)
                    if a.known_stone > 0 and miss_stone_ratio > 0:
                        stone_w = 1 + int(round(4.0 * miss_stone_ratio))
                        if a.group == 2:
                            stone_w += 2
                        pool += ["stone"] * max(1, stone_w)

                # region bias: dominant resource gets extra weight
                dom = REGION_DOMINANT.get(a.region)
                if dom:
                    pool += [dom] * 4

                choice = self.rng.choice(pool) if pool else (dom or "wood")
                tool_bonus = 1 if a.has_tool else 0
                knowledge_bonus = 1 if (
                    (a.known_wood + a.known_stone + a.known_food + a.known_water) >= GATHER_KNOWLEDGE_TH
                    and self.rng.random() < 0.60
                ) else 0

                if choice == "water":
                    amt = 1 + tool_bonus + knowledge_bonus
                    take = 0
                    if self.world.region_stock[a.region].get("water", 0) > 0:
                        take = min(amt, self.world.region_stock[a.region]["water"])
                        self.world.region_stock[a.region]["water"] -= take
                        a.water_store += take
                    elif self.world.stock["water"] > 0:
                        take = min(amt, self.world.stock["water"])
                        self.world.stock["water"] -= take
                        a.water_store += take
                    info["events"].append(f"gathered_water_{take}")
                elif choice == "food":
                    amt = 1 + tool_bonus + knowledge_bonus
                    take = 0
                    if self.world.region_stock[a.region].get("food", 0) > 0:
                        take = min(amt, self.world.region_stock[a.region]["food"])
                        self.world.region_stock[a.region]["food"] -= take
                        a.food_store += take
                    elif self.world.region_stock[a.region].get("animals", 0) > 0:
                        # Hunting is intentionally equivalent to food gathering in
                        # cost/yield terms to preserve existing fitness balance.
                        take = min(amt, self.world.region_stock[a.region]["animals"])
                        self.world.region_stock[a.region]["animals"] -= take
                        a.food_store += take
                        info["events"].append(f"hunted_animals_{take}")
                    elif self.world.stock["food"] > 0:
                        take = min(amt, self.world.stock["food"])
                        self.world.stock["food"] -= take
                        a.food_store += take
                    info["events"].append(f"gathered_food_{take}")
                elif choice == "wood":
                    amt = self.rng.randint(1, 2) + tool_bonus + knowledge_bonus
                    take = 0
                    if self.world.region_stock[a.region].get("wood", 0) > 0:
                        take = min(amt, self.world.region_stock[a.region]["wood"])
                        self.world.region_stock[a.region]["wood"] -= take
                        a.wood += take
                    elif self.world.stock["wood"] > 0:
                        take = min(amt, self.world.stock["wood"])
                        self.world.stock["wood"] -= take
                        a.wood += take
                    info["events"].append(f"gathered_wood_{take}")
                else:
                    amt = self.rng.randint(1, 2) + tool_bonus + knowledge_bonus
                    take = 0
                    if self.world.region_stock[a.region].get("stone", 0) > 0:
                        take = min(amt, self.world.region_stock[a.region]["stone"])
                        self.world.region_stock[a.region]["stone"] -= take
                        a.stone += take
                    elif self.world.stock["stone"] > 0:
                        take = min(amt, self.world.stock["stone"])
                        self.world.stock["stone"] -= take
                        a.stone += take
                    info["events"].append(f"gathered_stone_{take}")

                keep_food = KEEP_FOOD_RESERVE + (LATE_KEEP_FOOD_BONUS if self.world.day >= CONSUME_PRIORITY_DAY else 0)
                keep_water = KEEP_WATER_RESERVE + (LATE_KEEP_WATER_BONUS if self.world.day >= CONSUME_PRIORITY_DAY else 0)
                donate_frac = LATE_DONATE_EXCESS_FRACTION if self.world.day >= CONSUME_PRIORITY_DAY else DONATE_EXCESS_FRACTION

                excess_food = max(0, a.food_store - keep_food)
                excess_water = max(0, a.water_store - keep_water)
                excess_wood = max(0, a.wood - KEEP_WOOD_RESERVE)
                excess_stone = max(0, a.stone - KEEP_STONE_RESERVE)

                donate_food = int(math.ceil(excess_food * donate_frac)) if excess_food > 0 else 0
                donate_water = int(math.ceil(excess_water * donate_frac)) if excess_water > 0 else 0
                donate_wood = int(math.ceil(excess_wood * donate_frac)) if excess_wood > 0 else 0
                donate_stone = int(math.ceil(excess_stone * donate_frac)) if excess_stone > 0 else 0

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

        # clamps
        a.hunger = max(0, a.hunger)
        a.thirst = max(0, a.thirst)
        a.health = _clamp_int(a.health, 0, 100)
        a.energy = _clamp_int(a.energy, 0, 100)
        a.morale = _clamp_int(a.morale, 0, 100)

        # simple movement inside region for visualization
        if a.id in self.world.agent_pos:
            x, y = self.world.agent_pos[a.id]
            step = 0
            if action == "explore":
                step = 3
            elif action == "gather":
                step = 2
            elif action in ("build", "craft"):
                step = 1
            elif action in ("socialize", "message"):
                step = 1
            elif action in ("rest", "water", "food", "heal"):
                step = 0
            if step > 0:
                dx = self.rng.randint(-step, step)
                dy = self.rng.randint(-step, step)
                rx = (a.region % 2) * REGION_W
                ry = (a.region // 2) * REGION_H
                nx = _clamp_int(x + dx, rx, rx + REGION_W - 1)
                ny = _clamp_int(y + dy, ry, ry + REGION_H - 1)
                self.world.agent_pos[a.id] = (nx, ny)

        self._apply_daily_needs(a)
        self._death_check(a)

        a.day += 1
        return reward, info

    def step_day(self):
        self._seasonal_update()
        self._world_decay()
        self.world.day += 1


# -----------------------------
# Fitness evaluation
# -----------------------------
def evaluate_population(
    brain: GroupBrain,
    days: int,
    seed: int,
    sim_log_path: Optional[str] = None,
    msg_log_path: Optional[str] = None,
    viz: bool = False,
) -> Tuple[float, Dict]:
    sim = EvoWorld(seed=seed)
    sim.reset()

    vis = None
    if VISUALIZE:
        try:
            from visualizer_tk import SimVisualizer
            vis = SimVisualizer(REGION_NAMES)
        except Exception as e:
            print("Visualizer failed to start:", e)
            vis = None

    fout = open(sim_log_path, "w", encoding="utf-8") if sim_log_path else None
    mout = open(msg_log_path, "w", encoding="utf-8") if msg_log_path else None

    total_alive_days = 0.0
    target_day = min(int(days), int(SURVIVAL_TARGET_DAY))
    alive_auc_target_sum = 0.0
    alive_at_target = 0
    daily_dieoff_sum = 0.0
    prev_alive_end = N_AGENTS
    collapse_events = 0
    heal_spam = 0
    board_use_sum = 0.0

    risk_sum = 0.0
    risk_spike_sum = 0.0
    prev_day_risk = None

    role_score = 0.0
    scout_discoveries = 0
    gather_donations = 0
    builder_progress = 0
    care_effective_heals = 0
    msg_count = 0
    build_attempts = 0
    build_successes = 0
    build_failures = 0
    build_success_by_type = {"communal_fire": 0, "communal_shelter": 0, "communal_storage": 0}
    build_fail_by_type = {"communal_fire": 0, "communal_shelter": 0, "communal_storage": 0}

    prev_alive = N_AGENTS

    def next_build_target_and_cost():
        if not sim.world.communal_fire:
            return "communal_fire", dict(COMMUNAL_FIRE_COST)
        if not sim.world.communal_shelter:
            return "communal_shelter", dict(COMMUNAL_SHELTER_COST)
        if not sim.world.communal_storage:
            return "communal_storage", dict(COMMUNAL_STORAGE_COST)
        return None, {"wood": 0, "stone": 0}

    def write_web_viz(day_idx: int, alive_list, action_counts, last_actions):
        if not WEB_VIZ or not viz:
            return
        data = {
            "day": day_idx,
            "alive": len(alive_list),
            "regions": REGION_NAMES,
            "map": {"w": MAP_W, "h": MAP_H, "region_w": REGION_W, "region_h": REGION_H},
            "weather": {"rain_today": bool(sim.world.env.rain_today), "season": int(sim.world.env.season)},
            "world_stock": dict(sim.world.stock),
            "region_stock": [dict(rs) for rs in sim.world.region_stock],
            "msg_board": dict(sim.world.msg_board),
            "action_counts": dict(action_counts),
            "build_status": {},
            "agents": [
                {
                    "id": a.id,
                    "group": a.group,
                    "region": a.region,
                    "action": last_actions.get(a.id),
                    "pos": list(sim.world.agent_pos.get(a.id, (0, 0))),
                    "health": a.health,
                    "energy": a.energy,
                    "hunger": a.hunger,
                    "thirst": a.thirst,
                    "morale": a.morale,
                }
                for a in alive_list
            ],
        }
        target, cost = next_build_target_and_cost()
        data["build_status"] = {
            "next_target": target,
            "cost": dict(cost),
            "stock": {"wood": int(sim.world.stock["wood"]), "stone": int(sim.world.stock["stone"])},
            "missing": {
                "wood": max(0, int(cost.get("wood", 0)) - int(sim.world.stock["wood"])),
                "stone": max(0, int(cost.get("stone", 0)) - int(sim.world.stock["stone"])),
            },
            "attempts_total": int(build_attempts),
            "successes_total": int(build_successes),
            "failures_total": int(build_failures),
        }
        with open(WEB_VIZ_PATH, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)

    for _t in range(days):
        alive_list = sim.alive_agents()
        alive = len(alive_list)
        alive_ratio = alive / float(N_AGENTS)
        total_alive_days += alive
        if sim.world.day < target_day:
            alive_auc_target_sum += alive

        # write early snapshot so extinction still updates the map
        write_web_viz(sim.world.day, alive_list, {k: 0 for k in ACTIONS}, {})

        # collapse detection
        if sim.world.day > 0 and prev_alive > 0:
            drop = prev_alive - alive
            if drop / float(prev_alive) >= COLLAPSE_ALPHA:
                collapse_events += 1
        prev_alive = alive

        # board usage proxy
        board_mag = sum(abs(v) for v in sim.world.msg_board.values())
        board_use_sum += board_mag

        # risk tracking
        if alive > 0:
            day_risk = sum(agent_risk(a) for a in alive_list) / alive
        else:
            day_risk = 1.0

        risk_scale = WARMUP_RISK_SCALE if sim.world.day < WARMUP_DAYS else 1.0
        risk_sum += day_risk * risk_scale
        if prev_day_risk is not None:
            spike = max(0.0, day_risk - prev_day_risk)
            risk_spike_sum += spike * risk_scale
        prev_day_risk = day_risk

        if alive == 0:
            if fout:
                fout.write(json.dumps({
                    "day": sim.world.day,
                    "type": "extinction",
                    "alive": 0,
                    "world": {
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
        last_actions = {}

        for a in alive_list:
            act, scores, x = brain.act(a, sim.world, alive_ratio)

            # Optional hard override is disabled by default to avoid direct coercion.
            forced = None
            if USE_HARD_OVERRIDE:
                forced = sim.safety_override(a)
            if forced is not None:
                act = forced

            action_counts[act] += 1
            last_actions[a.id] = act
            if act == "heal":
                heal_spam += 1

            msg_out = {}
            r, info = sim.step_agent(a, act, msg_out=msg_out)

            if act == "build":
                build_attempts += 1
                for ev in info.get("events", []):
                    if ev.startswith("built_"):
                        b = ev[len("built_"):]
                        if b in build_success_by_type:
                            build_success_by_type[b] += 1
                            build_successes += 1
                    elif ev.startswith("build_failed_"):
                        b = ev[len("build_failed_"):]
                        if b in build_fail_by_type:
                            build_fail_by_type[b] += 1
                            build_failures += 1

            # --- role scoring (light, mostly for analysis; gated in fitness)
            gname = GROUP_NAMES[a.group]
            if gname == "SCOUT" and act == "explore":
                # count discoveries from events
                for ev in info.get("events", []):
                    if ev.startswith("found_") and ev != "found_nothing":
                        scout_discoveries += 1
                        role_score += 2.0
            if gname == "GATHER" and act == "gather":
                for ev in info.get("events", []):
                    if ev.startswith("donated_"):
                        gather_donations += 1
                        role_score += 1.0
            if gname == "BUILDER" and act == "build":
                builder_progress += 1
                role_score += 0.5
            if gname == "CARE" and act == "heal":
                # effective heal heuristic: healed while health < 70
                if a.health < 70:
                    care_effective_heals += 1
                    role_score += 0.5

            if act == "message":
                msg_count += 1

            if fout:
                fout.write(json.dumps({
                    "day": sim.world.day,
                    "agent_id": a.id,
                    "group": GROUP_NAMES[a.group],
                    "region": REGION_NAMES[a.region],
                    "action": act,
                    "info": info,
                    "agent_state": asdict(a),
                    "world_state": {
                        "stock": dict(sim.world.stock),
                        "region_stock": [dict(rs) for rs in sim.world.region_stock],
                        "built": {
                            "communal_fire": sim.world.communal_fire,
                            "communal_shelter": sim.world.communal_shelter,
                            "communal_storage": sim.world.communal_storage,
                        },
                        "first_build_day": dict(sim.world.first_build_day),
                        "season": sim.world.env.season,
                        "rain_today": bool(sim.world.env.rain_today),
                        "msg_board": dict(sim.world.msg_board),
                    },
                    "brain_scores": [float(s) for s in scores],
                    "brain_input": [float(v) for v in x],
                }, ensure_ascii=False) + "\n")

            if mout and act == "message":
                mout.write(json.dumps({
                    "day": sim.world.day,
                    "agent_id": a.id,
                    "group": GROUP_NAMES[a.group],
                    "region": REGION_NAMES[a.region],
                    "msg_type": msg_out.get("msg_type"),
                    "payload": msg_out.get("payload", {}),
                    "social_sat": float(a.social_sat),
                    "hunger": a.hunger,
                    "thirst": a.thirst,
                    "energy": a.energy,
                    "risk": float(agent_risk(a)),
                }, ensure_ascii=False) + "\n")

        # day summary + visualization
        write_web_viz(sim.world.day, alive_list, action_counts, last_actions)
        if WEB_VIZ_DAY_SLEEP > 0 and viz:
            time.sleep(WEB_VIZ_DAY_SLEEP)
        if vis is not None:
            vis.update(
                day=sim.world.day,
                agents=alive_list,
                world_stock=sim.world.stock,
                region_stock=sim.world.region_stock,
                msg_board=sim.world.msg_board,
                action_counts=action_counts,
                last_actions=last_actions,
            )
            if VISUALIZE_DAY_SLEEP > 0:
                time.sleep(VISUALIZE_DAY_SLEEP)

        alive_end_day = len(sim.alive_agents())
        if prev_alive_end is not None and alive_end_day < prev_alive_end:
            drop_ratio = (prev_alive_end - alive_end_day) / float(max(1, N_AGENTS))
            daily_dieoff_sum += drop_ratio * drop_ratio
        prev_alive_end = alive_end_day
        if (sim.world.day + 1) == target_day:
            alive_at_target = alive_end_day

        if fout:
            next_target, next_cost = next_build_target_and_cost()
            fout.write(json.dumps({
                "day": sim.world.day + 1,
                    "type": "day_summary",
                    "alive": alive_end_day,
                    "action_counts": {k: v for k, v in action_counts.items() if v > 0},
                    "world_stock": dict(sim.world.stock),
                    "region_stock": [dict(rs) for rs in sim.world.region_stock],
                    "built": {
                        "communal_fire": sim.world.communal_fire,
                        "communal_shelter": sim.world.communal_shelter,
                        "communal_storage": sim.world.communal_storage,
                },
                "first_build_day": dict(sim.world.first_build_day),
                "msg_board": dict(sim.world.msg_board),
                "weather": {
                    "season": int(sim.world.env.season),
                    "rain_today": bool(sim.world.env.rain_today),
                },
                "avg_risk": float(day_risk),
                "build_progress": {
                    "next_target": next_target,
                    "next_cost": dict(next_cost),
                    "communal_stock": {
                        "wood": int(sim.world.stock["wood"]),
                        "stone": int(sim.world.stock["stone"]),
                    },
                    "missing_for_next": {
                        "wood": max(0, int(next_cost.get("wood", 0)) - int(sim.world.stock["wood"])),
                        "stone": max(0, int(next_cost.get("stone", 0)) - int(sim.world.stock["stone"])),
                    },
                    "attempts_today": int(action_counts.get("build", 0)),
                    "attempts_total": int(build_attempts),
                    "successes_total": int(build_successes),
                    "failures_total": int(build_failures),
                    "success_by_type": dict(build_success_by_type),
                    "fail_by_type": dict(build_fail_by_type),
                },
            }, ensure_ascii=False) + "\n")

        sim.step_day()

    if fout:
        fout.close()
    if mout:
        mout.close()

    final_alive = len(sim.alive_agents())
    extinct = (final_alive == 0)
    if sim.world.day < target_day:
        alive_at_target = final_alive

    tech_score = 0
    tech_score += 1 if sim.world.communal_fire else 0
    tech_score += 2 if sim.world.communal_shelter else 0
    tech_score += 2 if sim.world.communal_storage else 0

    days_ran = max(1, sim.world.day)
    avg_risk_over_run = risk_sum / float(days_ran)
    avg_risk_spike_over_run = risk_spike_sum / float(max(1, days_ran - 1))
    gate = _clip01(1.0 - avg_risk_over_run)  # high risk => gate small
    gate = max(GATE_MIN, gate)

    fitness = 0.0
    alive_target_ratio = alive_at_target / float(max(1, N_AGENTS))
    alive_auc_ratio = alive_auc_target_sum / float(max(1, N_AGENTS * max(1, target_day)))
    fitness += FIT_ALIVE_TARGET * alive_target_ratio
    fitness += FIT_ALIVE_AUC * alive_auc_ratio

    # survival dominates, but with run-length normalization to avoid
    # preferring artificially short lifetimes due to cumulative penalties.
    fitness -= FIT_RISK_SUM * avg_risk_over_run
    fitness -= FIT_RISK_SPIKE * avg_risk_spike_over_run
    fitness -= FIT_DAILY_DIEOFF * daily_dieoff_sum

    # gated long-horizon rewards
    fitness += gate * (FIT_TECH * tech_score)
    fitness += gate * (FIT_BOARD_USE * (board_use_sum / max(1.0, sim.world.day)))
    fitness += gate * (FIT_ROLE * role_score)

    fitness -= FIT_COLLAPSE * collapse_events
    fitness -= FIT_HEAL_SPAM * (heal_spam / max(1.0, total_alive_days)) * 1000.0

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
            "survival_target_day": int(target_day),
            "alive_at_target": int(alive_at_target),
            "alive_target_ratio": float(round(alive_target_ratio, 6)),
            "alive_auc_target_sum": float(round(alive_auc_target_sum, 6)),
            "alive_auc_ratio": float(round(alive_auc_ratio, 6)),
            "daily_dieoff_sum": float(round(daily_dieoff_sum, 6)),
            "risk_sum": float(round(risk_sum, 6)),
            "risk_spike_sum": float(round(risk_spike_sum, 6)),
            "avg_risk_over_run": float(round(avg_risk_over_run, 6)),
            "avg_risk_spike_over_run": float(round(avg_risk_spike_over_run, 6)),
            "gate": float(round(gate, 6)),
            "tech_score": int(tech_score),
            "board_use_avg": float(round(board_use_sum / max(1.0, sim.world.day), 6)),
            "role_score": float(round(role_score, 3)),
            "scout_discoveries": int(scout_discoveries),
            "gather_donations": int(gather_donations),
            "builder_progress": int(builder_progress),
            "care_effective_heals": int(care_effective_heals),
            "heal_spam": int(heal_spam),
            "msg_count": int(msg_count),
            "build_attempts": int(build_attempts),
            "build_successes": int(build_successes),
            "build_failures": int(build_failures),
            "build_success_by_type": dict(build_success_by_type),
            "build_fail_by_type": dict(build_fail_by_type),
        },
        "world_stock": dict(sim.world.stock),
    }
    return fitness, summary


# -----------------------------
# Evolution runner
# -----------------------------
def evolve():
    rng = random.Random(MASTER_SEED)
    pop = [random_group_brain(rng) for _ in range(POP_SIZE)]
    best_ever_fit = -1e30
    best_ever_brain = None
    best_ever_sum = None

    with open(EVOLUTION_LOG, "w", encoding="utf-8") as f:
        for gen in range(GENERATIONS):
            scored = []
            gen_eval_seeds = [rng.randint(0, 10**9) for _ in range(EVAL_MULTI_SEED_K)]
            for _i, br in enumerate(pop):
                per_seed = []
                for seed in gen_eval_seeds:
                    fit, summ = evaluate_population(
                        br,
                        days=EVAL_DAYS,
                        seed=seed,
                        sim_log_path=None,
                        msg_log_path=None,
                        viz=False,
                    )
                    per_seed.append((fit, summ))

                fit_mean = sum(x[0] for x in per_seed) / float(max(1, len(per_seed)))
                rep_fit, rep_sum = max(per_seed, key=lambda x: x[0])
                rep_sum = dict(rep_sum)
                rep_sum["fitness_single_seed_best"] = rep_fit
                rep_sum["fitness"] = fit_mean
                rep_sum["multi_seed_eval"] = {
                    "k": int(EVAL_MULTI_SEED_K),
                    "seeds": list(gen_eval_seeds),
                    "fitness_values": [float(round(x[0], 6)) for x in per_seed],
                    "fitness_mean": float(round(fit_mean, 6)),
                    "days_values": [int(x[1]["days_ran"]) for x in per_seed],
                    "days_mean": float(round(sum(x[1]["days_ran"] for x in per_seed) / float(max(1, len(per_seed))), 4)),
                    "days_min": int(min(x[1]["days_ran"] for x in per_seed)),
                    "days_max": int(max(x[1]["days_ran"] for x in per_seed)),
                }
                scored.append((fit_mean, br, rep_sum))

            scored.sort(key=lambda x: x[0], reverse=True)
            best_fit, best_brain, best_sum = scored[0]

            if best_fit > best_ever_fit:
                best_ever_fit = best_fit
                best_ever_brain = best_brain
                best_ever_sum = best_sum

            f.write(json.dumps({
                "generation": gen,
                "best_fitness": best_fit,
                "best_summary": best_sum,
                "global_best_fitness": best_ever_fit,
                "global_best_summary": best_ever_sum,
                "elite_fitnesses": [scored[i][0] for i in range(min(ELITE_K, len(scored)))],
            }, ensure_ascii=False) + "\n")

            print(f"[GEN {gen}] best_fit={best_fit:.2f} global_best={best_ever_fit:.2f} "
                  f"alive={best_sum['final_alive']}/{N_AGENTS} built={best_sum['built']} "
                  f"first_build={best_sum['first_build_day']}")

            with open(CHAMPION_JSON, "w", encoding="utf-8") as cf:
                # Persist global-best champion, not only current generation best.
                d = best_ever_brain.to_json()
                d["summary"] = best_ever_sum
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
        viz=True,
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
    print("log_written:", CHAMPION_RUN_LOG)
    print("messages_written:", MESSAGES_LOG)


if __name__ == "__main__":
    if RUN_MODE == "evolve_only":
        evolve()
    elif RUN_MODE == "evolve_then_champion":
        evolve()
        run_champion()
    else:
        run_champion()
