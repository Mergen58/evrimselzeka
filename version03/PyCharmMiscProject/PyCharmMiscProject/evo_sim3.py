# evo_sim3.py (STAGE: B / shared-world + social + communal, FIXED + STABILIZED)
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

N_AGENTS = 150

DEFAULT_WORLD_NODES = {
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

# Fitness weights (keep as you had)
FIT_A_LIFE_DAYS = 1.0
FIT_B_LOG_PER_CAP = 0.9
FIT_C_EXTINCTION = 400.0
FIT_D_COLLAPSE = 25.0
FIT_E_NEED_SEVERITY = 0.25

COLLAPSE_ALPHA = 0.25

SOCIAL_DECAY = 0.06
SOCIAL_GAIN = 0.22
SOCIAL_MORALE_BOOST = 3
SOCIAL_MORALE_PENALTY = 2

COMMUNAL_FIRE_COST = {"wood": 20, "stone": 5}
COMMUNAL_SHELTER_COST = {"wood": 40, "stone": 20}
COMMUNAL_STORAGE_COST = {"wood": 30, "stone": 15}

DECAY_NO_STORAGE_FOOD = 0.10
DECAY_NO_STORAGE_WATER = 0.06
DECAY_WITH_STORAGE_FOOD = 0.02
DECAY_WITH_STORAGE_WATER = 0.01

# --- NEW: stabilizers ---
# rationing thresholds (prevents draining communal early)
RATION_HUNGER = 70
RATION_THIRST = 70

# extra penalty when trying to eat/drink but none available
FAILED_EAT_ENERGY = 4
FAILED_EAT_MORALE = 2
FAILED_EAT_HUNGER_ADD = 2

FAILED_DRINK_ENERGY = 4
FAILED_DRINK_MORALE = 2
FAILED_DRINK_THIRST_ADD = 2

# keep buffers before donation
KEEP_FOOD_NO_STORAGE = 4
KEEP_WATER_NO_STORAGE = 4
KEEP_MATS_NO_STORAGE = 4

KEEP_FOOD_WITH_STORAGE = 2
KEEP_WATER_WITH_STORAGE = 2
KEEP_MATS_WITH_STORAGE = 3

# communal fire makes gathering slightly more productive (tech leverage)
FIRE_GATHER_BONUS = 1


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

    social_sat: float = 0.45  # 0..1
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


# -----------------------------
# Utilities
# -----------------------------
def _clip01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


def _clamp_int(x: int, lo: int, hi: int) -> int:
    return lo if x < lo else (hi if x > hi else x)


# -----------------------------
# Feature engineering (Brain input)
# -----------------------------
def featurize(agent: AgentState, world: WorldState, alive_ratio: float) -> List[float]:
    def n(x, lo, hi):
        if hi == lo:
            return 0.0
        return (x - lo) / (hi - lo)

    eps = 1e-6
    alive_est = N_AGENTS * alive_ratio + eps
    food_pc = world.stock["food"] / alive_est
    water_pc = world.stock["water"] / alive_est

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
    ]
    return feats


FEATURE_DIM = len(featurize(AgentState(id=0), WorldState(), 1.0))


# -----------------------------
# Linear Brain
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

        # --- NEW: ration buffers based on storage ---
        if self.world.communal_storage:
            keep_food = KEEP_FOOD_WITH_STORAGE
            keep_water = KEEP_WATER_WITH_STORAGE
            keep_mats = KEEP_MATS_WITH_STORAGE
        else:
            keep_food = KEEP_FOOD_NO_STORAGE
            keep_water = KEEP_WATER_NO_STORAGE
            keep_mats = KEEP_MATS_NO_STORAGE

        if action == "water":
            if a.water_store > 0:
                a.water_store -= 1
                a.thirst -= 35
                a.energy -= 2
            else:
                # NEW: rationing: only take communal if really thirsty
                if a.thirst >= RATION_THIRST and self.world.stock["water"] > 0:
                    self.world.stock["water"] -= 1
                    a.thirst -= 30
                    a.energy -= 3
                    info["events"].append("took_communal_water")
                else:
                    # NEW: stronger penalty for wasting the action
                    a.energy -= FAILED_DRINK_ENERGY
                    a.morale -= FAILED_DRINK_MORALE
                    a.thirst += FAILED_DRINK_THIRST_ADD
                    info["events"].append("failed_drink_no_water")

        elif action == "food":
            if a.food_store > 0:
                a.food_store -= 1
                a.hunger -= 35
                a.energy -= 3
            else:
                # NEW: rationing: only take communal if really hungry
                if a.hunger >= RATION_HUNGER and self.world.stock["food"] > 0:
                    self.world.stock["food"] -= 1
                    a.hunger -= 30
                    a.energy -= 4
                    info["events"].append("took_communal_food")
                else:
                    # NEW: stronger penalty for wasting the action
                    a.energy -= FAILED_EAT_ENERGY
                    a.morale -= FAILED_EAT_MORALE
                    a.hunger += FAILED_EAT_HUNGER_ADD
                    info["events"].append("failed_eat_no_food")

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

        elif action == "socialize":
            a.energy -= 3
            a.hunger += 1
            a.thirst += 1
            a.social_sat = min(1.0, a.social_sat + SOCIAL_GAIN)
            a.morale += 2
            info["events"].append("socialized")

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
                pool = []
                if a.thirst > 60 and a.known_water > 0:
                    pool += ["water"] * 4
                if a.hunger > 60 and a.known_food > 0:
                    pool += ["food"] * 4
                if a.known_wood > 0:
                    pool += ["wood"] * 2
                if a.known_stone > 0:
                    pool += ["stone"] * 2
                choice = self.rng.choice(pool) if pool else "wood"

                tool_bonus = 1 if a.has_tool else 0
                fire_bonus = FIRE_GATHER_BONUS if self.world.communal_fire else 0

                if choice == "water":
                    amt = 1 + tool_bonus + fire_bonus
                    a.water_store += amt
                    info["events"].append(f"gathered_water_{amt}")
                elif choice == "food":
                    amt = 1 + tool_bonus + fire_bonus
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

                # --- donate excess (NEW buffers) ---
                donate_food = max(0, a.food_store - keep_food)
                donate_water = max(0, a.water_store - keep_water)
                donate_wood = max(0, a.wood - keep_mats)
                donate_stone = max(0, a.stone - keep_mats)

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

        # clamps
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


# -----------------------------
# Fitness
# -----------------------------
def evaluate_population(brain: LinearBrain, days: int, seed: int, log_path: Optional[str] = None) -> Tuple[float, Dict]:
    sim = EvoWorld(seed=seed)
    sim.reset()

    total_life_days = 0.0
    total_log_percap = 0.0
    collapse_events = 0
    need_severity_sum = 0.0

    prev_alive = N_AGENTS
    built_any = {"communal_fire": 0, "communal_shelter": 0, "communal_storage": 0}

    fout = open(log_path, "w", encoding="utf-8") if log_path else None

    for t in range(days):
        alive_list = sim.alive_agents()
        alive = len(alive_list)
        alive_ratio = alive / float(N_AGENTS)

        total_life_days += alive

        if t > 0 and prev_alive > 0:
            drop = prev_alive - alive
            if drop / float(prev_alive) >= COLLAPSE_ALPHA:
                collapse_events += 1
        prev_alive = alive

        eps = 1e-6
        food_pc = sim.world.stock["food"] / (alive + eps)
        water_pc = sim.world.stock["water"] / (alive + eps)
        total_log_percap += math.log1p(max(0.0, food_pc)) + math.log1p(max(0.0, water_pc))

        if alive > 0:
            avg_h = sum(a.hunger for a in alive_list) / alive
            avg_t = sum(a.thirst for a in alive_list) / alive
            need_severity_sum += (avg_h / 120.0) + (avg_t / 120.0)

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
                    }
                }, ensure_ascii=False) + "\n")
            break

        action_counts = {k: 0 for k in ACTIONS}

        for a in alive_list:
            act, scores, x = brain.act(a, sim.world, alive_ratio)
            action_counts[act] += 1
            r, info = sim.step_agent(a, act)

            built_any["communal_fire"] = 1 if sim.world.communal_fire else built_any["communal_fire"]
            built_any["communal_shelter"] = 1 if sim.world.communal_shelter else built_any["communal_shelter"]
            built_any["communal_storage"] = 1 if sim.world.communal_storage else built_any["communal_storage"]

            if fout:
                rec = {
                    "day": sim.world.day,
                    "agent_id": a.id,
                    "action": act,
                    "agent_reward_debug": r,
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
                    },
                    "brain_scores": [float(s) for s in scores],
                    "brain_input": [float(v) for v in x],
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

        sim.step_day()

        if fout:
            fout.write(json.dumps({
                "day": sim.world.day,
                "type": "day_summary",
                "alive": len(sim.alive_agents()),
                "action_counts": {k: v for k, v in action_counts.items() if v > 0},
                "world_stock": dict(sim.world.stock),
                "built": {
                    "communal_fire": sim.world.communal_fire,
                    "communal_shelter": sim.world.communal_shelter,
                    "communal_storage": sim.world.communal_storage,
                },
                "first_build_day": dict(sim.world.first_build_day),
            }, ensure_ascii=False) + "\n")

    if fout:
        fout.close()

    final_alive = len(sim.alive_agents())
    extinct = (final_alive == 0)

    fitness = 0.0
    fitness += FIT_A_LIFE_DAYS * total_life_days
    fitness += FIT_B_LOG_PER_CAP * total_log_percap
    fitness -= FIT_D_COLLAPSE * collapse_events
    fitness -= FIT_E_NEED_SEVERITY * need_severity_sum
    if extinct:
        fitness -= FIT_C_EXTINCTION

    summary = {
        "fitness": fitness,
        "days_ran": sim.world.day,
        "final_alive": final_alive,
        "built": dict(built_any),
        "first_build_day": dict(sim.world.first_build_day),
        "world_stock": dict(sim.world.stock),
        "world_nodes": dict(sim.world.nodes),
        "collapse_events": collapse_events,
        "metrics": {
            "total_life_days": total_life_days,
            "total_log_percap": total_log_percap,
            "need_severity_sum": need_severity_sum,
        }
    }
    return fitness, summary


# -----------------------------
# Evolution runner
# -----------------------------
def evolve(
        generations: int = 35,
        pop_size: int = 80,
        elite_k: int = 10,
        eval_days: int = 120,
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

            print(f"[GEN {gen}] best_fit={best_fit:.2f} alive={best_sum['final_alive']}/{N_AGENTS} "
                  f"built={best_sum['built']} first_build={best_sum['first_build_day']}")

            with open(champion_path, "w", encoding="utf-8") as cf:
                json.dump({"W": best_brain.W, "summary": best_sum}, cf, ensure_ascii=False, indent=2)

            elites = [scored[i][1] for i in range(elite_k)]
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
        days: int = 160,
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
    print("final_alive:", summ["final_alive"], "/", N_AGENTS)
    print("built:", summ["built"])
    print("first_build_day:", summ["first_build_day"])
    print("collapse_events:", summ["collapse_events"])
    print("world_stock:", summ["world_stock"])
    print("world_nodes:", summ["world_nodes"])
    print("log_written:", log_path)


if __name__ == "__main__":
    evolve(
        generations=35,
        pop_size=80,
        elite_k=10,
        eval_days=120,
        master_seed=7,
        log_path="evo_evolution_log.jsonl",
        champion_path="champion_brain.json",
    )

    run_champion(
        champion_path="champion_brain.json",
        days=160,
        seed=7,
        log_path="champion_run.jsonl",
    )
