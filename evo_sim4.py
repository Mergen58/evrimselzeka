# evo_sim4.py  (200 agents, shared world, communication + job coordination, logged)
import random
import json
import math
from dataclasses import dataclass, asdict, field
from typing import Dict, List, Tuple, Optional
from collections import Counter, defaultdict

# -----------------------------
# Config
# -----------------------------
ACTIONS = [
    "water", "food", "rest", "warmth", "shade", "heal",
    "explore", "gather", "craft", "build", "socialize", "communicate"
]

N_AGENTS = 200

DEFAULT_WORLD_NODES = {
    "water": 280,
    "food": 240,
    "wood": 220,
    "stone": 210,
    "cave": 140,
}
DEFAULT_WORLD_STOCK = {"wood": 0, "stone": 0, "food": 0, "water": 0}

# Fitness weights (tune)
FIT_LIFE_DAYS = 1.0
FIT_SURVIVORS = 25.0
FIT_STOCK = 0.8
FIT_BUILD = 260.0
FIT_EXTINCTION_PENALTY = 1000.0
FIT_NEED_SEVERITY = 0.35
COLLAPSE_ALPHA = 0.25
FIT_COLLAPSE = 70.0

# Social
SOCIAL_DECAY = 0.06
SOCIAL_GAIN = 0.22
SOCIAL_MORALE_BOOST = 2
SOCIAL_MORALE_PENALTY = 2

# Communication (chat)
CHAT_COST_ENERGY = 2
CHAT_COST_HUNGER = 1
CHAT_COST_THIRST = 1
CHAT_SOCIAL_GAIN = 0.16
CHAT_MORALE_GAIN = 1
CHAT_PER_DAY = 3            # how many chats happen per day (events), each includes a few agents
CHAT_GROUP_SIZE = 6         # number of agents per chat circle
CHAT_SHARE_PROB = 0.70      # probability that an agent shares a useful info/intention

# Coordination / intentions
INTENT_DECAY = 0.18         # how fast intentions lose strength daily
INTENT_GAIN = 0.55          # how strong a shared intention becomes
INTENT_MAX = 1.0

# Communal build costs
COMMUNAL_FIRE_COST = {"wood": 20, "stone": 5}
COMMUNAL_SHELTER_COST = {"wood": 45, "stone": 22}
COMMUNAL_STORAGE_COST = {"wood": 35, "stone": 18}

# Storage decay
DECAY_NO_STORAGE_FOOD = 0.10
DECAY_NO_STORAGE_WATER = 0.06
DECAY_WITH_STORAGE_FOOD = 0.02
DECAY_WITH_STORAGE_WATER = 0.01

# Exploration discovery probabilities
P_FIND_WATER = 0.20
P_FIND_FOOD = 0.20
P_FIND_WOOD = 0.15
P_FIND_STONE = 0.15
P_FIND_CAVE = 0.08

# Gather yields
Y_WATER = (1, 2)
Y_FOOD = (1, 2)
Y_WOOD = (1, 2)
Y_STONE = (1, 2)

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

    # communication-driven intentions (emergent job allocation)
    intent_gather_water: float = 0.0
    intent_gather_food: float = 0.0
    intent_gather_wood: float = 0.0
    intent_gather_stone: float = 0.0
    intent_build: float = 0.0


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

    # shared knowledge and shared needs signal (from chats)
    shared_need_water: float = 0.0
    shared_need_food: float = 0.0
    shared_need_build: float = 0.0


# -----------------------------
# Helpers
# -----------------------------
def _clip01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)

def _clamp_int(x: int, lo: int, hi: int) -> int:
    return lo if x < lo else (hi if x > hi else x)


# -----------------------------
# Brain features
# -----------------------------
def featurize(agent: AgentState, world: WorldState, alive_ratio: float) -> List[float]:
    def n(x, lo, hi):
        if hi == lo:
            return 0.0
        return (x - lo) / (hi - lo)

    alive_est = N_AGENTS * alive_ratio + 1e-6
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

        _clip01(world.nodes["water"] / 350.0),
        _clip01(world.nodes["food"] / 350.0),

        # intentions + shared needs (communication effects)
        _clip01(agent.intent_gather_water),
        _clip01(agent.intent_gather_food),
        _clip01(agent.intent_gather_wood),
        _clip01(agent.intent_gather_stone),
        _clip01(agent.intent_build),

        _clip01(world.shared_need_water),
        _clip01(world.shared_need_food),
        _clip01(world.shared_need_build),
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
# World dynamics + Communication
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

        # intent decay (job allocation fades if not reinforced)
        a.intent_gather_water = max(0.0, a.intent_gather_water - INTENT_DECAY)
        a.intent_gather_food = max(0.0, a.intent_gather_food - INTENT_DECAY)
        a.intent_gather_wood = max(0.0, a.intent_gather_wood - INTENT_DECAY)
        a.intent_gather_stone = max(0.0, a.intent_gather_stone - INTENT_DECAY)
        a.intent_build = max(0.0, a.intent_build - INTENT_DECAY)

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

    # ---------- Feasible actions ----------
    def _feasible_actions(self, a: AgentState) -> List[str]:
        feasible = set(ACTIONS)

        # water/food must be accessible
        has_any_water = (a.water_store > 0) or (self.world.stock["water"] > 0) or (a.known_water > 0 and self.world.nodes["water"] > 0)
        has_any_food = (a.food_store > 0) or (self.world.stock["food"] > 0) or (a.known_food > 0 and self.world.nodes["food"] > 0)

        if not has_any_water:
            feasible.discard("water")
        if not has_any_food:
            feasible.discard("food")

        # build: only if something missing
        if self.world.communal_fire and self.world.communal_shelter and self.world.communal_storage:
            feasible.discard("build")

        # communicate: only if at least 2 alive in population (otherwise meaningless)
        if len(self.alive_agents()) < 2:
            feasible.discard("communicate")

        return list(feasible)

    # ---------- Reflex layer ----------
    def reflex_action(self, a: AgentState) -> Optional[str]:
        if a.thirst >= 100:
            if "water" in self._feasible_actions(a):
                return "water"
            if a.known_water > 0 and self.world.nodes["water"] > 0:
                return "gather"
            return "explore"

        if a.hunger >= 100:
            if "food" in self._feasible_actions(a):
                return "food"
            if a.known_food > 0 and self.world.nodes["food"] > 0:
                return "gather"
            return "explore"

        if a.energy <= 12:
            return "rest"

        if a.temperature < 0:
            return "warmth"
        if a.temperature > 40:
            return "shade"

        if a.health <= 25 and a.energy >= 10:
            return "heal"

        # if very socially deprived, chatting is more "human" than gathering
        if a.social_sat <= 0.10 and a.energy >= 8 and len(self.alive_agents()) >= 2:
            return "communicate"

        return None

    # ---------- Brain action with masking ----------
    def brain_action(self, brain: LinearBrain, a: AgentState, alive_ratio: float) -> Tuple[str, List[float], List[float]]:
        x = featurize(a, self.world, alive_ratio)
        scores = brain.scores(x)

        feasible = set(self._feasible_actions(a))
        for i, act in enumerate(ACTIONS):
            if act not in feasible:
                scores[i] = -1e18

        best_i = max(range(len(ACTIONS)), key=lambda i: scores[i])
        return ACTIONS[best_i], scores, x

    # -----------------------------
    # Communication system
    # -----------------------------
    def _agent_need_signal(self, a: AgentState) -> Dict[str, float]:
        # high thirst/hunger -> request
        water_need = _clip01((a.thirst - 60) / 60.0)
        food_need = _clip01((a.hunger - 60) / 60.0)

        # build need if communal infra missing but enough stock exists
        build_need = 0.0
        if not self.world.communal_fire and (self.world.stock["wood"] >= 10 and self.world.stock["stone"] >= 3):
            build_need = 0.5
        if self.world.communal_fire and (not self.world.communal_shelter) and (self.world.stock["wood"] >= 25 and self.world.stock["stone"] >= 12):
            build_need = 0.6
        if self.world.communal_shelter and (not self.world.communal_storage) and (self.world.stock["wood"] >= 18 and self.world.stock["stone"] >= 10):
            build_need = 0.5

        return {"water": water_need, "food": food_need, "build": build_need}

    def run_daily_chats(self, fout=None) -> None:
        alive = self.alive_agents()
        if len(alive) < 2:
            self.world.shared_need_water = 0.0
            self.world.shared_need_food = 0.0
            self.world.shared_need_build = 0.0
            return

        # reset shared signals (they'll be re-aggregated)
        agg_water = 0.0
        agg_food = 0.0
        agg_build = 0.0
        events = []

        for _ in range(CHAT_PER_DAY):
            group = self.rng.sample(alive, k=min(CHAT_GROUP_SIZE, len(alive)))
            # each agent may share needs + discoveries + propose roles
            group_needs = []
            group_shares = []

            for a in group:
                # pay tiny costs (talking takes time/energy)
                a.energy -= CHAT_COST_ENERGY
                a.hunger += CHAT_COST_HUNGER
                a.thirst += CHAT_COST_THIRST
                a.social_sat = min(1.0, a.social_sat + CHAT_SOCIAL_GAIN)
                a.morale = _clamp_int(a.morale + CHAT_MORALE_GAIN, 0, 100)

                sig = self._agent_need_signal(a)
                group_needs.append(sig)

                if self.rng.random() < CHAT_SHARE_PROB:
                    share = {
                        "agent": a.id,
                        "known": {
                            "water": a.known_water,
                            "food": a.known_food,
                            "wood": a.known_wood,
                            "stone": a.known_stone,
                            "cave": a.known_cave
                        },
                        "needs": sig,
                    }
                    group_shares.append(share)

            # aggregate needs
            if group_needs:
                w = sum(x["water"] for x in group_needs) / len(group_needs)
                f = sum(x["food"] for x in group_needs) / len(group_needs)
                b = sum(x["build"] for x in group_needs) / len(group_needs)
                agg_water += w
                agg_food += f
                agg_build += b

            # job allocation (very simple):
            # If water need high -> some agents get intent gather water
            # If food need high -> intent gather food
            # If build need -> intent build + materials gathering
            # distribute based on group average needs
            if group_needs:
                gw = sum(x["water"] for x in group_needs) / len(group_needs)
                gf = sum(x["food"] for x in group_needs) / len(group_needs)
                gb = sum(x["build"] for x in group_needs) / len(group_needs)

                # pick "workers" in this group (top energy agents)
                sorted_group = sorted(group, key=lambda a: a.energy, reverse=True)

                if gw > 0.25:
                    for a in sorted_group[:2]:
                        a.intent_gather_water = min(INTENT_MAX, max(a.intent_gather_water, INTENT_GAIN * gw))
                if gf > 0.25:
                    for a in sorted_group[2:4]:
                        a.intent_gather_food = min(INTENT_MAX, max(a.intent_gather_food, INTENT_GAIN * gf))
                if gb > 0.20:
                    for a in sorted_group[:2]:
                        a.intent_build = min(INTENT_MAX, max(a.intent_build, INTENT_GAIN * gb))
                    # and material runners
                    for a in sorted_group[2:4]:
                        a.intent_gather_wood = min(INTENT_MAX, max(a.intent_gather_wood, 0.4))
                        a.intent_gather_stone = min(INTENT_MAX, max(a.intent_gather_stone, 0.4))

            events.append({
                "day": self.world.day,
                "participants": [a.id for a in group],
                "shares": group_shares[:3],  # log a few shares to keep file smaller
            })

        # normalize shared needs into 0..1-ish
        denom = max(1, CHAT_PER_DAY)
        self.world.shared_need_water = _clip01(agg_water / denom)
        self.world.shared_need_food = _clip01(agg_food / denom)
        self.world.shared_need_build = _clip01(agg_build / denom)

        if fout:
            for ev in events:
                fout.write(json.dumps({
                    "type": "chat_event",
                    "day": ev["day"],
                    "participants": ev["participants"],
                    "shares_sample": ev["shares"],
                    "shared_need": {
                        "water": float(self.world.shared_need_water),
                        "food": float(self.world.shared_need_food),
                        "build": float(self.world.shared_need_build),
                    }
                }, ensure_ascii=False) + "\n")

    # -----------------------------
    # Step agent actions
    # -----------------------------
    def step_agent(self, a: AgentState, action: str) -> Tuple[float, Dict]:
        info = {"action": action, "events": []}
        reward = 0.05

        if not a.alive:
            return reward, info

        if action == "communicate":
            # communication happens globally in run_daily_chats(), but agents can still "choose" it:
            # selecting communicate gives extra personal social benefit + raises intent a bit.
            a.energy -= 2
            a.hunger += 1
            a.thirst += 1
            a.social_sat = min(1.0, a.social_sat + 0.18)
            a.morale = _clamp_int(a.morale + 2, 0, 100)

            # strengthen intents based on shared needs
            a.intent_gather_water = min(INTENT_MAX, max(a.intent_gather_water, self.world.shared_need_water * 0.6))
            a.intent_gather_food = min(INTENT_MAX, max(a.intent_gather_food, self.world.shared_need_food * 0.6))
            a.intent_build = min(INTENT_MAX, max(a.intent_build, self.world.shared_need_build * 0.6))

            info["events"].append("communicated")
            reward += 0.08

        elif action == "water":
            if a.water_store > 0:
                a.water_store -= 1
                a.thirst -= 35
                a.energy -= 2
                reward += 0.8
            elif self.world.stock["water"] > 0:
                self.world.stock["water"] -= 1
                a.thirst -= 30
                a.energy -= 3
                info["events"].append("took_communal_water")
                reward += 0.6
            else:
                if a.known_water > 0 and self.world.nodes["water"] > 0 and self.rng.random() < 0.55:
                    a.thirst -= 25
                    a.energy -= 4
                    info["events"].append("drank_from_source")
                    reward += 0.4
                else:
                    a.energy -= 2
                    a.morale -= 1
                    reward -= 0.4

        elif action == "food":
            if a.food_store > 0:
                a.food_store -= 1
                a.hunger -= 35
                a.energy -= 3
                reward += 0.8
            elif self.world.stock["food"] > 0:
                self.world.stock["food"] -= 1
                a.hunger -= 30
                a.energy -= 4
                info["events"].append("took_communal_food")
                reward += 0.6
            else:
                if a.known_food > 0 and self.world.nodes["food"] > 0 and self.rng.random() < 0.55:
                    a.hunger -= 25
                    a.energy -= 6
                    info["events"].append("ate_from_patch")
                    reward += 0.4
                else:
                    a.energy -= 2
                    a.morale -= 1
                    reward -= 0.4

        elif action == "rest":
            gain = 26 + (6 if self.world.communal_shelter else 0) + (4 if self.world.communal_fire else 0)
            a.energy += gain
            a.hunger += 3
            a.thirst += 3
            a.morale += 1
            reward += 0.2

        elif action == "warmth":
            a.temperature += 4
            a.energy -= 2
            reward += 0.05

        elif action == "shade":
            a.temperature -= 4
            a.energy -= 2
            reward += 0.05

        elif action == "heal":
            if a.energy >= 10:
                a.health += 10
                a.energy -= 8
                reward += 0.15
            else:
                a.health += 4
                a.energy -= 2
                reward += 0.05

        elif action == "socialize":
            a.energy -= 3
            a.hunger += 1
            a.thirst += 1
            a.social_sat = min(1.0, a.social_sat + SOCIAL_GAIN)
            a.morale += 2
            info["events"].append("socialized")
            reward += 0.1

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
                reward -= 0.25

            roll = self.rng.random()
            found = "nothing"

            total_nodes = sum(max(0, self.world.nodes[k]) for k in ["water", "food", "wood", "stone", "cave"])
            if total_nodes > 0:
                if roll < P_FIND_WATER and self.world.nodes["water"] > 0:
                    a.known_water += 1
                    self.world.nodes["water"] -= 1
                    found = "water_source"
                elif roll < P_FIND_WATER + P_FIND_FOOD and self.world.nodes["food"] > 0:
                    a.known_food += 1
                    self.world.nodes["food"] -= 1
                    found = "food_patch"
                elif roll < P_FIND_WATER + P_FIND_FOOD + P_FIND_WOOD and self.world.nodes["wood"] > 0:
                    a.known_wood += 1
                    self.world.nodes["wood"] -= 1
                    found = "wood_area"
                elif roll < P_FIND_WATER + P_FIND_FOOD + P_FIND_WOOD + P_FIND_STONE and self.world.nodes["stone"] > 0:
                    a.known_stone += 1
                    self.world.nodes["stone"] -= 1
                    found = "stone_area"
                elif roll < P_FIND_WATER + P_FIND_FOOD + P_FIND_WOOD + P_FIND_STONE + P_FIND_CAVE and self.world.nodes["cave"] > 0:
                    a.known_cave += 1
                    self.world.nodes["cave"] -= 1
                    found = "cave"

            info["events"].append(f"found_{found}")
            if found != "nothing":
                reward += 0.25
                a.morale += 1
            else:
                reward += 0.02

        elif action == "gather":
            a.energy -= 6
            a.hunger += 1
            a.thirst += 1

            # Intent-driven weighting (job allocation)
            # if agent has high intent, it will bias what it gathers
            options = []
            iw = a.intent_gather_water
            ifo = a.intent_gather_food
            iwood = a.intent_gather_wood
            istone = a.intent_gather_stone

            if (a.thirst > 55 or iw > 0.3) and a.known_water > 0 and self.world.nodes["water"] > 0:
                options += ["water"] * int(2 + 6 * max(iw, 0.2))
            if (a.hunger > 55 or ifo > 0.3) and a.known_food > 0 and self.world.nodes["food"] > 0:
                options += ["food"] * int(2 + 6 * max(ifo, 0.2))
            if (iwood > 0.2) and a.known_wood > 0 and self.world.nodes["wood"] > 0:
                options += ["wood"] * int(2 + 5 * iwood)
            if (istone > 0.2) and a.known_stone > 0 and self.world.nodes["stone"] > 0:
                options += ["stone"] * int(2 + 5 * istone)

            # fallback
            if not options:
                if a.thirst > 60 and a.known_water > 0 and self.world.nodes["water"] > 0:
                    options += ["water"] * 5
                if a.hunger > 60 and a.known_food > 0 and self.world.nodes["food"] > 0:
                    options += ["food"] * 5
                if a.known_wood > 0 and self.world.nodes["wood"] > 0:
                    options += ["wood"] * 2
                if a.known_stone > 0 and self.world.nodes["stone"] > 0:
                    options += ["stone"] * 2

            if not options:
                info["events"].append("no_gather_options")
                reward -= 0.2
            else:
                choice = self.rng.choice(options)
                tool_bonus = 1 if a.has_tool else 0

                if choice == "water":
                    self.world.nodes["water"] -= 1
                    amt = self.rng.randint(*Y_WATER) + tool_bonus
                    a.water_store += amt
                    info["events"].append(f"gathered_water_{amt}")
                    reward += 0.25
                elif choice == "food":
                    self.world.nodes["food"] -= 1
                    amt = self.rng.randint(*Y_FOOD) + tool_bonus
                    a.food_store += amt
                    info["events"].append(f"gathered_food_{amt}")
                    reward += 0.25
                elif choice == "wood":
                    self.world.nodes["wood"] -= 1
                    amt = self.rng.randint(*Y_WOOD) + tool_bonus
                    a.wood += amt
                    info["events"].append(f"gathered_wood_{amt}")
                    reward += 0.18
                else:
                    self.world.nodes["stone"] -= 1
                    amt = self.rng.randint(*Y_STONE) + tool_bonus
                    a.stone += amt
                    info["events"].append(f"gathered_stone_{amt}")
                    reward += 0.18

                # donate excess to communal stock (cooperation)
                donate_food = max(0, a.food_store - 2)
                donate_water = max(0, a.water_store - 2)
                donate_wood = max(0, a.wood - 3)
                donate_stone = max(0, a.stone - 3)

                if donate_food:
                    a.food_store -= donate_food
                    self.world.stock["food"] += donate_food
                    info["events"].append(f"donated_food_{donate_food}")
                    reward += 0.05
                if donate_water:
                    a.water_store -= donate_water
                    self.world.stock["water"] += donate_water
                    info["events"].append(f"donated_water_{donate_water}")
                    reward += 0.05
                if donate_wood:
                    a.wood -= donate_wood
                    self.world.stock["wood"] += donate_wood
                    info["events"].append(f"donated_wood_{donate_wood}")
                    reward += 0.03
                if donate_stone:
                    a.stone -= donate_stone
                    self.world.stock["stone"] += donate_stone
                    info["events"].append(f"donated_stone_{donate_stone}")
                    reward += 0.03

        elif action == "craft":
            a.energy -= 5
            if (not a.has_tool) and a.wood >= 2 and a.stone >= 1:
                a.wood -= 2
                a.stone -= 1
                a.has_tool = True
                a.morale += 2
                info["events"].append("crafted_tool")
                reward += 0.2
            else:
                conv_wood = min(a.wood, 2)
                conv_stone = min(a.stone, 1)
                if conv_wood or conv_stone:
                    a.wood -= conv_wood
                    a.stone -= conv_stone
                    self.world.stock["wood"] += conv_wood
                    self.world.stock["stone"] += conv_stone
                    info["events"].append(f"organized_to_communal_{conv_wood}_{conv_stone}")
                    reward += 0.05
                else:
                    info["events"].append("craft_failed")
                    reward -= 0.05

        elif action == "build":
            a.energy -= 7
            built_now = False
            if not self.world.communal_fire:
                built_now = self._maybe_build_communal("communal_fire", self.world.day, info["events"])
            elif not self.world.communal_shelter:
                built_now = self._maybe_build_communal("communal_shelter", self.world.day, info["events"])
            elif not self.world.communal_storage:
                built_now = self._maybe_build_communal("communal_storage", self.world.day, info["events"])
            else:
                info["events"].append("nothing_to_build")

            if built_now:
                reward += 0.6

        else:
            info["events"].append("unknown_action")
            reward -= 0.1

        # clamp + daily needs
        a.hunger = max(0, a.hunger)
        a.thirst = max(0, a.thirst)
        a.health = _clamp_int(a.health, 0, 100)
        a.energy = _clamp_int(a.energy, 0, 100)
        a.morale = _clamp_int(a.morale, 0, 100)

        self._apply_daily_needs(a)
        self._death_check(a)

        # punish severe needs
        reward -= 0.01 * max(0, a.hunger - 70)
        reward -= 0.015 * max(0, a.thirst - 70)

        if not a.alive:
            reward -= 2.0

        a.day += 1
        return reward, info

    def step_day(self, fout=None):
        self._seasonal_update()
        self._world_decay()
        # chats happen once per day (global)
        self.run_daily_chats(fout=fout)
        self.world.day += 1


# -----------------------------
# Evaluation (fitness)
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
    need_severity_sum = 0.0
    collapse_events = 0
    total_reward = 0.0

    prev_alive = N_AGENTS
    built_any = {"communal_fire": 0, "communal_shelter": 0, "communal_storage": 0}

    fout = open(log_path, "w", encoding="utf-8") if log_path else None

    for _t in range(days):
        alive_list = sim.alive_agents()
        alive = len(alive_list)
        alive_ratio = alive / float(N_AGENTS)

        total_life_days += alive

        if _t > 0 and prev_alive > 0:
            drop = prev_alive - alive
            if drop / float(prev_alive) >= COLLAPSE_ALPHA:
                collapse_events += 1
        prev_alive = alive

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

        action_counts = Counter()

        for a in alive_list:
            # Reflex
            reflex = sim.reflex_action(a)
            if reflex is not None:
                act = reflex
                scores = None
                x = None
                used_reflex = True
            else:
                act, scores, x = sim.brain_action(brain, a, alive_ratio)
                used_reflex = False

            action_counts[act] += 1
            r, info = sim.step_agent(a, act)
            total_reward += r

            built_any["communal_fire"] = 1 if sim.world.communal_fire else built_any["communal_fire"]
            built_any["communal_shelter"] = 1 if sim.world.communal_shelter else built_any["communal_shelter"]
            built_any["communal_storage"] = 1 if sim.world.communal_storage else built_any["communal_storage"]

            if fout:
                rec = {
                    "type": "agent_step",
                    "day": sim.world.day,
                    "agent_id": a.id,
                    "action": act,
                    "used_reflex": used_reflex,
                    "agent_reward": float(r),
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
                        "shared_need": {
                            "water": float(sim.world.shared_need_water),
                            "food": float(sim.world.shared_need_food),
                            "build": float(sim.world.shared_need_build),
                        }
                    },
                }
                if scores is not None:
                    rec["brain_scores"] = [float(s) for s in scores]
                if x is not None:
                    rec["brain_input"] = [float(v) for v in x]
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

        # end of day (includes chats + chat logs)
        sim.step_day(fout=fout)

        if fout:
            fout.write(json.dumps({
                "type": "day_summary",
                "day": sim.world.day,
                "alive": len(sim.alive_agents()),
                "action_counts": dict(action_counts),
                "world_stock": dict(sim.world.stock),
                "world_nodes": dict(sim.world.nodes),
                "built": {
                    "communal_fire": sim.world.communal_fire,
                    "communal_shelter": sim.world.communal_shelter,
                    "communal_storage": sim.world.communal_storage,
                },
                "first_build_day": dict(sim.world.first_build_day),
                "shared_need": {
                    "water": float(sim.world.shared_need_water),
                    "food": float(sim.world.shared_need_food),
                    "build": float(sim.world.shared_need_build),
                }
            }, ensure_ascii=False) + "\n")

    if fout:
        fout.close()

    final_alive = len(sim.alive_agents())
    extinct = (final_alive == 0)

    stock_score = 2.0 * (sim.world.stock["food"] + sim.world.stock["water"]) + 0.4 * (sim.world.stock["wood"] + sim.world.stock["stone"])
    build_score = built_any["communal_fire"] + built_any["communal_shelter"] + built_any["communal_storage"]

    fitness = 0.0
    fitness += FIT_LIFE_DAYS * total_life_days
    fitness += FIT_SURVIVORS * final_alive
    fitness += FIT_STOCK * stock_score
    fitness += FIT_BUILD * build_score
    fitness += 0.7 * total_reward
    fitness -= FIT_COLLAPSE * collapse_events
    fitness -= FIT_NEED_SEVERITY * need_severity_sum
    if extinct:
        fitness -= FIT_EXTINCTION_PENALTY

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
            "need_severity_sum": need_severity_sum,
            "total_reward": total_reward,
            "stock_score": stock_score,
        }
    }
    return fitness, summary


# -----------------------------
# Evolution runner
# -----------------------------
def evolve(
        generations: int = 45,
        pop_size: int = 90,
        elite_k: int = 12,
        eval_days: int = 260,
        master_seed: int = 7,
        log_path: str = "evo_evolution_log.jsonl",
        champion_path: str = "champion_brain.json",
):
    rng = random.Random(master_seed)
    pop = [random_brain(rng) for _ in range(pop_size)]

    with open(log_path, "w", encoding="utf-8") as f:
        for gen in range(generations):
            scored = []
            for _br in pop:
                seed = rng.randint(0, 10**9)
                fit, summ = evaluate_population(_br, days=eval_days, seed=seed, log_path=None)
                scored.append((fit, _br, summ))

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
                f"alive={best_sum['final_alive']}/{N_AGENTS} "
                f"built={best_sum['built']} "
                f"stock={best_sum['world_stock']} "
                f"nodes={best_sum['world_nodes']}"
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
        days: int = 380,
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
        generations=45,
        pop_size=90,
        elite_k=12,
        eval_days=260,
        master_seed=7,
        log_path="evo_evolution_log.jsonl",
        champion_path="champion_brain.json",
    )

    run_champion(
        champion_path="champion_brain.json",
        days=380,
        seed=7,
        log_path="champion_run.jsonl",
    )
