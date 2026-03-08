# evo_sim5.py
# Multi-agent civilization simulator with SOCIAL + MESSAGE BOARD + separate message log
# Single-file runnable.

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

# ---- Fitness weights (tuned to avoid "everyone dies at day ~15") ----
FIT_A_LIFE_DAYS = 1.0              # total alive-days
FIT_B_LOG_PER_CAP = 0.6            # log1p per-capita communal food+water
FIT_C_EXTINCTION = 700.0           # extinction penalty
FIT_D_COLLAPSE = 35.0              # collapse event penalty
FIT_E_NEED_SEVERITY = 9.0          # IMPORTANT: stronger hunger/thirst pressure
FIT_F_FINAL_ALIVE = 3.0            # reward for survivors at end
FIT_G_BUILD = 120.0                # reward if any communal build achieved

COLLAPSE_ALPHA = 0.25

# ---- Social & messaging ----
SOCIAL_DECAY = 0.06
SOCIAL_GAIN_SOCIALIZE = 0.22
SOCIAL_GAIN_MESSAGE_SEND = 0.05
SOCIAL_GAIN_MESSAGE_READ = 0.02

SOCIAL_MORALE_BOOST = 3
SOCIAL_MORALE_PENALTY = 2

# Message board decay (so old messages fade)
MSG_DECAY = 0.60

# Message sending probabilities
BASE_MSG_PROB = 0.10            # baseline chance to send a message/day
LOW_SOC_BONUS = 0.25            # if social_sat low, more likely to "call" others

# ---- Communal build costs ----
COMMUNAL_FIRE_COST = {"wood": 20, "stone": 5}
COMMUNAL_SHELTER_COST = {"wood": 40, "stone": 20}
COMMUNAL_STORAGE_COST = {"wood": 30, "stone": 15}

# ---- Decay of stored resources ----
DECAY_NO_STORAGE_FOOD = 0.10
DECAY_NO_STORAGE_WATER = 0.06
DECAY_WITH_STORAGE_FOOD = 0.02
DECAY_WITH_STORAGE_WATER = 0.01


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
class MessageBoard:
    """
    Aggregated message signals in the world (decayed each day).
    We store "intensities" rather than raw strings for brain features.
    """
    need_water: float = 0.0
    need_food: float = 0.0
    need_help: float = 0.0
    found_water: float = 0.0
    found_food: float = 0.0
    found_wood: float = 0.0
    found_stone: float = 0.0
    call_build: float = 0.0
    call_explore: float = 0.0

    def decay(self):
        for k in self.__dict__.keys():
            self.__dict__[k] *= MSG_DECAY

    def add(self, k: str, amount: float = 1.0):
        if hasattr(self, k):
            self.__dict__[k] += amount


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

    msg: MessageBoard = field(default_factory=MessageBoard)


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

    # message board normalized signals (cap-ish)
    m = world.msg
    # (division constants are just scale guesses so values land ~0..1)
    msg_feats = [
        _clip01(m.need_water / 20.0),
        _clip01(m.need_food / 20.0),
        _clip01(m.need_help / 20.0),
        _clip01(m.found_water / 20.0),
        _clip01(m.found_food / 20.0),
        _clip01(m.found_wood / 20.0),
        _clip01(m.found_stone / 20.0),
        _clip01(m.call_build / 20.0),
        _clip01(m.call_explore / 20.0),
    ]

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

    # Add message features at the end
    feats.extend(msg_feats)
    return feats


# IMPORTANT: FEATURE_DIM must match featurize output length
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
            # dot product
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
# Messaging (templates)
# -----------------------------
def compose_message(agent: AgentState, world: WorldState) -> Optional[Tuple[str, str]]:
    """
    Returns (msg_type, text) or None.
    msg_type is a compact label; text is the human-readable content.
    """
    # priority needs first
    if agent.thirst >= 90:
        return ("need_water", f"AG{agent.id}: Suya çok ihtiyacım var! (thirst={agent.thirst})")
    if agent.hunger >= 90:
        return ("need_food", f"AG{agent.id}: Açlıktan bitiyorum! (hunger={agent.hunger})")

    # signal discoveries / coordination hints
    if agent.known_water > 0 and world.stock["water"] == 0 and agent.thirst > 60:
        return ("found_water", f"AG{agent.id}: Su kaynağı biliyorum; su toplayalım.")
    if agent.known_food > 0 and world.stock["food"] == 0 and agent.hunger > 60:
        return ("found_food", f"AG{agent.id}: Yiyecek bölgesi biliyorum; yiyecek toplayalım.")

    # call for building when enough materials exist
    if (not world.communal_fire) and (world.stock["wood"] >= COMMUNAL_FIRE_COST["wood"] * 0.7):
        return ("call_build", f"AG{agent.id}: Ateş için malzeme birikiyor; inşa deneyelim.")
    if world.communal_fire and (not world.communal_shelter) and (world.stock["wood"] >= COMMUNAL_SHELTER_COST["wood"] * 0.6):
        return ("call_build", f"AG{agent.id}: Barınak için malzeme fena değil; inşa deneyelim.")

    # generic help/coordination
    if agent.health < 35:
        return ("need_help", f"AG{agent.id}: Yaralıyım, yardıma ihtiyacım var. (health={agent.health})")

    return None


def board_key_from_type(msg_type: str) -> Optional[str]:
    mapping = {
        "need_water": "need_water",
        "need_food": "need_food",
        "need_help": "need_help",
        "found_water": "found_water",
        "found_food": "found_food",
        "found_wood": "found_wood",
        "found_stone": "found_stone",
        "call_build": "call_build",
        "call_explore": "call_explore",
    }
    return mapping.get(msg_type)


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
        # decay communal food/water (spoils)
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

    # ---- Messaging phase ----
    def messaging_phase(self, alive_list: List[AgentState], messages_out):
        """
        Agents optionally send messages; messages are logged to messages_log.jsonl
        and aggregated into the world's message board (world.msg).
        """
        # decay board once per day (before adding fresh signals)
        self.world.msg.decay()

        for a in alive_list:
            # probability depends on low social (more talk/seek help)
            p = BASE_MSG_PROB + (LOW_SOC_BONUS if a.social_sat < 0.30 else 0.0)
            # also if near death (high hunger/thirst), more likely
            if a.thirst > 85 or a.hunger > 85:
                p += 0.20

            if self.rng.random() < p:
                m = compose_message(a, self.world)
                if m is None:
                    continue
                msg_type, text = m

                # social link: sending message satisfies social a bit
                a.social_sat = min(1.0, a.social_sat + SOCIAL_GAIN_MESSAGE_SEND)

                # add to board
                key = board_key_from_type(msg_type)
                if key:
                    self.world.msg.add(key, 1.0)

                # log message
                if messages_out:
                    messages_out.write(json.dumps({
                        "day": self.world.day,
                        "sender_id": a.id,
                        "msg_type": msg_type,
                        "text": text,
                        "social_sat_after_send": a.social_sat,
                        "world_stock_snapshot": dict(self.world.stock),
                        "built": {
                            "communal_fire": self.world.communal_fire,
                            "communal_shelter": self.world.communal_shelter,
                            "communal_storage": self.world.communal_storage,
                        }
                    }, ensure_ascii=False) + "\n")

        # reading the "board" (everyone benefits a bit socially if there is activity)
        total_signal = sum(self.world.msg.__dict__.values())
        if total_signal > 0:
            for a in alive_list:
                a.social_sat = min(1.0, a.social_sat + SOCIAL_GAIN_MESSAGE_READ)

    def step_agent(self, a: AgentState, action: str) -> Tuple[float, Dict]:
        info = {"action": action, "events": []}
        reward = 0.0

        if not a.alive:
            return reward, info

        # hard safety shortcuts: if extreme thirst/hunger, allow action effect to be strong
        # (keeps evolution learnable in early gens)
        if action == "water":
            if a.water_store > 0:
                a.water_store -= 1
                a.thirst -= 40
                a.energy -= 2
            else:
                if self.world.stock["water"] > 0:
                    self.world.stock["water"] -= 1
                    a.thirst -= 35
                    a.energy -= 3
                    info["events"].append("took_communal_water")
                else:
                    a.energy -= 2
                    a.morale -= 1

        elif action == "food":
            if a.food_store > 0:
                a.food_store -= 1
                a.hunger -= 40
                a.energy -= 3
            else:
                if self.world.stock["food"] > 0:
                    self.world.stock["food"] -= 1
                    a.hunger -= 35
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

        elif action == "socialize":
            # socialize is both "chat + coordination" behavior
            a.energy -= 3
            a.hunger += 1
            a.thirst += 1
            a.social_sat = min(1.0, a.social_sat + SOCIAL_GAIN_SOCIALIZE)
            a.morale += 2
            info["events"].append("socialized")

            # while socializing, agent "amplifies" the board call_build / call_explore a bit
            # (connects social behavior to coordination)
            if self.world.stock["wood"] + self.world.stock["stone"] > 20:
                self.world.msg.add("call_build", 0.5)
            else:
                self.world.msg.add("call_explore", 0.3)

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
                self.world.msg.add("found_water", 0.6)
            elif disc_roll < 0.40:
                a.known_food += 1
                found = "food_patch"
                self.world.msg.add("found_food", 0.6)
            elif disc_roll < 0.55:
                a.known_wood += 1
                found = "wood_area"
                self.world.msg.add("found_wood", 0.6)
            elif disc_roll < 0.70:
                a.known_stone += 1
                found = "stone_area"
                self.world.msg.add("found_stone", 0.6)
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
                self.world.msg.add("call_explore", 0.5)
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

                # message-board influence: if many need_water messages, bias gather to water etc.
                if self.world.msg.need_water > self.world.msg.need_food:
                    pool += ["water"] * int(min(6, self.world.msg.need_water / 2.0))
                else:
                    pool += ["food"] * int(min(6, self.world.msg.need_food / 2.0))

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

                # donate excess to communal stock (enables "civilization seed")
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
                # "organize" resources into communal stock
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
                self._maybe_build_communal("communal_shelter", self.world.day, info["events"])
            elif not self.world.communal_storage:
                self._maybe_build_communal("communal_storage", self.world.day, info["events"])
            else:
                info["events"].append("nothing_to_build")

        else:
            info["events"].append("unknown_action")

        # clamp basics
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
# Fitness evaluation
# -----------------------------
def evaluate_population(
    brain: LinearBrain,
    days: int,
    seed: int,
    run_log_path: Optional[str] = None,
    messages_log_path: Optional[str] = None,
) -> Tuple[float, Dict]:

    sim = EvoWorld(seed=seed)
    sim.reset()

    total_life_days = 0.0
    total_log_percap = 0.0
    collapse_events = 0
    need_severity_sum = 0.0

    prev_alive = N_AGENTS
    built_any = {"communal_fire": 0, "communal_shelter": 0, "communal_storage": 0}

    fout = open(run_log_path, "w", encoding="utf-8") if run_log_path else None
    msg_out = open(messages_log_path, "w", encoding="utf-8") if messages_log_path else None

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

        # extinction handling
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
                        "msg_board": dict(sim.world.msg.__dict__),
                    }
                }, ensure_ascii=False) + "\n")
            break

        # ---- Messaging phase BEFORE actions ----
        sim.messaging_phase(alive_list, msg_out)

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
                        "msg_board": dict(sim.world.msg.__dict__),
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
                "msg_board": dict(sim.world.msg.__dict__),
            }, ensure_ascii=False) + "\n")

    if fout:
        fout.close()
    if msg_out:
        msg_out.close()

    final_alive = len(sim.alive_agents())
    extinct = (final_alive == 0)

    # extra build reward if any communal tech achieved
    build_score = 0.0
    build_score += 1.0 if built_any["communal_fire"] else 0.0
    build_score += 1.0 if built_any["communal_shelter"] else 0.0
    build_score += 1.0 if built_any["communal_storage"] else 0.0

    fitness = 0.0
    fitness += FIT_A_LIFE_DAYS * total_life_days
    fitness += FIT_B_LOG_PER_CAP * total_log_percap
    fitness -= FIT_D_COLLAPSE * collapse_events
    fitness -= FIT_E_NEED_SEVERITY * need_severity_sum
    fitness += FIT_F_FINAL_ALIVE * final_alive
    fitness += FIT_G_BUILD * build_score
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
    generations: int = 40,
    pop_size: int = 90,
    elite_k: int = 12,
    eval_days: int = 200,
    master_seed: int = 7,
    evo_log_path: str = "evo_evolution_log.jsonl",
    champion_path: str = "champion_brain.json",
):
    rng = random.Random(master_seed)
    pop = [random_brain(rng) for _ in range(pop_size)]

    with open(evo_log_path, "w", encoding="utf-8") as f:
        for gen in range(generations):
            scored = []
            for _i, br in enumerate(pop):
                seed = rng.randint(0, 10**9)
                fit, summ = evaluate_population(br, days=eval_days, seed=seed, run_log_path=None, messages_log_path=None)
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
                f"alive={best_sum['final_alive']}/{N_AGENTS} built={best_sum['built']} "
                f"first_build={best_sum['first_build_day']}"
            )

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
    print("Evolution log:", evo_log_path)


def run_champion(
    champion_path: str = "champion_brain.json",
    days: int = 260,
    seed: int = 7,
    run_log_path: str = "champion_run.jsonl",
    messages_log_path: str = "messages_log.jsonl",
):
    with open(champion_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    brain = LinearBrain(data["W"])

    fit, summ = evaluate_population(
        brain,
        days=days,
        seed=seed,
        run_log_path=run_log_path,
        messages_log_path=messages_log_path,
    )

    print("=== CHAMPION SUMMARY ===")
    print("fitness:", round(fit, 2))
    print("days_ran:", summ["days_ran"])
    print("final_alive:", summ["final_alive"], "/", N_AGENTS)
    print("built:", summ["built"])
    print("first_build_day:", summ["first_build_day"])
    print("collapse_events:", summ["collapse_events"])
    print("world_stock:", summ["world_stock"])
    print("world_nodes:", summ["world_nodes"])
    print("log_written:", run_log_path)
    print("messages_written:", messages_log_path)


if __name__ == "__main__":
    evolve(
        generations=40,
        pop_size=90,
        elite_k=12,
        eval_days=200,
        master_seed=7,
        evo_log_path="evo_evolution_log.jsonl",
        champion_path="champion_brain.json",
    )

    run_champion(
        champion_path="champion_brain.json",
        days=260,
        seed=7,
        run_log_path="champion_run.jsonl",
        messages_log_path="messages_log.jsonl",
    )