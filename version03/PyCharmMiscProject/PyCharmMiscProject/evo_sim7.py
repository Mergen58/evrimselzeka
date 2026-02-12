# evo_sim4.py  (C OPTION: symbolic communication + 200 agents, single-file runnable)
import random
import json
import math
from dataclasses import dataclass, asdict, field
from typing import Dict, List, Tuple, Optional

# =============================
# CONFIG
# =============================
ACTIONS = [
    "water", "food", "rest", "warmth", "shade", "heal",
    "explore", "gather", "craft", "build", "socialize"
]

# C option: symbolic messaging
VOCAB_SIZE = 12          # token sayısı (sembolik kelimeler) -> anlamı evrim çıkaracak
MSG_LEN = 2              # her ajan günde 2 token gönderir (mini cümle)
N_AGENTS = 200

# World "richness" (NOT depleting). Bigger = easier to gather.
WORLD_RICHNESS = {
    "water": 1.00,
    "food": 0.95,
    "wood": 0.90,
    "stone": 0.80,
    "cave": 0.55
}

# Communal build costs
COMMUNAL_FIRE_COST = {"wood": 45, "stone": 12}
COMMUNAL_SHELTER_COST = {"wood": 70, "stone": 35}
COMMUNAL_STORAGE_COST = {"wood": 55, "stone": 28}

# Stock decay (spoilage)
DECAY_NO_STORAGE_FOOD = 0.12
DECAY_NO_STORAGE_WATER = 0.07
DECAY_WITH_STORAGE_FOOD = 0.03
DECAY_WITH_STORAGE_WATER = 0.015

# Social need
SOCIAL_DECAY = 0.055
SOCIAL_GAIN = 0.22
SOCIAL_MORALE_BOOST = 2
SOCIAL_MORALE_PENALTY = 2

# Fitness weights
FIT_LIFE_DAYS = 1.0
FIT_LOG_PER_CAP = 1.0
FIT_EXTINCTION = 600.0
FIT_COLLAPSE = 35.0
FIT_NEED_SEVERITY = 0.35
FIT_COMMUNAL_BONUS = 120.0  # built communal structures reward

# Collapse detection
COLLAPSE_ALPHA = 0.30  # % drop in alive in one day

# =============================
# STATE
# =============================
@dataclass
class AgentState:
    id: int
    day: int = 0
    health: int = 100
    energy: int = 70
    hunger: int = 30   # 0..120
    thirst: int = 30   # 0..120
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

    # communal stockpile
    stock: Dict[str, int] = field(default_factory=lambda: {"wood": 0, "stone": 0, "food": 0, "water": 0})

    communal_fire: bool = False
    communal_shelter: bool = False
    communal_storage: bool = False

    first_build_day: Dict[str, Optional[int]] = field(default_factory=lambda: {
        "communal_fire": None,
        "communal_shelter": None,
        "communal_storage": None,
    })

    # Communication board (yesterday)
    msg_hist_yday: List[int] = field(default_factory=lambda: [0] * VOCAB_SIZE)


# =============================
# HELPERS
# =============================
def _clip01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)

def _clamp_int(x: int, lo: int, hi: int) -> int:
    return lo if x < lo else (hi if x > hi else x)

def _soft_norm_hist(hist: List[int]) -> List[float]:
    s = sum(hist) + 1e-6
    return [h / s for h in hist]

# =============================
# FEATURES (Brain input)
# =============================
def featurize(agent: AgentState, world: WorldState, alive_ratio: float) -> List[float]:
    def n(x, lo, hi):
        if hi == lo:
            return 0.0
        return (x - lo) / (hi - lo)

    eps = 1e-6
    alive_est = N_AGENTS * alive_ratio + eps
    food_pc = world.stock["food"] / alive_est
    water_pc = world.stock["water"] / alive_est

    msg_norm = _soft_norm_hist(world.msg_hist_yday)

    feats = [
        1.0,
        n(agent.health, 0, 100),
        n(agent.energy, 0, 100),
        n(agent.hunger, 0, 120),
        n(agent.thirst, 0, 120),
        n(agent.temperature, -20, 45),
        n(agent.morale, 0, 100),

        n(agent.wood, 0, 14),
        n(agent.stone, 0, 14),
        n(agent.food_store, 0, 12),
        n(agent.water_store, 0, 12),

        1.0 if agent.has_tool else 0.0,

        n(agent.known_water, 0, 10),
        n(agent.known_food, 0, 10),
        n(agent.known_cave, 0, 8),
        n(agent.known_wood, 0, 10),
        n(agent.known_stone, 0, 10),

        _clip01(agent.social_sat),
        _clip01(alive_ratio),

        _clip01(food_pc / 4.0),
        _clip01(water_pc / 4.0),

        1.0 if world.communal_fire else 0.0,
        1.0 if world.communal_shelter else 0.0,
        1.0 if world.communal_storage else 0.0,

        n(world.env.season, 0, 3),
    ]

    # Append message histogram features (C option)
    feats.extend(msg_norm)  # VOCAB_SIZE floats

    return feats

FEATURE_DIM = len(featurize(AgentState(id=0), WorldState(), 1.0))

# =============================
# BRAIN (actions + messages)
# =============================
class CommLinearBrain:
    """
    Outputs:
      - action logits for len(ACTIONS)
      - message token logits for MSG_LEN * VOCAB_SIZE
    Genome = two weight matrices:
      Wa: [A][F]
      Wm: [MSG_LEN*V][F]
    """
    def __init__(self, Wa: List[List[float]], Wm: List[List[float]]):
        self.Wa = Wa
        self.Wm = Wm

    def _dot(self, w: List[float], x: List[float]) -> float:
        s = 0.0
        for j in range(FEATURE_DIM):
            s += w[j] * x[j]
        return s

    def act_and_message(self, agent: AgentState, world: WorldState, alive_ratio: float) -> Tuple[str, List[int], Dict]:
        x = featurize(agent, world, alive_ratio)

        # action
        a_scores = [self._dot(self.Wa[i], x) for i in range(len(ACTIONS))]
        best_ai = max(range(len(ACTIONS)), key=lambda i: a_scores[i])
        act = ACTIONS[best_ai]

        # message tokens (argmax per position)
        msg_tokens = []
        m_scores_all = []
        for pos in range(MSG_LEN):
            scores = []
            base = pos * VOCAB_SIZE
            for t in range(VOCAB_SIZE):
                scores.append(self._dot(self.Wm[base + t], x))
            best_t = max(range(VOCAB_SIZE), key=lambda k: scores[k])
            msg_tokens.append(best_t)
            m_scores_all.append(scores)

        debug = {
            "brain_input": [float(v) for v in x],
            "action_scores": [float(s) for s in a_scores],
            "msg_scores": [[float(v) for v in row] for row in m_scores_all],
        }
        return act, msg_tokens, debug


def random_brain(rng: random.Random, sigma: float = 0.45) -> CommLinearBrain:
    Wa = [[rng.gauss(0, sigma) for _ in range(FEATURE_DIM)] for _ in range(len(ACTIONS))]
    Wm = [[rng.gauss(0, sigma) for _ in range(FEATURE_DIM)] for _ in range(MSG_LEN * VOCAB_SIZE)]
    return CommLinearBrain(Wa, Wm)


def mutate(br: CommLinearBrain, rng: random.Random, rate: float = 0.10, sigma: float = 0.22) -> CommLinearBrain:
    Wa2 = []
    for i in range(len(ACTIONS)):
        row = []
        for j in range(FEATURE_DIM):
            w = br.Wa[i][j]
            if rng.random() < rate:
                w += rng.gauss(0, sigma)
            row.append(w)
        Wa2.append(row)

    Wm2 = []
    for i in range(MSG_LEN * VOCAB_SIZE):
        row = []
        for j in range(FEATURE_DIM):
            w = br.Wm[i][j]
            if rng.random() < rate:
                w += rng.gauss(0, sigma)
            row.append(w)
        Wm2.append(row)

    return CommLinearBrain(Wa2, Wm2)


def crossover(a: CommLinearBrain, b: CommLinearBrain, rng: random.Random) -> CommLinearBrain:
    Wa = []
    for i in range(len(ACTIONS)):
        row = []
        for j in range(FEATURE_DIM):
            row.append(a.Wa[i][j] if rng.random() < 0.5 else b.Wa[i][j])
        Wa.append(row)

    Wm = []
    for i in range(MSG_LEN * VOCAB_SIZE):
        row = []
        for j in range(FEATURE_DIM):
            row.append(a.Wm[i][j] if rng.random() < 0.5 else b.Wm[i][j])
        Wm.append(row)

    return CommLinearBrain(Wa, Wm)

# =============================
# WORLD SIM
# =============================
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
        s = self.world.env.season
        if s == 0:   # spring
            self.world.env.day_temp_base = 18
            self.world.env.night_cold = -2
        elif s == 1: # summer
            self.world.env.day_temp_base = 28
            self.world.env.night_cold = 10
        elif s == 2: # autumn
            self.world.env.day_temp_base = 16
            self.world.env.night_cold = -4
        else:        # winter
            self.world.env.day_temp_base = 6
            self.world.env.night_cold = -12

        self.world.env.danger_level = 0.12 if s == 3 else 0.10

    def alive_agents(self) -> List[AgentState]:
        return [a for a in self.agents if a.alive]

    def _apply_daily_needs(self, a: AgentState):
        a.hunger += 5
        a.thirst += 6
        a.energy -= 4

        a.social_sat = max(0.0, a.social_sat - SOCIAL_DECAY)

        # temp drift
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

    def _can_pay(self, cost: Dict[str, int]) -> bool:
        return self.world.stock["wood"] >= cost["wood"] and self.world.stock["stone"] >= cost["stone"]

    def _pay(self, cost: Dict[str, int]):
        self.world.stock["wood"] -= cost["wood"]
        self.world.stock["stone"] -= cost["stone"]

    def _maybe_build(self, which: str, events: List[str]):
        if which == "communal_fire":
            if self.world.communal_fire:
                return
            cost = COMMUNAL_FIRE_COST
        elif which == "communal_shelter":
            if self.world.communal_shelter:
                return
            cost = COMMUNAL_SHELTER_COST
        elif which == "communal_storage":
            if self.world.communal_storage:
                return
            cost = COMMUNAL_STORAGE_COST
        else:
            return

        if self._can_pay(cost):
            self._pay(cost)
            setattr(self.world, which, True)
            if self.world.first_build_day[which] is None:
                self.world.first_build_day[which] = self.world.day
            events.append(f"built_{which}")
        else:
            events.append(f"build_failed_{which}")

    def step_agent(self, a: AgentState, action: str) -> Dict:
        info = {"action": action, "events": []}
        if not a.alive:
            return info

        # consume actions
        if action == "water":
            if a.water_store > 0:
                a.water_store -= 1
                a.thirst -= 35
                a.energy -= 2
            elif self.world.stock["water"] > 0:
                self.world.stock["water"] -= 1
                a.thirst -= 28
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
            elif self.world.stock["food"] > 0:
                self.world.stock["food"] -= 1
                a.hunger -= 28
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

            # discoveries (note: richness influences how often you discover that type)
            roll = self.rng.random() * self.world.env.discovery_bias
            found = "nothing"
            if roll < 0.18 * WORLD_RICHNESS["water"]:
                a.known_water += 1
                found = "water_source"
            elif roll < 0.36 * WORLD_RICHNESS["food"]:
                a.known_food += 1
                found = "food_patch"
            elif roll < 0.52 * WORLD_RICHNESS["wood"]:
                a.known_wood += 1
                found = "wood_area"
            elif roll < 0.67 * WORLD_RICHNESS["stone"]:
                a.known_stone += 1
                found = "stone_area"
            elif roll < 0.74 * WORLD_RICHNESS["cave"]:
                a.known_cave += 1
                found = "cave"
            info["events"].append(f"found_{found}")

        elif action == "gather":
            a.energy -= 6
            a.hunger += 1
            a.thirst += 1

            # choose based on needs + what you "know"
            if (a.known_wood + a.known_stone + a.known_food + a.known_water) == 0:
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

                # gather yield is stochastic but not limited by world_nodes depletion
                if choice == "water":
                    amt = 1 + tool_bonus + (1 if self.rng.random() < 0.15 * WORLD_RICHNESS["water"] else 0)
                    a.water_store += amt
                    info["events"].append(f"gathered_water_{amt}")
                elif choice == "food":
                    amt = 1 + tool_bonus + (1 if self.rng.random() < 0.12 * WORLD_RICHNESS["food"] else 0)
                    a.food_store += amt
                    info["events"].append(f"gathered_food_{amt}")
                elif choice == "wood":
                    amt = self.rng.randint(1, 2) + tool_bonus + (1 if self.rng.random() < 0.10 * WORLD_RICHNESS["wood"] else 0)
                    a.wood += amt
                    info["events"].append(f"gathered_wood_{amt}")
                else:
                    amt = self.rng.randint(1, 2) + tool_bonus + (1 if self.rng.random() < 0.08 * WORLD_RICHNESS["stone"] else 0)
                    a.stone += amt
                    info["events"].append(f"gathered_stone_{amt}")

                # injury
                injury_chance = 0.05 if not a.has_tool else 0.025
                if self.rng.random() < injury_chance:
                    dmg = self.rng.randint(2, 8)
                    a.health -= dmg
                    info["events"].append(f"gather_injury_{dmg}")

                # donate "excess" to communal stock (enables civilization)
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
            # craft personal tool OR convert materials to communal organization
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
            # build communal structures in order
            if not self.world.communal_fire:
                self._maybe_build("communal_fire", info["events"])
            elif not self.world.communal_shelter:
                self._maybe_build("communal_shelter", info["events"])
            elif not self.world.communal_storage:
                self._maybe_build("communal_storage", info["events"])
            else:
                info["events"].append("nothing_to_build")

        else:
            info["events"].append("unknown_action")

        # clamp & daily needs
        a.hunger = max(0, a.hunger)
        a.thirst = max(0, a.thirst)
        a.health = _clamp_int(a.health, 0, 100)
        a.energy = _clamp_int(a.energy, 0, 100)
        a.morale = _clamp_int(a.morale, 0, 100)

        self._apply_daily_needs(a)
        self._death_check(a)
        a.day += 1
        return info

    def step_day_end(self, msg_hist_today: List[int]):
        # store today's messages for tomorrow's inputs
        self.world.msg_hist_yday = msg_hist_today[:]
        self._world_decay()
        self.world.day += 1
        self._seasonal_update()


# =============================
# EVALUATION (Population fitness)
# =============================
def evaluate_population(brain: CommLinearBrain, days: int, seed: int, log_path: Optional[str] = None) -> Tuple[float, Dict]:
    sim = EvoWorld(seed=seed)
    sim.reset()

    total_life_days = 0.0
    total_log_percap = 0.0
    collapse_events = 0
    need_severity_sum = 0.0

    prev_alive = N_AGENTS
    built_any = {"communal_fire": 0, "communal_shelter": 0, "communal_storage": 0}

    fout = open(log_path, "w", encoding="utf-8") if log_path else None

    for _t in range(days):
        alive_list = sim.alive_agents()
        alive = len(alive_list)
        alive_ratio = alive / float(N_AGENTS)

        total_life_days += alive

        if sim.world.day > 0 and prev_alive > 0:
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
                        "msg_hist_yday": sim.world.msg_hist_yday,
                    }
                }, ensure_ascii=False) + "\n")
            break

        # per-day message aggregation
        msg_hist_today = [0] * VOCAB_SIZE
        action_counts = {k: 0 for k in ACTIONS}

        # shuffle alive to avoid ordering artifacts
        sim.rng.shuffle(alive_list)

        for a in alive_list:
            act, msg_tokens, debug = brain.act_and_message(a, sim.world, alive_ratio)
            action_counts[act] += 1

            # log messages (C option): broadcast to shared board
            for tok in msg_tokens:
                if 0 <= tok < VOCAB_SIZE:
                    msg_hist_today[tok] += 1

            info = sim.step_agent(a, act)

            built_any["communal_fire"] = 1 if sim.world.communal_fire else built_any["communal_fire"]
            built_any["communal_shelter"] = 1 if sim.world.communal_shelter else built_any["communal_shelter"]
            built_any["communal_storage"] = 1 if sim.world.communal_storage else built_any["communal_storage"]

            if fout:
                rec = {
                    "day": sim.world.day,
                    "agent_id": a.id,
                    "action": act,
                    "message_tokens": msg_tokens,          # <- C: konuşma/mesaj burada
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
                        "msg_hist_yday": sim.world.msg_hist_yday,
                    },
                    "brain_debug": debug
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

        # day summary log
        sim.step_day_end(msg_hist_today)

        if fout:
            fout.write(json.dumps({
                "day": sim.world.day,
                "type": "day_summary",
                "alive": len(sim.alive_agents()),
                "action_counts": {k: v for k, v in action_counts.items() if v > 0},
                "msg_hist_today": msg_hist_today,
                "msg_hist_yday": sim.world.msg_hist_yday,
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

    # communal bonus
    communal_bonus = 0.0
    communal_bonus += FIT_COMMUNAL_BONUS if built_any["communal_fire"] else 0.0
    communal_bonus += FIT_COMMUNAL_BONUS if built_any["communal_shelter"] else 0.0
    communal_bonus += FIT_COMMUNAL_BONUS if built_any["communal_storage"] else 0.0

    fitness = 0.0
    fitness += FIT_LIFE_DAYS * total_life_days
    fitness += FIT_LOG_PER_CAP * total_log_percap
    fitness += communal_bonus
    fitness -= FIT_COLLAPSE * collapse_events
    fitness -= FIT_NEED_SEVERITY * need_severity_sum
    if extinct:
        fitness -= FIT_EXTINCTION

    summary = {
        "fitness": fitness,
        "days_ran": sim.world.day,
        "final_alive": final_alive,
        "built": dict(built_any),
        "first_build_day": dict(sim.world.first_build_day),
        "world_stock": dict(sim.world.stock),
        "collapse_events": collapse_events,
        "metrics": {
            "total_life_days": total_life_days,
            "total_log_percap": total_log_percap,
            "need_severity_sum": need_severity_sum,
            "communal_bonus": communal_bonus,
        },
        "comm": {
            "vocab_size": VOCAB_SIZE,
            "msg_len": MSG_LEN,
        }
    }
    return fitness, summary


# =============================
# EVOLUTION
# =============================
def evolve(
        generations: int = 40,
        pop_size: int = 90,
        elite_k: int = 12,
        eval_days: int = 160,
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
                json.dump({
                    "Wa": best_brain.Wa,
                    "Wm": best_brain.Wm,
                    "summary": best_sum,
                    "meta": {
                        "N_AGENTS": N_AGENTS,
                        "ACTIONS": ACTIONS,
                        "VOCAB_SIZE": VOCAB_SIZE,
                        "MSG_LEN": MSG_LEN,
                        "FEATURE_DIM": FEATURE_DIM,
                        "WORLD_RICHNESS": WORLD_RICHNESS,
                    }
                }, cf, ensure_ascii=False, indent=2)

            elites = [scored[i][1] for i in range(elite_k)]
            next_pop = elites[:]
            while len(next_pop) < pop_size:
                p1 = rng.choice(elites)
                p2 = rng.choice(elites)
                child = crossover(p1, p2, rng)
                child = mutate(child, rng, rate=0.11, sigma=0.23)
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

    brain = CommLinearBrain(data["Wa"], data["Wm"])

    fit, summ = evaluate_population(brain, days=days, seed=seed, log_path=log_path)

    print("=== CHAMPION SUMMARY ===")
    print("fitness:", round(fit, 2))
    print("days_ran:", summ["days_ran"])
    print("final_alive:", summ["final_alive"], "/", N_AGENTS)
    print("built:", summ["built"])
    print("first_build_day:", summ["first_build_day"])
    print("collapse_events:", summ["collapse_events"])
    print("world_stock:", summ["world_stock"])
    print("comm:", summ["comm"])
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
