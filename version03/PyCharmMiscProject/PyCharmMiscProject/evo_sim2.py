import random
import json
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Optional

# ============================================================
# MULTI-AGENT ONE-WORLD CIVILIZATION SIM (B Option)
# ============================================================

# -----------------------------
# Agent / World State
# -----------------------------
@dataclass
class AgentState:
    id: int
    day: int = 0
    alive: bool = True

    health: int = 100
    energy: int = 70
    hunger: int = 30      # 0 good, 120 death
    thirst: int = 30      # 0 good, 120 death
    temperature: float = 20.0
    morale: int = 50

    # social
    loneliness: float = 0.0  # 0 good, grows when no socialize
    social_need: float = 0.6 # intrinsic tendency weight (0..1)

    # personal inventory (small)
    wood: int = 0
    stone: int = 0
    food_store: int = 0
    water_store: int = 0

    # personal "tech" (optional; most progress is communal)
    has_tool: bool = False

    # exploration memory (personal)
    known_water: int = 0
    known_food: int = 0
    known_cave: int = 0
    known_wood: int = 0
    known_stone: int = 0


@dataclass
class WorldState:
    day: int = 0
    season: int = 0
    day_temp_base: float = 18.0
    night_cold: float = -8.0
    danger_level: float = 0.10
    discovery_bias: float = 1.0

    # shared "structures" = civilization seeds
    communal_fire: bool = False
    communal_shelter: bool = False
    communal_storage: bool = False

    # shared stockpile (exists fully only after communal_storage)
    stock_wood: int = 0
    stock_stone: int = 0
    stock_food: int = 0
    stock_water: int = 0

    # world resource richness (abstract)
    water_nodes: int = 1
    food_nodes: int = 1
    wood_nodes: int = 1
    stone_nodes: int = 1
    cave_nodes: int = 0


# -----------------------------
# Actions
# -----------------------------
ACTIONS = [
    "water", "food", "rest", "warmth", "shade", "heal",
    "explore", "gather", "craft",
    "socialize",     # NEW: talk/share
    "contribute"     # NEW: donate to communal stockpile
]

# ============================================================
# Feature engineering + Linear Brain (genome policy)
# ============================================================
def _clip01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)

def featurize(a: AgentState, w: WorldState) -> List[float]:
    """
    Agent + World -> fixed feature vector (normalized).
    """
    def n(x, lo, hi):
        if hi == lo:
            return 0.0
        return (x - lo) / (hi - lo)

    # normalized public goods signals (civilization markers)
    feats = [
        1.0,  # bias

        # agent physiology
        n(a.health, 0, 100),
        n(a.energy, 0, 100),
        n(a.hunger, 0, 120),
        n(a.thirst, 0, 120),
        n(a.temperature, -20, 45),
        n(a.morale, 0, 100),

        # social
        _clip01(a.loneliness / 50.0),
        _clip01(a.social_need),

        # personal inventory
        n(a.wood, 0, 20),
        n(a.stone, 0, 20),
        n(a.food_store, 0, 10),
        n(a.water_store, 0, 10),

        # personal tech
        1.0 if a.has_tool else 0.0,

        # personal knowledge
        n(a.known_water, 0, 10),
        n(a.known_food, 0, 10),
        n(a.known_cave, 0, 5),
        n(a.known_wood, 0, 10),
        n(a.known_stone, 0, 10),

        # world civilization state
        1.0 if w.communal_fire else 0.0,
        1.0 if w.communal_shelter else 0.0,
        1.0 if w.communal_storage else 0.0,

        # world stockpile (if exists)
        n(w.stock_wood, 0, 300),
        n(w.stock_stone, 0, 300),
        n(w.stock_food, 0, 300),
        n(w.stock_water, 0, 300),

        # world richness
        n(w.water_nodes, 0, 20),
        n(w.food_nodes, 0, 20),
        n(w.wood_nodes, 0, 20),
        n(w.stone_nodes, 0, 20),
        n(w.cave_nodes, 0, 10),

        # season
        n(w.season, 0, 3),
    ]
    return feats

FEATURE_DIM = None  # set after first featurize

class LinearBrain:
    """
    Genome = action x feature weight matrix.
    """
    def __init__(self, W: List[List[float]]):
        self.W = W

    def act(self, a: AgentState, w: WorldState) -> str:
        x = featurize(a, w)
        best_i = 0
        best_s = -1e18
        for i in range(len(ACTIONS)):
            wi = self.W[i]
            s = 0.0
            # dot
            for j in range(len(x)):
                s += wi[j] * x[j]
            if s > best_s:
                best_s = s
                best_i = i
        return ACTIONS[best_i]

def random_brain(rng: random.Random, feat_dim: int, sigma: float = 0.4) -> LinearBrain:
    W = [[rng.gauss(0, sigma) for _ in range(feat_dim)] for _ in range(len(ACTIONS))]
    return LinearBrain(W)

def mutate(br: LinearBrain, rng: random.Random, rate: float = 0.08, sigma: float = 0.25) -> LinearBrain:
    newW = []
    for i in range(len(ACTIONS)):
        row = []
        for j in range(len(br.W[i])):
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
        for j in range(len(a.W[i])):
            row.append(a.W[i][j] if rng.random() < 0.5 else b.W[i][j])
        W.append(row)
    return LinearBrain(W)

# ============================================================
# Multi-Agent One-World Environment
# ============================================================
class CivWorld:
    def __init__(self, seed: int = 7, n_agents: int = 150):
        self.rng = random.Random(seed)
        self.n_agents = n_agents
        self.reset()

    def reset(self):
        self.w = WorldState()
        self.w.day = 0
        # start richness (small but non-zero)
        self.w.water_nodes = 1
        self.w.food_nodes  = 1
        self.w.wood_nodes  = 1
        self.w.stone_nodes = 1
        self.w.cave_nodes  = 0

        self.agents = [AgentState(id=i) for i in range(self.n_agents)]
        # add slight variation
        for a in self.agents:
            a.social_need = _clip01(self.rng.uniform(0.35, 0.85))
            a.morale = int(self.rng.uniform(40, 60))
            a.energy = int(self.rng.uniform(60, 80))
            a.temperature = self.rng.uniform(18, 22)

        return self.agents, self.w

    def _seasonal_update(self):
        self.w.season = (self.w.day // 75) % 4
        if self.w.season == 0:      # spring
            self.w.day_temp_base = 18
            self.w.night_cold = -2
        elif self.w.season == 1:    # summer
            self.w.day_temp_base = 28
            self.w.night_cold = 10
        elif self.w.season == 2:    # autumn
            self.w.day_temp_base = 16
            self.w.night_cold = -4
        else:                       # winter
            self.w.day_temp_base = 6
            self.w.night_cold = -12

        self.w.danger_level = 0.12 if self.w.season == 3 else 0.10

    def _apply_daily_needs(self, a: AgentState):
        # baseline metabolism
        a.hunger += 5
        a.thirst += 6
        a.energy -= 4

        # social decay: if no socialize, loneliness grows
        a.loneliness += 1.0 + 1.2 * a.social_need  # more social -> faster loneliness

        # temperature drift
        day_variation = self.rng.uniform(-3, 3)
        target_temp = self.w.day_temp_base + day_variation

        # communal shelter moderates drift, communal fire raises cold floor
        reg_penalty = 1.0 + (0.5 if a.energy < 20 else 0.0)

        if self.w.communal_shelter:
            target_temp = (a.temperature * 0.65) + (target_temp * 0.35)

        a.temperature += (target_temp - a.temperature) * (0.35 / reg_penalty)

        night_hit = self.w.night_cold
        if self.w.communal_fire:
            night_hit += 6
        if self.w.communal_shelter:
            night_hit += 4
        a.temperature += (night_hit - a.temperature) * 0.15

        # penalties cold/hot
        if a.temperature < 0:
            a.health -= 3
            a.morale -= 2
            a.energy -= 2
        if a.temperature > 38:
            a.health -= 2
            a.morale -= 1
            a.thirst += 2

        # starvation/dehydration
        if a.hunger >= 90:
            a.health -= 2
            a.morale -= 2
        if a.thirst >= 90:
            a.health -= 3
            a.morale -= 3

        # loneliness penalty (this is the "social necessity" mechanism)
        if a.loneliness > 12:
            # morale erosion and mild health cost
            a.morale -= int(min(5, (a.loneliness - 12) * 0.25))
            if a.loneliness > 25:
                a.health -= 1

        # clamp
        a.energy = max(0, min(100, a.energy))
        a.health = max(0, min(100, a.health))
        a.morale = max(0, min(100, a.morale))
        a.hunger = max(0, a.hunger)
        a.thirst = max(0, a.thirst)

        # death
        if a.health <= 0 or a.hunger >= 120 or a.thirst >= 120:
            a.alive = False

    # -----------------------------
    # world auto-build: nobody is "forced"
    # contribute creates emergent structures
    # -----------------------------
    def _world_progress_check(self):
        # build communal shelter
        if (not self.w.communal_shelter) and (self.w.stock_wood >= 80 or self.w.cave_nodes > 0):
            # if cave discovered, shelter can emerge with smaller wood
            if self.w.cave_nodes > 0:
                if self.w.stock_wood >= 30:
                    self.w.stock_wood -= 30
                    self.w.communal_shelter = True
            else:
                self.w.stock_wood -= 80
                self.w.communal_shelter = True

        # build communal fire
        if (not self.w.communal_fire) and (self.w.stock_wood >= 40):
            self.w.stock_wood -= 40
            self.w.communal_fire = True

        # build communal storage
        if (not self.w.communal_storage) and self.w.communal_shelter and (self.w.stock_wood >= 60) and (self.w.stock_stone >= 20):
            self.w.stock_wood -= 60
            self.w.stock_stone -= 20
            self.w.communal_storage = True

    # -----------------------------
    # agent step
    # -----------------------------
    def step_agent(self, a: AgentState, action: str) -> Tuple[float, Dict]:
        """
        Executes action effects (before daily needs).
        Returns (reward, info).
        """
        info = {"action": action, "events": []}
        reward = 0.0

        if not a.alive:
            return 0.0, info

        # --- action effects ---
        if action == "water":
            if a.water_store > 0:
                a.water_store -= 1
                a.thirst -= 35
                a.energy -= 2
                reward += 2.0
            else:
                # drink directly if knows water OR world has water nodes
                if (a.known_water > 0 or self.w.water_nodes > 0) and self.rng.random() < 0.55:
                    a.thirst -= 25
                    a.energy -= 4
                    info["events"].append("drank_from_source")
                    reward += 1.0
                else:
                    a.energy -= 2
                    a.morale -= 2
                    reward -= 1.0

        elif action == "food":
            if a.food_store > 0:
                a.food_store -= 1
                a.hunger -= 35
                a.energy -= 3
                reward += 2.0
            else:
                if (a.known_food > 0 or self.w.food_nodes > 0) and self.rng.random() < 0.55:
                    a.hunger -= 25
                    a.energy -= 6
                    info["events"].append("ate_from_patch")
                    reward += 1.0
                else:
                    a.energy -= 2
                    a.morale -= 2
                    reward -= 1.0

        elif action == "rest":
            base = 26
            if self.w.communal_shelter:
                base += 6
            if self.w.communal_fire:
                base += 4
            a.energy += base
            a.hunger += 3
            a.thirst += 3
            a.morale += 1
            reward += 0.8

        elif action == "warmth":
            a.temperature += 4
            a.energy -= 2
            reward += 0.3

        elif action == "shade":
            a.temperature -= 4
            a.energy -= 2
            reward += 0.3

        elif action == "heal":
            if a.energy >= 10:
                a.health += 10
                a.energy -= 8
                reward += 0.7
            else:
                a.health += 4
                a.energy -= 2
                reward += 0.1

        elif action == "explore":
            a.energy -= 9
            a.hunger += 2
            a.thirst += 2

            # risk
            injury_chance = self.w.danger_level + (0.06 if a.energy < 25 else 0.0)
            if self.rng.random() < injury_chance:
                dmg = self.rng.randint(4, 12)
                a.health -= dmg
                a.morale -= 4
                info["events"].append(f"injury_{dmg}")
                reward -= 1.0

            # discoveries now can increase WORLD richness too
            disc_roll = self.rng.random() * self.w.discovery_bias
            found = "nothing"
            if disc_roll < 0.18:
                a.known_water += 1
                self.w.water_nodes += 1
                found = "water_source"
            elif disc_roll < 0.36:
                a.known_food += 1
                self.w.food_nodes += 1
                found = "food_patch"
            elif disc_roll < 0.52:
                a.known_wood += 1
                self.w.wood_nodes += 1
                found = "wood_area"
            elif disc_roll < 0.68:
                a.known_stone += 1
                self.w.stone_nodes += 1
                found = "stone_area"
            elif disc_roll < 0.76:
                a.known_cave += 1
                self.w.cave_nodes += 1
                found = "cave"

            info["events"].append(f"found_{found}")
            if found != "nothing":
                reward += 2.0
                a.morale += 2
            else:
                reward += 0.1

        elif action == "gather":
            a.energy -= 6
            a.hunger += 1
            a.thirst += 1

            # decide what to gather based on needs & world nodes
            # (we keep it simple + realistic: world richness matters)
            if (self.w.wood_nodes + self.w.stone_nodes + self.w.food_nodes + self.w.water_nodes) <= 0:
                reward -= 1.0
                info["events"].append("barren_world")
            else:
                # weights
                choice_pool = []
                if a.thirst > 60 and (a.known_water > 0 or self.w.water_nodes > 0):
                    choice_pool += ["water"] * 4
                if a.hunger > 60 and (a.known_food > 0 or self.w.food_nodes > 0):
                    choice_pool += ["food"] * 4
                if (a.known_wood > 0 or self.w.wood_nodes > 0):
                    choice_pool += ["wood"] * 2
                if (a.known_stone > 0 or self.w.stone_nodes > 0):
                    choice_pool += ["stone"] * 2

                choice = self.rng.choice(choice_pool) if choice_pool else "wood"
                tool_bonus = 1 if a.has_tool else 0

                if choice == "water":
                    amt = 1 + tool_bonus
                    a.water_store += amt
                    info["events"].append(f"gathered_water_{amt}")
                    reward += 1.2
                elif choice == "food":
                    amt = 1 + tool_bonus
                    a.food_store += amt
                    info["events"].append(f"gathered_food_{amt}")
                    reward += 1.2
                elif choice == "wood":
                    amt = self.rng.randint(1, 2) + tool_bonus
                    a.wood += amt
                    info["events"].append(f"gathered_wood_{amt}")
                    reward += 0.9
                else:
                    amt = self.rng.randint(1, 2) + tool_bonus
                    a.stone += amt
                    info["events"].append(f"gathered_stone_{amt}")
                    reward += 0.9

                # minor injury chance
                injury_chance = 0.06 if not a.has_tool else 0.03
                if self.rng.random() < injury_chance:
                    dmg = self.rng.randint(2, 8)
                    a.health -= dmg
                    info["events"].append(f"gather_injury_{dmg}")
                    reward -= 0.4

        elif action == "craft":
            a.energy -= 5
            # personal tool craft (still relevant; improves gather yield)
            if (not a.has_tool) and a.wood >= 2 and a.stone >= 1:
                a.wood -= 2
                a.stone -= 1
                a.has_tool = True
                info["events"].append("crafted_tool")
                reward += 2.0
                a.morale += 2
            else:
                info["events"].append("craft_failed")
                reward -= 0.2

        elif action == "socialize":
            # social action: reduces loneliness, shares knowledge, may share resources
            a.energy -= 3
            # "meet" success depends on how many alive agents exist
            alive_count = sum(1 for x in self.agents if x.alive)
            meet_prob = min(0.9, 0.15 + alive_count / max(50, self.n_agents) * 0.35)
            if self.rng.random() < meet_prob:
                # choose a partner
                partners = [x for x in self.agents if x.alive and x.id != a.id]
                if partners:
                    b = self.rng.choice(partners)

                    # both benefit socially
                    a.loneliness = max(0.0, a.loneliness - (10.0 + 8.0 * a.social_need))
                    b.loneliness = max(0.0, b.loneliness - (7.0 + 6.0 * b.social_need))
                    a.morale += 3
                    b.morale += 2

                    # knowledge sharing (max-wise)
                    b.known_water = max(b.known_water, a.known_water)
                    b.known_food  = max(b.known_food,  a.known_food)
                    b.known_cave  = max(b.known_cave,  a.known_cave)
                    b.known_wood  = max(b.known_wood,  a.known_wood)
                    b.known_stone = max(b.known_stone, a.known_stone)

                    a.known_water = max(a.known_water, b.known_water)
                    a.known_food  = max(a.known_food,  b.known_food)
                    a.known_cave  = max(a.known_cave,  b.known_cave)
                    a.known_wood  = max(a.known_wood,  b.known_wood)
                    a.known_stone = max(a.known_stone, b.known_stone)

                    # small altruism: share water/food if one is low (emergent cooperation)
                    if a.water_store > 2 and b.thirst > 70:
                        a.water_store -= 1
                        b.water_store += 1
                        info["events"].append("shared_water")
                    if a.food_store > 2 and b.hunger > 70:
                        a.food_store -= 1
                        b.food_store += 1
                        info["events"].append("shared_food")

                    reward += 1.6
                    info["events"].append("met_partner")
                else:
                    reward += 0.2
                    info["events"].append("no_partner")
            else:
                # tried but failed to meet
                a.loneliness = max(0.0, a.loneliness - 2.0)
                reward += 0.1
                info["events"].append("no_meet")

        elif action == "contribute":
            # donate some resources to world stockpile
            # This is the "civilization seed" mechanism.
            a.energy -= 4
            donated = False

            # donate priorities: wood/stone for structures; food/water later for communal resilience
            if a.wood >= 2:
                amt = 2
                a.wood -= amt
                self.w.stock_wood += amt
                donated = True
                info["events"].append(f"donated_wood_{amt}")
                reward += 1.0

            if a.stone >= 1 and self.rng.random() < 0.6:
                amt = 1
                a.stone -= amt
                self.w.stock_stone += amt
                donated = True
                info["events"].append(f"donated_stone_{amt}")
                reward += 0.6

            # donate food/water only if comfortable
            if self.w.communal_storage:
                if a.water_store >= 3 and self.rng.random() < 0.6:
                    a.water_store -= 1
                    self.w.stock_water += 1
                    donated = True
                    info["events"].append("donated_water_1")
                    reward += 0.5
                if a.food_store >= 3 and self.rng.random() < 0.6:
                    a.food_store -= 1
                    self.w.stock_food += 1
                    donated = True
                    info["events"].append("donated_food_1")
                    reward += 0.5

            if not donated:
                reward -= 0.2
                info["events"].append("nothing_to_donate")

        else:
            reward -= 0.1
            info["events"].append("unknown_action")

        # clamp needs after action
        a.hunger = max(0, a.hunger)
        a.thirst = max(0, a.thirst)
        a.health = max(0, min(100, a.health))
        a.morale = max(0, min(100, a.morale))
        a.energy = max(0, min(100, a.energy))

        return reward, info

    def step_day(self, brain: LinearBrain, log_per_agent: bool = False) -> Dict:
        """
        One shared day: every alive agent chooses an action and acts.
        World then updates (season + auto-build), and agents get daily needs.
        Returns daily summary.
        """
        self._seasonal_update()

        alive_agents = [a for a in self.agents if a.alive]
        day_actions = {k: 0 for k in ACTIONS}
        day_reward = 0.0
        day_events = 0
        agent_logs = []

        # each agent acts
        for a in alive_agents:
            act = brain.act(a, self.w)
            r, info = self.step_agent(a, act)
            day_reward += r
            day_actions[act] += 1
            if info.get("events"):
                day_events += len(info["events"])

            if log_per_agent:
                agent_logs.append({
                    "agent_id": a.id,
                    "action": act,
                    "reward": r,
                    "info": info,
                    "state": asdict(a)
                })

        # emergent world progression based on contributions
        before = (self.w.communal_fire, self.w.communal_shelter, self.w.communal_storage)
        self._world_progress_check()
        after = (self.w.communal_fire, self.w.communal_shelter, self.w.communal_storage)
        built = []
        if after[0] and not before[0]: built.append("communal_fire")
        if after[1] and not before[1]: built.append("communal_shelter")
        if after[2] and not before[2]: built.append("communal_storage")

        # communal storage lets world redistribute minimal food/water (resilience)
        if self.w.communal_storage:
            # emergency distribution to most critical agents
            critical = [a for a in self.agents if a.alive and (a.thirst > 85 or a.hunger > 85)]
            self.rng.shuffle(critical)
            for a in critical[: min(25, len(critical))]:
                if a.thirst > 85 and self.w.stock_water > 0:
                    self.w.stock_water -= 1
                    a.water_store += 1
                if a.hunger > 85 and self.w.stock_food > 0:
                    self.w.stock_food -= 1
                    a.food_store += 1

        # daily needs + death checks
        deaths_today = 0
        for a in self.agents:
            if a.alive:
                self._apply_daily_needs(a)
                if not a.alive:
                    deaths_today += 1
            a.day = self.w.day

        alive_after = sum(1 for a in self.agents if a.alive)

        # advance world day
        self.w.day += 1

        summary = {
            "day": self.w.day,
            "alive": alive_after,
            "deaths_today": deaths_today,
            "day_reward": day_reward,
            "actions": {k: v for k, v in day_actions.items() if v > 0},
            "built_today": built,
            "world": {
                "season": self.w.season,
                "communal_fire": self.w.communal_fire,
                "communal_shelter": self.w.communal_shelter,
                "communal_storage": self.w.communal_storage,
                "stock_wood": self.w.stock_wood,
                "stock_stone": self.w.stock_stone,
                "stock_food": self.w.stock_food,
                "stock_water": self.w.stock_water,
                "nodes": {
                    "water": self.w.water_nodes,
                    "food": self.w.food_nodes,
                    "wood": self.w.wood_nodes,
                    "stone": self.w.stone_nodes,
                    "cave": self.w.cave_nodes,
                }
            }
        }
        if log_per_agent:
            summary["agents"] = agent_logs
        return summary


# ============================================================
# Fitness Evaluation (Civilization-focused, not forced)
# ============================================================
def evaluate_brain(
    seed: int,
    brain: LinearBrain,
    n_agents: int = 150,
    days: int = 180,
    log_path: Optional[str] = None,
    log_per_agent: bool = False
) -> Tuple[float, Dict]:
    env = CivWorld(seed=seed, n_agents=n_agents)
    agents, world = env.reset()

    total_reward = 0.0
    alive_curve = []
    built_flags = {"communal_fire": 0, "communal_shelter": 0, "communal_storage": 0}
    first_build_day = {"communal_fire": None, "communal_shelter": None, "communal_storage": None}

    out = open(log_path, "w", encoding="utf-8") if log_path else None
    try:
        for _ in range(days):
            alive_now = sum(1 for a in env.agents if a.alive)
            if alive_now == 0:
                break

            rec = env.step_day(brain, log_per_agent=log_per_agent)
            total_reward += rec["day_reward"]
            alive_curve.append(rec["alive"])

            for b in rec["built_today"]:
                built_flags[b] = 1
                if first_build_day[b] is None:
                    first_build_day[b] = rec["day"]

            if out:
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
    finally:
        if out:
            out.close()

    # metrics
    final_alive = sum(1 for a in env.agents if a.alive)
    days_ran = env.w.day

    # Civilization score (emergent):
    civ_score = 0.0
    civ_score += 100.0 if built_flags["communal_fire"] else 0.0
    civ_score += 180.0 if built_flags["communal_shelter"] else 0.0
    civ_score += 220.0 if built_flags["communal_storage"] else 0.0

    # Earlier emergence is better (not forced: emerges only from contributions)
    # if built, reward earlier
    for k, d in first_build_day.items():
        if d is not None:
            civ_score += max(0.0, 80.0 - d * 0.8)

    # Population viability (not everyone must survive, but not total collapse)
    # Encourage "non-extinction" + decent survivors
    pop_score = 0.0
    pop_score += (final_alive / n_agents) * 350.0
    if final_alive == 0:
        pop_score -= 300.0

    # Consistent survival over time
    if alive_curve:
        avg_alive = sum(alive_curve) / len(alive_curve)
        pop_score += (avg_alive / n_agents) * 200.0

    # Fitness
    fitness = 0.0
    fitness += days_ran * 5.0
    fitness += total_reward * 0.5
    fitness += civ_score
    fitness += pop_score

    summary = {
        "fitness": fitness,
        "days_ran": days_ran,
        "final_alive": final_alive,
        "built": built_flags,
        "first_build_day": first_build_day,
        "world_stock": {
            "wood": env.w.stock_wood,
            "stone": env.w.stock_stone,
            "food": env.w.stock_food,
            "water": env.w.stock_water
        },
        "world_nodes": {
            "water": env.w.water_nodes,
            "food": env.w.food_nodes,
            "wood": env.w.wood_nodes,
            "stone": env.w.stone_nodes,
            "cave": env.w.cave_nodes
        }
    }
    return fitness, summary

# ============================================================
# Evolution Runner
# ============================================================
def evolve(
    generations: int = 35,
    pop_size: int = 60,
    elite_k: int = 10,
    eval_days: int = 180,
    n_agents: int = 150,
    master_seed: int = 7,
    log_path: str = "evo_evolution_log.jsonl",
    champion_path: str = "champion_brain.json"
):
    rng = random.Random(master_seed)

    # determine feature dim once
    tmp_env = CivWorld(seed=master_seed, n_agents=5)
    tmp_env.reset()
    x = featurize(tmp_env.agents[0], tmp_env.w)
    feat_dim = len(x)

    # init population
    pop = [random_brain(rng, feat_dim) for _ in range(pop_size)]

    with open(log_path, "w", encoding="utf-8") as f:
        for gen in range(generations):
            scored = []
            # evaluate each brain with different seeds (reduce luck)
            for _i, br in enumerate(pop):
                seed = rng.randint(0, 10**9)
                fit, summ = evaluate_brain(
                    seed=seed,
                    brain=br,
                    n_agents=n_agents,
                    days=eval_days,
                    log_path=None
                )
                scored.append((fit, br, summ))

            scored.sort(key=lambda t: t[0], reverse=True)
            best_fit, best_brain, best_sum = scored[0]

            record = {
                "generation": gen,
                "best_fitness": best_fit,
                "best_summary": best_sum,
                "elite_fitnesses": [scored[i][0] for i in range(min(elite_k, len(scored)))]
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

            print(f"[GEN {gen}] best_fit={best_fit:.1f} "
                  f"alive={best_sum['final_alive']}/{n_agents} "
                  f"built={best_sum['built']} first_build={best_sum['first_build_day']}")

            # save champion
            with open(champion_path, "w", encoding="utf-8") as cf:
                json.dump({"W": best_brain.W, "summary": best_sum}, cf, ensure_ascii=False, indent=2)

            elites = [scored[i][1] for i in range(min(elite_k, len(scored)))]
            next_pop = elites[:]

            # refill
            while len(next_pop) < pop_size:
                p1 = rng.choice(elites)
                p2 = rng.choice(elites)
                child = crossover(p1, p2, rng)
                child = mutate(child, rng, rate=0.10, sigma=0.22)
                next_pop.append(child)
            pop = next_pop

    print("Evolution done.")
    print("Champion saved:", champion_path)
    print("Evolution log:", log_path)

# ============================================================
# Run champion with detailed log
# ============================================================
def run_with_champion(
    champion_path: str,
    seed: int = 777,
    n_agents: int = 150,
    days: int = 220,
    log_path: str = "champion_run.jsonl",
    log_per_agent: bool = False
):
    with open(champion_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    brain = LinearBrain(data["W"])

    fit, summ = evaluate_brain(
        seed=seed,
        brain=brain,
        n_agents=n_agents,
        days=days,
        log_path=log_path,
        log_per_agent=log_per_agent
    )

    print("=== CHAMPION SUMMARY ===")
    print("fitness:", round(fit, 2))
    print("days_ran:", summ["days_ran"])
    print("final_alive:", summ["final_alive"], "/", n_agents)
    print("built:", summ["built"])
    print("first_build_day:", summ["first_build_day"])
    print("world_stock:", summ["world_stock"])
    print("world_nodes:", summ["world_nodes"])
    print("log_written:", log_path)

# ============================================================
# MAIN (single run)
# ============================================================
if __name__ == "__main__":
    # 1) Evolve in ONE WORLD with 150 agents
    evolve(
        generations=35,
        pop_size=60,
        elite_k=10,
        eval_days=180,
        n_agents=150,
        master_seed=7,
        log_path="evo_evolution_log.jsonl",
        champion_path="champion_brain.json"
    )

    # 2) Run champion and write detailed day-by-day log
    run_with_champion(
        champion_path="champion_brain.json",
        seed=7,
        n_agents=150,
        days=220,
        log_path="champion_run.jsonl",
        log_per_agent=False  # True yaparsan log aşırı büyür
    )
