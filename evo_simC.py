# evo_simC.py  (C Seçeneği: kabile/grup + konuşma/koordinasyon + ayrı mesaj logu)
import random
import json
import math
from dataclasses import dataclass, asdict, field
from typing import Dict, List, Tuple, Optional

# -----------------------------
# CONFIG
# -----------------------------
ACTIONS = [
    "water", "food", "rest", "warmth", "shade", "heal",
    "explore", "gather", "craft", "build",
    "socialize", "communicate"
]

N_AGENTS = 200
N_GROUPS = 10
AGENTS_PER_GROUP = N_AGENTS // N_GROUPS

# dünya kaynak düğümleri (her grup için başlangıç)
DEFAULT_GROUP_NODES = {
    "water": 120,
    "food": 120,
    "wood": 120,
    "stone": 120,
    "cave": 80,
}

# grup deposu (her grup)
DEFAULT_GROUP_STOCK = {
    "wood": 0,
    "stone": 0,
    "food": 0,
    "water": 0,
}

# grup komünal yapılar maliyeti (grup bazlı)
COMMUNAL_FIRE_COST = {"wood": 18, "stone": 4}
COMMUNAL_SHELTER_COST = {"wood": 36, "stone": 16}
COMMUNAL_STORAGE_COST = {"wood": 28, "stone": 12}

# stok bozulması (depo yoksa daha hızlı)
DECAY_NO_STORAGE_FOOD = 0.08
DECAY_NO_STORAGE_WATER = 0.05
DECAY_WITH_STORAGE_FOOD = 0.02
DECAY_WITH_STORAGE_WATER = 0.01

# sosyallik
SOCIAL_DECAY = 0.06
SOCIAL_GAIN = 0.22

# mesaj panosu: zamanla sönüm
BOARD_DECAY = 0.60

# -----------------------------
# FITNESS (evrim hedefi)
# -----------------------------
FIT_A_ALIVE_DAYS = 1.0
FIT_B_TECH = 120.0          # grup yapıları ödülü (medeniyet)
FIT_C_EXTINCTION = 600.0     # tüm gruplar yok olursa büyük ceza
FIT_D_COLLAPSE = 35.0        # hızlı toplu ölüm dalgası cezalı
FIT_E_NEED = 0.55            # açlık/susuzluk ortalaması cezalı
FIT_F_HEAL_SPAM = 0.30       # yanlış heal spam cezalı
FIT_G_BOARD_USE = 0.05       # iletişim davranışı “çok az” olmasın diye küçük teşvik (zorunlu değil)

COLLAPSE_ALPHA = 0.25        # bir günde yaşayanların %25+ düşüşü = collapse

# -----------------------------
# UTILS
# -----------------------------
def _clip01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)

def _clamp_int(x: int, lo: int, hi: int) -> int:
    return lo if x < lo else (hi if x > hi else x)

# -----------------------------
# STATES
# -----------------------------
@dataclass
class AgentState:
    id: int
    group_id: int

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
class GroupState:
    id: int
    stock: Dict[str, int] = field(default_factory=lambda: dict(DEFAULT_GROUP_STOCK))
    nodes: Dict[str, int] = field(default_factory=lambda: dict(DEFAULT_GROUP_NODES))

    communal_fire: bool = False
    communal_shelter: bool = False
    communal_storage: bool = False

    first_build_day: Dict[str, Optional[int]] = field(default_factory=lambda: {
        "communal_fire": None,
        "communal_shelter": None,
        "communal_storage": None,
    })

    # grup mesaj panosu (koordinasyon sinyalleri)
    board: Dict[str, float] = field(default_factory=lambda: {
        "need_water": 0.0,
        "need_food": 0.0,
        "need_help": 0.0,
        "found_water": 0.0,
        "found_food": 0.0,
        "found_wood": 0.0,
        "found_stone": 0.0,
        "call_explore": 0.0,
        "call_gather": 0.0,
        "call_build": 0.0,
    })


@dataclass
class WorldState:
    day: int = 0
    env: EnvState = field(default_factory=EnvState)
    groups: List[GroupState] = field(default_factory=list)


# -----------------------------
# BRAIN (Linear)
# -----------------------------
def featurize(a: AgentState, g: GroupState, env: EnvState, alive_ratio_in_group: float) -> List[float]:
    def n(x, lo, hi):
        if hi == lo:
            return 0.0
        return (x - lo) / (hi - lo)

    # grup kişi başı stok (yaklaşık)
    eps = 1e-6
    food_pc = g.stock["food"] / (AGENTS_PER_GROUP * alive_ratio_in_group + eps)
    water_pc = g.stock["water"] / (AGENTS_PER_GROUP * alive_ratio_in_group + eps)

    b = g.board

    feats = [
        1.0,  # bias

        n(a.health, 0, 100),
        n(a.energy, 0, 100),
        n(a.hunger, 0, 120),
        n(a.thirst, 0, 120),
        n(a.temperature, -20, 45),
        n(a.morale, 0, 100),

        n(a.wood, 0, 12),
        n(a.stone, 0, 12),
        n(a.food_store, 0, 10),
        n(a.water_store, 0, 10),

        1.0 if a.has_tool else 0.0,
        _clip01(a.social_sat),

        n(a.known_water, 0, 10),
        n(a.known_food, 0, 10),
        n(a.known_cave, 0, 8),
        n(a.known_wood, 0, 10),
        n(a.known_stone, 0, 10),

        _clip01(alive_ratio_in_group),
        _clip01(food_pc / 3.0),
        _clip01(water_pc / 3.0),

        1.0 if g.communal_fire else 0.0,
        1.0 if g.communal_shelter else 0.0,
        1.0 if g.communal_storage else 0.0,

        n(env.season, 0, 3),

        # ---- board signals (0..1 clamp)
        _clip01(b["need_water"] / 40.0),
        _clip01(b["need_food"] / 40.0),
        _clip01(b["call_explore"] / 40.0),
        _clip01(b["call_gather"] / 40.0),
        _clip01(b["call_build"] / 40.0),
        _clip01(b["found_water"] / 40.0),
        _clip01(b["found_food"] / 40.0),
    ]
    return feats


class LinearBrain:
    def __init__(self, W: List[List[float]]):
        self.W = W

    def act(self, feats: List[float]) -> Tuple[str, List[float]]:
        scores = []
        for i in range(len(ACTIONS)):
            s = 0.0
            wi = self.W[i]
            for j in range(len(feats)):
                s += wi[j] * feats[j]
            scores.append(s)

        best_i = 0
        best_v = scores[0]
        for i in range(1, len(scores)):
            if scores[i] > best_v:
                best_v = scores[i]
                best_i = i
        return ACTIONS[best_i], scores


def random_brain(rng: random.Random, feature_dim: int, sigma: float = 0.45) -> LinearBrain:
    W = []
    for _ in range(len(ACTIONS)):
        W.append([rng.gauss(0, sigma) for _ in range(feature_dim)])
    return LinearBrain(W)

def crossover(a: LinearBrain, b: LinearBrain, rng: random.Random) -> LinearBrain:
    W = []
    for i in range(len(ACTIONS)):
        row = []
        for j in range(len(a.W[i])):
            row.append(a.W[i][j] if rng.random() < 0.5 else b.W[i][j])
        W.append(row)
    return LinearBrain(W)

def mutate(br: LinearBrain, rng: random.Random, rate: float = 0.10, sigma: float = 0.25) -> LinearBrain:
    W = []
    for i in range(len(ACTIONS)):
        row = []
        for j in range(len(br.W[i])):
            w = br.W[i][j]
            if rng.random() < rate:
                w += rng.gauss(0, sigma)
            row.append(w)
        W.append(row)
    return LinearBrain(W)

# -----------------------------
# SIMULATOR (World + Groups)
# -----------------------------
class EvoSim:
    def __init__(self, seed: int = 7):
        self.rng = random.Random(seed)
        self.world = WorldState(day=0, env=EnvState(), groups=[GroupState(id=i) for i in range(N_GROUPS)])
        self.agents: List[AgentState] = []
        self.reset()

    def reset(self):
        self.world = WorldState(day=0, env=EnvState(), groups=[GroupState(id=i) for i in range(N_GROUPS)])
        self.agents = []
        for gid in range(N_GROUPS):
            for k in range(AGENTS_PER_GROUP):
                aid = gid * AGENTS_PER_GROUP + k
                self.agents.append(AgentState(id=aid, group_id=gid))
        self._seasonal_update()

    def _seasonal_update(self):
        d = self.world.day
        e = self.world.env
        e.season = (d // 75) % 4
        if e.season == 0:
            e.day_temp_base = 18; e.night_cold = -2
        elif e.season == 1:
            e.day_temp_base = 28; e.night_cold = 10
        elif e.season == 2:
            e.day_temp_base = 16; e.night_cold = -4
        else:
            e.day_temp_base = 6;  e.night_cold = -12
        e.danger_level = 0.12 if e.season == 3 else 0.10

    def alive_agents_in_group(self, gid: int) -> List[AgentState]:
        return [a for a in self.agents if a.group_id == gid and a.alive]

    def _apply_daily_needs(self, a: AgentState, g: GroupState):
        a.hunger += 5
        a.thirst += 6
        a.energy -= 4

        a.social_sat = max(0.0, a.social_sat - SOCIAL_DECAY)

        day_variation = self.rng.uniform(-3, 3)
        target_temp = self.world.env.day_temp_base + day_variation
        reg_penalty = 1.0 + (0.5 if a.energy < 20 else 0.0)

        if g.communal_shelter:
            target_temp = (a.temperature * 0.6) + (target_temp * 0.4)
        a.temperature += (target_temp - a.temperature) * (0.35 / reg_penalty)

        night_hit = self.world.env.night_cold
        if g.communal_fire:
            night_hit += 7
        if g.communal_shelter:
            night_hit += 5
        a.temperature += (night_hit - a.temperature) * 0.15

        if a.temperature < 0:
            a.health -= 3; a.morale -= 2; a.energy -= 2
        if a.temperature > 38:
            a.health -= 2; a.morale -= 1; a.thirst += 2

        if a.hunger >= 90:
            a.health -= 2; a.morale -= 2
        if a.thirst >= 90:
            a.health -= 3; a.morale -= 3

        a.energy = _clamp_int(a.energy, 0, 100)
        a.health = _clamp_int(a.health, 0, 100)
        a.morale = _clamp_int(a.morale, 0, 100)

    def _death_check(self, a: AgentState):
        if a.health <= 0 or a.hunger >= 120 or a.thirst >= 120:
            a.alive = False

    def _group_stock_decay(self, g: GroupState):
        if g.communal_storage:
            fdec = DECAY_WITH_STORAGE_FOOD
            wdec = DECAY_WITH_STORAGE_WATER
        else:
            fdec = DECAY_NO_STORAGE_FOOD
            wdec = DECAY_NO_STORAGE_WATER

        if g.stock["food"] > 0:
            g.stock["food"] -= int(g.stock["food"] * fdec)
        if g.stock["water"] > 0:
            g.stock["water"] -= int(g.stock["water"] * wdec)

        for k in g.stock:
            if g.stock[k] < 0:
                g.stock[k] = 0

    def _decay_board(self, g: GroupState):
        for k in g.board:
            g.board[k] *= BOARD_DECAY

    def _maybe_build(self, g: GroupState, which: str, events: List[str]):
        if which == "communal_fire":
            if g.communal_fire: return
            cost = COMMUNAL_FIRE_COST
        elif which == "communal_shelter":
            if g.communal_shelter: return
            cost = COMMUNAL_SHELTER_COST
        elif which == "communal_storage":
            if g.communal_storage: return
            cost = COMMUNAL_STORAGE_COST
        else:
            return

        if g.stock["wood"] >= cost["wood"] and g.stock["stone"] >= cost["stone"]:
            g.stock["wood"] -= cost["wood"]
            g.stock["stone"] -= cost["stone"]
            if which == "communal_fire": g.communal_fire = True
            if which == "communal_shelter": g.communal_shelter = True
            if which == "communal_storage": g.communal_storage = True
            if g.first_build_day[which] is None:
                g.first_build_day[which] = self.world.day
            events.append(f"built_{which}")
        else:
            events.append(f"build_failed_{which}")

    def step_agent(self, a: AgentState, act: str, messages_out: List[Dict]) -> Dict:
        g = self.world.groups[a.group_id]
        info = {"action": act, "events": []}

        if not a.alive:
            return info

        # ---- core actions ----
        if act == "water":
            if a.water_store > 0:
                a.water_store -= 1
                a.thirst -= 35
                a.energy -= 2
            elif g.stock["water"] > 0:
                g.stock["water"] -= 1
                a.thirst -= 28
                a.energy -= 3
                info["events"].append("took_group_water")
            else:
                a.energy -= 2
                a.morale -= 1
                g.board["need_water"] += 2.0

        elif act == "food":
            if a.food_store > 0:
                a.food_store -= 1
                a.hunger -= 35
                a.energy -= 3
            elif g.stock["food"] > 0:
                g.stock["food"] -= 1
                a.hunger -= 28
                a.energy -= 4
                info["events"].append("took_group_food")
            else:
                a.energy -= 2
                a.morale -= 1
                g.board["need_food"] += 2.0

        elif act == "rest":
            gain = 26 + (6 if g.communal_shelter else 0) + (4 if g.communal_fire else 0)
            a.energy += gain
            a.hunger += 3
            a.thirst += 3
            a.morale += 1

        elif act == "warmth":
            a.temperature += 4
            a.energy -= 2

        elif act == "shade":
            a.temperature -= 4
            a.energy -= 2

        elif act == "heal":
            # heal yanlış yerde seçilirse fitness’ta ayrıca cezaya girecek
            if a.energy >= 10:
                a.health += 10
                a.energy -= 8
            else:
                a.health += 4
                a.energy -= 2

        elif act == "socialize":
            a.energy -= 3
            a.hunger += 1
            a.thirst += 1
            a.social_sat = min(1.0, a.social_sat + SOCIAL_GAIN)
            a.morale += 2
            info["events"].append("socialized")

        elif act == "communicate":
            # iletişim: sosyal doyum yüksekse daha etkili sinyal bırakır
            a.energy -= 2
            strength = 1.0 + 1.5 * a.social_sat

            msg_type = None
            if a.thirst > 70:
                g.board["need_water"] += 2.5 * strength
                msg_type = "need_water"
            elif a.hunger > 70:
                g.board["need_food"] += 2.5 * strength
                msg_type = "need_food"
            elif (not g.communal_fire) or (not g.communal_shelter) or (not g.communal_storage):
                g.board["call_build"] += 2.0 * strength
                msg_type = "call_build"
            else:
                # default: keşif / toplama çağrısı
                if self.rng.random() < 0.5:
                    g.board["call_explore"] += 1.8 * strength
                    msg_type = "call_explore"
                else:
                    g.board["call_gather"] += 1.8 * strength
                    msg_type = "call_gather"

            info["events"].append(f"communicated_{msg_type}")

            # ayrı mesaj loguna yazılacak payload
            messages_out.append({
                "day": self.world.day,
                "group_id": a.group_id,
                "agent_id": a.id,
                "type": msg_type,
                "strength": float(strength),
                "agent_snapshot": {
                    "health": a.health, "energy": a.energy, "hunger": a.hunger, "thirst": a.thirst,
                    "social_sat": round(a.social_sat, 3),
                }
            })

        elif act == "explore":
            a.energy -= 9
            a.hunger += 2
            a.thirst += 2

            injury_chance = self.world.env.danger_level + (0.06 if a.energy < 25 else 0.0)
            if self.rng.random() < injury_chance:
                dmg = self.rng.randint(4, 12)
                a.health -= dmg
                a.morale -= 3
                info["events"].append(f"injury_{dmg}")
                g.board["need_help"] += 1.0

            disc_roll = self.rng.random() * self.world.env.discovery_bias
            found = "nothing"
            if disc_roll < 0.20 and g.nodes["water"] > 0:
                a.known_water += 1
                g.nodes["water"] -= 1
                found = "water"
                g.board["found_water"] += 2.0
            elif disc_roll < 0.40 and g.nodes["food"] > 0:
                a.known_food += 1
                g.nodes["food"] -= 1
                found = "food"
                g.board["found_food"] += 2.0
            elif disc_roll < 0.55 and g.nodes["wood"] > 0:
                a.known_wood += 1
                g.nodes["wood"] -= 1
                found = "wood"
                g.board["found_wood"] += 1.5
            elif disc_roll < 0.70 and g.nodes["stone"] > 0:
                a.known_stone += 1
                g.nodes["stone"] -= 1
                found = "stone"
                g.board["found_stone"] += 1.5
            elif disc_roll < 0.78 and g.nodes["cave"] > 0:
                a.known_cave += 1
                g.nodes["cave"] -= 1
                found = "cave"

            info["events"].append(f"found_{found}")

        elif act == "gather":
            a.energy -= 6
            a.hunger += 1
            a.thirst += 1

            if a.known_wood + a.known_stone + a.known_food + a.known_water == 0:
                info["events"].append("no_known_sources")
                g.board["call_explore"] += 1.0
            else:
                pool = []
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

                # küçük yaralanma riski
                injury_chance = 0.06 if not a.has_tool else 0.03
                if self.rng.random() < injury_chance:
                    dmg = self.rng.randint(2, 8)
                    a.health -= dmg
                    info["events"].append(f"gather_injury_{dmg}")
                    g.board["need_help"] += 1.0

                # grup deposuna bağışla (fazlayı)
                donate_food = max(0, a.food_store - 2)
                donate_water = max(0, a.water_store - 2)
                donate_wood = max(0, a.wood - 3)
                donate_stone = max(0, a.stone - 3)

                if donate_food:
                    a.food_store -= donate_food; g.stock["food"] += donate_food
                    info["events"].append(f"donated_food_{donate_food}")
                if donate_water:
                    a.water_store -= donate_water; g.stock["water"] += donate_water
                    info["events"].append(f"donated_water_{donate_water}")
                if donate_wood:
                    a.wood -= donate_wood; g.stock["wood"] += donate_wood
                    info["events"].append(f"donated_wood_{donate_wood}")
                if donate_stone:
                    a.stone -= donate_stone; g.stock["stone"] += donate_stone
                    info["events"].append(f"donated_stone_{donate_stone}")

        elif act == "craft":
            a.energy -= 5
            if (not a.has_tool) and a.wood >= 2 and a.stone >= 1:
                a.wood -= 2; a.stone -= 1
                a.has_tool = True
                a.morale += 2
                info["events"].append("crafted_tool")
            else:
                # craft yerine “organizasyon”: eldeki materyali gruba aktar
                conv_wood = min(a.wood, 2)
                conv_stone = min(a.stone, 1)
                if conv_wood or conv_stone:
                    a.wood -= conv_wood; a.stone -= conv_stone
                    g.stock["wood"] += conv_wood; g.stock["stone"] += conv_stone
                    info["events"].append(f"moved_to_group_{conv_wood}_{conv_stone}")
                else:
                    info["events"].append("craft_failed")

        elif act == "build":
            a.energy -= 7
            if not g.communal_fire:
                self._maybe_build(g, "communal_fire", info["events"])
            elif not g.communal_shelter:
                self._maybe_build(g, "communal_shelter", info["events"])
            elif not g.communal_storage:
                self._maybe_build(g, "communal_storage", info["events"])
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

        self._apply_daily_needs(a, g)
        self._death_check(a)
        a.day = self.world.day  # world time
        return info

    def step_day_end(self):
        # gün sonu: grup stok bozulması + board decay + sezon
        for g in self.world.groups:
            self._group_stock_decay(g)
            self._decay_board(g)

        self.world.day += 1
        self._seasonal_update()


# -----------------------------
# EVALUATION
# -----------------------------
def evaluate_brain_population(
    brain: LinearBrain,
    days: int,
    seed: int,
    champion_log_path: Optional[str] = None,
    messages_log_path: Optional[str] = None,
) -> Tuple[float, Dict]:
    sim = EvoSim(seed=seed)
    sim.reset()

    feature_dim = len(featurize(sim.agents[0], sim.world.groups[0], sim.world.env, 1.0))
    if any(len(row) != feature_dim for row in brain.W):
        raise ValueError("Brain weight dim mismatch with current features")

    fout = open(champion_log_path, "w", encoding="utf-8") if champion_log_path else None
    mout = open(messages_log_path, "w", encoding="utf-8") if messages_log_path else None

    total_alive_days = 0.0
    collapse_events = 0
    need_severity_sum = 0.0
    heal_spam = 0.0
    board_use = 0.0

    prev_alive_total = N_AGENTS

    built_groups = {"communal_fire": 0, "communal_shelter": 0, "communal_storage": 0}

    for t in range(days):
        alive_total = 0
        group_alive_counts = [0] * N_GROUPS
        for gid in range(N_GROUPS):
            alive_g = len(sim.alive_agents_in_group(gid))
            group_alive_counts[gid] = alive_g
            alive_total += alive_g

        total_alive_days += alive_total

        # collapse check
        if t > 0 and prev_alive_total > 0:
            drop = prev_alive_total - alive_total
            if drop / float(prev_alive_total) >= COLLAPSE_ALPHA:
                collapse_events += 1
        prev_alive_total = alive_total

        # extinction check (tüm gruplar)
        if alive_total == 0:
            if fout:
                fout.write(json.dumps({"day": sim.world.day, "event": "extinction"}, ensure_ascii=False) + "\n")
            break

        # action count for summaries
        day_action_counts = {k: 0 for k in ACTIONS}

        # run each group
        messages_out: List[Dict] = []
        for gid in range(N_GROUPS):
            g = sim.world.groups[gid]
            alive_list = sim.alive_agents_in_group(gid)
            alive_g = len(alive_list)
            if alive_g == 0:
                continue

            alive_ratio = alive_g / float(AGENTS_PER_GROUP)

            # need severity (group average)
            avg_h = sum(a.hunger for a in alive_list) / alive_g
            avg_t = sum(a.thirst for a in alive_list) / alive_g
            need_severity_sum += (avg_h / 120.0) + (avg_t / 120.0)

            for a in alive_list:
                feats = featurize(a, g, sim.world.env, alive_ratio)
                act, scores = brain.act(feats)
                day_action_counts[act] += 1

                # heal spam measure: health zaten yüksekken heal seçmek
                if act == "heal" and a.health >= 90:
                    heal_spam += 1.0

                if act in ("communicate", "socialize"):
                    board_use += 1.0

                info = sim.step_agent(a, act, messages_out)

                # build tracking
                built_groups["communal_fire"] += 1 if g.communal_fire else 0
                built_groups["communal_shelter"] += 1 if g.communal_shelter else 0
                built_groups["communal_storage"] += 1 if g.communal_storage else 0

                if fout:
                    rec = {
                        "day": sim.world.day,
                        "agent_id": a.id,
                        "group_id": a.group_id,
                        "action": act,
                        "info": info,
                        "agent_state": asdict(a),
                        "group_state": {
                            "stock": dict(g.stock),
                            "nodes": dict(g.nodes),
                            "built": {
                                "communal_fire": g.communal_fire,
                                "communal_shelter": g.communal_shelter,
                                "communal_storage": g.communal_storage,
                            },
                            "board": dict(g.board),
                            "season": sim.world.env.season,
                        },
                        "brain_scores": [float(s) for s in scores],
                        "brain_input": [float(v) for v in feats],
                    }
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

        # write messages
        if mout:
            for m in messages_out:
                mout.write(json.dumps(m, ensure_ascii=False) + "\n")

        # day summary line
        if fout:
            groups_built = {
                "communal_fire": sum(1 for g in sim.world.groups if g.communal_fire),
                "communal_shelter": sum(1 for g in sim.world.groups if g.communal_shelter),
                "communal_storage": sum(1 for g in sim.world.groups if g.communal_storage),
            }
            fout.write(json.dumps({
                "day": sim.world.day,
                "type": "day_summary",
                "alive_total": alive_total,
                "alive_by_group": group_alive_counts,
                "action_counts": {k: v for k, v in day_action_counts.items() if v > 0},
                "groups_built": groups_built,
            }, ensure_ascii=False) + "\n")

        sim.step_day_end()

    # group tech score: kaç grup yapıları tamamladı?
    tech_score = 0
    for g in sim.world.groups:
        tech_score += (1 if g.communal_fire else 0)
        tech_score += (1 if g.communal_shelter else 0)
        tech_score += (1 if g.communal_storage else 0)

    extinct = (sum(1 for a in sim.agents if a.alive) == 0)

    fitness = 0.0
    fitness += FIT_A_ALIVE_DAYS * total_alive_days
    fitness += FIT_B_TECH * tech_score
    fitness -= FIT_D_COLLAPSE * collapse_events
    fitness -= FIT_E_NEED * need_severity_sum
    fitness -= FIT_F_HEAL_SPAM * heal_spam
    fitness += FIT_G_BOARD_USE * board_use
    if extinct:
        fitness -= FIT_C_EXTINCTION

    summary = {
        "fitness": fitness,
        "days_ran": sim.world.day,
        "final_alive": sum(1 for a in sim.agents if a.alive),
        "collapse_events": collapse_events,
        "fitness_terms": {
            "total_alive_days": total_alive_days,
            "need_severity_sum": round(need_severity_sum, 3),
            "heal_spam": round(heal_spam, 1),
            "board_use": round(board_use, 1),
            "tech_score": tech_score,
        },
        "groups_built": {
            "communal_fire": sum(1 for g in sim.world.groups if g.communal_fire),
            "communal_shelter": sum(1 for g in sim.world.groups if g.communal_shelter),
            "communal_storage": sum(1 for g in sim.world.groups if g.communal_storage),
        },
    }

    if fout: fout.close()
    if mout: mout.close()
    return fitness, summary


# -----------------------------
# EVOLUTION
# -----------------------------
def evolve(
    generations: int = 40,
    pop_size: int = 90,
    elite_k: int = 12,
    eval_days: int = 140,
    master_seed: int = 7,
    evo_log_path: str = "evo_evolution_log.jsonl",
    champion_path: str = "champion_brain.json",
):
    rng = random.Random(master_seed)

    # feature dim discover
    tmp = EvoSim(seed=master_seed)
    feat_dim = len(featurize(tmp.agents[0], tmp.world.groups[0], tmp.world.env, 1.0))

    pop = [random_brain(rng, feat_dim) for _ in range(pop_size)]

    with open(evo_log_path, "w", encoding="utf-8") as f:
        for gen in range(generations):
            scored = []
            for _ in range(pop_size):
                br = pop[_]
                seed = rng.randint(0, 10**9)
                fit, summ = evaluate_brain_population(br, days=eval_days, seed=seed)
                scored.append((fit, br, summ))

            scored.sort(key=lambda x: x[0], reverse=True)
            best_fit, best_br, best_sum = scored[0]

            f.write(json.dumps({
                "generation": gen,
                "best_fitness": best_fit,
                "best_summary": best_sum,
                "elite_fitnesses": [scored[i][0] for i in range(min(elite_k, len(scored)))],
            }, ensure_ascii=False) + "\n")

            print(f"[GEN {gen}] best_fit={best_fit:.2f} "
                  f"alive={best_sum['final_alive']}/{N_AGENTS} "
                  f"groups_built={best_sum['groups_built']} "
                  f"heal_spam={best_sum['fitness_terms']['heal_spam']} "
                  f"need={best_sum['fitness_terms']['need_severity_sum']}")

            with open(champion_path, "w", encoding="utf-8") as cf:
                json.dump({"W": best_br.W, "summary": best_sum}, cf, ensure_ascii=False, indent=2)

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
    days: int = 220,
    seed: int = 7,
    champion_log: str = "champion_run.jsonl",
    messages_log: str = "messages_log.jsonl",
):
    with open(champion_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    brain = LinearBrain(data["W"])

    fit, summ = evaluate_brain_population(
        brain,
        days=days,
        seed=seed,
        champion_log_path=champion_log,
        messages_log_path=messages_log,
    )

    print("=== CHAMPION SUMMARY ===")
    print("fitness:", round(fit, 2))
    print("days_ran:", summ["days_ran"])
    print("final_alive:", summ["final_alive"], "/", N_AGENTS)
    print("groups_built:", summ["groups_built"])
    print("collapse_events:", summ["collapse_events"])
    print("fitness_terms:", summ["fitness_terms"])
    print("log_written:", champion_log)
    print("messages_written:", messages_log)


if __name__ == "__main__":
    evolve(
        generations=40,
        pop_size=90,
        elite_k=12,
        eval_days=140,
        master_seed=7,
        evo_log_path="evo_evolution_log.jsonl",
        champion_path="champion_brain.json",
    )

    run_champion(
        champion_path="champion_brain.json",
        days=220,
        seed=7,
        champion_log="champion_run.jsonl",
        messages_log="messages_log.jsonl",
    )