import random
import json
from dataclasses import dataclass, asdict
from typing import Dict, Tuple, List

# -----------------------------
# World / Agent State
# -----------------------------
@dataclass
class AgentState:
    day: int = 0
    health: int = 100
    energy: int = 70
    hunger: int = 30      # 0 good, 120 death
    thirst: int = 30      # 0 good, 120 death
    temperature: float = 20.0  # Celsius-ish proxy
    morale: int = 50

    # inventory & tech
    wood: int = 0
    stone: int = 0
    food_store: int = 0
    water_store: int = 0

    has_tool: bool = False
    has_fire: bool = False
    has_shelter: bool = False
    has_storage: bool = False

    # exploration memory
    known_water: int = 0
    known_food: int = 0
    known_cave: int = 0
    known_wood: int = 0
    known_stone: int = 0

    alive: bool = True


@dataclass
class EnvState:
    season: int = 0               # 0..3
    day_temp_base: float = 18.0   # changes by season
    night_cold: float = -8.0
    danger_level: float = 0.10    # injury chance baseline
    discovery_bias: float = 1.0   # tune exploration


ACTIONS = ["water", "food", "rest", "warmth", "shade", "heal", "explore", "gather", "craft", "build"]

# -----------------------------
# Environment Dynamics
# -----------------------------
class EvoEnv:
    def __init__(self, seed: int = 42):
        random.seed(seed)
        self.env = EnvState()
        self.reset()

    def reset(self) -> AgentState:
        self.agent = AgentState()
        self.env = EnvState()
        return self.agent

    def _seasonal_update(self):
        self.env.season = (self.agent.day // 75) % 4

        if self.env.season == 0:      # spring
            self.env.day_temp_base = 18
            self.env.night_cold = -2
        elif self.env.season == 1:    # summer
            self.env.day_temp_base = 28
            self.env.night_cold = 10
        elif self.env.season == 2:    # autumn
            self.env.day_temp_base = 16
            self.env.night_cold = -4
        else:                          # winter
            self.env.day_temp_base = 6
            self.env.night_cold = -12

        self.env.danger_level = 0.12 if self.env.season == 3 else 0.10

    def _apply_daily_needs(self):
        a = self.agent

        a.hunger += 5
        a.thirst += 6
        a.energy -= 4

        day_variation = random.uniform(-3, 3)
        target_temp = self.env.day_temp_base + day_variation

        reg_penalty = 1.0 + (0.5 if a.energy < 20 else 0.0)

        if a.has_shelter:
            target_temp = (a.temperature * 0.6) + (target_temp * 0.4)

        a.temperature += (target_temp - a.temperature) * (0.35 / reg_penalty)

        night_hit = self.env.night_cold
        if a.has_fire:
            night_hit += 6
        if a.has_shelter:
            night_hit += 4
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

        a.energy = max(0, min(100, a.energy))
        a.health = max(0, min(100, a.health))
        a.morale = max(0, min(100, a.morale))

    def _death_check(self):
        a = self.agent
        if a.health <= 0 or a.hunger >= 120 or a.thirst >= 120:
            a.alive = False

    def step(self, action: str) -> Tuple[AgentState, float, Dict]:
        a = self.agent
        self._seasonal_update()

        info = {"action": action, "events": []}
        reward = 0.0

        if action == "water":
            if a.water_store > 0:
                a.water_store -= 1
                a.thirst -= 35
                a.energy -= 2
                reward += 2
            else:
                if a.known_water > 0 and random.random() < 0.55:
                    a.thirst -= 25
                    a.energy -= 4
                    info["events"].append("drank_from_source")
                    reward += 1
                else:
                    a.energy -= 2
                    a.morale -= 2
                    reward -= 1

        elif action == "food":
            if a.food_store > 0:
                a.food_store -= 1
                a.hunger -= 35
                a.energy -= 3
                reward += 2
            else:
                if a.known_food > 0 and random.random() < 0.55:
                    a.hunger -= 25
                    a.energy -= 6
                    info["events"].append("ate_from_patch")
                    reward += 1
                else:
                    a.energy -= 2
                    a.morale -= 2
                    reward -= 1

        elif action == "rest":
            gain = 28 + (6 if a.has_shelter else 0) + (4 if a.has_fire else 0)
            a.energy += gain
            a.hunger += 3
            a.thirst += 3
            a.morale += 1
            reward += 1

        elif action == "warmth":
            a.temperature += 4
            a.energy -= 2
            reward += 0.5

        elif action == "shade":
            a.temperature -= 4
            a.energy -= 2
            reward += 0.5

        elif action == "heal":
            if a.energy >= 10:
                a.health += 10
                a.energy -= 8
                reward += 1
            else:
                a.health += 4
                a.energy -= 2
                reward += 0.2

        elif action == "explore":
            a.energy -= 9
            a.hunger += 2
            a.thirst += 2

            injury_chance = self.env.danger_level + (0.06 if a.energy < 25 else 0.0)
            if random.random() < injury_chance:
                dmg = random.randint(4, 12)
                a.health -= dmg
                a.morale -= 4
                info["events"].append(f"injury_{dmg}")
                reward -= 1.0

            disc_roll = random.random() * self.env.discovery_bias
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
            else:
                found = "nothing"

            info["events"].append(f"found_{found}")

            if found != "nothing":
                reward += 2.5
                a.morale += 2
            else:
                reward += 0.2

        elif action == "gather":
            a.energy -= 6
            a.hunger += 1
            a.thirst += 1

            if a.known_wood + a.known_stone + a.known_food + a.known_water == 0:
                reward -= 1
                info["events"].append("no_known_sources")
            else:
                choice_pool = []
                if a.thirst > 60 and a.known_water > 0:
                    choice_pool += ["water"] * 4
                if a.hunger > 60 and a.known_food > 0:
                    choice_pool += ["food"] * 4
                if a.known_wood > 0:
                    choice_pool += ["wood"] * 2
                if a.known_stone > 0:
                    choice_pool += ["stone"] * 2
                choice = random.choice(choice_pool) if choice_pool else "wood"

                tool_bonus = 1 if a.has_tool else 0

                if choice == "water":
                    amt = 1 + tool_bonus
                    a.water_store += amt
                    info["events"].append(f"gathered_water_{amt}")
                    reward += 1.5
                elif choice == "food":
                    amt = 1 + tool_bonus
                    a.food_store += amt
                    info["events"].append(f"gathered_food_{amt}")
                    reward += 1.5
                elif choice == "wood":
                    amt = random.randint(1, 2) + tool_bonus
                    a.wood += amt
                    info["events"].append(f"gathered_wood_{amt}")
                    reward += 1.0
                else:
                    amt = random.randint(1, 2) + tool_bonus
                    a.stone += amt
                    info["events"].append(f"gathered_stone_{amt}")
                    reward += 1.0

                injury_chance = 0.06 if not a.has_tool else 0.03
                if random.random() < injury_chance:
                    dmg = random.randint(2, 8)
                    a.health -= dmg
                    info["events"].append(f"gather_injury_{dmg}")
                    reward -= 0.5

        elif action == "craft":
            a.energy -= 5
            if (not a.has_tool) and a.wood >= 2 and a.stone >= 1:
                a.wood -= 2
                a.stone -= 1
                a.has_tool = True
                info["events"].append("crafted_tool")
                reward += 3.0
                a.morale += 3
            elif (not a.has_fire) and a.wood >= 2 and a.has_tool:
                a.wood -= 2
                if random.random() < 0.65:
                    a.has_fire = True
                    info["events"].append("made_fire")
                    reward += 4.0
                    a.morale += 5
                else:
                    info["events"].append("fire_failed")
                    reward += 0.2
            else:
                reward -= 0.5
                info["events"].append("craft_failed")

        elif action == "build":
            a.energy -= 7
            if (not a.has_shelter) and (a.known_cave > 0 or a.wood >= 6):
                if a.known_cave > 0 and random.random() < 0.7:
                    a.has_shelter = True
                    info["events"].append("moved_into_cave")
                    reward += 4.0
                elif a.wood >= 6:
                    a.wood -= 6
                    a.has_shelter = True
                    info["events"].append("built_shelter")
                    reward += 4.0
                else:
                    reward -= 0.5
                    info["events"].append("build_failed")
            elif (not a.has_storage) and a.has_shelter and a.has_tool and a.wood >= 4:
                a.wood -= 4
                a.has_storage = True
                info["events"].append("built_storage")
                reward += 3.0
            else:
                reward -= 0.5
                info["events"].append("build_failed")

        else:
            reward -= 0.2
            info["events"].append("unknown_action")

        a.hunger = max(0, a.hunger)
        a.thirst = max(0, a.thirst)

        self._apply_daily_needs()
        self._death_check()

        if a.alive:
            reward += 0.1
        else:
            reward -= 20.0
            info["events"].append("death")

        a.day += 1
        return a, reward, info


# -----------------------------
# Feature engineering
# -----------------------------
def featurize(a: AgentState) -> List[float]:
    def n(x, lo, hi):
        if hi == lo:
            return 0.0
        v = (x - lo) / (hi - lo)
        if v < 0: return 0.0
        if v > 1: return 1.0
        return v

    return [
        1.0,  # bias
        n(a.health, 0, 100),
        n(a.energy, 0, 100),
        n(a.hunger, 0, 120),
        n(a.thirst, 0, 120),
        n(a.temperature, -20, 45),
        n(a.morale, 0, 100),
        n(a.wood, 0, 20),
        n(a.stone, 0, 20),
        n(a.food_store, 0, 10),
        n(a.water_store, 0, 10),
        1.0 if a.has_tool else 0.0,
        1.0 if a.has_fire else 0.0,
        1.0 if a.has_shelter else 0.0,
        1.0 if a.has_storage else 0.0,
        n(a.known_water, 0, 10),
        n(a.known_food, 0, 10),
        n(a.known_cave, 0, 5),
        n(a.known_wood, 0, 10),
        n(a.known_stone, 0, 10),
    ]

FEATURE_DIM = 20

# -----------------------------
# Brain (genome -> policy)
# -----------------------------
class LinearBrain:
    def __init__(self, weights: List[List[float]]):
        self.W = weights  # [len(ACTIONS)][FEATURE_DIM]

    def scores(self, a: AgentState) -> List[float]:
        x = featurize(a)
        out = []
        for i in range(len(ACTIONS)):
            s = 0.0
            wi = self.W[i]
            for j in range(FEATURE_DIM):
                s += wi[j] * x[j]
            out.append(s)
        return out


def random_brain(rng: random.Random, sigma: float = 0.5) -> LinearBrain:
    W = []
    for _ in range(len(ACTIONS)):
        W.append([rng.gauss(0, sigma) for _ in range(FEATURE_DIM)])
    return LinearBrain(W)

def mutate(brain: LinearBrain, rng: random.Random, rate: float = 0.10, sigma: float = 0.30) -> LinearBrain:
    newW = []
    for i in range(len(ACTIONS)):
        row = []
        for j in range(FEATURE_DIM):
            w = brain.W[i][j]
            if rng.random() < rate:
                w = w + rng.gauss(0, sigma)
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
# Safety override + action masking
# -----------------------------
def safety_override(a: AgentState) -> str | None:
    # En gerçekçi: kritik ihtiyaçta beyin özgürlüğü yok.
    if a.thirst > 85:
        return "water"
    if a.hunger > 85:
        return "food"
    if a.energy < 15:
        return "rest"
    if a.health < 35 and a.energy > 10:
        return "heal"
    if a.temperature < 2:
        return "warmth"
    if a.temperature > 37:
        return "shade"
    return None

def allowed_actions(a: AgentState) -> Dict[str, bool]:
    can = {k: True for k in ACTIONS}

    # craft şartları
    can_tool = (not a.has_tool) and (a.wood >= 2 and a.stone >= 1)
    can_fire = (not a.has_fire) and a.has_tool and (a.wood >= 2)
    can["craft"] = can_tool or can_fire

    # build şartları
    can_shelter = (not a.has_shelter) and (a.known_cave > 0 or a.wood >= 6)
    can_storage = (not a.has_storage) and a.has_shelter and a.has_tool and (a.wood >= 4)
    can["build"] = can_shelter or can_storage

    # gather anlamlı mı?
    can["gather"] = (a.known_wood + a.known_stone + a.known_food + a.known_water) > 0

    # water/food store yok ve kaynak bilinmiyorsa anlamı az ama yine de kalsın:
    # can["water"] / can["food"] = True

    return can

def choose_action(brain: LinearBrain, a: AgentState) -> Tuple[str, List[float]]:
    # 1) safety
    so = safety_override(a)
    if so is not None:
        return so, []

    # 2) brain scores
    scores = brain.scores(a)

    # 3) action masking: geçersiz aksiyonlar seçilemesin
    can = allowed_actions(a)
    for i, act in enumerate(ACTIONS):
        if not can.get(act, True):
            scores[i] = -1e18

    # argmax
    best_i = 0
    best_v = scores[0]
    for i in range(1, len(scores)):
        if scores[i] > best_v:
            best_v = scores[i]
            best_i = i
    return ACTIONS[best_i], [float(s) for s in scores]

# -----------------------------
# Evaluation (fitness)
# -----------------------------
def evaluate_brain(env_cls, brain: LinearBrain, days: int, seed: int) -> Tuple[float, Dict]:
    env = env_cls(seed=seed)
    a = env.reset()

    total_reward = 0.0
    action_counts = {k: 0 for k in ACTIONS}

    fail_build = 0
    fail_craft = 0
    no_sources = 0

    for _ in range(days):
        if not a.alive:
            break

        act, _scores = choose_action(brain, a)
        action_counts[act] += 1

        a, r, info = env.step(act)
        total_reward += r

        evs = info.get("events", [])
        if "build_failed" in evs:
            fail_build += 1
        if "craft_failed" in evs:
            fail_craft += 1
        if "no_known_sources" in evs:
            no_sources += 1

        # Ek shaping: kritik ihtiyaçlar yükselirse ceza (evrimi düz yola sokar)
        if a.hunger > 90:
            total_reward -= (a.hunger - 90) * 0.8
        if a.thirst > 90:
            total_reward -= (a.thirst - 90) * 1.0
        if a.energy <= 0:
            total_reward -= 5.0

    days_survived = env.agent.day
    alive = env.agent.alive

    tech_score = 0
    tech_score += 1 if env.agent.has_tool else 0
    tech_score += 2 if env.agent.has_fire else 0
    tech_score += 3 if env.agent.has_shelter else 0
    tech_score += 2 if env.agent.has_storage else 0

    fitness = 0.0
    fitness += days_survived * 12.0
    fitness += total_reward * 1.0
    fitness += tech_score * (60.0 if alive else 20.0)  # ölüyse tech bonusu daha anlamsız

    # Geçersiz/boş iş cezaları
    fitness -= fail_build * 25.0
    fitness -= fail_craft * 20.0
    fitness -= no_sources * 10.0

    if not alive:
        fitness -= 400.0

    summary = {
        "fitness": fitness,
        "days_survived": days_survived,
        "alive": alive,
        "total_reward": total_reward,
        "penalties": {"build_failed": fail_build, "craft_failed": fail_craft, "no_known_sources": no_sources},
        "tech": {
            "tool": env.agent.has_tool,
            "fire": env.agent.has_fire,
            "shelter": env.agent.has_shelter,
            "storage": env.agent.has_storage,
        },
        "final_state": {
            "health": env.agent.health,
            "energy": env.agent.energy,
            "hunger": env.agent.hunger,
            "thirst": env.agent.thirst,
            "temperature": round(env.agent.temperature, 2),
            "morale": env.agent.morale,
        },
        "action_counts": {k: v for k, v in action_counts.items() if v > 0}
    }
    return fitness, summary

# -----------------------------
# Evolution runner
# -----------------------------
def evolve(env_cls,
           generations: int = 60,
           pop_size: int = 80,
           elite_k: int = 10,
           eval_days: int = 250,
           master_seed: int = 7,
           seeds_per_brain: int = 3,
           log_path: str = "evo_evolution_log.jsonl",
           champion_path: str = "champion_brain.json"):
    rng = random.Random(master_seed)
    pop = [random_brain(rng) for _ in range(pop_size)]

    with open(log_path, "w", encoding="utf-8") as f:
        for gen in range(generations):
            scored = []
            for br in pop:
                # Şans etkisini azalt: aynı beyni birkaç seed ile ortalama değerlendir
                fits = []
                last_sum = None
                for _ in range(seeds_per_brain):
                    seed = rng.randint(0, 10**9)
                    fit, summary = evaluate_brain(env_cls, br, eval_days, seed)
                    fits.append(fit)
                    last_sum = summary
                fit_mean = sum(fits) / len(fits)
                scored.append((fit_mean, br, last_sum))

            scored.sort(key=lambda x: x[0], reverse=True)
            best_fit, best_brain, best_sum = scored[0]

            record = {
                "generation": gen,
                "best_fitness": best_fit,
                "best_summary": best_sum,
                "elite_fitnesses": [scored[i][0] for i in range(min(elite_k, len(scored)))],
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

            print(f"[GEN {gen}] best_fitness={best_fit:.1f} days={best_sum['days_survived']} alive={best_sum['alive']} tech={best_sum['tech']} penalties={best_sum['penalties']}")

            with open(champion_path, "w", encoding="utf-8") as cf:
                json.dump({"W": best_brain.W, "summary": best_sum}, cf, ensure_ascii=False, indent=2)

            elites = [scored[i][1] for i in range(elite_k)]
            next_pop = elites[:]
            while len(next_pop) < pop_size:
                p1 = rng.choice(elites)
                p2 = rng.choice(elites)
                child = crossover(p1, p2, rng)
                child = mutate(child, rng, rate=0.10, sigma=0.30)
                next_pop.append(child)

            pop = next_pop

    print("Evolution done.")
    print("Champion saved:", champion_path)
    print("Evolution log:", log_path)

# -----------------------------
# Champion run + detailed log
# -----------------------------
def run_with_champion(env_cls, champion_path: str, days: int = 300, seed: int = 7, log_path: str = "champion_run.jsonl"):
    with open(champion_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    brain = LinearBrain(data["W"])

    env = env_cls(seed=seed)
    a = env.reset()

    action_counts = {k: 0 for k in ACTIONS}

    with open(log_path, "w", encoding="utf-8") as out:
        for _ in range(days):
            if not a.alive:
                break
            act, scores = choose_action(brain, a)
            action_counts[act] += 1
            a, r, info = env.step(act)
            rec = {
                "day": a.day,
                "action": act,
                "reward": r,
                "info": info,
                "state": asdict(a),
                "brain_scores": scores,  # mask + argmax sonrası
            }
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print("champion_days_survived:", env.agent.day, "alive:", env.agent.alive)
    print("champion_tech:", {"tool": env.agent.has_tool, "fire": env.agent.has_fire, "shelter": env.agent.has_shelter, "storage": env.agent.has_storage})
    print("champion_actions:", {k: v for k, v in action_counts.items() if v > 0})
    print("log_written:", log_path)

if __name__ == "__main__":
    # 1) evrimi çalıştır
    evolve(EvoEnv,
           generations=60,
           pop_size=80,
           elite_k=10,
           eval_days=250,
           master_seed=7,
           seeds_per_brain=3,
           log_path="evo_evolution_log.jsonl",
           champion_path="champion_brain.json")

    # 2) şampiyonu normal simde koştur + log al
    run_with_champion(EvoEnv,
                      champion_path="champion_brain.json",
                      days=300,
                      seed=7,
                      log_path="champion_run.jsonl")
