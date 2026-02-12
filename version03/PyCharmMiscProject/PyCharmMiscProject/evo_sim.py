import random
import json
from dataclasses import dataclass, asdict
from typing import Dict, Tuple, List

# ============================================================
#  STATE
# ============================================================
@dataclass
class AgentState:
    day: int = 0
    health: int = 100
    energy: int = 70
    hunger: int = 30      # 0 good, 120 death
    thirst: int = 30      # 0 good, 120 death
    temperature: float = 20.0
    morale: int = 50

    wood: int = 0
    stone: int = 0
    food_store: int = 0
    water_store: int = 0

    has_tool: bool = False
    has_fire: bool = False
    has_shelter: bool = False
    has_storage: bool = False

    known_water: int = 0
    known_food: int = 0
    known_cave: int = 0
    known_wood: int = 0
    known_stone: int = 0

    alive: bool = True


@dataclass
class EnvState:
    season: int = 0
    day_temp_base: float = 18.0
    night_cold: float = -8.0
    danger_level: float = 0.10
    discovery_bias: float = 1.0


ACTIONS = ["water", "food", "rest", "warmth", "shade", "heal", "explore", "gather", "craft", "build"]


# ============================================================
#  ENV
# ============================================================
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


# ============================================================
#  EVOLUTION BRAIN (Linear)
# ============================================================
def _clip01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)

def featurize(a: AgentState) -> List[float]:
    def n(x, lo, hi):
        if hi == lo:
            return 0.0
        return _clip01((x - lo) / (hi - lo))

    return [
        1.0,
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

def instinct_override(a: AgentState) -> str | None:
    # “Hayatta kalma içgüdüsü” (gerçekçilik + stabilite)
    if a.thirst > 85:
        return "water"
    if a.hunger > 85:
        return "food"
    if a.energy < 18:
        return "rest"
    if a.health < 35 and a.energy > 15:
        return "heal"
    if a.temperature < 1.0:
        return "warmth"
    if a.temperature > 38.0:
        return "shade"
    return None

def allowed_actions(a: AgentState) -> List[str]:
    # İmkânsız aksiyonları “mask”liyoruz (build spam olmasın)
    allowed = set(ACTIONS)

    # craft ancak gerçekten bir şey craft edebiliyorsa mantıklı
    can_craft_tool = (not a.has_tool) and (a.wood >= 2 and a.stone >= 1)
    can_craft_fire = (not a.has_fire) and a.has_tool and (a.wood >= 2)
    if not (can_craft_tool or can_craft_fire):
        allowed.discard("craft")

    # build ancak şartları varsa
    can_build_shelter = (not a.has_shelter) and (a.known_cave > 0 or a.wood >= 6)
    can_build_storage = (not a.has_storage) and a.has_shelter and a.has_tool and (a.wood >= 4)
    if not (can_build_shelter or can_build_storage):
        allowed.discard("build")

    # gather: hiçbir şey bilinmiyorsa gather anlamsız
    if (a.known_wood + a.known_stone + a.known_food + a.known_water) == 0:
        allowed.discard("gather")

    return [x for x in ACTIONS if x in allowed]

class LinearBrain:
    def __init__(self, weights: List[List[float]]):
        self.W = weights  # [len(ACTIONS)][FEATURE_DIM]

    def act(self, a: AgentState) -> str:
        instinct = instinct_override(a)
        if instinct is not None:
            return instinct

        x = featurize(a)
        allowed = allowed_actions(a)

        best_action = allowed[0]
        best_s = -1e18
        for act in allowed:
            i = ACTIONS.index(act)
            s = 0.0
            wi = self.W[i]
            for j in range(FEATURE_DIM):
                s += wi[j] * x[j]
            if s > best_s:
                best_s = s
                best_action = act
        return best_action

def random_brain(rng: random.Random, sigma: float = 0.6) -> LinearBrain:
    W = []
    for _ in range(len(ACTIONS)):
        W.append([rng.gauss(0, sigma) for _ in range(FEATURE_DIM)])
    return LinearBrain(W)

def mutate(brain: LinearBrain, rng: random.Random, rate: float = 0.10, sigma: float = 0.35) -> LinearBrain:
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


# ============================================================
#  FITNESS (multi-seed, robust)
# ============================================================
def evaluate_once(brain: LinearBrain, days: int, seed: int) -> Tuple[float, Dict]:
    env = EvoEnv(seed=seed)
    a = env.reset()

    total_reward = 0.0
    action_counts = {k: 0 for k in ACTIONS}
    fail_count = 0

    for _ in range(days):
        if not a.alive:
            break
        act = brain.act(a)
        action_counts[act] += 1
        a, r, info = env.step(act)
        total_reward += r

        # başarısız aksiyonları cezalandır (build_failed, craft_failed, no_known_sources)
        for ev in info.get("events", []):
            if ev in ("build_failed", "craft_failed", "no_known_sources"):
                fail_count += 1

    days_survived = env.agent.day
    alive = env.agent.alive

    tech_score = 0
    tech_score += 1 if env.agent.has_tool else 0
    tech_score += 2 if env.agent.has_fire else 0
    tech_score += 3 if env.agent.has_shelter else 0
    tech_score += 2 if env.agent.has_storage else 0

    fitness = 0.0
    fitness += days_survived * 10.0
    fitness += total_reward * 1.0
    fitness += tech_score * 60.0           # tech’i biraz daha kıymetli yaptık
    fitness -= fail_count * 3.0            # boş aksiyon spam cezası
    if not alive:
        fitness -= 250.0                   # ölüm cezası

    summary = {
        "fitness": fitness,
        "days_survived": days_survived,
        "alive": alive,
        "total_reward": total_reward,
        "fail_count": fail_count,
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

def evaluate_robust(brain: LinearBrain, days: int, base_seed: int, trials: int = 5) -> Tuple[float, Dict]:
    fits = []
    best_sum = None
    best_fit = -1e18

    rng = random.Random(base_seed)
    for _ in range(trials):
        seed = rng.randint(0, 10**9)
        fit, summ = evaluate_once(brain, days, seed)
        fits.append(fit)
        if fit > best_fit:
            best_fit = fit
            best_sum = summ

    mean_fit = sum(fits) / len(fits)
    # std cezası: stabil beyin kazansın
    var = sum((x - mean_fit) ** 2 for x in fits) / max(1, (len(fits) - 1))
    std = var ** 0.5
    robust_fit = mean_fit - 0.15 * std

    out = {
        "robust_fit": robust_fit,
        "mean_fit": mean_fit,
        "std_fit": std,
        "best_trial_summary": best_sum,
    }
    return robust_fit, out


# ============================================================
#  EVOLVE + SAVE BEST EVER
# ============================================================
def evolve(
    generations: int = 60,
    pop_size: int = 80,
    elite_k: int = 10,
    eval_days: int = 250,
    trials: int = 5,
    master_seed: int = 7,
    log_path: str = "evo_evolution_log.jsonl",
    champion_path: str = "champion_brain.json"
):
    rng = random.Random(master_seed)
    pop = [random_brain(rng) for _ in range(pop_size)]

    best_ever_fit = -1e18
    best_ever_brain = None
    best_ever_info = None

    with open(log_path, "w", encoding="utf-8") as f:
        for gen in range(generations):
            scored = []
            for br in pop:
                fit, info = evaluate_robust(br, eval_days, base_seed=rng.randint(0, 10**9), trials=trials)
                scored.append((fit, br, info))

            scored.sort(key=lambda x: x[0], reverse=True)
            best_fit, best_brain, best_info = scored[0]

            if best_fit > best_ever_fit:
                best_ever_fit = best_fit
                best_ever_brain = best_brain
                best_ever_info = best_info

                with open(champion_path, "w", encoding="utf-8") as cf:
                    json.dump(
                        {"W": best_ever_brain.W, "best_ever_fit": best_ever_fit, "best_ever_info": best_ever_info},
                        cf, ensure_ascii=False, indent=2
                    )

            record = {
                "generation": gen,
                "best_robust_fit": best_fit,
                "best_info": best_info,
                "elite_fitnesses": [scored[i][0] for i in range(min(elite_k, len(scored)))],
                "best_ever_fit_so_far": best_ever_fit,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

            bt = best_info["best_trial_summary"]["tech"]
            print(f"[GEN {gen}] robust_fit={best_fit:.1f} (mean={best_info['mean_fit']:.1f}, std={best_info['std_fit']:.1f}) "
                  f"bestTrial_days={best_info['best_trial_summary']['days_survived']} alive={best_info['best_trial_summary']['alive']} tech={bt} "
                  f"bestEver={best_ever_fit:.1f}")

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
    print("Best-ever champion saved:", champion_path)
    print("Evolution log:", log_path)


def run_with_champion(champion_path: str, days: int = 300, seed: int = 7, log_path: str = "champion_run.jsonl"):
    with open(champion_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    brain = LinearBrain(data["W"])

    env = EvoEnv(seed=seed)
    a = env.reset()

    with open(log_path, "w", encoding="utf-8") as out:
        for _ in range(days):
            if not a.alive:
                break
            act = brain.act(a)
            a, r, info = env.step(act)
            rec = {"day": a.day, "action": act, "reward": r, "info": info, "state": asdict(a)}
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print("champion_days_survived:", env.agent.day, "alive:", env.agent.alive)
    print("champion_tech:", {"tool": env.agent.has_tool, "fire": env.agent.has_fire, "shelter": env.agent.has_shelter, "storage": env.agent.has_storage})
    print("log_written:", log_path)


if __name__ == "__main__":
    # 1) Evrimi çalıştır
    evolve(
        generations=60,
        pop_size=80,
        elite_k=10,
        eval_days=250,
        trials=5,
        master_seed=7,
        log_path="evo_evolution_log_v2.jsonl",
        champion_path="champion_brain_v2.json"
    )

    # 2) Şampiyonu sabit seed ile koş (genel performans görmek için)
    run_with_champion(
        champion_path="champion_brain_v2.json",
        days=300,
        seed=7,
        log_path="champion_run_v2.jsonl"
    )
