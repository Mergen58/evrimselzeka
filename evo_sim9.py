import random
import json
from dataclasses import dataclass, asdict
from typing import List, Dict

# =============================
# CONFIG
# =============================

N_AGENTS = 200
DAYS = 200

ZONES = ["water_zone", "wood_zone", "stone_zone"]

# Bölgesel üretim katsayıları
ZONE_PRODUCTION = {
    "water_zone": {"water": 3, "wood": 0, "stone": 0},
    "wood_zone": {"water": 0, "wood": 3, "stone": 0},
    "stone_zone": {"water": 0, "wood": 0, "stone": 3},
}

SURVIVAL_NEEDS = {
    "water": 1,
    "wood": 1,
    "stone": 1
}

# =============================
# DATA CLASSES
# =============================

@dataclass
class Agent:
    id: int
    zone: str
    water: int = 0
    wood: int = 0
    stone: int = 0
    alive: bool = True

    def produce(self):
        prod = ZONE_PRODUCTION[self.zone]
        self.water += prod["water"]
        self.wood += prod["wood"]
        self.stone += prod["stone"]

    def consume(self):
        for res in SURVIVAL_NEEDS:
            if getattr(self, res) < SURVIVAL_NEEDS[res]:
                self.alive = False
                return
        for res in SURVIVAL_NEEDS:
            setattr(self, res, getattr(self, res) - SURVIVAL_NEEDS[res])


# =============================
# WORLD
# =============================

class World:
    def __init__(self):
        self.agents: List[Agent] = []
        self.day = 0
        self.messages_today = 0

        for i in range(N_AGENTS):
            zone = random.choice(ZONES)
            self.agents.append(Agent(i, zone))

    def alive_agents(self):
        return [a for a in self.agents if a.alive]

    def trade_phase(self):
        alive = self.alive_agents()
        zone_groups: Dict[str, List[Agent]] = {z: [] for z in ZONES}
        for a in alive:
            zone_groups[a.zone].append(a)

        # Basit takas mekanizması
        for zone_a in ZONES:
            for zone_b in ZONES:
                if zone_a == zone_b:
                    continue
                for a in zone_groups[zone_a]:
                    for b in zone_groups[zone_b]:
                        if not a.alive or not b.alive:
                            continue

                        # Eğer a'nın fazlası var ve b'nin ihtiyacı varsa
                        if a.water > 2 and b.water < 1:
                            a.water -= 1
                            b.water += 1
                            self.messages_today += 1

                        if a.wood > 2 and b.wood < 1:
                            a.wood -= 1
                            b.wood += 1
                            self.messages_today += 1

                        if a.stone > 2 and b.stone < 1:
                            a.stone -= 1
                            b.stone += 1
                            self.messages_today += 1

    def step(self):
        self.messages_today = 0

        # Üretim
        for a in self.alive_agents():
            a.produce()

        # Takas
        self.trade_phase()

        # Tüketim
        for a in self.alive_agents():
            a.consume()

        self.day += 1


# =============================
# RUN
# =============================

def run():
    world = World()

    log = []

    for _ in range(DAYS):
        if len(world.alive_agents()) == 0:
            break

        world.step()

        log.append({
            "day": world.day,
            "alive": len(world.alive_agents()),
            "messages": world.messages_today
        })

    with open("evo_sim4_log.json", "w") as f:
        json.dump(log, f, indent=2)

    print("Simulation finished.")
    print("Days survived:", world.day)
    print("Alive:", len(world.alive_agents()))
    print("Log saved: evo_sim4_log.json")


if __name__ == "__main__":
    run()