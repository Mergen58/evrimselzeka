import json

file_path = "champion_run_seed27_pre_tune.jsonl"
days = {}

with open(file_path, "r", encoding="utf-8") as f:
    for line in f:
        data = json.loads(line)
        if data.get("type") == "day_summary":
            day = data["day"]
            days[day] = {
                "alive": data["alive"],
                "world_water": data["world_stock"]["water"],
                "region_water": sum(rs["water"] for rs in data["region_stock"]),
                "avg_risk": data.get("avg_risk", 0)
            }
        elif "agent_id" in data:
            day = data["day"]
            if day not in days:
                days[day] = {"thirsts": []}
            if "thirsts" not in days[day]:
                days[day]["thirsts"] = []
            days[day]["thirsts"].append(data["agent_state"]["thirst"])

print("Day | Alive | World Water | Region Water | Avg Thirst")
print("----|-------|-------------|--------------|-----------")
for day in sorted(days.keys()):
    d = days[day]
    if "alive" not in d: continue
    avg_thirst = sum(d["thirsts"]) / len(d["thirsts"]) if d.get("thirsts") else 0
    print(f"{day:3} | {d['alive']:5} | {d['world_water']:11} | {d['region_water']:12} | {avg_thirst:10.2f}")
