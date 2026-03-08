import random
import tkinter as tk
from typing import Dict, List


GROUP_COLORS = ["#2b6cb0", "#38a169", "#c05621", "#805ad5"]
ACTION_COLORS = {
    "water": "#00a3c4",
    "food": "#2f855a",
    "rest": "#718096",
    "warmth": "#dd6b20",
    "shade": "#2d3748",
    "heal": "#e53e3e",
    "explore": "#d69e2e",
    "gather": "#68d391",
    "craft": "#9f7aea",
    "build": "#ed8936",
    "socialize": "#f56565",
    "message": "#ed64a6",
}


class SimVisualizer:
    def __init__(self, region_names: List[str]):
        self.root = tk.Tk()
        self.root.title("Survival Civilization Simulation")

        self.canvas = tk.Canvas(self.root, width=900, height=600, bg="#f7fafc")
        self.canvas.pack(side="left", fill="both", expand=True)

        self.panel = tk.Frame(self.root, width=320, bg="#ffffff")
        self.panel.pack(side="right", fill="y")

        self.info = tk.Text(self.panel, height=40, width=42, bg="#ffffff", fg="#1a202c")
        self.info.pack(fill="both", expand=True, padx=8, pady=8)
        self.info.configure(state="disabled")

        self.region_names = region_names
        self.region_boxes = self._make_region_boxes()
        self.agent_positions: Dict[int, tuple] = {}
        self.agent_items: Dict[int, int] = {}
        self.agent_prev_region: Dict[int, int] = {}

        self._draw_regions()

    def _make_region_boxes(self):
        # 2x2 grid
        return [
            (20, 20, 440, 280),   # region 0
            (460, 20, 880, 280),  # region 1
            (20, 300, 440, 560),  # region 2
            (460, 300, 880, 560), # region 3
        ]

    def _draw_regions(self):
        for i, (x1, y1, x2, y2) in enumerate(self.region_boxes):
            self.canvas.create_rectangle(x1, y1, x2, y2, outline="#cbd5e0", width=2)
            name = self.region_names[i] if i < len(self.region_names) else f"REGION {i}"
            self.canvas.create_text((x1 + x2) / 2, y1 + 12, text=name, fill="#2d3748", font=("Helvetica", 12, "bold"))

    def _random_point_in_region(self, region: int):
        x1, y1, x2, y2 = self.region_boxes[region]
        x = random.randint(x1 + 10, x2 - 10)
        y = random.randint(y1 + 20, y2 - 10)
        return x, y

    def update(self, day: int, agents, world_stock, region_stock, msg_board, action_counts, last_actions):
        # update agent dots
        for a in agents:
            rid = a.region
            if a.id not in self.agent_positions:
                self.agent_positions[a.id] = self._random_point_in_region(rid)
                self.agent_prev_region[a.id] = rid
            else:
                if self.agent_prev_region[a.id] != rid:
                    self.agent_positions[a.id] = self._random_point_in_region(rid)
                    self.agent_prev_region[a.id] = rid

            x, y = self.agent_positions[a.id]
            color = GROUP_COLORS[a.group % len(GROUP_COLORS)]
            action = last_actions.get(a.id, None)
            outline = ACTION_COLORS.get(action, "#1a202c") if action else "#1a202c"

            if a.id not in self.agent_items:
                item = self.canvas.create_oval(x - 3, y - 3, x + 3, y + 3, fill=color, outline=outline, width=1)
                self.agent_items[a.id] = item
            else:
                self.canvas.coords(self.agent_items[a.id], x - 3, y - 3, x + 3, y + 3)
                self.canvas.itemconfig(self.agent_items[a.id], fill=color, outline=outline)

        # update info panel
        lines = []
        lines.append(f"Day: {day}")
        lines.append("")
        lines.append("World Stock:")
        for k, v in world_stock.items():
            lines.append(f"  {k}: {v}")
        lines.append("")
        lines.append("Region Stock:")
        for i, rs in enumerate(region_stock):
            name = self.region_names[i] if i < len(self.region_names) else f"R{i}"
            lines.append(f"  {name}: {rs}")
        lines.append("")
        lines.append("Msg Board:")
        for k, v in msg_board.items():
            lines.append(f"  {k}: {round(v, 2)}")
        lines.append("")
        lines.append("Action Counts:")
        for k, v in sorted(action_counts.items(), key=lambda x: x[0]):
            lines.append(f"  {k}: {v}")

        self.info.configure(state="normal")
        self.info.delete("1.0", "end")
        self.info.insert("1.0", "\n".join(lines))
        self.info.configure(state="disabled")

        self.root.update_idletasks()
        self.root.update()

