import tkinter as tk
from tkinter import ttk, simpledialog, messagebox
import numpy as np
import matplotlib.pyplot as plt
import heapq


# === Core A* ===
class Node:
    def __init__(self, position, parent=None, g=0, h=0):
        self.position = position
        self.parent = parent
        self.g = g
        self.h = h
        self.f = g + h

    def __lt__(self, other):
        return self.f < other.f


def heuristic(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def astar(grid, start, end):
    import itertools
    counter = itertools.count()
    open_list = []
    entry_finder = {}
    REMOVED = "<removed>"
    closed_set = set()

    def add_to_open(node):
        if node.position in entry_finder:
            old_entry = entry_finder[node.position]
            if old_entry[0] <= node.f:
                return
            old_entry[-1] = REMOVED
        count = next(counter)
        entry = [node.f, count, node]
        entry_finder[node.position] = entry
        heapq.heappush(open_list, entry)

    def pop_best():
        while open_list:
            _, _, node = heapq.heappop(open_list)
            if node != REMOVED:
                del entry_finder[node.position]
                return node
        raise KeyError("pop from empty priority queue")

    g_score = {start: 0}
    start_node = Node(start, None, 0, heuristic(start, end))
    add_to_open(start_node)

    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    while open_list:
        current_node = pop_best()
        current_pos = current_node.position

        if current_pos == end:
            path = []
            while current_node:
                path.append(current_node.position)
                current_node = current_node.parent
            return path[::-1]

        closed_set.add(current_pos)

        for dx, dy in directions:
            nx, ny = current_pos[0] + dx, current_pos[1] + dy
            neighbor_pos = (nx, ny)

            if not (0 <= nx < grid.shape[0] and 0 <= ny < grid.shape[1]):
                continue
            if grid[nx, ny] == 1 or neighbor_pos in closed_set:
                continue

            tentative_g = g_score[current_pos] + 1
            if neighbor_pos not in g_score or tentative_g < g_score[neighbor_pos]:
                g_score[neighbor_pos] = tentative_g
                h = heuristic(neighbor_pos, end)
                add_to_open(Node(neighbor_pos, current_node, tentative_g, h))

    return None


def calculate_path_cost(path):
    if not path or len(path) < 2:
        return 0.0

    cost = 1.0
    prev_x, prev_y = path[0]
    curr_x, curr_y = path[1]
    current_direction = "H" if curr_x == prev_x else "V"

    for i in range(1, len(path) - 1):
        x1, y1 = path[i]
        x2, y2 = path[i + 1]

        new_direction = "H" if x2 == x1 else "V"
        if new_direction == current_direction:
            cost += 1
        else:
            cost += 1.5
            current_direction = new_direction

    return cost


def draw_grid(grid, start, end, path=None, cost=None):
    fig, ax = plt.subplots()
    ax.imshow(grid, cmap="Greys", origin="upper")

    if path:
        # Dessiner le path
        px, py = zip(*path)
        ax.plot(py, px, color="blue", linewidth=2, label="Path")

        # Chercher les changements de direction
        change_points = []
        prev_dir = None
        for i in range(len(path) - 1):
            x1, y1 = path[i]
            x2, y2 = path[i + 1]
            curr_dir = "H" if x2 == x1 else "V"
            if prev_dir and curr_dir != prev_dir:
                change_points.append((x1, y1))
            prev_dir = curr_dir

        # Marquer les changements sur le path
        if change_points:
            cx, cy = zip(*change_points)
            ax.scatter(
                cy, cx, color='orange', s=100, marker='o',
                edgecolor='black', label='change of direction'
            )

    ax.scatter(start[1], start[0], color="green", label="Start")
    ax.scatter(end[1], end[0], color="red", label="End")

    rows, cols = grid.shape
    ax.set_xticks(np.arange(0, cols, 1))
    ax.set_yticks(np.arange(0, rows, 1))
    ax.set_xticks(np.arange(-.5, cols, 1), minor=True)
    ax.set_yticks(np.arange(-.5, rows, 1), minor=True)
    ax.grid(which='minor', color='black', linestyle='-', linewidth=1)
    ax.set_xlim(-0.5, cols - 0.5)
    ax.set_ylim(rows - 0.5, -0.5)

    ax.set_title("A* Pathfinding Grid")

    # Texte coût total
    if cost is not None:
        ax.text(
            1.08, 0.5,
            f"Total Cost:\n{cost} units",
            ha="left",
            va="top",
            transform=ax.transAxes,
            fontsize=10,
            color="black",
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7)
        )

    ax.legend(loc='upper left', bbox_to_anchor=(1.05, 1))
    plt.tight_layout()
    plt.show()


# === GUI ===
def launch_gui():
    def next_step():
        try:
            rows = int(entry_rows.get())
            cols = int(entry_cols.get())
            start = tuple(map(int, entry_start.get().split(',')))
            end = tuple(map(int, entry_end.get().split(',')))
            nb_obstacles = int(entry_nb_obs.get())

            if not (0 <= start[0] < rows and 0 <= start[1] < cols):
                messagebox.showerror(
                    "Error",
                    f"Le point de départ {start} est hors des limites de la grille {rows}x{cols}."
                )
                return
            if not (0 <= end[0] < rows and 0 <= end[1] < cols):
                messagebox.showerror(
                    "Error",
                    f"Le point d'arrivée {end} est hors des limites de la grille {rows}x{cols}."
                )
                return

            grid = np.zeros((rows, cols))
            obstacle_list = []
            for i in range(nb_obstacles):
                while True:
                    try:
                        coord = simpledialog.askstring(
                            "Obstacle",
                            f"Obstacle coordinate {i + 1} (x,y):"
                        )
                        x, y = map(int, coord.strip().split(','))
                        if (x, y) in [start, end]:
                            messagebox.showerror(
                                "Error",
                                "Ce point est déjà utilisé comme départ ou arrivée."
                            )
                            continue
                        if not (0 <= x < rows and 0 <= y < cols):
                            messagebox.showerror("Error", "Coordonnée hors-grille.")
                            continue
                        if grid[x][y] == 1:
                            messagebox.showerror(
                                "Error",
                                "Obstacle déjà placé ici."
                            )
                            continue
                        grid[x][y] = 1
                        obstacle_list.append((x, y))
                        break
                    except Exception:
                        messagebox.showerror(
                            "Error",
                            "Format invalide. Exemple : 2,3"
                        )

            path = astar(grid, start, end)
            if path:
                total_cost = calculate_path_cost(path)
                draw_grid(grid, start, end, path, cost=total_cost)
            else:
                messagebox.showinfo(
                    "No solution",
                    "There is no way to reach this end point."
                )
                draw_grid(grid, start, end, path)
        except Exception as e:
            messagebox.showerror("Error", str(e))

    root = tk.Tk()
    root.title("A* Pathfinding")
    root.geometry("1000x550")
    root.configure(bg="#f0f4f7")

    style = ttk.Style()
    style.theme_use("clam")
    style.configure("TLabel", background="#eaf3f9", font=('Arial', 13))
    style.configure("TEntry", padding=6, font=('Arial', 13))
    style.configure(
        "TButton",
        padding=10,
        background="#007acc",
        foreground="white",
        font=('Arial', 13)
    )
    style.map(
        "TButton",
        background=[("active", "#005f99")]
    )

    frm = ttk.Frame(root, padding=20)
    frm.pack(expand=True)

    ttk.Label(frm, text="Grid lines:").grid(row=0, column=0, sticky="w")
    entry_rows = ttk.Entry(frm)
    entry_rows.grid(row=0, column=1)

    ttk.Label(frm, text="Grid columns:").grid(row=1, column=0, sticky="w")
    entry_cols = ttk.Entry(frm)
    entry_cols.grid(row=1, column=1)

    ttk.Label(frm, text="Departure (x,y):").grid(row=2, column=0, sticky="w")
    entry_start = ttk.Entry(frm)
    entry_start.grid(row=2, column=1)

    ttk.Label(frm, text="Arrival (x,y):").grid(row=3, column=0, sticky="w")
    entry_end = ttk.Entry(frm)
    entry_end.grid(row=3, column=1)

    ttk.Label(frm, text="Number of obstacles:").grid(row=4, column=0, sticky="w")
    entry_nb_obs = ttk.Entry(frm)
    entry_nb_obs.grid(row=4, column=1)

    ttk.Button(frm, text="Launch A*", command=next_step).grid(
        row=5, columnspan=2, pady=10
    )

    root.mainloop()


if __name__ == '__main__':
    launch_gui()
