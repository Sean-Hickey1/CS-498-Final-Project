"""
Random-legal baseline evaluator for the single-player Catan MILP project.

Approach:
- Build the same seeded random board/start as MILP
- Simulate turns with the same timing convention
- At each action decision, sample uniformly from legal actions
- Use a fixed random seed for repeatable behavior

Rules in this evaluator:
- No bank trades
- Dev cards are all knights
- Largest Army (+2 VP) activates at 3 played knights
- Max total dev-card purchases is configurable (default 3)
- Max total newly built roads is configurable (default 2)
- Conservative road gating as in the greedy baseline:
  * only build road when no legal settlement site currently exists (topology-only)
  * road must unlock at least one legal settlement site
"""

from collections import deque
from copy import deepcopy
import csv
import json
import os
import random

from Final_Project import (
    COST,
    PRODUCTION_SCALE,
    RESOURCES,
    build_seeded_random_board_with_strong_start,
    print_board_summary,
)


def expected_vertex_yield(board, v):
    return PRODUCTION_SCALE * sum(
        board["hex_prob"][h] for h in board["adjHex"][v] if board["hex_resource"][h] != "desert"
    )


def can_afford(resources, item):
    return all(resources[r] + 1e-9 >= COST[item][r] for r in RESOURCES)


def spend_cost(resources, item):
    for r in RESOURCES:
        resources[r] -= COST[item][r]
        if abs(resources[r]) < 1e-12:
            resources[r] = 0.0


def compute_production(board, settlements_owned, cities_owned):
    prod = {r: 0.0 for r in RESOURCES}
    for v in settlements_owned:
        for h in board["adjHex"][v]:
            rr = board["hex_resource"][h]
            if rr != "desert":
                prod[rr] += PRODUCTION_SCALE * board["hex_prob"][h]
    for v in cities_owned:
        for h in board["adjHex"][v]:
            rr = board["hex_resource"][h]
            if rr != "desert":
                prod[rr] += 2.0 * PRODUCTION_SCALE * board["hex_prob"][h]
    return prod


def vp_value(state):
    return float(
        len(state["settlements_owned"]) + 2 * len(state["cities_owned"]) + (2 if state["largest_army_active"] else 0)
    )


def is_settlement_topology_legal(board, v, roads_owned, settlements_owned, cities_owned):
    occupied = settlements_owned | cities_owned
    if v in occupied:
        return False
    for w in board["vertex_neighbors"][v]:
        if w in occupied:
            return False
    if not any(e in roads_owned for e in board["adjEdge"][v]):
        return False
    return True


def legal_settlement_sites_topology(board, roads_owned, settlements_owned, cities_owned):
    return {
        v
        for v in board["V"]
        if is_settlement_topology_legal(board, v, roads_owned, settlements_owned, cities_owned)
    }


def is_road_legal(board, e, roads_owned, settlements_owned, cities_owned):
    if e in roads_owned:
        return False

    u, v = board["endpoints"][e]

    def anchored(x):
        if x in settlements_owned or x in cities_owned:
            return True
        return any(e2 in roads_owned for e2 in board["adjEdge"][x])

    return anchored(u) or anchored(v)


def road_unlock_features(board, e, roads_owned, settlements_owned, cities_owned):
    sites_before = legal_settlement_sites_topology(board, roads_owned, settlements_owned, cities_owned)
    roads_after = set(roads_owned)
    roads_after.add(e)
    sites_after = legal_settlement_sites_topology(board, roads_after, settlements_owned, cities_owned)
    unlocked = sorted(list(sites_after - sites_before))
    if not unlocked:
        return None
    return {
        "unlocked_count": len(unlocked),
        "best_unlocked_yield": max(expected_vertex_yield(board, v) for v in unlocked),
    }


def action_sort_key(action):
    a_type, a_id = action
    # deterministic tie-break order
    type_rank = {"city": 0, "settlement": 1, "road": 2, "dev": 3}
    return (type_rank[a_type], a_id if a_id is not None else -1)


def legal_actions(
    board,
    state,
    settlements_prev_turn,
    max_new_roads,
    max_dev_cards_total,
):
    actions = []

    roads_owned = state["roads_owned"]
    settlements_owned = state["settlements_owned"]
    cities_owned = state["cities_owned"]
    resources = state["resources"]

    # Cities (must be pre-turn settlements)
    if can_afford(resources, "city"):
        city_candidates = []
        for v in sorted(settlements_prev_turn):
            if v in settlements_owned and v not in cities_owned:
                city_candidates.append((expected_vertex_yield(board, v), v))
        city_candidates.sort(key=lambda x: (-x[0], x[1]))
        actions.extend(("city", v) for _, v in city_candidates)

    # Settlements
    if can_afford(resources, "settlement"):
        settle_candidates = []
        for v in board["V"]:
            if is_settlement_topology_legal(board, v, roads_owned, settlements_owned, cities_owned):
                settle_candidates.append((expected_vertex_yield(board, v), v))
        settle_candidates.sort(key=lambda x: (-x[0], x[1]))
        actions.extend(("settlement", v) for _, v in settle_candidates)

    # Roads (conservative gating: only when no settlement site currently exists)
    if state["new_roads_built_total"] < max_new_roads and can_afford(resources, "road"):
        sites_before = legal_settlement_sites_topology(board, roads_owned, settlements_owned, cities_owned)
        if not sites_before:
            road_candidates = []
            for e in board["E"]:
                if not is_road_legal(board, e, roads_owned, settlements_owned, cities_owned):
                    continue
                features = road_unlock_features(board, e, roads_owned, settlements_owned, cities_owned)
                if features is None:
                    continue
                road_candidates.append(
                    (features["unlocked_count"], features["best_unlocked_yield"], e)
                )
            road_candidates.sort(key=lambda x: (-x[0], -x[1], x[2]))
            actions.extend(("road", e) for _, _, e in road_candidates)

    # Dev buy (all knights)
    if state["dev_cards_bought_total"] < max_dev_cards_total and can_afford(resources, "dev_card"):
        actions.append(("dev", None))

    actions.sort(key=action_sort_key)
    return actions


def apply_action(state, action):
    a_type, a_id = action
    if a_type == "city":
        spend_cost(state["resources"], "city")
        state["settlements_owned"].remove(a_id)
        state["cities_owned"].add(a_id)
        return

    if a_type == "settlement":
        spend_cost(state["resources"], "settlement")
        state["settlements_owned"].add(a_id)
        return

    if a_type == "road":
        spend_cost(state["resources"], "road")
        state["roads_owned"].add(a_id)
        state["new_roads_built_total"] += 1
        return

    if a_type == "dev":
        spend_cost(state["resources"], "dev_card")
        state["knight_hand"] += 1
        state["dev_cards_bought_total"] += 1
        return

    raise ValueError(f"Unknown action type: {a_type}")


def start_turn(state, board):
    production = compute_production(board, state["settlements_owned"], state["cities_owned"])
    for r in RESOURCES:
        state["resources"][r] += production[r]

    # One knight play per turn; cannot play newly bought (buys happen later this turn).
    played_knight = False
    if state["knight_hand"] >= 1:
        state["knight_hand"] -= 1
        state["knights_played"] += 1
        played_knight = True

    settlements_prev_turn = set(state["settlements_owned"])
    return production, played_knight, settlements_prev_turn


def end_turn_update(state):
    if state["knights_played"] >= 3:
        state["largest_army_active"] = True


def choose_action_random(
    board,
    state,
    settlements_prev_turn,
    max_new_roads,
    max_dev_cards_total,
    rng,
):
    actions = legal_actions(
        board,
        state,
        settlements_prev_turn,
        max_new_roads=max_new_roads,
        max_dev_cards_total=max_dev_cards_total,
    )
    if not actions:
        return None
    return rng.choice(actions)


def road_connection_sources(board, e, old_roads, old_settlements, old_cities):
    u, v = board["endpoints"][e]
    adjacent_edges = sorted(list((set(board["adjEdge"][u]) | set(board["adjEdge"][v])) - {e}))
    touching_roads = [e2 for e2 in adjacent_edges if e2 in old_roads]

    touching_structures = []
    for vv in (u, v):
        if vv in old_cities:
            touching_structures.append(f"vertex {vv} (city)")
        elif vv in old_settlements:
            touching_structures.append(f"vertex {vv} (settlement)")
    return touching_roads, touching_structures


def prior_network_anchor_vertices(board, old_roads, old_settlements, old_cities):
    anchors = set()
    for v in board["V"]:
        has_structure = (v in old_settlements) or (v in old_cities)
        has_old_road = any(e in old_roads for e in board["adjEdge"][v])
        if has_structure or has_old_road:
            anchors.add(v)
    return anchors


def build_open_road_neighbors(board, open_edges):
    neighbors = {v: [] for v in board["V"]}
    for e in open_edges:
        u, v = board["endpoints"][e]
        neighbors[u].append((v, e))
        neighbors[v].append((u, e))
    return neighbors


def find_path_to_anchor(open_neighbors, start_vertices, anchor_vertices):
    visited = {}
    q = deque()

    for s in start_vertices:
        if s in visited:
            continue
        visited[s] = (None, None)
        q.append(s)
        if s in anchor_vertices:
            return s, []

    while q:
        cur = q.popleft()
        for nxt, e in open_neighbors[cur]:
            if nxt in visited:
                continue
            visited[nxt] = (cur, e)
            if nxt in anchor_vertices:
                path_edges = []
                node = nxt
                while visited[node][0] is not None:
                    prev, edge_used = visited[node]
                    path_edges.append(edge_used)
                    node = prev
                path_edges.reverse()
                return nxt, path_edges
            q.append(nxt)

    return None, None


def simulate_random_policy(
    board,
    initial_state,
    target_vp=10,
    t_max=100,
    max_new_roads=2,
    max_dev_cards_total=3,
    action_seed=2026,
):
    rng = random.Random(action_seed)

    state = {
        "roads_owned": set(initial_state.get("initial_roads", {}).keys()),
        "settlements_owned": set(initial_state.get("initial_settlements", {}).keys()),
        "cities_owned": set(initial_state.get("initial_cities", {}).keys()),
        "resources": {r: float(initial_state.get("initial_resources", {}).get(r, 0.0)) for r in RESOURCES},
        "knight_hand": 0,
        "knights_played": 0,
        "largest_army_active": False,
        "dev_cards_bought_total": 0,
        "new_roads_built_total": 0,
    }

    history = []
    finish_turn = None

    for t in range(1, t_max + 1):
        old_roads = set(state["roads_owned"])
        old_settlements = set(state["settlements_owned"])
        old_cities = set(state["cities_owned"])

        production, played_knight, settlements_prev_turn = start_turn(state, board)

        built_roads = []
        built_settlements = []
        built_cities = []
        dev_bought_this_turn = 0

        while True:
            action = choose_action_random(
                board=board,
                state=state,
                settlements_prev_turn=settlements_prev_turn,
                max_new_roads=max_new_roads,
                max_dev_cards_total=max_dev_cards_total,
                rng=rng,
            )
            if action is None:
                break

            a_type, a_id = action
            apply_action(state, action)

            if a_type == "road":
                built_roads.append(a_id)
            elif a_type == "settlement":
                built_settlements.append(a_id)
            elif a_type == "city":
                built_cities.append(a_id)
            elif a_type == "dev":
                dev_bought_this_turn += 1

        end_turn_update(state)
        vp_end = vp_value(state)
        if finish_turn is None and vp_end >= target_vp - 1e-9:
            finish_turn = t

        history.append(
            {
                "turn": t,
                "old_roads": old_roads,
                "old_settlements": old_settlements,
                "old_cities": old_cities,
                "built_roads": list(built_roads),
                "built_settlements": list(built_settlements),
                "built_cities": list(built_cities),
                "dev_bought": dev_bought_this_turn,
                "played_knight": played_knight,
                "production": deepcopy(production),
                "resources_end": deepcopy(state["resources"]),
                "knight_hand_end": state["knight_hand"],
                "knights_played_end": state["knights_played"],
                "largest_army_end": state["largest_army_active"],
                "vp_end": vp_end,
            }
        )

        if finish_turn is not None:
            break

    return {
        "history": history,
        "finish_turn": finish_turn,
        "target_vp": target_vp,
        "t_max": t_max,
        "roads_owned": state["roads_owned"],
        "settlements_owned": state["settlements_owned"],
        "cities_owned": state["cities_owned"],
        "dev_cards_bought_total": state["dev_cards_bought_total"],
        "knights_played": state["knights_played"],
        "largest_army_active": state["largest_army_active"],
        "action_seed": action_seed,
    }


def report_random_solution(board, result):
    print("\n============================")
    print("Random Legal-Action Catan Simulation")
    print("============================")
    print("Solver status: RANDOM_POLICY")
    print(f"Target VP: {result['target_vp']}")
    print(f"Max turns: {result['t_max']}")
    print("Bank trades enabled: False")
    print(f"Production scale per decision turn: x{PRODUCTION_SCALE:.1f}")
    print(f"Action RNG seed: {result['action_seed']}")
    print(f"First turn reaching target VP: {result['finish_turn']}")

    for row in result["history"]:
        t = row["turn"]
        print(f"\n Turn: {t}\n")

        built_roads = row["built_roads"]
        old_roads = row["old_roads"]
        old_settlements = row["old_settlements"]
        old_cities = row["old_cities"]

        road_text = ", ".join(f"edge {e} {board['endpoints'][e]}" for e in built_roads) if built_roads else "none"
        print(f"  Build roads: {road_text}")

        if built_roads:
            open_edges = set(old_roads)
            anchor_vertices = prior_network_anchor_vertices(board, old_roads, old_settlements, old_cities)
            for e in built_roads:
                open_edges.add(e)
                open_neighbors = build_open_road_neighbors(board, open_edges)
                touching_roads, touching_structures = road_connection_sources(board, e, old_roads, old_settlements, old_cities)
                road_sources = ", ".join(f"edge {e2} {board['endpoints'][e2]}" for e2 in touching_roads) if touching_roads else "none"
                structure_sources = ", ".join(touching_structures) if touching_structures else "none"
                print(f"    Connects to prior roads: {road_sources}")
                print(f"    Connects to prior structures: {structure_sources}")
                if not touching_roads and not touching_structures:
                    u, v = board["endpoints"][e]
                    anchor_v, path_edges = find_path_to_anchor(open_neighbors, [u, v], anchor_vertices)
                    if anchor_v is None:
                        print("    WARNING: no anchor path found in old+new road graph (road legality violation).")
                    else:
                        anchor_tags = []
                        if anchor_v in old_cities:
                            anchor_tags.append("city")
                        elif anchor_v in old_settlements:
                            anchor_tags.append("settlement")
                        if any(e2 in old_roads for e2 in board["adjEdge"][anchor_v]):
                            anchor_tags.append("road-network")
                        tag_text = ", ".join(anchor_tags) if anchor_tags else "unknown"
                        path_text = ", ".join(f"edge {ee} {board['endpoints'][ee]}" for ee in path_edges) if path_edges else "none"
                        print(f"    Connected via same-turn chain to anchor vertex {anchor_v} ({tag_text})")
                        print(f"    Anchor path (old+new edges): {path_text}")

        built_settlements = row["built_settlements"]
        settlement_text = (
            ", ".join(
                f"vertex {v}, hexes {board['adjHex'][v]}, "
                f"resources {[board['hex_resource'][h] for h in board['adjHex'][v]]}, "
                f"tokens {[board['hex_number'][h] for h in board['adjHex'][v]]}"
                for v in built_settlements
            )
            if built_settlements
            else "none"
        )
        print(f"  Build settlements: {settlement_text}")

        built_cities = row["built_cities"]
        city_text = (
            ", ".join(
                f"vertex {v}, hexes {board['adjHex'][v]}, "
                f"resources {[board['hex_resource'][h] for h in board['adjHex'][v]]}, "
                f"tokens {[board['hex_number'][h] for h in board['adjHex'][v]]}"
                for v in built_cities
            )
            if built_cities
            else "none"
        )
        print(f"  Build cities: {city_text}")

        print(f"  Buy dev cards (all knights): {row['dev_bought']}")
        print(f"  Play knight this turn: {'yes' if row['played_knight'] else 'no'}")

        print("  Production:")
        for r in RESOURCES:
            print(f"    {r}: {row['production'][r]:.4f}")

        print("  End-of-turn resources:")
        for r in RESOURCES:
            print(f"    {r}: {row['resources_end'][r]:.4f}")

        print(f"  End-of-turn knight hand: {row['knight_hand_end']}")
        print(f"  Cumulative knights played: {row['knights_played_end']}")
        largest_text = "yes" if row["largest_army_end"] else "no"
        largest_bonus = 2 if row["largest_army_end"] else 0
        print(f"  Largest Army active: {largest_text} (VP bonus: {largest_bonus})")
        print(f"  End-of-turn VP: {row['vp_end']:.4f}")

    final_roads = sorted(list(result["roads_owned"]))
    final_settlements = sorted(list(result["settlements_owned"]))
    final_cities = sorted(list(result["cities_owned"]))

    print("\nFinal owned state")
    final_road_text = ", ".join(f"edge {e} {board['endpoints'][e]}" for e in final_roads) if final_roads else "none"
    print(f"  Roads: {final_road_text}")
    print(f"  Settlements: {final_settlements}")
    print(f"  Cities: {final_cities}")
    print(f"  Total dev cards bought (all knights): {result['dev_cards_bought_total']}")
    print(f"  Total knights played: {result['knights_played']}")
    largest_turn = None
    for row in result["history"]:
        if row["largest_army_end"]:
            largest_turn = row["turn"]
            break
    print(f"  Largest Army achieved on turn: {largest_turn if largest_turn is not None else 'not achieved'}")

    if result["finish_turn"] is None:
        print(f"\nDid not reach target VP={result['target_vp']} by T_max={result['t_max']}.")


def random_result_row(board_seed, run_index, action_seed, result):
    last_vp = result["history"][-1]["vp_end"] if result["history"] else 0.0
    return {
        "board_seed": board_seed,
        "run_index": run_index,
        "action_seed": action_seed,
        "finish_turn": result["finish_turn"] if result["finish_turn"] is not None else "",
        "reached_target": int(result["finish_turn"] is not None),
        "turns_simulated": len(result["history"]),
        "final_vp": f"{last_vp:.4f}",
        "total_dev_cards": result["dev_cards_bought_total"],
        "total_knights_played": result["knights_played"],
        "largest_army": int(result["largest_army_active"]),
    }


def run_batch_random_policy(
    board_seed_start=120,
    board_seed_end=129,
    runs_per_seed=10,
    target_vp=10,
    t_max=100,
    max_new_roads=2,
    max_dev_cards_total=3,
    action_seed_base=2026,
    out_dir=None,
):
    if out_dir is None:
        out_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(out_dir, exist_ok=True)

    rows = []
    for board_seed in range(board_seed_start, board_seed_end + 1):
        board, initial_state = build_seeded_random_board_with_strong_start(seed=board_seed, max_attempts=2000)
        for run_index in range(runs_per_seed):
            action_seed = action_seed_base + board_seed * 100 + run_index
            result = simulate_random_policy(
                board=board,
                initial_state=initial_state,
                target_vp=target_vp,
                t_max=t_max,
                max_new_roads=max_new_roads,
                max_dev_cards_total=max_dev_cards_total,
                action_seed=action_seed,
            )
            rows.append(random_result_row(board_seed, run_index, action_seed, result))

    csv_path = os.path.join(out_dir, "random_action_seed_120_129_runs10.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "board_seed",
                "run_index",
                "action_seed",
                "finish_turn",
                "reached_target",
                "turns_simulated",
                "final_vp",
                "total_dev_cards",
                "total_knights_played",
                "largest_army",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    summary_rows = []
    for board_seed in range(board_seed_start, board_seed_end + 1):
        seed_rows = [r for r in rows if r["board_seed"] == board_seed]
        reached_rows = [r for r in seed_rows if r["reached_target"] == 1]
        finish_turns = [int(r["finish_turn"]) for r in reached_rows]
        final_vps = [float(r["final_vp"]) for r in seed_rows]
        summary_rows.append(
            {
                "board_seed": board_seed,
                "runs": len(seed_rows),
                "reached_count": len(reached_rows),
                "best_finish_turn": min(finish_turns) if finish_turns else "",
                "avg_finish_turn_success": f"{(sum(finish_turns) / len(finish_turns)):.4f}" if finish_turns else "",
                "avg_final_vp": f"{(sum(final_vps) / len(final_vps)):.4f}" if final_vps else "0.0000",
            }
        )

    summary_csv_path = os.path.join(out_dir, "random_action_seed_120_129_runs10_summary.csv")
    with open(summary_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "board_seed",
                "runs",
                "reached_count",
                "best_finish_turn",
                "avg_finish_turn_success",
                "avg_final_vp",
            ],
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    meta = {
        "board_seed_start": board_seed_start,
        "board_seed_end": board_seed_end,
        "runs_per_seed": runs_per_seed,
        "target_vp": target_vp,
        "t_max": t_max,
        "max_new_roads": max_new_roads,
        "max_dev_cards_total": max_dev_cards_total,
        "action_seed_base": action_seed_base,
        "output_csv": os.path.basename(csv_path),
        "output_summary_csv": os.path.basename(summary_csv_path),
    }
    meta_path = os.path.join(out_dir, "random_action_seed_120_129_runs10_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return csv_path, summary_csv_path, meta_path


def main():
    csv_path, summary_csv_path, meta_path = run_batch_random_policy(
        board_seed_start=120,
        board_seed_end=129,
        runs_per_seed=10,
        target_vp=10,
        t_max=100,
        max_new_roads=2,
        max_dev_cards_total=3,
        action_seed_base=2026,
    )
    print(f"Wrote random-action batch results: {csv_path}")
    print(f"Wrote random-action summary: {summary_csv_path}")
    print(f"Wrote random-action metadata: {meta_path}")


if __name__ == "__main__":
    main()
