"""
Greedy baseline evaluator for the single-player Catan MILP project.

Policy requested:
- Same random board/start generator as MILP, with deterministic seed=120
- No bank trades
- Includes dev cards/knights/largest-army logic
- Action loop each turn until no policy action can be taken
- Priority: build city, else settlement, else road
- Roads are capped at 2 newly built roads total
- Conservative road rule: only build roads when there is currently no legal
  settlement site (topology-only), and only if the new road creates one
- Dev cards are capped at 3 total purchases (all dev cards are knights)
- Run until target VP or T_max=50
"""

from collections import deque
from copy import deepcopy
import csv
import json
import os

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


def vp_value(settlements_owned, cities_owned, largest_army_active):
    return float(len(settlements_owned) + 2 * len(cities_owned) + (2 if largest_army_active else 0))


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


def choose_best_city(board, settlements_prev_turn, settlements_owned, cities_owned, resources):
    if not can_afford(resources, "city"):
        return None

    best_v = None
    best_score = None
    for v in sorted(settlements_prev_turn):
        if v not in settlements_owned:
            continue
        if v in cities_owned:
            continue
        score = expected_vertex_yield(board, v)
        key = (score, -v)
        if best_score is None or key > best_score:
            best_score = key
            best_v = v
    return best_v


def choose_best_settlement(board, roads_owned, settlements_owned, cities_owned, resources):
    if not can_afford(resources, "settlement"):
        return None

    best_v = None
    best_score = None
    for v in board["V"]:
        if not is_settlement_topology_legal(board, v, roads_owned, settlements_owned, cities_owned):
            continue
        score = expected_vertex_yield(board, v)
        key = (score, -v)
        if best_score is None or key > best_score:
            best_score = key
            best_v = v
    return best_v


def is_road_legal(board, e, roads_owned, settlements_owned, cities_owned):
    if e in roads_owned:
        return False

    u, v = board["endpoints"][e]

    def anchored(x):
        if x in settlements_owned or x in cities_owned:
            return True
        return any(e2 in roads_owned for e2 in board["adjEdge"][x])

    return anchored(u) or anchored(v)


def choose_best_road(
    board,
    roads_owned,
    settlements_owned,
    cities_owned,
    resources,
    new_roads_built_total,
    max_new_roads,
):
    # Global road cap.
    if new_roads_built_total >= max_new_roads:
        return None
    if not can_afford(resources, "road"):
        return None

    # User rule: do not build roads while any legal settlement site already exists,
    # even if we cannot afford the settlement yet.
    sites_before = legal_settlement_sites_topology(board, roads_owned, settlements_owned, cities_owned)
    if sites_before:
        return None

    best_e = None
    best_key = None
    for e in board["E"]:
        if not is_road_legal(board, e, roads_owned, settlements_owned, cities_owned):
            continue

        roads_after = set(roads_owned)
        roads_after.add(e)
        sites_after = legal_settlement_sites_topology(board, roads_after, settlements_owned, cities_owned)
        unlocked = sorted(list(sites_after - sites_before))
        if not unlocked:
            continue

        unlocked_best = max(expected_vertex_yield(board, v) for v in unlocked)
        key = (len(unlocked), unlocked_best, -e)
        if best_key is None or key > best_key:
            best_key = key
            best_e = e
    return best_e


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


def simulate_greedy(
    board,
    initial_state,
    target_vp=10,
    t_max=50,
    max_new_roads=2,
    max_dev_cards_total=3,
):
    roads_owned = set(initial_state.get("initial_roads", {}).keys())
    settlements_owned = set(initial_state.get("initial_settlements", {}).keys())
    cities_owned = set(initial_state.get("initial_cities", {}).keys())
    resources = {r: float(initial_state.get("initial_resources", {}).get(r, 0.0)) for r in RESOURCES}

    knight_hand = 0
    knights_played = 0
    largest_army_active = False
    dev_cards_bought_total = 0
    new_roads_built_total = 0

    history = []
    finish_turn = None

    for t in range(1, t_max + 1):
        old_roads = set(roads_owned)
        old_settlements = set(settlements_owned)
        old_cities = set(cities_owned)
        settlements_prev_turn = set(settlements_owned)

        production = compute_production(board, settlements_owned, cities_owned)
        for r in RESOURCES:
            resources[r] += production[r]

        # Play at most one knight from hand that existed at start of turn.
        playable_knights = knight_hand
        played_knight = False
        if playable_knights >= 1:
            knight_hand -= 1
            knights_played += 1
            played_knight = True

        built_roads = []
        built_settlements = []
        built_cities = []
        dev_bought_this_turn = 0

        while True:
            acted = False

            city_v = choose_best_city(board, settlements_prev_turn, settlements_owned, cities_owned, resources)
            if city_v is not None:
                spend_cost(resources, "city")
                settlements_owned.remove(city_v)
                cities_owned.add(city_v)
                built_cities.append(city_v)
                acted = True

            if acted:
                continue

            settle_v = choose_best_settlement(board, roads_owned, settlements_owned, cities_owned, resources)
            if settle_v is not None:
                spend_cost(resources, "settlement")
                settlements_owned.add(settle_v)
                built_settlements.append(settle_v)
                acted = True

            if acted:
                continue

            road_e = choose_best_road(
                board,
                roads_owned,
                settlements_owned,
                cities_owned,
                resources,
                new_roads_built_total,
                max_new_roads,
            )
            if road_e is not None:
                spend_cost(resources, "road")
                roads_owned.add(road_e)
                built_roads.append(road_e)
                new_roads_built_total += 1
                acted = True

            if acted:
                continue

            if dev_cards_bought_total < max_dev_cards_total and can_afford(resources, "dev_card"):
                spend_cost(resources, "dev_card")
                knight_hand += 1
                dev_cards_bought_total += 1
                dev_bought_this_turn += 1
                acted = True

            if not acted:
                break

        if knights_played >= 3:
            largest_army_active = True

        vp_end = vp_value(settlements_owned, cities_owned, largest_army_active)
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
                "resources_end": deepcopy(resources),
                "knight_hand_end": knight_hand,
                "knights_played_end": knights_played,
                "largest_army_end": largest_army_active,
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
        "roads_owned": roads_owned,
        "settlements_owned": settlements_owned,
        "cities_owned": cities_owned,
        "dev_cards_bought_total": dev_cards_bought_total,
        "knights_played": knights_played,
        "largest_army_active": largest_army_active,
    }


def report_greedy_solution(board, initial_state, result):
    print("\n============================")
    print("Greedy Catan Simulation")
    print("============================")
    print("Solver status: GREEDY_POLICY")
    print(f"Target VP: {result['target_vp']}")
    print(f"Max turns: {result['t_max']}")
    print("Bank trades enabled: False")
    print(f"Production scale per decision turn: x{PRODUCTION_SCALE:.1f}")
    print(f"First turn reaching target VP: {result['finish_turn']}")

    for row in result["history"]:
        t = row["turn"]
        print(f"\n Turn: {t}\n")

        built_roads = row["built_roads"]
        old_roads = row["old_roads"]
        old_settlements = row["old_settlements"]
        old_cities = row["old_cities"]

        if built_roads:
            road_text = ", ".join(f"edge {e} {board['endpoints'][e]}" for e in built_roads)
        else:
            road_text = "none"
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
        if built_settlements:
            settlement_text = ", ".join(
                f"vertex {v}, hexes {board['adjHex'][v]}, "
                f"resources {[board['hex_resource'][h] for h in board['adjHex'][v]]}, "
                f"tokens {[board['hex_number'][h] for h in board['adjHex'][v]]}"
                for v in built_settlements
            )
        else:
            settlement_text = "none"
        print(f"  Build settlements: {settlement_text}")

        built_cities = row["built_cities"]
        if built_cities:
            city_text = ", ".join(
                f"vertex {v}, hexes {board['adjHex'][v]}, "
                f"resources {[board['hex_resource'][h] for h in board['adjHex'][v]]}, "
                f"tokens {[board['hex_number'][h] for h in board['adjHex'][v]]}"
                for v in built_cities
            )
        else:
            city_text = "none"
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


def greedy_result_row(board_seed, result):
    last_vp = result["history"][-1]["vp_end"] if result["history"] else 0.0
    return {
        "board_seed": board_seed,
        "finish_turn": result["finish_turn"] if result["finish_turn"] is not None else "",
        "reached_target": int(result["finish_turn"] is not None),
        "turns_simulated": len(result["history"]),
        "final_vp": f"{last_vp:.4f}",
        "total_dev_cards": result["dev_cards_bought_total"],
        "total_knights_played": result["knights_played"],
        "largest_army": int(result["largest_army_active"]),
    }


def run_batch_greedy(
    board_seed_start=120,
    board_seed_end=129,
    target_vp=10,
    t_max=100,
    max_new_roads=2,
    max_dev_cards_total=3,
    out_dir=None,
):
    if out_dir is None:
        out_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(out_dir, exist_ok=True)

    rows = []
    for seed in range(board_seed_start, board_seed_end + 1):
        board, initial_state = build_seeded_random_board_with_strong_start(seed=seed, max_attempts=2000)
        result = simulate_greedy(
            board=board,
            initial_state=initial_state,
            target_vp=target_vp,
            t_max=t_max,
            max_new_roads=max_new_roads,
            max_dev_cards_total=max_dev_cards_total,
        )
        rows.append(greedy_result_row(seed, result))

    csv_path = os.path.join(out_dir, "greedy_seed_120_129.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "board_seed",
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

    config = {
        "board_seed_start": board_seed_start,
        "board_seed_end": board_seed_end,
        "target_vp": target_vp,
        "t_max": t_max,
        "max_new_roads": max_new_roads,
        "max_dev_cards_total": max_dev_cards_total,
        "output_csv": os.path.basename(csv_path),
    }
    meta_path = os.path.join(out_dir, "greedy_seed_120_129_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    return csv_path, meta_path


def main():
    csv_path, meta_path = run_batch_greedy(
        board_seed_start=120,
        board_seed_end=129,
        target_vp=10,
        t_max=100,
        max_new_roads=2,
        max_dev_cards_total=3,
    )
    print(f"Wrote greedy batch results: {csv_path}")
    print(f"Wrote greedy batch metadata: {meta_path}")


if __name__ == "__main__":
    main()
