"""
Catan MILP Project - Full Single-Player Model on a Standard 19-Hex Board using Gurobi

Included features
-----------------
- Time-indexed MILP with resource balance across turns
- Legal Catan build costs
- Roads, settlements, and cities
- Settlements must be built on owned roads
- Settlements obey the distance rule (no adjacent occupied intersections)
- Cities can only be built where a settlement currently exists
- One structure per location (upgrading to a city removes the settlement)
- Road connectivity: each new road must connect to the existing owned network
- Dev cards modeled for Largest Army (all dev cards are knights)
- Expected-value resource production based on Catan number-token probabilities:
    * settlement touching a hex of resource r with token n => +P(roll=n) of resource r per turn
    * city touching a hex of resource r with token n => +2*P(roll=n) of resource r per turn
- Optional 4-for-1 bank trading
- Objective: minimize the turn where the VP target is first reached

Board used here
---------------
Standard 19-hex board with radius 2 in axial coordinates.
Resource multiset used:
    4 wheat, 4 wood, 4 sheep, 3 ore, 3 brick, 1 desert
Fixed number tokens are assigned to specific hex IDs for this board.
Expected production uses two-dice probabilities.

Turn timing
-----------
Within each turn:
    1) collect production from structures that existed at end of previous turn
    2) optionally trade with bank (4-for-1)
    3) spend resources on builds during the turn
    4) update owned roads / settlements / cities to end-of-turn state
So a structure built on turn t does not produce until turn t+1.

Run:
    python catan_full_19hex_gurobi.py
"""

from collections import defaultdict, deque
import csv
import json
import math
import os
import random
import gurobipy as gp
from gurobipy import GRB


# ============================================================
# Basic constants
# ============================================================

RESOURCES = ["wood", "brick", "wheat", "sheep", "ore"]
ALL_HEX_TYPES = RESOURCES + ["desert"]

COST = {
    "road": {"wood": 1, "brick": 1, "wheat": 0, "sheep": 0, "ore": 0},
    "settlement": {"wood": 1, "brick": 1, "wheat": 1, "sheep": 1, "ore": 0},
    "city": {"wood": 0, "brick": 0, "wheat": 2, "sheep": 0, "ore": 3},
    "dev_card": {"wood": 0, "brick": 0, "wheat": 1, "sheep": 1, "ore": 1},
}

DICE_WAYS = {
    2: 1,
    3: 2,
    4: 3,
    5: 4,
    6: 5,
    8: 5,
    9: 4,
    10: 3,
    11: 2,
    12: 1,
}
DICE_PROB = {n: DICE_WAYS[n] / 36.0 for n in DICE_WAYS}

# Expected-roll multiplier per decision turn.
# Set to 4.0 to approximate a 4-player table where ~4 rolls occur between your turns.
PRODUCTION_SCALE = 4.0

# One fixed 19-hex assignment. Easy to change later.
# Axial coordinate order is generated in build_standard_catan_board().
STANDARD_RESOURCE_LIST = [
    "wheat", "wood", "sheep", "ore", "brick",
    "wood", "sheep", "wheat", "brick", "desert",
    "ore", "sheep", "wood", "wheat", "brick",
    "wood", "sheep", "wheat", "ore",
]

# Fixed number-token assignment (same axial order as STANDARD_RESOURCE_LIST).
# Use None for desert.
STANDARD_NUMBER_LIST = [
    5, 2, 6, 3, 8,
    10, 9, 12, 11, None,
    4, 8, 10, 9, 4,
    5, 11, 6, 3,
]

# Standard randomization multisets
RESOURCE_MULTISET = (
    ["wheat"] * 4
    + ["wood"] * 4
    + ["sheep"] * 4
    + ["ore"] * 3
    + ["brick"] * 3
    + ["desert"] * 1
)
NUMBER_TOKEN_MULTISET = [2, 3, 3, 4, 4, 5, 5, 6, 6, 8, 8, 9, 9, 10, 10, 11, 11, 12]


# ============================================================
# Standard 19-hex board construction
# ============================================================


def _canonical_vertex(pt, precision=6):
    return (round(pt[0], precision), round(pt[1], precision))


def token_probability(token):
    if token is None:
        return 0.0
    return DICE_PROB.get(token, 0.0)


def build_standard_catan_board(resource_list=None, number_list=None):
    """
    Build the standard radius-2 hex board (19 hexes) combinatorially.

    Returns a dictionary containing:
        H: list of hex IDs
        V: list of vertex IDs
        E: list of edge IDs
        hex_resource: dict[h] -> resource type
        hex_number: dict[h] -> number token (None for desert)
        hex_prob: dict[h] -> probability of that token on 2d6
        hex_axial: dict[h] -> (q, r)
        adjHex[v]: list of hexes touching vertex v
        adjEdge[v]: list of incident edges at vertex v
        endpoints[e]: tuple (u, v)
        adjVertex[e]: same as endpoints[e]
        adjHexEdge[e]: list of hexes touching edge e
        vertex_neighbors[v]: list of adjacent vertices
        hex_vertices[h]: boundary vertices of hex h in cyclic order
    """
    if resource_list is None:
        resource_list = STANDARD_RESOURCE_LIST
    if number_list is None:
        number_list = STANDARD_NUMBER_LIST

    if len(resource_list) != 19:
        raise ValueError("resource_list must have length 19 for the standard board.")
    if len(number_list) != 19:
        raise ValueError("number_list must have length 19 for the standard board.")

    radius = 2
    axial_positions = []
    for q in range(-radius, radius + 1):
        for r in range(-radius, radius + 1):
            s = -q - r
            if max(abs(q), abs(r), abs(s)) <= radius:
                axial_positions.append((q, r))
    axial_positions = sorted(axial_positions)

    H = list(range(len(axial_positions)))
    hex_axial = {h: axial_positions[h] for h in H}
    hex_resource = {h: resource_list[h] for h in H}
    hex_number = {h: number_list[h] for h in H}

    for h in H:
        token = hex_number[h]
        if hex_resource[h] == "desert":
            if token is not None:
                raise ValueError(f"Desert hex {h} must have token None, got {token}.")
        else:
            if token not in DICE_WAYS:
                raise ValueError(f"Non-desert hex {h} must use a Catan token in {sorted(DICE_WAYS.keys())}, got {token}.")

    size = 1.0
    sqrt3 = math.sqrt(3)

    def axial_to_xy(q, r):
        x = size * sqrt3 * (q + r / 2)
        y = size * 1.5 * r
        return x, y

    def hex_corners(center_x, center_y):
        corners = []
        for k in range(6):
            angle_deg = 60 * k - 30
            angle_rad = math.radians(angle_deg)
            corners.append((center_x + size * math.cos(angle_rad), center_y + size * math.sin(angle_rad)))
        return corners

    vertex_map = {}
    vertex_xy_list = []
    hex_vertices = {}

    for h in H:
        cx, cy = axial_to_xy(*hex_axial[h])
        corners = hex_corners(cx, cy)
        vids = []
        for pt in corners:
            key = _canonical_vertex(pt)
            if key not in vertex_map:
                vertex_map[key] = len(vertex_map)
                vertex_xy_list.append(key)
            vids.append(vertex_map[key])
        hex_vertices[h] = vids

    V = list(range(len(vertex_xy_list)))

    edge_map = {}
    edge_hexes = defaultdict(list)
    hex_edges = {}
    for h in H:
        vs = hex_vertices[h]
        local_edges = []
        for i in range(6):
            u = vs[i]
            v = vs[(i + 1) % 6]
            key = tuple(sorted((u, v)))
            if key not in edge_map:
                edge_map[key] = len(edge_map)
            e = edge_map[key]
            edge_hexes[e].append(h)
            local_edges.append(e)
        hex_edges[h] = local_edges

    E = list(range(len(edge_map)))
    endpoints = {e: edge for edge, e in edge_map.items()}
    adjVertex = {e: endpoints[e] for e in E}
    adjHexEdge = {e: sorted(edge_hexes[e]) for e in E}

    adjHex = {v: [] for v in V}
    adjEdge = {v: [] for v in V}
    vertex_neighbors = {v: set() for v in V}

    for h in H:
        for v in hex_vertices[h]:
            adjHex[v].append(h)

    for e in E:
        u, v = endpoints[e]
        adjEdge[u].append(e)
        adjEdge[v].append(e)
        vertex_neighbors[u].add(v)
        vertex_neighbors[v].add(u)

    return {
        "H": H,
        "V": V,
        "E": E,
        "hex_resource": hex_resource,
        "hex_number": hex_number,
        "hex_prob": {h: token_probability(hex_number[h]) for h in H},
        "hex_axial": hex_axial,
        "hex_vertices": hex_vertices,
        "hex_edges": hex_edges,
        "adjHex": {v: sorted(adjHex[v]) for v in V},
        "adjEdge": {v: sorted(adjEdge[v]) for v in V},
        "endpoints": endpoints,
        "adjVertex": adjVertex,
        "adjHexEdge": {e: sorted(adjHexEdge[e]) for e in E},
        "vertex_neighbors": {v: sorted(list(vertex_neighbors[v])) for v in V},
        "vertex_xy": {v: vertex_xy_list[v] for v in V},
    }


def sample_random_hex_assignments(rng):
    """
    Sample a random 19-hex assignment from the standard resource/token multisets.
    Returns (resource_list, number_list) in board axial-order.
    """
    resource_list = list(RESOURCE_MULTISET)
    rng.shuffle(resource_list)

    token_pool = list(NUMBER_TOKEN_MULTISET)
    rng.shuffle(token_pool)

    number_list = []
    token_idx = 0
    for resource in resource_list:
        if resource == "desert":
            number_list.append(None)
        else:
            number_list.append(token_pool[token_idx])
            token_idx += 1

    if token_idx != len(token_pool):
        raise RuntimeError("Random token assignment did not consume all non-desert tokens.")
    return resource_list, number_list


def build_seeded_random_board_with_strong_start(seed=0, max_attempts=1000):
    """
    Rejection-sample random board assignments until two legal starting settlements
    are found that cover all five resources.
    """
    rng = random.Random(seed)
    last_error = None

    for attempt in range(1, max_attempts + 1):
        resource_list, number_list = sample_random_hex_assignments(rng)
        board = build_standard_catan_board(resource_list=resource_list, number_list=number_list)
        try:
            initial_state = choose_strong_initial_state(board)
        except RuntimeError as exc:
            last_error = exc
            continue

        board["generation_meta"] = {
            "mode": "random",
            "seed": seed,
            "attempt": attempt,
            "resource_list": list(resource_list),
            "number_list": list(number_list),
        }
        return board, initial_state

    raise RuntimeError(
        f"Could not generate a random board with a legal all-5-resource starting pair "
        f"within {max_attempts} attempts (seed={seed}). Last error: {last_error}"
    )


# ============================================================
# Initial state selection
# ============================================================


def choose_strong_initial_state(board):
    """
    Choose two legal starting settlements so that together they touch all five resources.

    Desired property:
    - each chosen vertex touches exactly 3 non-desert hexes
    - the union of resource types across the two vertices contains all 5 resources
    - the two vertices are not adjacent (respecting the distance rule)
    - among all such feasible pairs, choose the one with maximum combined
      expected yield per decision-turn

    For each chosen settlement, pick one incident road for the initial road network.
    """
    V = board["V"]
    adjHex = board["adjHex"]
    adjEdge = board["adjEdge"]
    vertex_neighbors = board["vertex_neighbors"]
    hex_resource = board["hex_resource"]
    hex_prob = board["hex_prob"]

    candidates = []
    for v in V:
        non_desert_hexes = [h for h in adjHex[v] if hex_resource[h] != "desert"]
        resources = [hex_resource[h] for h in non_desert_hexes]
        if len(resources) == 3:
            # Settlement expected total is the sum of adjacent token probabilities.
            # Multiply by PRODUCTION_SCALE to express it in per-decision-turn units.
            expected_total = PRODUCTION_SCALE * sum(hex_prob[h] for h in non_desert_hexes)
            candidates.append((v, set(resources), expected_total))

    best_pair = None
    best_pair_yield = -1.0
    tol = 1e-12
    for i in range(len(candidates)):
        v1, s1, y1 = candidates[i]
        for j in range(i + 1, len(candidates)):
            v2, s2, y2 = candidates[j]
            if v2 in vertex_neighbors[v1]:
                continue
            union = s1 | s2
            if len(union) == 5:
                pair_yield = y1 + y2
                pair_key = tuple(sorted((v1, v2)))
                best_key = tuple(sorted(best_pair)) if best_pair is not None else None
                if pair_yield > best_pair_yield + tol:
                    best_pair = (v1, v2)
                    best_pair_yield = pair_yield
                elif abs(pair_yield - best_pair_yield) <= tol:
                    # Deterministic tiebreak.
                    if best_key is None or pair_key < best_key:
                        best_pair = (v1, v2)

    if best_pair is None:
        raise RuntimeError("Could not find two legal starting settlements whose combined resources cover all five resource types.")

    v1, v2 = best_pair
    initial_settlements = {v1: 1, v2: 1}
    initial_cities = {}

    # Pick distinct incident roads if possible.
    initial_roads = {adjEdge[v1][0]: 1}
    road2 = None
    for e in adjEdge[v2]:
        if e not in initial_roads:
            road2 = e
            break
    if road2 is None:
        road2 = adjEdge[v2][0]
    initial_roads[road2] = 1

    return {
        "initial_settlements": initial_settlements,
        "initial_cities": initial_cities,
        "initial_roads": initial_roads,
        "initial_resources": {r: 0.0 for r in RESOURCES},
    }


# ============================================================
# Model builder
# ============================================================


def build_full_catan_model(
    T=5,
    target_vp=4,
    board=None,
    initial_state=None,
    allow_bank_trades=True,
    optimize_finish_turn=True,
    production_scale=PRODUCTION_SCALE,
):
    """Build the full single-player Catan MILP on the standard 19-hex board."""
    if board is None:
        board = build_standard_catan_board()
    if initial_state is None:
        initial_state = choose_strong_initial_state(board)

    H = board["H"]
    V = board["V"]
    E = board["E"]
    adjHex = board["adjHex"]
    adjEdge = board["adjEdge"]
    endpoints = board["endpoints"]
    vertex_neighbors = board["vertex_neighbors"]
    hex_resource = board["hex_resource"]
    hex_prob = board["hex_prob"]
    directed_arcs = []
    arc_edge = {}
    in_arcs = {v: [] for v in V}
    out_arcs = {v: [] for v in V}
    for e in E:
        u, v = endpoints[e]
        directed_arcs.append((u, v))
        directed_arcs.append((v, u))
        arc_edge[(u, v)] = e
        arc_edge[(v, u)] = e
        out_arcs[u].append((u, v))
        out_arcs[v].append((v, u))
        in_arcs[v].append((u, v))
        in_arcs[u].append((v, u))

    expected_resource_yield = {}
    for v in V:
        for r in RESOURCES:
            expected_resource_yield[v, r] = sum(
                hex_prob[h] for h in adjHex[v] if hex_resource[h] == r
            )

    init_sett = initial_state.get("initial_settlements", {})
    init_city = initial_state.get("initial_cities", {})
    init_road = initial_state.get("initial_roads", {})
    init_res = initial_state.get("initial_resources", {r: 0.0 for r in RESOURCES})

    turns = range(1, T + 1)
    turns0 = range(0, T + 1)

    model = gp.Model("Catan_Full_19Hex_SinglePlayer")

    # --------------------------------------------------------
    # Action variables
    # --------------------------------------------------------
    x_road = model.addVars(E, turns, vtype=GRB.BINARY, name="x_road")
    x_settle = model.addVars(V, turns, vtype=GRB.BINARY, name="x_settle")
    x_city = model.addVars(V, turns, vtype=GRB.BINARY, name="x_city")
    # Dev-card simplification for Largest Army: every dev card is a knight.
    x_dev_buy = model.addVars(turns, vtype=GRB.INTEGER, lb=0, name="x_dev_buy")
    x_knight_play = model.addVars(turns, vtype=GRB.BINARY, name="x_knight_play")
    road_endpoint_active = model.addVars(V, turns, vtype=GRB.BINARY, name="road_endpoint_active")
    road_flow = model.addVars(directed_arcs, turns, vtype=GRB.CONTINUOUS, lb=0.0, name="road_flow")
    road_source = model.addVars(V, turns, vtype=GRB.CONTINUOUS, lb=0.0, name="road_source")

    # Optional 4:1 bank trades.
    # trade_out[give, get, t] = number of 4-for-1 trades of type give -> get on turn t
    if allow_bank_trades:
        trade_out = model.addVars(
            [(rg, rr, t) for rg in RESOURCES for rr in RESOURCES if rg != rr for t in turns],
            vtype=GRB.INTEGER,
            lb=0,
            name="trade_out",
        )
    else:
        trade_out = {}

    # --------------------------------------------------------
    # State variables
    # --------------------------------------------------------
    road_owned = model.addVars(E, turns0, vtype=GRB.BINARY, name="road_owned")
    settle_owned = model.addVars(V, turns0, vtype=GRB.BINARY, name="settle_owned")
    city_owned = model.addVars(V, turns0, vtype=GRB.BINARY, name="city_owned")
    occ = model.addVars(V, turns0, vtype=GRB.BINARY, name="occupied")

    R = model.addVars(RESOURCES, turns0, vtype=GRB.CONTINUOUS, lb=0.0, name="R")
    prod = model.addVars(RESOURCES, turns, vtype=GRB.CONTINUOUS, lb=0.0, name="prod")
    knight_hand = model.addVars(turns0, vtype=GRB.INTEGER, lb=0, name="knight_hand")
    knights_played = model.addVars(turns0, vtype=GRB.INTEGER, lb=0, name="knights_played")
    largest_army = model.addVars(turns0, vtype=GRB.BINARY, name="largest_army")
    VP = model.addVars(turns0, vtype=GRB.CONTINUOUS, lb=0.0, name="VP")
    if optimize_finish_turn:
        finish = model.addVars(turns, vtype=GRB.BINARY, name="finish")
    else:
        finish = {}

    # --------------------------------------------------------
    # Initial conditions
    # --------------------------------------------------------
    for e in E:
        model.addConstr(road_owned[e, 0] == int(init_road.get(e, 0)), name=f"init_road_{e}")

    for v in V:
        model.addConstr(settle_owned[v, 0] == int(init_sett.get(v, 0)), name=f"init_settle_{v}")
        model.addConstr(city_owned[v, 0] == int(init_city.get(v, 0)), name=f"init_city_{v}")
        model.addConstr(occ[v, 0] == int(init_sett.get(v, 0) + init_city.get(v, 0)), name=f"init_occ_{v}")
        model.addConstr(settle_owned[v, 0] + city_owned[v, 0] <= 1, name=f"init_one_structure_{v}")

    for r in RESOURCES:
        model.addConstr(R[r, 0] == float(init_res.get(r, 0.0)), name=f"init_resource_{r}")

    model.addConstr(knight_hand[0] == 0, name="init_knight_hand")
    model.addConstr(knights_played[0] == 0, name="init_knights_played")
    model.addConstr(largest_army[0] == 0, name="init_largest_army")

    model.addConstr(
        VP[0] == gp.quicksum(settle_owned[v, 0] + 2 * city_owned[v, 0] for v in V) + 2 * largest_army[0],
        name="init_vp",
    )

    for v in V:
        for w in vertex_neighbors[v]:
            if v < w:
                model.addConstr(occ[v, 0] + occ[w, 0] <= 1, name=f"init_distance_{v}_{w}")

    # --------------------------------------------------------
    # State transitions
    # --------------------------------------------------------
    for t in turns:
        for e in E:
            model.addConstr(road_owned[e, t] == road_owned[e, t - 1] + x_road[e, t], name=f"road_transition_{e}_{t}")

        for v in V:
            model.addConstr(
                settle_owned[v, t] == settle_owned[v, t - 1] + x_settle[v, t] - x_city[v, t],
                name=f"settle_transition_{v}_{t}",
            )
            model.addConstr(city_owned[v, t] == city_owned[v, t - 1] + x_city[v, t], name=f"city_transition_{v}_{t}")
            model.addConstr(occ[v, t] == settle_owned[v, t] + city_owned[v, t], name=f"occ_definition_{v}_{t}")
            model.addConstr(settle_owned[v, t] + city_owned[v, t] <= 1, name=f"one_structure_{v}_{t}")

        model.addConstr(knight_hand[t] == knight_hand[t - 1] + x_dev_buy[t] - x_knight_play[t], name=f"knight_hand_{t}")
        model.addConstr(knights_played[t] == knights_played[t - 1] + x_knight_play[t], name=f"knights_played_{t}")
        model.addConstr(x_knight_play[t] <= knight_hand[t - 1], name=f"play_owned_knight_{t}")
        # With no opponents, Largest Army is equivalent to having played at least 3 knights.
        model.addConstr(knights_played[t] >= 3 * largest_army[t], name=f"largest_army_lb_{t}")
        model.addConstr(knights_played[t] <= 2 + T * largest_army[t], name=f"largest_army_ub_{t}")
        model.addConstr(largest_army[t] >= largest_army[t - 1], name=f"largest_army_monotone_{t}")

        model.addConstr(
            VP[t] == gp.quicksum(settle_owned[v, t] + 2 * city_owned[v, t] for v in V) + 2 * largest_army[t],
            name=f"vp_{t}",
        )

    # --------------------------------------------------------
    # Build at most once per location
    # --------------------------------------------------------
    for e in E:
        model.addConstr(gp.quicksum(x_road[e, t] for t in turns) <= 1 - int(init_road.get(e, 0)), name=f"road_once_{e}")

    for v in V:
        model.addConstr(
            gp.quicksum(x_settle[v, t] for t in turns) <= 1 - int(init_sett.get(v, 0)) - int(init_city.get(v, 0)),
            name=f"settle_once_{v}",
        )
        model.addConstr(gp.quicksum(x_city[v, t] for t in turns) <= 1 - int(init_city.get(v, 0)), name=f"city_once_{v}")

    # --------------------------------------------------------
    # Legal city upgrades
    # --------------------------------------------------------
    for v in V:
        for t in turns:
            model.addConstr(x_city[v, t] <= settle_owned[v, t - 1], name=f"city_requires_settlement_{v}_{t}")

    # --------------------------------------------------------
    # Settlement legality
    # --------------------------------------------------------
    for v in V:
        for t in turns:
            model.addConstr(x_settle[v, t] <= 1 - occ[v, t - 1], name=f"settle_empty_{v}_{t}")
            # Distance rule is pairwise per adjacent vertex.
            # Using end-of-turn occupancy blocks both:
            #   1) building next to an existing structure
            #   2) building two adjacent settlements on the same turn
            for w in vertex_neighbors[v]:
                model.addConstr(
                    x_settle[v, t] + occ[w, t] <= 1,
                    name=f"distance_rule_{v}_{w}_{t}",
                )
            # Allow connecting road to be built on same turn.
            model.addConstr(
                x_settle[v, t] <= gp.quicksum(road_owned[e, t] for e in adjEdge[v]),
                name=f"settlement_requires_road_{v}_{t}",
            )

    # --------------------------------------------------------
    # Road connectivity with same-turn chaining (no sub-turn indexing)
    # --------------------------------------------------------
    # Every endpoint touched by a newly built road must be reachable from
    # the prior-turn owned network through old roads and/or roads built now.
    flow_cap = len(V)
    for t in turns:
        for v in V:
            if adjEdge[v]:
                model.addConstr(
                    road_endpoint_active[v, t] <= gp.quicksum(x_road[e, t] for e in adjEdge[v]),
                    name=f"road_endpoint_upper_{v}_{t}",
                )
                for e in adjEdge[v]:
                    model.addConstr(
                        road_endpoint_active[v, t] >= x_road[e, t],
                        name=f"road_endpoint_lower_{v}_{e}_{t}",
                    )
            else:
                model.addConstr(road_endpoint_active[v, t] == 0, name=f"road_endpoint_isolated_{v}_{t}")

            prior_anchor = (
                settle_owned[v, t - 1]
                + city_owned[v, t - 1]
                + gp.quicksum(road_owned[e, t - 1] for e in adjEdge[v])
            )
            model.addConstr(
                road_source[v, t] <= flow_cap * prior_anchor,
                name=f"road_source_anchor_{v}_{t}",
            )

        for (u, v) in directed_arcs:
            e = arc_edge[(u, v)]
            model.addConstr(
                road_flow[u, v, t] <= flow_cap * (road_owned[e, t - 1] + x_road[e, t]),
                name=f"road_flow_cap_{u}_{v}_{t}",
            )

        for v in V:
            model.addConstr(
                gp.quicksum(road_flow[a_u, a_v, t] for (a_u, a_v) in in_arcs[v]) + road_source[v, t]
                == gp.quicksum(road_flow[a_u, a_v, t] for (a_u, a_v) in out_arcs[v]) + road_endpoint_active[v, t],
                name=f"road_flow_balance_{v}_{t}",
            )

    # --------------------------------------------------------
    # Production
    # --------------------------------------------------------
    for t in turns:
        for r in RESOURCES:
            terms = []
            for v in V:
                expected_r = production_scale * expected_resource_yield[v, r]
                if expected_r > 0:
                    terms.append(expected_r * settle_owned[v, t - 1])
                    terms.append(2 * expected_r * city_owned[v, t - 1])
            model.addConstr(prod[r, t] == gp.quicksum(terms) if terms else 0.0, name=f"prod_{r}_{t}")

    # --------------------------------------------------------
    # Resource balances with optional bank trades
    # --------------------------------------------------------
    for t in turns:
        for r in RESOURCES:
            build_spend = (
                COST["road"][r] * gp.quicksum(x_road[e, t] for e in E)
                + COST["settlement"][r] * gp.quicksum(x_settle[v, t] for v in V)
                + COST["city"][r] * gp.quicksum(x_city[v, t] for v in V)
                + COST["dev_card"][r] * x_dev_buy[t]
            )

            if allow_bank_trades:
                bank_out = 4 * gp.quicksum(trade_out[r, rr, t] for rr in RESOURCES if rr != r)
                bank_in = gp.quicksum(trade_out[rg, r, t] for rg in RESOURCES if rg != r)
            else:
                bank_out = 0
                bank_in = 0

            model.addConstr(
                R[r, t] == R[r, t - 1] + prod[r, t] + bank_in - bank_out - build_spend,
                name=f"resource_balance_{r}_{t}",
            )

    model.addConstr(VP[T] >= target_vp, name="target_by_horizon")
    # --------------------------------------------------------
    # Objective
    # --------------------------------------------------------
    if optimize_finish_turn:
        model.addConstr(gp.quicksum(finish[t] for t in turns) == 1, name="choose_finish")
        for t in turns:
            model.addConstr(VP[t] >= target_vp * finish[t], name=f"finish_target_{t}")
        model.setObjective(gp.quicksum(t * finish[t] for t in turns), GRB.MINIMIZE)
    else:
        # Feasibility mode: find any plan that reaches target by horizon T.
        model.setObjective(0.0, GRB.MINIMIZE)

    vars_dict = {
        "board": board,
        "initial_state": initial_state,
        "T": T,
        "target_vp": target_vp,
        "allow_bank_trades": allow_bank_trades,
        "optimize_finish_turn": optimize_finish_turn,
        "production_scale": production_scale,
        "x_road": x_road,
        "x_settle": x_settle,
        "x_city": x_city,
        "x_dev_buy": x_dev_buy,
        "x_knight_play": x_knight_play,
        "road_endpoint_active": road_endpoint_active,
        "road_flow": road_flow,
        "road_source": road_source,
        "trade_out": trade_out,
        "road_owned": road_owned,
        "settle_owned": settle_owned,
        "city_owned": city_owned,
        "occ": occ,
        "R": R,
        "prod": prod,
        "knight_hand": knight_hand,
        "knights_played": knights_played,
        "largest_army": largest_army,
        "VP": VP,
        "finish": finish,
        "turns": list(turns),
        "turns0": list(turns0),
    }
    return model, vars_dict


# ============================================================
# Reporting helpers
# ============================================================


def print_board_summary(board, initial_state):
    print("\n============================")
    print("Standard 19-Hex Board Summary")
    print("============================")
    generation_meta = board.get("generation_meta", {})
    if generation_meta:
        print(f"Board mode: {generation_meta.get('mode', 'unknown')}")
        if generation_meta.get("mode") == "random":
            print(f"Random seed: {generation_meta.get('seed')}")
            print(f"Map attempts before valid start: {generation_meta.get('attempt')}")
    print(f"Production scale per decision turn: x{PRODUCTION_SCALE:.1f}")
    print("Hex resources by hex id and axial coordinate:")
    for h in board["H"]:
        token = board["hex_number"][h]
        token_text = token if token is not None else "-"
        print(
            f"  Hex {h:2d} at {board['hex_axial'][h]}: "
            f"{board['hex_resource'][h]}, token {token_text}, p={board['hex_prob'][h]:.4f}"
        )

    init_setts = sorted(initial_state.get("initial_settlements", {}).keys())
    print("\nInitial settlements:")
    for v in init_setts:
        touching = board["adjHex"][v]
        resource_list = [board["hex_resource"][h] for h in touching]
        token_list = [board["hex_number"][h] for h in touching]
        expected_total = sum(board["hex_prob"][h] for h in touching if board["hex_resource"][h] != "desert")
        print(
            f"  Vertex {v}: hexes {touching}, resources {resource_list}, "
            f"tokens {token_list}, total expected yield/decision-turn {(PRODUCTION_SCALE * expected_total):.4f}"
        )

    init_roads = sorted(initial_state.get("initial_roads", {}).keys())
    print("Initial roads:")
    if init_roads:
        for e in init_roads:
            print(f"  edge {e} {board['endpoints'][e]}")
    else:
        print("  none")


def road_connection_sources(board, road_owned, settle_owned, city_owned, e, t):
    """
    For a road built on turn t, list the prior-turn owned objects that legalize it.
    """
    u, v = board["endpoints"][e]
    adjacent_edges = sorted(list((set(board["adjEdge"][u]) | set(board["adjEdge"][v])) - {e}))

    touching_roads = [e2 for e2 in adjacent_edges if road_owned[e2, t - 1].X > 0.5]
    touching_structures = []

    for vv in (u, v):
        if city_owned[vv, t - 1].X > 0.5:
            touching_structures.append(f"vertex {vv} (city)")
        elif settle_owned[vv, t - 1].X > 0.5:
            touching_structures.append(f"vertex {vv} (settlement)")

    return touching_roads, touching_structures


def prior_network_anchor_vertices(board, road_owned, settle_owned, city_owned, t):
    anchors = set()
    for v in board["V"]:
        has_structure = settle_owned[v, t - 1].X > 0.5 or city_owned[v, t - 1].X > 0.5
        has_old_road = any(road_owned[e, t - 1].X > 0.5 for e in board["adjEdge"][v])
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


def configure_solver_params(
    model,
    output_flag=0,
    time_limit_sec=600,
    mip_gap=0.05,
    mip_focus=1,
    solution_limit=None,
):
    model.Params.OutputFlag = int(output_flag)
    if time_limit_sec is not None:
        model.Params.TimeLimit = float(time_limit_sec)
    if mip_gap is not None:
        model.Params.MIPGap = float(mip_gap)
    if mip_focus is not None:
        model.Params.MIPFocus = int(mip_focus)
    if solution_limit is not None:
        model.Params.SolutionLimit = int(solution_limit)


def has_feasible_solution(model):
    return model.SolCount > 0


def status_name(status_code):
    status_map = {}
    for attr_name in [
        "LOADED",
        "OPTIMAL",
        "INFEASIBLE",
        "INF_OR_UNBD",
        "UNBOUNDED",
        "CUTOFF",
        "ITERATION_LIMIT",
        "NODE_LIMIT",
        "TIME_LIMIT",
        "SOLUTION_LIMIT",
        "INTERRUPTED",
        "NUMERIC",
        "SUBOPTIMAL",
        "INPROGRESS",
        "USER_OBJ_LIMIT",
        "WORK_LIMIT",
        "MEM_LIMIT",
    ]:
        code = getattr(GRB, attr_name, None)
        if code is not None:
            status_map[code] = attr_name
    return status_map.get(status_code, f"STATUS_{status_code}")


def solve_and_report(model, vars_dict, solver_params=None, optimize_now=True):
    if solver_params is None:
        solver_params = {}
    configure_solver_params(model, **solver_params)
    if optimize_now:
        model.optimize()

    if model.Status == GRB.INFEASIBLE:
        print("Model status: INFEASIBLE")
        model.computeIIS()
        model.write("catan_full_19hex_infeasible.ilp")
        print("Wrote IIS file: catan_full_19hex_infeasible.ilp")
        return

    if not has_feasible_solution(model):
        print(f"Solver ended with status {status_name(model.Status)} and no feasible solution.")
        return

    board = vars_dict["board"]
    turns = vars_dict["turns"]
    T = vars_dict["T"]
    target_vp = vars_dict["target_vp"]
    allow_bank_trades = vars_dict["allow_bank_trades"]
    optimize_finish_turn = vars_dict.get("optimize_finish_turn", True)
    production_scale = vars_dict.get("production_scale", PRODUCTION_SCALE)

    x_road = vars_dict["x_road"]
    x_settle = vars_dict["x_settle"]
    x_city = vars_dict["x_city"]
    x_dev_buy = vars_dict["x_dev_buy"]
    x_knight_play = vars_dict["x_knight_play"]
    trade_out = vars_dict["trade_out"]
    road_owned = vars_dict["road_owned"]
    settle_owned = vars_dict["settle_owned"]
    city_owned = vars_dict["city_owned"]
    R = vars_dict["R"]
    prod = vars_dict["prod"]
    knight_hand = vars_dict["knight_hand"]
    knights_played = vars_dict["knights_played"]
    largest_army = vars_dict["largest_army"]
    VP = vars_dict["VP"]
    finish = vars_dict["finish"]

    finish_turn = None
    if optimize_finish_turn:
        for t in turns:
            if finish[t].X > 0.5:
                finish_turn = t
                break
    else:
        for t in turns:
            if VP[t].X >= target_vp - 1e-6:
                finish_turn = t
                break

    print("\n============================")
    print("Full Catan MILP Solution")
    print("============================")
    print(f"Solver status: {status_name(model.Status)}")
    if model.Status != GRB.OPTIMAL:
        print(f"MIPGap at termination: {model.MIPGap:.4f}")
    print(f"Runtime (s): {model.Runtime:.2f}")
    print(f"Target VP: {target_vp}")
    print(f"Max turns: {T}")
    print(f"Bank trades enabled: {allow_bank_trades}")
    print(f"Production scale per decision turn: x{production_scale:.1f}")
    print(f"First turn reaching target VP: {finish_turn}")
    if optimize_finish_turn:
        print(f"Objective value: {model.ObjVal:.0f}")
    else:
        print("Objective mode: feasibility by horizon")

    for t in turns:
        print(f"\n Turn: {t}\n")
        built_roads = [e for e in board["E"] if x_road[e, t].X > 0.5]
        old_roads = {e for e in board["E"] if road_owned[e, t - 1].X > 0.5}
        open_edges = old_roads | set(built_roads)
        anchor_vertices = prior_network_anchor_vertices(board, road_owned, settle_owned, city_owned, t)
        open_neighbors = build_open_road_neighbors(board, open_edges)
        if built_roads:
            road_text = ", ".join(f"edge {e} {board['endpoints'][e]}" for e in built_roads)
        else:
            road_text = "none"
        print(f"  Build roads: {road_text}")
        if built_roads:
            for e in built_roads:
                touching_roads, touching_structures = road_connection_sources(
                    board,
                    road_owned,
                    settle_owned,
                    city_owned,
                    e,
                    t,
                )
                if touching_roads:
                    road_sources = ", ".join(f"edge {e2} {board['endpoints'][e2]}" for e2 in touching_roads)
                else:
                    road_sources = "none"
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
                        if city_owned[anchor_v, t - 1].X > 0.5:
                            anchor_tags.append("city")
                        elif settle_owned[anchor_v, t - 1].X > 0.5:
                            anchor_tags.append("settlement")
                        if any(road_owned[e2, t - 1].X > 0.5 for e2 in board["adjEdge"][anchor_v]):
                            anchor_tags.append("road-network")
                        tag_text = ", ".join(anchor_tags) if anchor_tags else "unknown"
                        path_text = ", ".join(f"edge {ee} {board['endpoints'][ee]}" for ee in path_edges) if path_edges else "none"
                        print(f"    Connected via same-turn chain to anchor vertex {anchor_v} ({tag_text})")
                        print(f"    Anchor path (old+new edges): {path_text}")

        built_settlements = [v for v in board["V"] if x_settle[v, t].X > 0.5]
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

        built_cities = [v for v in board["V"] if x_city[v, t].X > 0.5]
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
        print(f"  Buy dev cards (all knights): {int(round(x_dev_buy[t].X))}")
        print(f"  Play knight this turn: {'yes' if x_knight_play[t].X > 0.5 else 'no'}")

        if allow_bank_trades:
            trades = []
            for rg in RESOURCES:
                for rr in RESOURCES:
                    if rg != rr and trade_out[rg, rr, t].X > 0.5:
                        trades.append(f"{int(round(trade_out[rg, rr, t].X))}x {rg}-> {rr}")
            print(f"  Trades: {trades if trades else 'none'}")

        print("  Production:")
        for r in RESOURCES:
            print(f"    {r}: {prod[r, t].X:.4f}")
        print("  End-of-turn resources:")
        for r in RESOURCES:
            print(f"    {r}: {R[r, t].X:.4f}")
        print(f"  End-of-turn knight hand: {int(round(knight_hand[t].X))}")
        print(f"  Cumulative knights played: {int(round(knights_played[t].X))}")
        print(
            f"  Largest Army active: {'yes' if largest_army[t].X > 0.5 else 'no'} "
            f"(VP bonus: {2 if largest_army[t].X > 0.5 else 0})"
        )
        print(f"  End-of-turn VP: {VP[t].X:.4f}")

    final_roads = [e for e in board["E"] if road_owned[e, T].X > 0.5]
    final_settlements = [v for v in board["V"] if settle_owned[v, T].X > 0.5]
    final_cities = [v for v in board["V"] if city_owned[v, T].X > 0.5]
    largest_army_turn = None
    for t in turns:
        if largest_army[t].X > 0.5:
            largest_army_turn = t
            break

    print("\nFinal owned state")
    final_road_text = ", ".join(f"edge {e} {board['endpoints'][e]}" for e in final_roads) if final_roads else "none"
    print(f"  Roads: {final_road_text}")
    print(f"  Settlements: {final_settlements}")
    print(f"  Cities: {final_cities}")
    print(f"  Total dev cards bought (all knights): {int(round(sum(x_dev_buy[t].X for t in turns)))}")
    print(f"  Total knights played: {int(round(knights_played[T].X))}")
    print(f"  Largest Army achieved on turn: {largest_army_turn if largest_army_turn is not None else 'not achieved'}")


def run_iterative_horizon_search(
    target_vp,
    T_min,
    T_max,
    board,
    initial_state,
    allow_bank_trades,
    solver_params,
):
    print("\n============================")
    print("Iterative Horizon Search")
    print("============================")
    print(f"Target VP: {target_vp}")
    print(f"Horizon range: T = {T_min}..{T_max}")
    print(
        "Solver params: "
        f"OutputFlag={solver_params.get('output_flag', 0)}, "
        f"TimeLimit={solver_params.get('time_limit_sec', 600)}, "
        f"MIPGap={solver_params.get('mip_gap', 0.05)}, "
        f"MIPFocus={solver_params.get('mip_focus', 1)}, "
        f"SolutionLimit={solver_params.get('solution_limit', 1)} (iterative feasibility mode)"
    )

    for T in range(T_min, T_max + 1):
        print(f"\n--- Solving horizon T={T} ---")
        model, vars_dict = build_full_catan_model(
            T=T,
            target_vp=target_vp,
            board=board,
            initial_state=initial_state,
            allow_bank_trades=allow_bank_trades,
            optimize_finish_turn=False,
        )
        horizon_params = dict(solver_params)
        # For horizon-feasibility runs we only need one feasible solution.
        # Setting SolutionLimit=1 can trigger extra feasibility heuristics.
        horizon_params.setdefault("solution_limit", 1)
        configure_solver_params(model, **horizon_params)
        model.optimize()

        if model.Status == GRB.INFEASIBLE:
            print(f"Horizon T={T}: infeasible")
            continue

        if not has_feasible_solution(model):
            print(f"Horizon T={T}: no feasible solution found within limits (status {status_name(model.Status)})")
            continue

        print(f"Horizon T={T}: feasible (status {status_name(model.Status)}, runtime {model.Runtime:.2f}s)")
        solve_and_report(model, vars_dict, solver_params=horizon_params, optimize_now=False)
        return model, vars_dict

    print("No feasible horizon found in the requested range.")
    return None, None


def run_any_feasible_horizon_ladder(
    target_vp,
    horizon_candidates,
    board,
    initial_state,
    allow_bank_trades,
    solver_params,
):
    print("\n============================")
    print("Any-Feasible Horizon Ladder")
    print("============================")
    print(f"Target VP: {target_vp}")
    print(f"Horizon candidates: {horizon_candidates}")
    print(
        "Solver params: "
        f"OutputFlag={solver_params.get('output_flag', 0)}, "
        f"TimeLimit={solver_params.get('time_limit_sec', 30)}, "
        f"MIPGap={solver_params.get('mip_gap', 0.05)}, "
        f"MIPFocus={solver_params.get('mip_focus', 1)}, "
        f"SolutionLimit={solver_params.get('solution_limit', 1)}"
    )

    for T in horizon_candidates:
        print(f"\n--- Trying feasible search at T={T} ---")
        model, vars_dict = build_full_catan_model(
            T=T,
            target_vp=target_vp,
            board=board,
            initial_state=initial_state,
            allow_bank_trades=allow_bank_trades,
            optimize_finish_turn=False,
        )
        ladder_params = dict(solver_params)
        ladder_params.setdefault("solution_limit", 1)
        configure_solver_params(model, **ladder_params)
        model.optimize()

        if has_feasible_solution(model):
            print(f"T={T}: feasible plan found (status {status_name(model.Status)}, runtime {model.Runtime:.2f}s)")
            solve_and_report(model, vars_dict, solver_params=ladder_params, optimize_now=False)
            return model, vars_dict

        if model.Status == GRB.INFEASIBLE:
            print(f"T={T}: proven infeasible")
        else:
            print(f"T={T}: no feasible solution found within limits (status {status_name(model.Status)})")

    print("No feasible plan found across candidate horizons.")
    return None, None


def first_turn_reaching_target(vars_dict):
    turns = vars_dict["turns"]
    target_vp = vars_dict["target_vp"]
    VP = vars_dict["VP"]
    for t in turns:
        if VP[t].X >= target_vp - 1e-9:
            return t
    return None


def run_iterative_seed_batch(
    board_seed_start=120,
    board_seed_end=129,
    target_vp=10,
    T_min=11,
    T_max=16,
    allow_bank_trades=True,
    solver_params=None,
    stop_at_first_nonfeasible_after_feasible=True,
    out_dir=None,
):
    if solver_params is None:
        solver_params = {
            "output_flag": 0,
            "time_limit_sec": 30,
            "mip_gap": 0.05,
            "mip_focus": 1,
            "solution_limit": 1,
        }

    if out_dir is None:
        out_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(out_dir, exist_ok=True)

    seed_rows = []
    horizon_rows = []

    for seed in range(board_seed_start, board_seed_end + 1):
        board, initial_state = build_seeded_random_board_with_strong_start(seed=seed, max_attempts=2000)
        generation_meta = board.get("generation_meta", {})

        feasible_found = False
        best_horizon_current = None
        best_finish_turn = None
        best_status = None
        best_runtime = None
        best_final_vp = None
        stopped_reason = ""
        total_runtime = 0.0
        horizons_tested = 0

        for T in range(T_max, T_min - 1, -1):
            model, vars_dict = build_full_catan_model(
                T=T,
                target_vp=target_vp,
                board=board,
                initial_state=initial_state,
                allow_bank_trades=allow_bank_trades,
                optimize_finish_turn=False,
            )

            horizon_params = dict(solver_params)
            horizon_params.setdefault("solution_limit", 1)
            configure_solver_params(model, **horizon_params)
            model.optimize()

            horizons_tested += 1
            status = status_name(model.Status)
            runtime_s = float(model.Runtime)
            total_runtime += runtime_s
            feasible = int(has_feasible_solution(model))

            finish_turn = ""
            final_vp = ""
            if feasible:
                ft = first_turn_reaching_target(vars_dict)
                finish_turn = ft if ft is not None else ""
                final_vp = f"{vars_dict['VP'][T].X:.4f}"

            horizon_rows.append(
                {
                    "board_seed": seed,
                    "horizon_T": T,
                    "status": status,
                    "feasible_found": feasible,
                    "runtime_s": f"{runtime_s:.4f}",
                    "finish_turn": finish_turn,
                    "final_vp_at_T": final_vp,
                }
            )

            if feasible:
                feasible_found = True
                # Descending search: lower feasible T is strictly better.
                best_horizon_current = T
                best_finish_turn = finish_turn
                best_status = status
                best_runtime = runtime_s
                best_final_vp = final_vp
            else:
                # Requested behavior: first miss after any feasible -> stop and accept T+1 as current best.
                if feasible_found and stop_at_first_nonfeasible_after_feasible:
                    stopped_reason = (
                        f"Stopped at T={T} with status={status}; "
                        f"current best is T={best_horizon_current}."
                    )
                    try:
                        model.dispose()
                    except Exception:
                        pass
                    break

                # Top horizon miss: no valid 'one above' exists.
                if not feasible_found and T == T_max:
                    stopped_reason = (
                        f"Top horizon T={T_max} had no feasible solution within limits "
                        f"(status={status})."
                    )
                    try:
                        model.dispose()
                    except Exception:
                        pass
                    break

            try:
                model.dispose()
            except Exception:
                pass

        seed_rows.append(
            {
                "board_seed": seed,
                "map_attempt": generation_meta.get("attempt", ""),
                "feasible_found": int(feasible_found),
                "best_horizon_current": best_horizon_current if best_horizon_current is not None else "",
                "finish_turn_at_best_horizon": best_finish_turn if best_finish_turn is not None else "",
                "status_at_best_horizon": best_status if best_status is not None else "",
                "runtime_at_best_horizon_s": f"{best_runtime:.4f}" if best_runtime is not None else "",
                "final_vp_at_best_horizon": best_final_vp if best_final_vp is not None else "",
                "horizons_tested": horizons_tested,
                "total_runtime_across_tested_horizons_s": f"{total_runtime:.4f}",
                "stopped_reason": stopped_reason,
            }
        )

    summary_csv_path = os.path.join(out_dir, "iterative_seed_120_129_summary.csv")
    with open(summary_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "board_seed",
                "map_attempt",
                "feasible_found",
                "best_horizon_current",
                "finish_turn_at_best_horizon",
                "status_at_best_horizon",
                "runtime_at_best_horizon_s",
                "final_vp_at_best_horizon",
                "horizons_tested",
                "total_runtime_across_tested_horizons_s",
                "stopped_reason",
            ],
        )
        writer.writeheader()
        writer.writerows(seed_rows)

    horizon_csv_path = os.path.join(out_dir, "iterative_seed_120_129_horizon_rows.csv")
    with open(horizon_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "board_seed",
                "horizon_T",
                "status",
                "feasible_found",
                "runtime_s",
                "finish_turn",
                "final_vp_at_T",
            ],
        )
        writer.writeheader()
        writer.writerows(horizon_rows)

    meta = {
        "board_seed_start": board_seed_start,
        "board_seed_end": board_seed_end,
        "target_vp": target_vp,
        "T_min": T_min,
        "T_max": T_max,
        "allow_bank_trades": allow_bank_trades,
        "solver_params": dict(solver_params),
        "search_order": "descending_T_max_to_T_min",
        "stop_at_first_nonfeasible_after_feasible": bool(stop_at_first_nonfeasible_after_feasible),
        "output_summary_csv": os.path.basename(summary_csv_path),
        "output_horizon_csv": os.path.basename(horizon_csv_path),
    }
    meta_path = os.path.join(out_dir, "iterative_seed_120_129_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return summary_csv_path, horizon_csv_path, meta_path


# ============================================================
# Main entry point
# ============================================================


def main():
    target_vp = 10
    allow_bank_trades = True
    T_min = 1
    T_max = 18
    board_seed = 128
    solver_params = {
        "output_flag": 0,
        "time_limit_sec": 30,
        "mip_gap": 0.05,
        "mip_focus": 1,
        "solution_limit": 1,
    }

    board, initial_state = build_seeded_random_board_with_strong_start(
        seed=board_seed, max_attempts=2000
    )
    print_board_summary(board, initial_state)

    # choose any range/order you want:
    # descending (faster best-known search style)
    horizons = [24, 23,22,21,20,19,18]

    for T in horizons:
        model, vars_dict = build_full_catan_model(
            T=T,
            target_vp=target_vp,
            board=board,
            initial_state=initial_state,
            allow_bank_trades=allow_bank_trades,
            optimize_finish_turn=False,
        )
        configure_solver_params(model, **solver_params)
        model.optimize()

        s = status_name(model.Status)
        feasible = has_feasible_solution(model)
        print(f"T={T}: status={s}, feasible={feasible}, runtime={model.Runtime:.2f}s")

        if feasible:
            ft = first_turn_reaching_target(vars_dict)
            final_vp = vars_dict["VP"][T].X
            print(f"  finish_turn={ft}, final_vp@T={final_vp:.4f}")

        try:
            model.dispose()
        except Exception:
            pass

    # summary_csv_path, horizon_csv_path, meta_path = run_iterative_seed_batch(
    #     board_seed_start=120,
    #     board_seed_end=129,
    #     target_vp=target_vp,
    #     T_min=T_min,
    #     T_max=T_max,
    #     allow_bank_trades=allow_bank_trades,
    #     solver_params=solver_params,
    # )
    # print(f"Wrote iterative batch summary: {summary_csv_path}")
    # print(f"Wrote iterative per-horizon rows: {horizon_csv_path}")
    # print(f"Wrote iterative batch metadata: {meta_path}")


if __name__ == "__main__":
    main()
