
# planner.py
import copy

OPPOSITE = {"North": "South", "South": "North", "East": "West", "West": "East"}

_CONFLICT_MATRIX = {
    ("North", "Straight"): [
        ("East", "Straight"), ("East", "Left Turn"),
        ("West", "Straight"), ("West", "Left Turn")
    ],
    ("North", "Left Turn"): [
        ("South", "Straight"), ("South", "Right Turn"),
        ("East", "Straight")
    ],
    ("North", "Right Turn"): [("West", "Straight")],

    ("East", "Straight"): [
        ("North", "Straight"), ("North", "Left Turn"),
        ("South", "Straight"), ("South", "Left Turn")
    ],
    ("East", "Left Turn"): [
        ("West", "Straight"), ("West", "Right Turn"),
        ("North", "Straight")
    ],
    ("East", "Right Turn"): [("South", "Straight")],

    ("South", "Straight"): [
        ("East", "Straight"), ("East", "Left Turn"),
        ("West", "Straight"), ("West", "Left Turn")
    ],
    ("South", "Left Turn"): [
        ("North", "Straight"), ("North", "Right Turn"),
        ("West", "Straight")
    ],
    ("South", "Right Turn"): [("East", "Straight")],

    ("West", "Straight"): [
        ("North", "Straight"), ("North", "Left Turn"),
        ("South", "Straight"), ("South", "Left Turn")
    ],
    ("West", "Left Turn"): [
        ("East", "Straight"), ("East", "Right Turn"),
        ("South", "Straight")
    ],
    ("West", "Right Turn"): [("North", "Straight")],
}

WEATHER_CAP_REDUCTION = {
    "Clear": 1.0,
    "Rain": 0.85,
    "Heavy Rain": 0.70,
    "Fog": 0.50,
    "Snow": 0.60,
    "Other": 0.90,
}

def movements_conflict(m1, m2):
    return (m2.get("direction"), m2.get("movement")) in _CONFLICT_MATRIX.get(
        (m1.get("direction"), m1.get("movement")), []
    )

def adjust_capacity_for_conditions(m, sat_flow_per_lane):
    if m.get("roadwork", "No") == "Full":
        return 0.0
    lanes = max(0, int(m.get("lanes", 1)))
    if m.get("roadwork", "No") == "Partial":
        if lanes > 1:
            lanes -= 1
        else:
            cap = max(1, lanes) * sat_flow_per_lane * 0.5
            w = m.get("weather", "Clear")
            return cap * WEATHER_CAP_REDUCTION.get(w, 0.9)
    cap = max(1, lanes) * sat_flow_per_lane
    w = m.get("weather", "Clear")
    return cap * WEATHER_CAP_REDUCTION.get(w, 1.0)

def should_skip_movement(m):
    return m.get("roadwork", "No") == "Full" or m.get("demand", 0) <= 0

def deduplicate_movements(movements):
    merged = {}
    for m in movements:
        key = (m.get("direction"), m.get("movement"), int(m.get("lanes", 1)),
               m.get("weather", "Clear"), m.get("roadwork", "No"), bool(m.get("emergency", False)))
        if key not in merged:
            merged[key] = dict(m)
        else:
            merged[key]["demand"] = merged[key].get("demand", 0) + m.get("demand", 0)
    return list(merged.values())

def build_conflict_free_phases(movements, merge_threshold=0.05):
    movs = [copy.deepcopy(m) for m in movements]
    total_demand = sum(max(0, m.get("demand", 0)) for m in movs) or 1.0

    candidates = []
    for m in movs:
        m["_skip"] = should_skip_movement(m)
        candidates.append(m)
    candidates.sort(key=lambda x: x.get("demand", 0), reverse=True)

    phases = []
    used = set()
    for i, m in enumerate(candidates):
        if m["_skip"] or i in used:
            continue
        phase = [m]
        used.add(i)
        for j, other in enumerate(candidates):
            if j in used or other["_skip"]:
                continue
            if not any(movements_conflict(existing, other) or movements_conflict(other, existing)
                       for existing in phase):
                phase.append(other)
                used.add(j)
        phases.append(phase)

    for i, m in enumerate(candidates):
        if m["_skip"] or i in used:
            continue
        frac = m.get("demand", 0) / total_demand
        if frac <= merge_threshold:
            for ph in phases:
                if not any(movements_conflict(existing, m) or movements_conflict(m, existing) for existing in ph):
                    ph.append(m)
                    used.add(i)
                    break

    named = []
    for idx, ph in enumerate(phases, start=1):
        for m in ph:
            m["phase"] = f"P{idx}"
        named.append(ph)

    if not named:
        idx = 1
        for m in candidates:
            if not m["_skip"]:
                m["phase"] = f"P{idx}"
                named.append([m])
                idx += 1

    return named

def _compute_core(
    movements,
    sat_flow_per_lane=1800.0,
    yellow=4.0,
    all_red=2.0,
    min_green=6.0,
    use_webster=True,
    override_cycle=None,
    merge_threshold=0.05,
):
    movs = [dict(m) for m in movements]

    for m in movs:
        if m.get("roadwork", "No") == "Full":
            m["demand"] = 0

    phases = build_conflict_free_phases(movs, merge_threshold=merge_threshold)

    for m in movs:
        m["adj_capacity"] = adjust_capacity_for_conditions(m, sat_flow_per_lane)

    phase_infos = []
    for ph in phases:
        Q = sum(max(0, m.get("demand", 0)) for m in ph)
        S = sum(max(1e-6, m.get("adj_capacity", sat_flow_per_lane)) for m in ph)
        phase_infos.append({"movements": ph, "Q": Q, "S": S})

    if not phase_infos:
        result = []
        C = override_cycle if override_cycle is not None else 60.0
        for m in movs:
            m["green"] = 0.0
            m["yellow"] = yellow
            m["red"] = round(C, 2)
            result.append(m)
        meta = {
            "cycle_sec": round(C, 2),
            "num_phases": 0,
            "Y_sum": 0.0,
            "effective_green_pool": 0.0,
            "lost_time_L": 0.0,
            "all_red": all_red,
        }
        return result, meta

    for p in phase_infos:
        p["y"] = p["Q"] / p["S"] if p["S"] > 0 else 0.0
    Y = sum(p["y"] for p in phase_infos)

    lost_time_per_phase = 3.0
    L = (lost_time_per_phase + all_red) * len(phase_infos)

    if override_cycle is not None:
        C = override_cycle
    elif use_webster and (1 - Y) > 0.05:
        C = max((1.5 * L + 5) / (1 - Y), 30.0)
    else:
        C = max(60.0, 30.0 + L)

    effective_green_pool = max(0.0, C - L)
    denom = sum(p["y"] for p in phase_infos) or 1e-6

    for p in phase_infos:
        share = p["y"] / denom if denom > 0 else 1.0 / len(phase_infos)
        p["G_phase_raw"] = max(min_green, share * effective_green_pool)

    total_G = sum(p["G_phase_raw"] for p in phase_infos)
    if total_G > effective_green_pool and total_G > 0:
        scale = effective_green_pool / total_G
        for p in phase_infos:
            p["G_phase_raw"] = max(min_green, p["G_phase_raw"] * scale)

    for p in phase_infos:
        p["G_phase"] = round(p["G_phase_raw"], 2)

    result_movements = []
    for p in phase_infos:
        ph_G = p["G_phase"]
        total_dem = sum(max(0, m.get("demand", 0)) for m in p["movements"])
        for m in p["movements"]:
            if m.get("roadwork", "No") == "Full" or m.get("demand", 0) <= 0:
                m["green"] = 0.0
                m["yellow"] = yellow
                m["red"] = round(C, 2)
            else:
                if total_dem > 0:
                    mv_green = max(min_green, round((m.get("demand", 0) / total_dem) * ph_G, 2))
                else:
                    mv_green = round(ph_G / max(1, len(p["movements"])), 2)
                m["green"] = mv_green
                m["yellow"] = yellow
                m["red"] = round(max(0.0, C - mv_green - m["yellow"]), 2)
            m["phase_green_total"] = ph_G
            result_movements.append(m)

    meta = {
        "cycle_sec": round(C, 2),
        "num_phases": len(phase_infos),
        "Y_sum": round(Y, 4),
        "effective_green_pool": round(effective_green_pool, 2),
        "lost_time_L": round(L, 2),
        "all_red": all_red,
    }

    return result_movements, meta

def compute_signal_plan(
    movements,
    sat_flow_per_lane=1800.0,
    yellow=4.0,
    all_red=2.0,
    min_green=6.0,
    use_webster=True,
    override_cycle=None,
    merge_threshold=0.05,
    emergency_preempt=False,
    max_emergency_green=40.0,
):
    movs = deduplicate_movements([dict(m) for m in movements])

    emergency_movements = [m for m in movs if m.get("emergency", False)]

    # CASE 1: Multiple emergencies - give them the whole cycle
    if emergency_preempt and len(emergency_movements) >= 2:
        num_emergencies = len(emergency_movements)
        green_each = max_emergency_green / num_emergencies  # equal split

        cycle_time = max_emergency_green + yellow + all_red

        result = []
        for m in movs:
            if m.get("emergency", False):
                m["phase"] = "EMERGENCY"
                m["green"] = round(green_each, 2)
                m["yellow"] = yellow
                m["red"] = round(cycle_time - m["green"] - m["yellow"], 2)
                m["phase_green_total"] = max_emergency_green
                m["adj_capacity"] = adjust_capacity_for_conditions(m, sat_flow_per_lane)
            else:
                m["phase"] = "NON-EMERGENCY"
                m["green"] = 0.0
                m["yellow"] = yellow
                m["red"] = round(cycle_time, 2)
                m["phase_green_total"] = 0.0
                m["adj_capacity"] = adjust_capacity_for_conditions(m, sat_flow_per_lane)
            result.append(m)

        meta = {
            "cycle_sec": round(cycle_time, 2),
            "num_phases": 1,
            "Y_sum": 0.0,
            "effective_green_pool": round(max_emergency_green, 2),
            "lost_time_L": all_red,
            "all_red": all_red,
        }
        return result, meta

    # CASE 2: Normal single-emergency or no-emergency logic
    if not emergency_preempt or not emergency_movements:
        return _compute_core(
            movs, sat_flow_per_lane, yellow, all_red, min_green,
            use_webster, override_cycle, merge_threshold
        )

    # Single emergency logic (original behavior)
    emergency_movements.sort(key=lambda x: x.get("demand", 0), reverse=True)
    em = emergency_movements[0]

    rem_movs = [
        m for m in movs if not (
            m.get("direction") == em.get("direction") and
            m.get("movement") == em.get("movement") and
            m.get("emergency", False)
        )
    ]

    normal_result, normal_meta = _compute_core(
        rem_movs, sat_flow_per_lane, yellow, all_red, min_green,
        use_webster, override_cycle, merge_threshold
    )

    em_entry = dict(em)
    em_entry["phase"] = "EMERGENCY"
    em_entry["green"] = float(max_emergency_green)
    em_entry["yellow"] = yellow
    em_entry["phase_green_total"] = float(max_emergency_green)
    em_entry["adj_capacity"] = adjust_capacity_for_conditions(em_entry, sat_flow_per_lane)

    combined = [em_entry] + normal_result
    C_combined = normal_meta["cycle_sec"] + em_entry["green"] + em_entry["yellow"] + all_red

    for m in combined:
        m["red"] = round(max(0.0, C_combined - m.get("green", 0) - m.get("yellow", yellow)), 2)

    meta = {
        "cycle_sec": round(C_combined, 2),
        "num_phases": normal_meta["num_phases"] + 1,
        "Y_sum": normal_meta.get("Y_sum", 0.0),
        "effective_green_pool": round(normal_meta.get("effective_green_pool", 0.0), 2),
        "lost_time_L": round(normal_meta.get("lost_time_L", 0.0) + all_red, 2),
        "all_red": all_red,
    }
    return combined, meta
