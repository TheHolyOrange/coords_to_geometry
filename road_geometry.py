"""
Road Geometry Classifier
Queries OpenStreetMap via Overpass API to classify road geometry at given coordinates.
"""

import sys
import math
import json
import argparse
import urllib.request
import urllib.parse
from collections import defaultdict


OVERPASS_URL = "https://overpass-api.de/api/interpreter"

ROAD_TYPES = {
    "motorway", "motorway_link", "trunk", "trunk_link",
    "primary", "primary_link", "secondary", "secondary_link",
    "tertiary", "tertiary_link", "unclassified", "residential",
    "living_street", "service", "road",
}


def haversine(lat1, lon1, lat2, lon2):
    R = 6_371_000  # metres
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def bearing(lat1, lon1, lat2, lon2):
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dlam = math.radians(lon2 - lon1)
    x = math.sin(dlam) * math.cos(phi2)
    y = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dlam)
    return (math.degrees(math.atan2(x, y)) + 360) % 360


def overpass_query(query: str) -> dict:
    data = urllib.parse.urlencode({"data": query}).encode()
    req = urllib.request.Request(OVERPASS_URL, data=data)
    req.add_header("Content-Type", "application/x-www-form-urlencoded")
    req.add_header("User-Agent", "RoadGeometryClassifier/1.0")
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode())


def fetch_road_data(lat: float, lon: float, radius: int = 50) -> dict:
    query = f"""
[out:json][timeout:25];
(
  way(around:{radius},{lat},{lon})["highway"~"^({'|'.join(ROAD_TYPES)})$"];
);
out body;
>;
out skel qt;
"""
    return overpass_query(query)


def parse_elements(data: dict):
    nodes = {}
    ways = []
    for el in data.get("elements", []):
        if el["type"] == "node":
            nodes[el["id"]] = (el["lat"], el["lon"])
        elif el["type"] == "way":
            ways.append(el)
    return nodes, ways


def find_nearest_node(lat, lon, nodes: dict):
    best_id, best_dist = None, float("inf")
    for nid, (nlat, nlon) in nodes.items():
        d = haversine(lat, lon, nlat, nlon)
        if d < best_dist:
            best_dist = d
            best_id = nid
    return best_id, best_dist


def build_node_way_map(ways):
    """Map each node id to the list of ways that pass through it."""
    node_ways = defaultdict(list)
    for way in ways:
        for nid in way.get("nodes", []):
            node_ways[nid].append(way)
    return node_ways


def angles_between(bearings: list[float]) -> list[float]:
    """Sorted angular differences between consecutive bearings."""
    s = sorted(bearings)
    diffs = []
    for i in range(len(s)):
        diffs.append((s[(i + 1) % len(s)] - s[i]) % 360)
    return sorted(diffs)


def classify_geometry(lat: float, lon: float, radius: int = 50) -> dict:
    data = fetch_road_data(lat, lon, radius)
    nodes, ways = parse_elements(data)

    if not ways:
        # Widen search once before giving up
        if radius < 150:
            return classify_geometry(lat, lon, radius * 3)
        return {"geometry": "unknown", "reason": "No road data found near this location."}

    # ── Check for roundabout ──────────────────────────────────────────────────
    ROUNDABOUT_JUNCTIONS = {"roundabout", "mini_roundabout", "circular"}
    for way in ways:
        tags = way.get("tags", {})
        if tags.get("junction") in ROUNDABOUT_JUNCTIONS:
            geom = "roundabout" if tags.get("junction") != "circular" else "traffic_circle"
            return {
                "geometry": geom,
                "osm_tag": tags.get("junction"),
                "highway": tags.get("highway"),
                "name": tags.get("name", ""),
            }

    # ── Find the best candidate node ─────────────────────────────────────────
    # Score nodes by (ways³ × arm_count) / (distance + 10)^1.5 so that
    # intersection nodes win over bare mid-segment nodes.
    node_way_map = build_node_way_map(ways)

    def node_arms(nid):
        count = 0
        for w in node_way_map.get(nid, []):
            wn = w.get("nodes", [])
            if nid in wn:
                idx = wn.index(nid)
                if idx > 0:
                    count += 1
                if idx < len(wn) - 1:
                    count += 1
        return count

    best_id, best_score = None, -1.0
    for nid in nodes:
        if nid not in node_way_map:
            continue
        nlat, nlon = nodes[nid]
        d = haversine(lat, lon, nlat, nlon)
        arms = node_arms(nid)
        n_ways = len(node_way_map.get(nid, []))
        score = (n_ways ** 3 * arms) / (d + 10) ** 1.5
        if score > best_score:
            best_score = score
            best_id = nid

    nearest_id = best_id
    if nearest_id is None:
        return {"geometry": "unknown", "reason": "Could not identify a road node."}
    dist = haversine(lat, lon, *nodes[nearest_id])

    node_lat, node_lon = nodes[nearest_id]
    touching_ways = node_way_map.get(nearest_id, [])

    # ── Determine arms radiating from nearest node ────────────────────────────
    # Each way contributes up to 2 arms at a node (one per adjacent node).
    arm_bearings = []
    for way in touching_ways:
        way_nodes = way.get("nodes", [])
        if nearest_id not in way_nodes:
            continue
        idx = way_nodes.index(nearest_id)
        neighbors = []
        if idx > 0:
            neighbors.append(way_nodes[idx - 1])
        if idx < len(way_nodes) - 1:
            neighbors.append(way_nodes[idx + 1])
        for nb in neighbors:
            if nb in nodes:
                nb_lat, nb_lon = nodes[nb]
                arm_bearings.append(bearing(node_lat, node_lon, nb_lat, nb_lon))

    # Deduplicate arms that are nearly identical (< 20°)
    unique_arms = []
    for b in sorted(arm_bearings):
        if not unique_arms or all(min((b - u) % 360, (u - b) % 360) > 20 for u in unique_arms):
            unique_arms.append(b)

    n_arms = len(unique_arms)

    # ── Classify by arm count ─────────────────────────────────────────────────
    if n_arms <= 1:
        geometry = "dead_end"
    elif n_arms == 2:
        # Two arms: likely a road segment or a sharp bend
        diff = (unique_arms[1] - unique_arms[0]) % 360
        diff = min(diff, 360 - diff)
        geometry = "road_segment"  # could also be a bend, but segment is the general term
    elif n_arms == 3:
        geometry = "t_junction"
    elif n_arms == 4:
        # Check if arms are roughly perpendicular (cross) or skewed
        diffs = angles_between(unique_arms)
        if all(60 <= d <= 120 for d in diffs):
            geometry = "cross_intersection"
        else:
            geometry = "skewed_intersection"
    elif n_arms == 5:
        geometry = "five_way_intersection"
    else:
        geometry = "complex_intersection"

    highway_types = list({w.get("tags", {}).get("highway", "unknown") for w in touching_ways})

    return {
        "geometry": geometry,
        "arms": n_arms,
        "arm_bearings_deg": [round(b, 1) for b in unique_arms],
        "nearest_node_id": nearest_id,
        "nearest_node_distance_m": round(dist, 1),
        "highway_types": highway_types,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Classify road geometry (roundabout, junction, segment…) at a lat/lon."
    )
    parser.add_argument("lat", type=float, help="Latitude")
    parser.add_argument("lon", type=float, help="Longitude")
    parser.add_argument(
        "--radius", type=int, default=50,
        help="Search radius in metres around the point (default: 50)"
    )
    parser.add_argument("--json", action="store_true", help="Output raw JSON")
    args = parser.parse_args()

    print(f"Querying road geometry at ({args.lat}, {args.lon}) …")
    result = classify_geometry(args.lat, args.lon, args.radius)

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"\nGeometry : {result['geometry'].upper()}")
        for k, v in result.items():
            if k != "geometry":
                print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
