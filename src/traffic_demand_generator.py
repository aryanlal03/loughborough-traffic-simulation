"""
Traffic-demand generator
-------------------------------------------------
Takes hourly count data and turns it into SUMO trips,
routes them, and tweaks the routes to predict vehicle
counts close to the target values.

NOTE: Code references at end of file
"""

from __future__ import annotations

import random
import subprocess
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import sumolib.net as net
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split

from data_visualiser import validate_and_visualize, compare_models_visualize

import sys, platform

print(">>> Running with", sys.executable, platform.python_version())

CSV_FILE = "../data/combined_traffic_data.csv"
NET_FILE = "../simulation/Loughborough_network.net.xml"
ROUTE_SAMPLER = "routeSampler.py"

EDGE_DATA_XML = "edgeData.xml"
SEED_TRIPS_XML = "seedTrips.xml"
ROUTES_XML = "routes.xml"
CAL_ROUTES_XML = "calibratedRoutes.xml"

SIM_START_HOUR = 7  # simulate between 07:00 - 18:00 (because the data is between these time bounds)
SIM_END_HOUR = 18
SEED_RAND = 42

TEST_RATIO = 0.20  # use 80% of dataset to train, 20% for test
N_ESTIMATORS = 600
LEARNING_RATE = 0.05
MAX_DEPTH = 3

random.seed(SEED_RAND)
np.random.seed(SEED_RAND)


# Data loading and preprocessing
def load_raw_csv() -> pd.DataFrame:
    """Load detector CSV and perform robust preprocessing (handle missing/outliers)."""
    df = pd.read_csv(CSV_FILE, parse_dates=["count_date"], dayfirst=True)
    df["hour"] = df["hour"].astype(int)

    # fill blank values with detector median
    df["all_motor_vehicles"] = pd.to_numeric(df["all_motor_vehicles"], errors="coerce")

    # created as a fallback and fills blanks with global median instead
    df["all_motor_vehicles"] = df.groupby("count_point_id")["all_motor_vehicles"] \
        .transform(lambda x: x.fillna(x.median()))

    if df["all_motor_vehicles"].isna().any():
        global_med = df["all_motor_vehicles"].median()
        df["all_motor_vehicles"].fillna(global_med, inplace=True)

    # removes outliers (1.5 x IQR - Inter-Quartile Range)
    Q1 = df.groupby("count_point_id")["all_motor_vehicles"].transform(lambda x: x.quantile(0.25))
    Q3 = df.groupby("count_point_id")["all_motor_vehicles"].transform(lambda x: x.quantile(0.75))
    IQR = Q3 - Q1

    upper_cap = Q3 + 1.5 * IQR
    df.loc[df["all_motor_vehicles"] > upper_cap, "all_motor_vehicles"] = upper_cap

    # convert float to int counts
    df["all_motor_vehicles"] = df["all_motor_vehicles"].round().astype(int)

    return df


def map_detectors_to_edges(df: pd.DataFrame, sumo_net: net.Net) -> pd.DataFrame:
    """
    Match each detector to its nearest driveable SUMO edge using
    sumolib’s lon/lat to cartesian geometry helper –
    https://sumo.dlr.de/docs/Tools/Sumolib.html#locate_nearby_edges_based_on_the_geo-coordinate
    """

    cache: Dict[Tuple[float, float], str | None] = {}

    def _map(row):
        key = (row.longitude, row.latitude)
        if key in cache:
            return cache[key]
        x, y = sumo_net.convertLonLat2XY(row.longitude, row.latitude)
        edge = find_nearest_edge(sumo_net, x, y)
        eid = edge.getID() if edge else None
        cache[key] = eid
        return eid

    df = df.copy()
    df["edge_id"] = df.apply(_map, axis=1)

    # only keep rows with a valid mapped edge
    mapped_df = df.dropna(subset=["edge_id"])
    return mapped_df


# helper function to measure point–segment distance, used for finding nearest edge
def point_to_segment_distance(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    """Pythagoras distance from a point to a line-segment."""
    apx, apy = px - ax, py - ay
    abx, aby = bx - ax, by - ay
    ab_len2 = abx ** 2 + aby ** 2
    if ab_len2 == 0:
        return np.hypot(apx, apy)
    t = max(0, min(1, (apx * abx + apy * aby) / ab_len2))
    cx, cy = ax + t * abx, ay + t * aby
    return np.hypot(px - cx, py - cy)


# uses helper function above to find the nearest edge for each edge
def find_nearest_edge(sumo_net: net.Net, x: float, y: float):
    """Return the nearest, driveable edge to coordinates (x,y)."""
    best_edge, best_dist = None, float("inf")
    for e in sumo_net.getEdges():
        if e.getID().startswith(":"):    # skip junction edges
            continue

        # use edge shape or simple from-to if shape is not defined
        pts = e.getShape() or [e.getFromNode().getCoord(), e.getToNode().getCoord()]
        for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
            d = point_to_segment_distance(x, y, ax, ay, bx, by)
            if d < best_dist:
                best_dist, best_edge = d, e
    return best_edge


# Prepare features for GBM and STARIMA model implementations
def _prepare_features(df: pd.DataFrame):
    """Prepare feature matrix for ML model (encode time and edge)."""
    df = df.copy()
    # time features
    df["doy"] = df["count_date"].dt.dayofyear.astype(int)
    df["dow"] = df["count_date"].dt.dayofweek.astype(int)
    df["month"] = df["count_date"].dt.month.astype(int)

    # Edge ID categorical encoding
    edge_codes, _ = pd.factorize(df["edge_id"])
    df["edge_code"] = edge_codes
    X = df[["edge_code", "hour", "dow", "month", "doy"]]
    y = df["all_motor_vehicles"]

    return X, y


# Train GBM model to predict flows
def train_and_predict_gbm(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Fit a Gradient Boosting model and predict flows for each edge.
    (based on scikit-learn doc example) –
    https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.GradientBoostingRegressor.html
    """
    # Train/test split by using date column from CSV
    uniq_dates = df_raw["count_date"].dt.date.unique()
    train_dates, _ = train_test_split(
        uniq_dates, test_size=TEST_RATIO, random_state=SEED_RAND
    )
    train_mask = df_raw["count_date"].dt.date.isin(train_dates)

    X_all, y_all = _prepare_features(df_raw)
    X_train, y_train = X_all[train_mask], y_all[train_mask]

    model = GradientBoostingRegressor(
        n_estimators=N_ESTIMATORS,
        learning_rate=LEARNING_RATE,
        max_depth=MAX_DEPTH,
        random_state=SEED_RAND,
    )
    print("Training Gradient-Boosting model …")
    model.fit(X_train, y_train)

    # build a full edge x hour grid for prediction
    edge_ids = df_raw["edge_id"].unique()
    hrs = np.arange(SIM_START_HOUR, SIM_END_HOUR + 1)

    # use the first training date just so these features are consistent
    rep_date = pd.Timestamp(min(train_dates))
    grid = pd.DataFrame(
        [(edge, hour, rep_date) for edge in edge_ids for hour in hrs],
        columns=["edge_id", "hour", "count_date"]
    )
    grid["all_motor_vehicles"] = 0  # dummy – only needed to satisfy the helper due to bug with helper

    # add feature engineering
    X_grid, _ = _prepare_features(grid)

    # map edge to code the same way the training set was mapped
    _, uniq_edges = pd.factorize(df_raw["edge_id"])
    edge_code_map = {edge: i for i, edge in enumerate(uniq_edges)}

    # place time features into grid
    grid["doy"] = rep_date.dayofyear
    grid["dow"] = rep_date.dayofweek
    grid["month"] = rep_date.month
    grid["edge_code"] = grid["edge_id"].map(edge_code_map).astype(int)

    X_grid = grid[["edge_code", "hour", "dow", "month", "doy"]]

    # model prediction
    preds = np.clip(model.predict(X_grid), 0, None).round().astype(int)
    grid["predicted"] = preds

    # return pivot (edge x hour)
    pivot = grid.pivot(index="edge_id", columns="hour", values="predicted").fillna(0).astype(int)
    return pivot


#  STARIMA that works with sparse (1-hour) DfT data and any SUMO version
def train_and_predict_starima(
        df_raw: pd.DataFrame,
        sumo_net: net.Net,
        gbm_pivot: pd.DataFrame,
) -> pd.DataFrame:
    """
    Do one simple STARIMA pass to smooth flows across
    neighbouring edges (STARIMA idea: see Cressie & Wikle 2011,
    “Statistics for Spatio-Temporal Data”).
    Online overview – https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0207518
    """
    # Build neighbourhood weight matrix W
    edge_ids = sorted(df_raw["edge_id"].unique())
    idx = {e: i for i, e in enumerate(edge_ids)}
    n = len(edge_ids)
    W = np.zeros((n, n), dtype=float)

    for edge in edge_ids:
        i = idx[edge]
        edge_obj = sumo_net.getEdge(edge)

        neighbours: list[net.Edge] = []

        # getOutgoing / getIncoming return dict OR list (even list-of-lists)
        for container in (edge_obj.getOutgoing(), edge_obj.getIncoming()):
            if isinstance(container, dict):
                iterable = container.values()
            else:
                iterable = container

            for item in iterable:
                # item may be Edge OR Connection OR nested iterable so we have to check all of these
                if hasattr(item, "getID"):  # already an Edge
                    neighbours.append(item)
                elif hasattr(item, "getTo"):  # Connection
                    neighbours.append(item.getTo())
                elif isinstance(item, (list, tuple)):
                    for sub in item:
                        if hasattr(sub, "getTo"):
                            neighbours.append(sub.getTo())

        # add weights
        for nb in neighbours:
            nb_id = nb.getID()
            if nb_id.startswith(":") or nb_id not in idx:
                continue
            W[i, idx[nb_id]] = 1.0

        # row normalise
        if W[i].sum() > 0:
            W[i] /= W[i].sum()

    # observe vector at 07:00
    obs7 = (
        df_raw.loc[df_raw["hour"] == SIM_START_HOUR]
        .groupby("edge_id")["all_motor_vehicles"]
        .mean()
        .reindex(edge_ids, fill_value=0)
        .to_numpy(dtype=float)
    )

    # fit α, φ with OLS on the 07:00 field as per STARIMA formula definition
    WY7 = W.dot(obs7)
    A = np.column_stack([np.ones_like(WY7), WY7])
    alpha, phi = np.linalg.lstsq(A, obs7, rcond=None)[0]
    print(f"STARIMA coefficients: alpha = {alpha:.2f}, φ = {phi:.3f}")

    # propagate hour-by-hour and re-scale to GBM totals
    hrs = np.arange(SIM_START_HOUR, SIM_END_HOUR + 1)
    pivot_star = pd.DataFrame(index=edge_ids, columns=hrs, dtype=float)
    pivot_star[SIM_START_HOUR] = obs7
    gbm_totals = gbm_pivot.sum(axis=0)

    y_prev = obs7.copy()
    for h in hrs[1:]:
        y_next = alpha + phi * W.dot(y_prev)
        y_next = np.clip(y_next, 0, None)

        net_total_pred = y_next.sum()
        scale = (
            gbm_totals.loc[h] / net_total_pred if net_total_pred > 0 else 1.0
        )
        y_next *= scale

        pivot_star[h] = y_next
        y_prev = y_next

    # return pivot
    return pivot_star.round().astype(int)


def build_minute_rate_table(pivot: pd.DataFrame) -> pd.DataFrame:
    """Convert hourly counts per edge into departure rates per 5-minute bin."""
    # Each hour is divided into 12 bins of 300 seconds
    bins = [hour * 3600 + k * 300 for hour in pivot.columns for k in range(12)]
    minute_rates = pd.DataFrame(index=pivot.index, columns=bins, dtype=int)
    for h in pivot.columns:
        # Distribute hourly volume evenly across 12 bins (uniform distribution within hour)
        vals = (pivot[h] // 12).astype(int)
        for k in range(12):
            minute_rates[h * 3600 + k * 300] = vals
    return minute_rates


def _edge_is_driveable(e) -> bool:
    """Check if edge e is driveable for passenger trips (non-internal and has outgoing connections)."""
    if e.getID().startswith(":") or not e.getOutgoing():
        return False
    for ln in e.getLanes():
        try:
            allowed = ln.getAllowed()
        except AttributeError:
            allowed = ""
        if not allowed or "passenger" in allowed.split():
            return True
    return False


def create_seed_trips(min_rates: pd.DataFrame, sumo_net: net.Net) -> None:
    """
    Write one <trip> for every counted vehicle, picking a random
    depart second and a random destination edge (see SUMO
    randomTrips.py idea) – https://sumo.dlr.de/docs/Tools/Trip.html
    """
    trips: List[str] = []
    driveable_edges = [e for e in sumo_net.getEdges() if _edge_is_driveable(e)]
    driveable_ids: set[str] = {e.getID() for e in driveable_edges}
    for edge_id, row in min_rates.iterrows():
        if edge_id not in driveable_ids:
            continue  # skip edges that cannot source a trip
        for depart_time, cnt in row.items():
            # For each vehicle count, generate a trip with random departure within the 5-min interval
            for _ in range(int(cnt)):
                depart_sec = int(depart_time + random.randint(0, 299))
                # Randomly choose a destination edge (avoid same-edge destination)
                to_edge = random.choice(driveable_edges)
                while to_edge.getID() == edge_id:
                    to_edge = random.choice(driveable_edges)
                trip_id = f"trip_{edge_id}_{depart_sec}_{random.randint(0, 1_000_000)}"
                trips.append(
                    f'    <trip id="{trip_id}" depart="{depart_sec}" from="{edge_id}" to="{to_edge.getID()}" />')
    # Sort trips by departure time to avoid departure time warning
    trips.sort(key=lambda line: int(line.split('depart="')[1].split('"')[0]))

    # Write trips to XML
    with open(SEED_TRIPS_XML, "w", encoding="utf-8") as f:
        f.write("<routes>\n")
        f.write(
            '    <vType id="passenger" vClass="passenger" accel="2.6" decel="4.5" length="5" minGap="2.5" maxSpeed="50"/>\n')
        for line in trips:
            f.write(line + "\n")
        f.write("</routes>\n")
    print(f"Generated {len(trips):,} trips in {SEED_TRIPS_XML}")


def generate_routes() -> None:
    """
    Run DUAROUTER once so every trip has a static path –
    https://sumo.dlr.de/docs/duarouter.html
    """
    cmd = [
        "duarouter",
        "-n", str(NET_FILE),
        "--trip-files", SEED_TRIPS_XML,
        "-o", ROUTES_XML,
        "--ignore-errors", "true",
        "--repair", "true",
        "--remove-loops", "true",
        "-W",
    ]
    print("Running DUAROUTER for route assignment")
    subprocess.run(cmd, check=True)
    print(f"Routes assigned and saved to {ROUTES_XML}")


def run_route_sampler() -> None:
    """
    Adjust route frequencies so simulated link counts equal
    the hourly targets (routeSampler) –
    https://sumo.dlr.de/docs/Tools/Turns.html
    """
    cmd = [
        "python", str(ROUTE_SAMPLER),
        "-r", ROUTES_XML,
        "--edgedata-files", EDGE_DATA_XML,
        "-o", CAL_ROUTES_XML,
    ]
    print("Running routeSampler calibration")
    subprocess.run(cmd, check=True)
    print(f"Calibrated routes written to {CAL_ROUTES_XML}")


# main function block which calls all other functions
def main() -> None:
    print("Loading data and network")
    raw_df = load_raw_csv()
    sumo_net = net.readNet(str(NET_FILE))
    print("Mapping detectors to network edges")
    mapped_df = map_detectors_to_edges(raw_df, sumo_net)
    print("Forecasting hourly traffic demand (ML & STARIMA)")

    pivot_gbm = train_and_predict_gbm(mapped_df)
    pivot_starima = train_and_predict_starima(mapped_df, sumo_net, pivot_gbm)

    pivot = pivot_gbm

    print("Converting hourly counts to 5-min departure rates")
    minute_rates = build_minute_rate_table(pivot)
    print("Writing observed counts to edgeData.xml")

    with open(EDGE_DATA_XML, "w", encoding="utf-8") as f:
        f.write('<edgedata id="detectorCounts">\n')
        for h in pivot.columns:
            begin, end = h * 3600, h * 3600 + 3600
            f.write(f'    <interval id="{h}" begin="{begin}" end="{end}">\n')
            for edge_id, val in pivot[h].items():
                if val > 0:
                    f.write(f'        <edge id="{edge_id}" entered="{int(val)}"/>\n')
            f.write("    </interval>\n")
        f.write("</edgedata>\n")

    print(f"wrote target counts to {EDGE_DATA_XML}")
    print("Generating trips from predicted volumes")
    create_seed_trips(minute_rates, sumo_net)
    print("Running route assignment (DUAROUTER)")
    generate_routes()
    print("Calibrating routes with routeSampler")
    run_route_sampler()
    print("Validating simulation against observed data")
    validate_and_visualize(pivot, mapped_df)
    compare_models_visualize(pivot_gbm, pivot_starima, mapped_df)
    print("Traffic demand modeling and simulation pipeline complete.")


if __name__ == "__main__":
    main()


# Code References
# -------------------------------------------------
# pandas read_csv – https://pandas.pydata.org/docs/reference/api/pandas.read_csv.html
# pandas concat  – https://pandas.pydata.org/docs/reference/api/pandas.concat.html
# scikit-learn GradientBoostingRegressor – https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.GradientBoostingRegressor.html
# sumolib convertLonLat2XY – https://sumo.dlr.de/docs/Tools/Sumolib.html#loading_a_network_file
# SUMO randomTrips.py – https://sumo.dlr.de/docs/Tools/Trip.html
# DUAROUTER – https://sumo.dlr.de/docs/duarouter.html
# routeSampler.py – https://sumo.dlr.de/docs/Tools/Turns.html
# STARIMA github implementation – https://github.com/scrat-online/pySTARMA/blob/master/pySTARMA/starma_model.py
# STARIMA textbook – Cressie & Wikle, *Statistics for Spatio-Temporal Data* (2011)
# GEH statistic guidance – https://assets.publishing.service.gov.uk/media/67ed0e54e9c76fa33048c634/tag-m3-1-highway-assignment-modelling.pdf