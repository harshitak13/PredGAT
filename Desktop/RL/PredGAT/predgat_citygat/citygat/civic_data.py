"""Data-backed civic context provider.

This module keeps civic signals deterministic and auditable.  It can read
optional JSON/CSV event streams and, for SUMO, augment them with live TraCI
telemetry such as emergency vehicles, pedestrians, and transit vehicles.
Missing data is represented as an explicit neutral context rather than sampled
noise.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping

import networkx as nx
import numpy as np


def _load_records(path: str | Path | None, project_root: Path) -> list[dict[str, Any]]:
    if not path:
        return []
    resolved = (project_root / str(path)).resolve()
    if not resolved.exists():
        raise RuntimeError(f"Civic data file not found: {resolved}")
    if resolved.suffix.lower() == ".json":
        with open(resolved, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, Mapping):
            for key in ("records", "events", "incidents", "emergency_events", "transit"):
                if isinstance(data.get(key), list):
                    return [dict(item) for item in data[key]]
            return [dict(data)]
        return [dict(item) for item in data]
    if resolved.suffix.lower() == ".csv":
        with open(resolved, newline="", encoding="utf-8") as f:
            return [dict(row) for row in csv.DictReader(f)]
    raise RuntimeError(f"Unsupported civic data format: {resolved}")


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _active(record: Mapping[str, Any], sim_step: int) -> bool:
    start = _as_float(record.get("start_step", record.get("start_time", 0.0)))
    end = record.get("end_step", record.get("end_time"))
    if end is None:
        duration = _as_float(record.get("duration", record.get("duration_steps", 0.0)))
        end_value = start + duration if duration > 0.0 else float("inf")
    else:
        end_value = _as_float(end, float("inf"))
    return start <= float(sim_step) <= end_value


def _distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return float(np.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1])))


class CivicDataProvider:
    """Build civic context from files and simulator telemetry.

    Args:
        graph: Controlled-junction graph.
        coordinates: Junction coordinates.
        project_root: Repository root used to resolve relative file paths.
        config: Optional ``citygat.data`` mapping. Supported keys are
            ``emergency_events``, ``event_calendar``, ``incidents``,
            ``pedestrian_counts``, and ``transit_schedule``.
        action_interval: Signal action interval in seconds.
    """

    def __init__(
        self,
        graph: nx.Graph,
        coordinates: Mapping[str, tuple[float, float]],
        project_root: Path,
        config: Mapping[str, Any] | None = None,
        action_interval: int = 10,
    ) -> None:
        self.graph = graph
        self.coordinates = dict(coordinates)
        self.project_root = project_root
        self.config = dict(config or {})
        self.action_interval = action_interval
        self.emergency_records = _load_records(self.config.get("emergency_events"), project_root)
        self.event_records = _load_records(self.config.get("event_calendar"), project_root)
        self.incident_records = _load_records(self.config.get("incidents"), project_root)
        self.pedestrian_records = _load_records(self.config.get("pedestrian_counts"), project_root)
        self.transit_records = _load_records(self.config.get("transit_schedule"), project_root)
        self._validate_required_sources()

    def _validate_required_sources(self) -> None:
        required = list(self.config.get("required_sources", []))
        if bool(self.config.get("require_data", False)) and not required:
            required = ["emergency_events", "event_calendar", "incidents", "pedestrian_counts", "transit_schedule"]
        counts = self.source_counts()
        missing = [source for source in required if counts.get(source, 0) == 0]
        if missing:
            raise RuntimeError(
                "Required civic data sources are empty or missing: "
                + ", ".join(missing)
                + ". Provide paths under citygat.data or disable require_data for neutral-context runs."
            )

    def source_counts(self) -> dict[str, int]:
        """Return configured civic data record counts by source."""

        return {
            "emergency_events": len(self.emergency_records),
            "event_calendar": len(self.event_records),
            "incidents": len(self.incident_records),
            "pedestrian_counts": len(self.pedestrian_records),
            "transit_schedule": len(self.transit_records),
        }

    def context_for(
        self,
        junction_id: str,
        sim_step: int,
        simulator: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Return deterministic civic context for one junction."""

        simulator = simulator or {}
        file_counts = self.source_counts()
        return {
            "junction_id": junction_id,
            "civic_source_counts": file_counts,
            "ev_context": self._emergency_context(junction_id, sim_step, simulator),
            "event_context": {"active_events": self._active_events(junction_id, sim_step)},
            "incident_context": {"nearby_incidents": self._nearby_incidents(junction_id, sim_step)},
            **self._vulnerable_context(junction_id, sim_step, simulator),
        }

    def _emergency_context(self, junction_id: str, sim_step: int, simulator: Mapping[str, Any]) -> dict[str, Any]:
        best: dict[str, Any] | None = None
        for record in self.emergency_records:
            if not _active(record, sim_step):
                continue
            route = self._route_from_record(record)
            eta = self._eta_from_route(route, junction_id, sim_step, record)
            candidate = {
                "ev_active": True,
                "ev_type": str(record.get("ev_type", record.get("type", "emergency"))),
                "ev_gps": self._record_position(record, route, sim_step),
                "ev_planned_route": route,
                "ev_eta_to_i": eta,
                "ev_urgency": _as_float(record.get("urgency", 1.0), 1.0),
            }
            if best is None or float(candidate["ev_eta_to_i"]) < float(best["ev_eta_to_i"]):
                best = candidate
        traci_candidate = self._sumo_emergency_context(junction_id, simulator)
        if traci_candidate["ev_active"] and (
            best is None or float(traci_candidate["ev_eta_to_i"]) < float(best["ev_eta_to_i"])
        ):
            best = traci_candidate
        return best or {
            "ev_active": False,
            "ev_type": "none",
            "ev_gps": (0.0, 0.0),
            "ev_planned_route": [],
            "ev_eta_to_i": float("inf"),
            "ev_urgency": 0.0,
        }

    def _route_from_record(self, record: Mapping[str, Any]) -> list[str]:
        route = record.get("route", record.get("ev_planned_route", []))
        if isinstance(route, str):
            return [item.strip() for item in route.split(",") if item.strip()]
        if isinstance(route, Iterable):
            return [str(item) for item in route]
        start = str(record.get("start_junction", record.get("origin", "")))
        dest = str(record.get("end_junction", record.get("destination", "")))
        if start in self.graph and dest in self.graph:
            try:
                return list(nx.shortest_path(self.graph, start, dest))
            except nx.NetworkXNoPath:
                return [start, dest]
        return []

    def _eta_from_route(self, route: list[str], junction_id: str, sim_step: int, record: Mapping[str, Any]) -> float:
        if junction_id not in route:
            return float("inf")
        start = _as_float(record.get("start_step", record.get("start_time", sim_step)), float(sim_step))
        index = max(0, int((float(sim_step) - start) // max(1, self.action_interval)))
        remaining = route[index:]
        if junction_id not in remaining:
            return 0.0
        return float(remaining.index(junction_id) * self.action_interval)

    def _record_position(
        self,
        record: Mapping[str, Any],
        route: list[str],
        sim_step: int,
    ) -> tuple[float, float]:
        if "x" in record and "y" in record:
            return (_as_float(record["x"]), _as_float(record["y"]))
        if not route:
            return (0.0, 0.0)
        start = _as_float(record.get("start_step", record.get("start_time", sim_step)), float(sim_step))
        index = min(len(route) - 1, max(0, int((float(sim_step) - start) // max(1, self.action_interval))))
        return self.coordinates.get(route[index], (0.0, 0.0))

    def _sumo_emergency_context(self, junction_id: str, simulator: Mapping[str, Any]) -> dict[str, Any]:
        traci = simulator.get("traci")
        if traci is None:
            return {"ev_active": False}
        target = self.coordinates.get(junction_id)
        if target is None:
            return {"ev_active": False}
        best: dict[str, Any] | None = None
        try:
            vehicle_ids = list(traci.vehicle.getIDList())
        except Exception:
            return {"ev_active": False}
        for vehicle_id in vehicle_ids:
            try:
                vclass = str(traci.vehicle.getVehicleClass(vehicle_id)).lower()
                type_id = str(traci.vehicle.getTypeID(vehicle_id)).lower()
            except Exception:
                continue
            labels = f"{vehicle_id} {vclass} {type_id}".lower()
            if not any(token in labels for token in ("emergency", "ambulance", "fire", "police")):
                continue
            try:
                pos = tuple(map(float, traci.vehicle.getPosition(vehicle_id)))
                speed = max(float(traci.vehicle.getSpeed(vehicle_id)), 1.0)
            except Exception:
                continue
            eta = _distance(pos, target) / speed
            candidate = {
                "ev_active": True,
                "ev_type": "emergency",
                "ev_gps": pos,
                "ev_planned_route": [junction_id] if eta <= 2.0 * self.action_interval else [],
                "ev_eta_to_i": eta,
                "ev_urgency": 1.0,
            }
            if best is None or eta < float(best["ev_eta_to_i"]):
                best = candidate
        return best or {"ev_active": False}

    def _active_events(self, junction_id: str, sim_step: int) -> list[dict[str, Any]]:
        x, y = self.coordinates.get(junction_id, (0.0, 0.0))
        events = []
        for record in self.event_records:
            if not _active(record, sim_step):
                continue
            venue = str(record.get("venue_id", record.get("junction_id", "")))
            vx = _as_float(record.get("venue_x", record.get("x")), self.coordinates.get(venue, (0.0, 0.0))[0])
            vy = _as_float(record.get("venue_y", record.get("y")), self.coordinates.get(venue, (0.0, 0.0))[1])
            start = _as_float(record.get("start_step", record.get("start_time", 0.0)))
            end = _as_float(record.get("end_step", record.get("end_time", start)))
            phase = str(record.get("phase", self._event_phase(start, end, sim_step)))
            events.append(
                {
                    "event_name": str(record.get("event_name", record.get("name", "event"))),
                    "venue_x": vx,
                    "venue_y": vy,
                    "distance_to_i": _distance((x, y), (vx, vy)),
                    "expected_attendance": int(_as_float(record.get("expected_attendance", record.get("attendance", 0.0)))),
                    "phase": phase,
                    "start_time": start,
                    "end_time": end,
                }
            )
        return events

    @staticmethod
    def _event_phase(start: float, end: float, sim_step: int) -> str:
        midpoint = start + 0.5 * max(end - start, 0.0)
        if float(sim_step) < start:
            return "arriving"
        if float(sim_step) <= midpoint:
            return "peak"
        return "leaving"

    def _nearby_incidents(self, junction_id: str, sim_step: int) -> list[dict[str, Any]]:
        x, y = self.coordinates.get(junction_id, (0.0, 0.0))
        incidents = []
        for record in self.incident_records:
            if not _active(record, sim_step):
                continue
            node = str(record.get("junction_id", record.get("node_id", "")))
            ix = _as_float(record.get("incident_x", record.get("x")), self.coordinates.get(node, (0.0, 0.0))[0])
            iy = _as_float(record.get("incident_y", record.get("y")), self.coordinates.get(node, (0.0, 0.0))[1])
            start = _as_float(record.get("start_step", record.get("start_time", sim_step)), float(sim_step))
            incidents.append(
                {
                    "incident_x": ix,
                    "incident_y": iy,
                    "distance_to_i": _distance((x, y), (ix, iy)),
                    "confidence_score": _as_float(record.get("confidence_score", record.get("confidence", 1.0)), 1.0),
                    "age_steps": max(0.0, float(sim_step) - start),
                    "incident_type": str(record.get("incident_type", record.get("type", "incident"))),
                    "capacity_factor": _as_float(record.get("capacity_factor", 0.0)),
                }
            )
        return incidents

    def _vulnerable_context(self, junction_id: str, sim_step: int, simulator: Mapping[str, Any]) -> dict[str, Any]:
        ped_wait = 0.0
        crossing_active = False
        for record in self.pedestrian_records:
            if str(record.get("junction_id", "")) == junction_id and _active(record, sim_step):
                ped_wait = max(ped_wait, _as_float(record.get("wait_normalized", record.get("ped_wait_normalized", 0.0))))
                crossing_active = crossing_active or bool(_as_float(record.get("crossing_active", 0.0)))
        transit_active = False
        deviation = 0.0
        load = 0.0
        for record in self.transit_records:
            if str(record.get("junction_id", "")) == junction_id and _active(record, sim_step):
                transit_active = True
                deviation = max(deviation, _as_float(record.get("schedule_deviation_normalized", 0.0)))
                load = max(load, _as_float(record.get("passenger_load_normalized", 0.0)))
        sumo_values = self._sumo_vulnerable_context(junction_id, simulator)
        return {
            "ped_wait_normalized": float(np.clip(max(ped_wait, sumo_values["ped_wait_normalized"]), 0.0, 1.0)),
            "crossing_active": bool(crossing_active or sumo_values["crossing_active"]),
            "transit_active": bool(transit_active or sumo_values["transit_active"]),
            "schedule_deviation_normalized": float(np.clip(max(deviation, sumo_values["schedule_deviation_normalized"]), 0.0, 1.0)),
            "passenger_load_normalized": float(np.clip(max(load, sumo_values["passenger_load_normalized"]), 0.0, 1.0)),
        }

    def _sumo_vulnerable_context(self, junction_id: str, simulator: Mapping[str, Any]) -> dict[str, Any]:
        traci = simulator.get("traci")
        values = {
            "ped_wait_normalized": 0.0,
            "crossing_active": False,
            "transit_active": False,
            "schedule_deviation_normalized": 0.0,
            "passenger_load_normalized": 0.0,
        }
        if traci is None:
            return values
        coord = self.coordinates.get(junction_id)
        if coord is None:
            return values
        try:
            persons = list(traci.person.getIDList())
        except Exception:
            persons = []
        waits = []
        for person_id in persons:
            try:
                pos = tuple(map(float, traci.person.getPosition(person_id)))
                if _distance(pos, coord) <= 50.0:
                    waits.append(float(traci.person.getWaitingTime(person_id)))
            except Exception:
                continue
        if waits:
            values["ped_wait_normalized"] = min(max(waits) / 120.0, 1.0)
            values["crossing_active"] = True
        try:
            vehicles = list(traci.vehicle.getIDList())
        except Exception:
            vehicles = []
        transit_count = 0
        for vehicle_id in vehicles:
            try:
                labels = f"{traci.vehicle.getVehicleClass(vehicle_id)} {traci.vehicle.getTypeID(vehicle_id)}".lower()
                pos = tuple(map(float, traci.vehicle.getPosition(vehicle_id)))
            except Exception:
                continue
            if any(token in labels for token in ("bus", "tram", "rail", "public_transport")) and _distance(pos, coord) <= 100.0:
                transit_count += 1
        if transit_count:
            values["transit_active"] = True
            values["passenger_load_normalized"] = min(transit_count / 4.0, 1.0)
        return values
