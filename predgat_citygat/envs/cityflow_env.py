"""CityFlow environment wrapper for existing real roadnet and flow files."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np

from citygat.civic_data import CivicDataProvider

CITYFLOW_CONFIGS = {
    "jinan": {
        "roadnet": "../envs/Jinan/roadnet_3_4.json",
        "flow": "../envs/Jinan/anon_3_4_jinan_real.json",
        "flow_variants": [
            "../envs/Jinan/anon_3_4_jinan_real_2000.json",
            "../envs/Jinan/anon_3_4_jinan_real_2500.json",
        ],
        "grid_rows": 3,
        "grid_cols": 4,
        "num_intersections": 12,
    },
    "hangzhou": {
        "roadnet": "../envs/Hangzhou/roadnet_4_4.json",
        "flow": "../envs/Hangzhou/anon_4_4_hangzhou_real.json",
        "flow_variants": [
            "../envs/Hangzhou/anon_4_4_hangzhou_real_5734.json",
            "../envs/Hangzhou/anon_4_4_hangzhou_real_5816.json",
        ],
        "grid_rows": 4,
        "grid_cols": 4,
        "num_intersections": 16,
    },
    "newyork": {
        "roadnet": "../envs/New York/roadnet_28_7.json",
        "flow": "../envs/New York/anon_28_7_newyork_real_double.json",
        "flow_variants": [
            "../envs/New York/anon_28_7_newyork_real_triple.json",
        ],
        "grid_rows": 7,
        "grid_cols": 28,
        "num_intersections": 196,
    },
}


class CityFlowEnv:
    """CityFlow wrapper that filters virtual intersections and writes temp config JSON.

    Args:
        name: Dataset key.
        flow_variant: Optional alternate flow path.
        action_interval: Signal action interval.
        max_steps: Maximum steps per episode.
        seed: Random seed.
        civic_config: Optional data-source mapping for civic signals.
    """

    def __init__(
        self,
        name: str = "jinan",
        flow_variant: str | None = None,
        action_interval: int = 10,
        max_steps: int = 3600,
        seed: int = 42,
        civic_config: dict[str, Any] | None = None,
    ) -> None:
        self.name = name
        self.project_root = Path(__file__).resolve().parents[1]
        cfg = CITYFLOW_CONFIGS[name]
        self.roadnet_path = (self.project_root / str(cfg["roadnet"])).resolve()
        self.flow_path = (self.project_root / (flow_variant or str(cfg["flow"]))).resolve()
        self.action_interval = action_interval
        self.max_steps = max_steps
        self.seed = seed
        self.engine: Any | None = None
        self.config_temp: tempfile.NamedTemporaryFile[str] | None = None
        self.step_count = 0
        self.graph, self.coordinates, self.intersections, self.legal_phases = self._parse_roadnet()
        self.junction_ids = list(self.intersections)
        self.current_phase = {jid: 0 for jid in self.junction_ids}
        self.elapsed = {jid: action_interval for jid in self.junction_ids}
        self.civic_config = civic_config or {}
        self.prev_arrived = 0
        self._init_civic_provider()

    def _init_civic_provider(self) -> None:
        self.civic_provider = CivicDataProvider(
            self.graph,
            self.coordinates,
            self.project_root,
            self.civic_config,
            action_interval=self.action_interval,
        )

    def _parse_roadnet(self) -> tuple[nx.DiGraph, dict[str, tuple[float, float]], list[str], dict[str, list[int]]]:
        if not self.roadnet_path.exists() or not self.flow_path.exists():
            raise RuntimeError(f"CityFlow files missing: roadnet={self.roadnet_path}, flow={self.flow_path}")
        with open(self.roadnet_path, encoding="utf-8") as f:
            data = json.load(f)
        graph = nx.DiGraph()
        coordinates: dict[str, tuple[float, float]] = {}
        intersections = []
        legal_phases: dict[str, list[int]] = {}
        for item in data.get("intersections", []):
            if bool(item.get("virtual", False)):
                continue
            iid = str(item["id"])
            point = item.get("point", {})
            coordinates[iid] = (float(point.get("x", 0.0)), float(point.get("y", 0.0)))
            graph.add_node(iid)
            intersections.append(iid)
            phases = item.get("trafficLight", {}).get("lightphases", [])
            legal = [
                idx
                for idx, phase in enumerate(phases)
                if len(list(phase.get("availableRoadLinks", []))) > 0 and float(phase.get("time", 0.0)) > 0.0
            ]
            legal_phases[iid] = legal or [0]
        for road in data.get("roads", []):
            start = str(road.get("startIntersection", ""))
            end = str(road.get("endIntersection", ""))
            if start in graph and end in graph:
                graph.add_edge(start, end, road_id=road.get("id"))
        return graph, coordinates, intersections, legal_phases

    def _write_config(self) -> str:
        data_dir = self.roadnet_path.parent.as_posix().rstrip("/") + "/"
        cfg = {
            "interval": 1.0,
            "seed": self.seed,
            "dir": data_dir,
            "roadnetFile": self.roadnet_path.name,
            "flowFile": self.flow_path.name,
            "rlTrafficLight": True,
            "saveReplay": False,
            "roadnetLogFile": "",
            "replayLogFile": "",
        }
        temp = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8")
        json.dump(cfg, temp)
        temp.flush()
        temp.close()
        self.config_temp = temp
        return temp.name

    def _ensure_engine(self) -> Any:
        if self.engine is not None:
            return self.engine
        try:
            import cityflow  # type: ignore
        except ImportError as exc:
            raise RuntimeError("cityflow is not installed. Install CityFlow before using CityFlowEnv.") from exc
        config_path = self._write_config()
        try:
            self.engine = cityflow.Engine(config_path, thread_num=1)
        except Exception as exc:
            raise RuntimeError(
                f"CityFlow Engine init failed. Check roadnet={self.roadnet_path}, flow={self.flow_path}, config={config_path}"
            ) from exc
        return self.engine

    def reset(self) -> dict[str, np.ndarray]:
        """Create a new CityFlow engine and return observations.

        Returns:
            Initial observation mapping.
        """

        self.engine = None
        self._ensure_engine()
        self.step_count = 0
        self.prev_arrived = 0
        self.current_phase = {jid: 0 for jid in self.junction_ids}
        self.elapsed = {jid: self.action_interval for jid in self.junction_ids}
        self._init_civic_provider()
        return self._observations()

    def step(self, actions: dict[str, int]) -> tuple[dict[str, np.ndarray], dict[str, float], dict[str, bool], dict[str, Any]]:
        """Apply phase actions and advance CityFlow.

        Args:
            actions: Phase per junction.

        Returns:
            ``(observations, rewards, dones, info)``.
        """

        engine = self._ensure_engine()
        for junction_id, phase in actions.items():
            if junction_id in self.current_phase:
                if int(phase) == self.current_phase[junction_id]:
                    self.elapsed[junction_id] += self.action_interval
                else:
                    self.elapsed[junction_id] = 0
                self.current_phase[junction_id] = int(phase)
                try:
                    engine.set_tl_phase(junction_id, int(phase))
                except AttributeError:
                    engine.set_tl_phase(junction_id, int(phase))
        for _ in range(self.action_interval):
            engine.next_step()
            self.step_count += 1
        obs = self._observations()
        rewards = {jid: -float(np.mean(obs[jid][: min(8, obs[jid].size)])) for jid in obs}
        done = self.step_count >= self.max_steps
        current_arrived = int(getattr(engine, "get_finished_vehicle_count", lambda: 0)())
        arrived_interval = current_arrived - self.prev_arrived
        self.prev_arrived = current_arrived
        info = {"step": self.step_count, "arrived": arrived_interval}
        return obs, rewards, {jid: done for jid in obs}, info

    def _observations(self) -> dict[str, np.ndarray]:
        engine = self._ensure_engine()
        lane_counts = engine.get_lane_vehicle_count()
        lane_waits = getattr(engine, "get_lane_waiting_vehicle_count", lambda: {})()
        observations: dict[str, np.ndarray] = {}
        for junction_id in self.junction_ids:
            incident_lanes = [k for k in lane_counts if junction_id in k][:8]
            queues = [float(lane_counts.get(lane, 0.0)) for lane in incident_lanes]
            waits = [float(lane_waits.get(lane, 0.0)) for lane in incident_lanes]
            occupancy = [min(q / 30.0, 1.0) for q in queues]
            phase_count = max(1, max(self.legal_phases.get(junction_id, [0])) + 1)
            phase_onehot = [float(i == self.current_phase[junction_id]) for i in range(phase_count)]
            neighbor_occ = []
            for nbr in self.get_neighbor_map().get(junction_id, [])[:4]:
                nbr_lanes = [k for k in lane_counts if nbr in k][:8]
                vals = [min(float(lane_counts.get(lane, 0.0)) / 30.0, 1.0) for lane in nbr_lanes]
                neighbor_occ.append(float(np.mean(vals)) if vals else 0.0)
            values = queues + waits + occupancy + phase_onehot + [self.elapsed[junction_id] / 10.0] + neighbor_occ
            observations[junction_id] = np.asarray(values, dtype=np.float32)
        return observations

    def get_graph(self) -> nx.DiGraph:
        """Return controlled-intersection graph.

        Returns:
            Directed graph.
        """

        return self.graph

    def get_neighbor_map(self) -> dict[str, list[str]]:
        """Return outgoing neighbor map.

        Returns:
            Neighbor map.
        """

        return {node: list(self.graph.successors(node)) for node in self.graph.nodes}

    def get_civic_context(self, junction_id: str, sim_step: int) -> dict[str, Any]:
        """Return combined data-backed civic context.

        Args:
            junction_id: Junction ID.
            sim_step: Simulation step.

        Returns:
            Combined context dictionary.
        """

        return self.civic_provider.context_for(junction_id, sim_step, {"engine": self.engine, "env": "cityflow"})

    def get_legal_phases(self, junction_id: str) -> list[int]:
        """Return legal phases for a junction.

        Args:
            junction_id: Junction ID.

        Returns:
            Legal phases.
        """

        return list(self.legal_phases.get(junction_id, [0]))

    def get_phase_duration_elapsed(self, junction_id: str) -> int:
        """Return elapsed phase duration.

        Args:
            junction_id: Junction ID.

        Returns:
            Elapsed duration in steps.
        """

        return int(self.elapsed.get(junction_id, self.action_interval))

    def get_current_phase(self, junction_id: str) -> int:
        """Return the tracked CityFlow signal phase."""

        return int(self.current_phase.get(junction_id, 0))

    def close(self) -> None:
        """Release CityFlow engine reference."""

        self.engine = None
