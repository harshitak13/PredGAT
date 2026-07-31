"""SUMO environment wrapper for existing 4x4 and 7x28 assets."""

from __future__ import annotations

import os
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np

from citygat.civic_data import CivicDataProvider

SUMO_CONFIGS = {
    "4x4": "../envs/4x4/4x4.sumocfg",
    "7x28": "../envs/7x28/7x28.sumocfg",
}


class SumoEnv:
    """traci-backed SUMO wrapper with data-backed civic context.

    Args:
        name: ``4x4`` or ``7x28``.
        sumocfg: Optional explicit config path relative to project root.
        action_interval: Signal action interval in simulator seconds.
        max_steps: Maximum episode steps.
        seed: Random seed.
        use_gui: Whether to launch ``sumo-gui`` instead of ``sumo``.
        civic_config: Optional data-source mapping for civic signals.
    """

    def __init__(
        self,
        name: str = "4x4",
        sumocfg: str | None = None,
        action_interval: int = 10,
        max_steps: int = 3600,
        seed: int = 42,
        use_gui: bool = False,
        civic_config: dict[str, Any] | None = None,
    ) -> None:
        self.name = name
        self.project_root = Path(__file__).resolve().parents[1]
        self.sumocfg = (self.project_root / (sumocfg or SUMO_CONFIGS[name])).resolve()
        self.action_interval = action_interval
        self.max_steps = max_steps
        self.seed = seed
        self.use_gui = use_gui
        self.traci: Any | None = None
        self.step_count = 0
        self.graph, self.coordinates = self._parse_graph()
        self.junction_ids = list(self.graph.nodes)
        # Manually tracked phase state (mirrors CityFlowEnv pattern) so that
        # get_phase_duration_elapsed() returns the true held duration instead
        # of being reset by every setPhase() call to TraCI.
        self.current_phase: dict[str, int] = {jid: 0 for jid in self.junction_ids}
        self.elapsed: dict[str, int] = {jid: self.action_interval for jid in self.junction_ids}
        self.civic_config = civic_config or {}
        self._init_civic_provider()

    def _init_civic_provider(self) -> None:
        self.civic_provider = CivicDataProvider(
            self.graph,
            self.coordinates,
            self.project_root,
            self.civic_config,
            action_interval=self.action_interval,
        )

    def _parse_graph(self) -> tuple[nx.DiGraph, dict[str, tuple[float, float]]]:
        full_graph = nx.DiGraph()
        coordinates_all: dict[str, tuple[float, float]] = {}
        net_file = self.sumocfg.with_suffix(".net.xml")
        if not net_file.exists():
            tree_cfg = ET.parse(self.sumocfg)
            net_value = tree_cfg.find(".//net-file")
            if net_value is not None:
                net_file = (self.sumocfg.parent / str(net_value.attrib.get("value", ""))).resolve()
        tree = ET.parse(net_file)
        tl_ids = {str(logic.attrib.get("id", "")) for logic in tree.findall("tlLogic")}
        for junction in tree.findall("junction"):
            jid = str(junction.attrib.get("id", ""))
            if not jid or jid.startswith(":") or junction.attrib.get("type") == "internal":
                continue
            x = float(junction.attrib.get("x", 0.0))
            y = float(junction.attrib.get("y", 0.0))
            full_graph.add_node(jid)
            coordinates_all[jid] = (x, y)
            if junction.attrib.get("type") == "traffic_light":
                tl_ids.add(jid)
        for edge in tree.findall("edge"):
            src = edge.attrib.get("from")
            dst = edge.attrib.get("to")
            if src in full_graph and dst in full_graph:
                full_graph.add_edge(str(src), str(dst))
        controlled = [node for node in full_graph.nodes if node in tl_ids]
        graph = full_graph.subgraph(controlled).copy()
        coordinates = {node: coordinates_all[node] for node in controlled}
        return graph, coordinates

    def _ensure_traci(self) -> Any:
        if self.traci is not None:
            return self.traci
        try:
            import traci  # type: ignore
        except ImportError as exc:
            raise RuntimeError("SUMO traci is not installed. Install SUMO/traci before using SumoEnv.") from exc
        self.traci = traci
        return traci

    def reset(self) -> dict[str, np.ndarray]:
        """Start SUMO and return initial observations.

        Returns:
            Mapping from junction ID to flat observation vector.
        """

        traci = self._ensure_traci()
        if traci.isLoaded():
            traci.close()
        binary = "sumo-gui" if self.use_gui else "sumo"
        last_error: Exception | None = None
        for _ in range(3):
            try:
                cwd = os.getcwd()
                os.chdir(self.sumocfg.parent)
                traci.start(
                    [
                        binary,
                        "-c",
                        str(self.sumocfg),
                        "--seed",
                        str(self.seed),
                        "--no-warnings",
                        "true",
                    ]
                )
                os.chdir(cwd)
                self.step_count = 0
                self.current_phase = {jid: 0 for jid in self.junction_ids}
                self.elapsed = {jid: self.action_interval for jid in self.junction_ids}
                self._init_civic_provider()
                return self._observations()
            except Exception as exc:  # traci raises custom exceptions
                last_error = exc
                time.sleep(2.0)
        raise RuntimeError(f"traci connection failed for {self.sumocfg}: {last_error}")

    def step(self, actions: dict[str, int]) -> tuple[dict[str, np.ndarray], dict[str, float], dict[str, bool], dict[str, Any]]:
        """Apply actions for one action interval.

        Args:
            actions: Phase action per junction.

        Returns:
            ``(observations, rewards, dones, info)``.
        """

        traci = self._ensure_traci()
        for junction_id, phase in actions.items():
            if junction_id in set(traci.trafficlight.getIDList()):
                if int(phase) == self.current_phase.get(junction_id, -1):
                    # Holding same phase — accumulate elapsed green time
                    self.elapsed[junction_id] = self.elapsed.get(junction_id, 0) + self.action_interval
                else:
                    # Phase switch — reset elapsed and apply to simulator
                    self.elapsed[junction_id] = 0
                    self.current_phase[junction_id] = int(phase)
                    traci.trafficlight.setPhase(junction_id, int(phase))
        arrived = 0
        departed = 0
        for _ in range(self.action_interval):
            traci.simulationStep()
            self.step_count += 1
            arrived += int(traci.simulation.getArrivedNumber())
            departed += int(traci.simulation.getDepartedNumber())
        obs = self._observations()
        rewards = {jid: -float(np.mean(obs[jid][: min(8, obs[jid].size)])) for jid in obs}
        done_flag = self.step_count >= self.max_steps or traci.simulation.getMinExpectedNumber() == 0
        dones = {jid: done_flag for jid in obs}
        info = {
            "step": self.step_count,
            "arrived": arrived,
            "departed": departed,
            "min_expected": int(traci.simulation.getMinExpectedNumber()),
        }
        return obs, rewards, dones, info

    def _observations(self) -> dict[str, np.ndarray]:
        traci = self._ensure_traci()
        tls_ids = list(traci.trafficlight.getIDList()) or self.junction_ids
        observations: dict[str, np.ndarray] = {}
        for junction_id in tls_ids:
            lanes = list(traci.trafficlight.getControlledLanes(junction_id))
            if not lanes:
                lanes = []
            queues = [float(traci.lane.getLastStepHaltingNumber(lane)) for lane in lanes[:8]]
            waits = [float(traci.lane.getWaitingTime(lane)) for lane in lanes[:8]]
            occ = [float(traci.lane.getLastStepOccupancy(lane)) / 100.0 for lane in lanes[:8]]
            phase_count = max(1, len(traci.trafficlight.getAllProgramLogics(junction_id)[0].phases))
            phase = int(traci.trafficlight.getPhase(junction_id)) if phase_count else 0
            phase_onehot = [float(k == phase) for k in range(min(8, phase_count))]
            elapsed = [float(self.get_phase_duration_elapsed(junction_id)) / max(self.action_interval, 1)]
            neighbor_occ = []
            for nbr in self.get_neighbor_map().get(junction_id, [])[:4]:
                nbr_lanes = list(traci.trafficlight.getControlledLanes(nbr)) if nbr in tls_ids else []
                values = [float(traci.lane.getLastStepOccupancy(lane)) / 100.0 for lane in nbr_lanes[:8]]
                neighbor_occ.append(float(np.mean(values)) if values else 0.0)
            values = queues + waits + occ + phase_onehot + elapsed + neighbor_occ
            observations[junction_id] = np.asarray(values, dtype=np.float32)
        return observations

    def get_graph(self) -> nx.DiGraph:
        """Return the parsed junction graph.

        Returns:
            Directed NetworkX graph.
        """

        return self.graph

    def get_neighbor_map(self) -> dict[str, list[str]]:
        """Return outgoing neighbors for each controlled junction.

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

        return self.civic_provider.context_for(junction_id, sim_step, {"traci": self._ensure_traci(), "env": "sumo"})

    def get_legal_phases(self, junction_id: str) -> list[int]:
        """Return legal signal phase IDs.

        Args:
            junction_id: Junction ID.

        Returns:
            Legal phase list.
        """

        traci = self._ensure_traci()
        tls_ids = set(traci.trafficlight.getIDList())
        if junction_id not in tls_ids:
            return [0]
        phases = traci.trafficlight.getAllProgramLogics(junction_id)[0].phases
        legal = []
        for idx, phase in enumerate(phases):
            state = str(getattr(phase, "state", ""))
            if state and "y" not in state.lower() and any(token in state for token in ("G", "g")):
                legal.append(idx)
        return legal or list(range(len(phases))) or [0]

    def get_phase_duration_elapsed(self, junction_id: str) -> int:
        """Return elapsed phase duration in seconds from manually tracked state.

        Args:
            junction_id: Junction ID.

        Returns:
            Elapsed green time in seconds.
        """

        return int(self.elapsed.get(junction_id, self.action_interval))

    def get_current_phase(self, junction_id: str) -> int:
        """Return the tracked current phase for a junction."""

        return int(self.current_phase.get(junction_id, 0))

    def close(self) -> None:
        """Close the traci connection."""

        if self.traci is not None and self.traci.isLoaded():
            self.traci.close()
