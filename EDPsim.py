from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from typing import List, Optional, Tuple

import numpy as np
from torch.fx import GraphModule, Node

import Estimate
from hardware_config import load_hardware_specs

logger = logging.getLogger(__name__)
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(_handler)
logger.setLevel(logging.INFO)
logger.propagate = False


@dataclass(frozen=True)
class _HardwareSnapshot:
    footprint: int
    mac_rows: int
    mac_cols: int
    num_pe: int
    gcram_read_bw_density: float
    gcram_write_bw_density: float
    rram_read_bw_density: float
    rram_write_bw_density: float


@lru_cache(maxsize=1)
def _hardware_snapshot() -> _HardwareSnapshot:
    system, tech = load_hardware_specs()
    footprint = system["physical"]["die_footprint"]
    num_pe_layers = system["physical"]["num_pe_layers"]
    num_pe = (footprint // tech["pe"]["footprint"]) * num_pe_layers
    logical = system["logical"]
    mem = tech["mem"]
    return _HardwareSnapshot(
        footprint=footprint,
        mac_rows=logical["mac_R"],
        mac_cols=logical["mac_C"],
        num_pe=num_pe,
        gcram_read_bw_density=mem["GCRAM_read_bw"],
        gcram_write_bw_density=mem["GCRAM_write_bw"],
        rram_read_bw_density=mem["RRAM_read_bw"],
        rram_write_bw_density=mem["RRAM_write_bw"],
    )

# Parallelizable operations
parallelizable_ops = ["matmul", "linear", "conv2d", "add", "mul", "rsub", "sub"]
lut_ops = ["relu", "gelu", "selu"]

class NodeInfo:
    def __init__(
        self,
        node: Node,
        energy: Optional[float] = None,
        latency: Optional[int] = None,
        completed: bool = False,
        exclude: bool = False,
        mac_R: Optional[int] = None,
        mac_C: Optional[int] = None,
    ):
        self.node = node
        self.completed = completed
        self.exclude = exclude  # if True, node is considered pruned and not simulated
        self.start_time = 0
        self.end_time = 0

        # initialize placeholders for linked list
        self.dependants = []
        self.dependencies = []

        # Extract operation name from node name
        self.operation = self._extract_operation_name(node.name)
        hw = _hardware_snapshot()
        self.mac_R = mac_R if mac_R is not None else hw.mac_rows
        self.mac_C = mac_C if mac_C is not None else hw.mac_cols

        # if its parallelizable, we need to store what portions have been computed
        if self.operation in parallelizable_ops and hasattr(self.node.meta.get("val", None), "shape"):
            output_shape = getattr(self.node.meta.get("val", None), "shape", None)
            logger.info("Input nodes for %s with output shape %s", self.node.name, output_shape)
            for input_node in self.node.all_input_nodes:
                logger.info("  dependency %s shape %s", input_node.name, getattr(input_node.meta.get("val", None), "shape", None))
            self.is_x_weight, self.is_y_weight = self.extract_is_xy_weights()
            # get the temporal dimension of the node from its dependencies
            self.X1 = self.extract_temporal_dimension()
            # extract the output stationary matrix for the node
            self.conv2d_output_shape = []  # conv2d modified to be 2d matmul
            self.output_stationary_matrix = self.extract_output_stationary_matrix()
        else:
            self.exclude = True
            self.X1 = None
            self.output_stationary_matrix = None

        # Set energy and latency
        self.energy = energy if energy is not None else 0
        self.latency = latency if latency is not None else 0
    
    def _extract_operation_name(self, node_name: str) -> str:
        """
        Extract the base operation name from a node name.
        Examples:
        - "conv2d_1" -> "conv2d"
        - "relu" -> "relu"
        """
        # Split by underscore and take the first part
        # This handles cases like "linear_6", "conv2d_1", etc.
        if '_' in node_name:
            # Check if the part after underscore is numeric
            parts = node_name.split('_', 1)  # Split only on first underscore
            if len(parts) == 2 and parts[1].isdigit():
                return parts[0]
        # If no numeric suffix found, return the original name
        return node_name

    def extract_temporal_dimension(self) -> int:
        """
        Extracts the temporal dimension of a node to facilitate output stationary parallelisim 
        """
        if self.operation == "mul" or self.operation == "add" or self.operation == "rsub" or self.operation == "sub":
            return 1
        if self.operation == "matmul":
            left = self.node.all_input_nodes[0].meta['val'].shape[-1]
            right = self.node.all_input_nodes[1].meta['val'].shape[-2]
            if left != right:
                raise ValueError("matmul operations must share the same temporal dimension")
            return left
        if self.operation == "linear":
            left = self.node.all_input_nodes[0].meta['val'].shape[-1]
            right = self.node.all_input_nodes[1].meta['val'].shape[-1]
            if left != right:
                raise ValueError("linear operations must share the same temporal dimension")
            return left
        if self.operation == "conv2d":
            for input_node in self.node.all_input_nodes:
                if "weight" in getattr(input_node, "name", ""):
                    return input_node.meta['val'].shape[1] * input_node.meta['val'].shape[2] * input_node.meta['val'].shape[3]

    def extract_output_stationary_matrix(self) -> np.ndarray:
        """
        Extracts the output stationary matrix for a node
        """
        shape = list(self.node.meta['val'].shape)
        # if batch size is not 1
        if shape[0] != 1:
            if len(shape) == 3:
                shape[1] = shape[0]
            elif len(shape) == 4:
                shape[2] = shape[0]
            else:
                raise ValueError(f"Unexpected shape for node {self.node.name}: {shape}")
        if self.operation == "conv2d":
            for node in self.node.all_input_nodes:
                if "weight" in node.name:
                    weight_matrix = node.meta['val'].shape
                else:
                    input_matrix = node.meta['val'].shape
            shape = [1, weight_matrix[0], input_matrix[2] * input_matrix[3]]
            self.conv2d_output_shape = shape
        if len(shape) > 2:
            new_shape = [math.ceil(shape[1] / self.mac_R), math.ceil(shape[2] / self.mac_C)] + list(shape[3:])
        else:
            new_shape = [1, math.ceil(shape[1] / self.mac_R)]
        output_stationary_matrix = np.zeros(new_shape, dtype=bool)
        logger.info("Assigned output stationary matrix shape for %s: %s", self.node.name, new_shape)
        return output_stationary_matrix

    def extract_is_xy_weights(self):
        weights = []
        for node in self.node.all_input_nodes:
            if "weight" in node.name:
                logger.info("Weight input detected for %s: %s", self.node.name, node.name)
                weights.append(node)
        if self.operation == "linear":
            if len(weights) != 1:
                raise ValueError(f"linear operation expects 1 weight matrix, found {len(weights)}")
            return True, False
        if self.operation == "conv2d":
            if len(weights) != 1:
                raise ValueError(f"conv2d operation expects 1 weight matrix, found {len(weights)}")
            return True, False
        return False, False     

class PEStatus(Enum):
    FREE = "free"
    BUSY = "busy"

@dataclass
class ProcessingElement:
    id: int
    status: PEStatus = PEStatus.FREE
    cycles_remaining: int = 0
    activation_bw_consumption: int = 0
    weight_bw_consumption: int = 0
    final_assignment: bool = False
    current_node: Optional[NodeInfo] = None
    macs_occupied: int = 0 

    def is_right_edge(self, shape: Tuple[int, int], position: Tuple[int, int]) -> bool:
        """
        Returns True if the position is on the right edge of the shape
        """
        return position[1] == shape[1] - 1

    def is_bottom_edge(self, shape: Tuple[int, int], position: Tuple[int, int]) -> bool:
        """
        Returns True if the position is on the bottom edge of the shape
        """
        return position[0] == shape[0] - 1
    
# note that this EDPsimulator requires a PyTorch GraphModule for its input or a list of NodeInfo objects. 
class EDPsimulator: 
    "simulates a pruned PyTorch GraphModule"
    def __init__(
        self,
        model: Optional[GraphModule] = None,
        decode: bool = False,
        num_pe: Optional[int] = None,
        nodes_ready: Optional[list[NodeInfo]] = None,
        int_bw: Optional[int] = None,
        mem_bw: Optional[float] = None,
        mac_R: Optional[int] = None,
        mac_C: Optional[int] = None,
        MoE: int = 1,
    ):
        self.model = model
        self.decode = decode
        hw = _hardware_snapshot()
        self.num_pe = num_pe if num_pe is not None else hw.num_pe
        self.pe_array: List[ProcessingElement] = []
        # Use provided memory bandwidths if available, otherwise use default values
        def _bw(default_density: float) -> float:
            density = mem_bw if mem_bw is not None else default_density
            return density * hw.footprint / 2

        self.GCRAM_read_bw = _bw(hw.gcram_read_bw_density)
        self.RRAM_read_bw = _bw(hw.rram_read_bw_density)
        self.GCRAM_write_bw = _bw(hw.gcram_write_bw_density)
        self.RRAM_write_bw = _bw(hw.rram_write_bw_density)
        logger.info(
            "Initialized bandwidths: GCRAM read %s, RRAM read %s, GCRAM write %s, RRAM write %s",
            self.GCRAM_read_bw,
            self.RRAM_read_bw,
            self.GCRAM_write_bw,
            self.RRAM_write_bw,
        )
        self.clock_cycles = 0
        self.bandwidth_limit_reached = False
        self.ic_energy_consumed = 0
        self.GCRAM_energy_consumed = 0
        self.RRAM_energy_consumed = 0
        self.pe_energy_consumed = 0
        self.refresh_energy_consumed = 0
        self.weight_bw_consumption_at_time = []
        self.activation_bw_consumption_at_time = []
        self.mac_utilization_at_time = []
        self.pe_utilization_at_time = []
        self.node_completed_at_time = []
        self.mac_C = mac_C if mac_C is not None else hw.mac_cols
        self.mac_R = mac_R if mac_R is not None else hw.mac_rows


        # get starting nodes; IE nodes without dependencies
        if nodes_ready is None:
            from SimUtilities import prune_graph_module
            self.nodes_ready = []
            for i in range(MoE):
                self.nodes_ready.extend(prune_graph_module(model, parallelizable_ops))
        else:
            self.nodes_ready = nodes_ready
        self.starting_nodes = self.nodes_ready.copy()

        # initialize PE array
        for i in range(self.num_pe):
            self.pe_array.append(ProcessingElement(id=i))
        
    def PEs_empty(self, pe_array: List[ProcessingElement]) -> bool:
        """
        Checks if all PEs are free
        """
        return all(pe.status == PEStatus.FREE for pe in pe_array)

    def get_free_PEs(self) -> List[ProcessingElement]:
        """
        Returns every free PE in the array.
        """
        result = []
        for pe in self.pe_array:
            if pe.status == PEStatus.FREE:
                result.append(pe)
        return result

    def get_mac_utilization(self) -> float:
        """
        Returns the mac utilization as a percent
        """
        total_macs = self.mac_R * self.mac_C * self.num_pe
        occupied_macs = sum(pe.macs_occupied for pe in self.pe_array if pe.status == PEStatus.BUSY)
        return occupied_macs / total_macs

    def get_pe_utilization(self) -> float:
        """
        Returns the PE utilization as a percent
        """
        total_pes = self.num_pe
        occupied_pes = sum(pe.status == PEStatus.BUSY for pe in self.pe_array)
        return occupied_pes / total_pes

    def get_current_bandwidth_consumption(self) -> int:
        """
        Returns the current bandwidth consumption of the PE array
        """
        activation_bw_consumption = sum(pe.activation_bw_consumption for pe in self.pe_array if pe.status == PEStatus.BUSY)
        weight_bw_consumption = sum(pe.weight_bw_consumption for pe in self.pe_array if pe.status == PEStatus.BUSY)
        return activation_bw_consumption, weight_bw_consumption

    def optimal_config(self, node_array: np.ndarray, PE_count: int) -> np.ndarray:
        """
        Returns the optimal configuration of PEs to use for a node
        """
        def place_PE(location: tuple[int, int], result: np.ndarray, PE_count: int, candidates: list[tuple[int, int]], occupied: np.ndarray, top_data: set, left_data: set):
            """places a single PE in the provided location"""
            result[location] = 1
            top_data.add(location[0])
            left_data.add(location[1])
            candidates.remove(location)
            for dy, dx in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                y_cand, x_cand = location[0] + dy, location[1] + dx
                if (0 <= y_cand < result.shape[0] and 
                    0 <= x_cand < result.shape[1] and 
                    result[y_cand, x_cand] == 0 and 
                    occupied[y_cand, x_cand] == 0 and
                    (y_cand, x_cand) not in candidates):
                    candidates.append((y_cand, x_cand))
            return PE_count - 1
        
        result = np.zeros(node_array.shape, dtype=int)
        candidates = []
        left_data = set()
        top_data = set()
        # place first PE in most top left corner that's available 
        while PE_count > 0:

            valid_coords = np.argwhere(np.bitwise_or(node_array, result) == 0)

            best_first_spot = tuple(min(valid_coords, key=lambda coord: coord[0] + coord[1]))
            candidates.append(best_first_spot)
            
            PE_count = place_PE(best_first_spot, result, PE_count, candidates, node_array, left_data, top_data)

            # now place PE's iteratively while minimizing perimeter
            while PE_count > 0:
                # if there are no candidates we need to try a new starting spot
                if not candidates:
                    break

                candidate_scores = {}
                # score all PEs adjacent to the current cluster
                for y_cand, x_cand in candidates:
                        score = 0
                        if (y_cand in left_data):
                            score += 1
                        if (x_cand in top_data):
                            score += 1
                        # store the candidate and its score
                        candidate_scores[(y_cand, x_cand)] = score


                max_score = max(candidate_scores.values())
                candidate_scores = {k: v for k, v in candidate_scores.items() if v == max_score}
                # break ties by prioritizing PEs that match row and column bw consumption
                for y_cand, x_cand in candidate_scores.keys():
                        score = 0
                        if len(left_data) > len(top_data):
                            if (y_cand in left_data):
                                score += 1
                        else:
                            if (x_cand in top_data):
                                score += 1
                        # store the candidate and its score
                        candidate_scores[(y_cand, x_cand)] += score

                max_score = max(candidate_scores.values())
                candidate_scores = {k: v for k, v in candidate_scores.items() if v == max_score}

                # break ties by prioritizing PEs closer to the top left
                best_candidate = min(candidate_scores, key=lambda x: x[0] + x[1])

                # place the PE in the selected best spot
                if best_candidate is not None:
                    PE_count = place_PE(best_candidate, result, PE_count, candidates, node_array, left_data, top_data)

        # once all PEs are placed the optimal config has been found
        return result

    def decrement_optimal_config(self, optimal_config: np.ndarray, bw_type: str, is_x_weight: bool, is_y_weight: bool) -> np.ndarray:
        """
        Decrements the optimal configuration of PEs by setting either the final 
        filled row or final filled column to 0, whichever has fewer PEs
        """
        case = ""
        if bw_type == "activation":
            assert not (is_x_weight and is_y_weight), "activation bw type cannot be decremented if node inputs are both weights"
            if is_x_weight:
                case = "row"
            elif is_y_weight:
                case = "column"
            else: 
                case = "both"
        if bw_type == "weight":
            assert is_x_weight or is_y_weight, "weight bw type cannot be decremented if node inputs are both activations"
            if is_x_weight:
                case = "column"
            if is_y_weight:
                case = "row"
            if is_x_weight and is_y_weight:
                case = "both"
        # Find the final (last) filled row and column
        row_idx = -1
        col_idx = -1
        
        for idx, row in enumerate(optimal_config):
            if row.sum() > 0:
                row_idx = idx
        for idx, col in enumerate(optimal_config.T):
            if col.sum() > 0:
                col_idx = idx
        
        # If no filled rows/columns found, return as is
        if row_idx == -1 or col_idx == -1:
            return optimal_config
        
        if case == "both":
            # Compare which has fewer PEs and set entire row/column to 0
            if optimal_config[row_idx].sum() < optimal_config.T[col_idx].sum():
                optimal_config[row_idx, :] = 0  # Set entire row to 0
            else:
                optimal_config[:, col_idx] = 0  # Set entire column to 0
        elif case == "row":
            optimal_config[row_idx, :] = 0  # Set entire row to 0
        elif case == "column":
            optimal_config[:, col_idx] = 0  # Set entire column to 0
        return optimal_config

    def _layer_matrices(self, node: NodeInfo) -> List[Tuple[Optional[int], np.ndarray]]:
        matrix = node.output_stationary_matrix
        if matrix is None:
            return []
        if matrix.ndim <= 2:
            return [(None, matrix)]
        return [(idx, matrix[:, :, idx]) for idx in range(matrix.shape[2])]

    def _compute_output_matrix_metadata(self, node: NodeInfo) -> tuple[Estimate.Matrix, Tuple[int, int]]:
        output_matrix_shape = list(node.node.meta['val'].shape)
        if self.decode:
            if len(output_matrix_shape) == 3:
                output_matrix_shape[1] = output_matrix_shape[0]
            elif len(output_matrix_shape) == 4:
                output_matrix_shape[2] = output_matrix_shape[0]
        if node.operation == "conv2d":
            output_matrix_shape = node.conv2d_output_shape
        if len(output_matrix_shape) > 2:
            node_output_matrix = Estimate.Matrix(output_matrix_shape[2], output_matrix_shape[1])
            output_tuple = (output_matrix_shape[1], output_matrix_shape[2])
        else:
            node_output_matrix = Estimate.Matrix(output_matrix_shape[1], 1)
            output_tuple = (1, output_matrix_shape[1])
        return node_output_matrix, output_tuple

    def _fit_bandwidth_limits(
        self,
        node: NodeInfo,
        layer_matrix: np.ndarray,
        optimal_config: np.ndarray,
        temp_dim: int,
        node_output_matrix: Estimate.Matrix,
    ) -> Tuple[Optional[np.ndarray], float, float]:
        while True:
            act_bw, weight_bw = Estimate.get_bw_requirement(
                "OS",
                "read",
                optimal_config,
                temp_dim,
                node_output_matrix,
                node.operation,
                node.is_y_weight,
                node.is_x_weight,
            )
            current_act, current_weight = self.get_current_bandwidth_consumption()
            if (
                act_bw + current_act <= self.GCRAM_read_bw
                and weight_bw + current_weight <= self.RRAM_read_bw
            ):
                return optimal_config, act_bw, weight_bw
            if act_bw + current_act > self.GCRAM_read_bw:
                optimal_config = self.decrement_optimal_config(optimal_config, "activation", node.is_x_weight, node.is_y_weight)
            if weight_bw + current_weight > self.RRAM_read_bw:
                optimal_config = self.decrement_optimal_config(optimal_config, "weight", node.is_x_weight, node.is_y_weight)
            pe_count = int(np.sum(optimal_config == 1))
            if pe_count == 0:
                return None, act_bw, weight_bw
            optimal_config = self.optimal_config(layer_matrix, pe_count)

    def _update_energy_counters(
        self,
        node: NodeInfo,
        optimal_config: np.ndarray,
        temp_dim: int,
        node_output_matrix: Estimate.Matrix,
    ) -> None:
        self.pe_energy_consumed += Estimate.calc_pe_energy("OS", optimal_config, temp_dim, node_output_matrix)
        GCRAM_energy, RRAM_energy = Estimate.calc_mem_energy(
            "OS", "read", optimal_config, temp_dim, node_output_matrix, node.operation, node.is_y_weight, node.is_x_weight
        )
        self.RRAM_energy_consumed += RRAM_energy
        self.GCRAM_energy_consumed += GCRAM_energy
        self.ic_energy_consumed += Estimate.calc_int_energy(
            "OS", "read", optimal_config, temp_dim, node_output_matrix, node.operation, node.is_y_weight, node.is_x_weight
        )
        GCRAM_energy, RRAM_energy = Estimate.calc_mem_energy(
            "OS", "write", optimal_config, temp_dim, node_output_matrix, node.operation, node.is_y_weight, node.is_x_weight
        )
        self.RRAM_energy_consumed += RRAM_energy
        self.GCRAM_energy_consumed += GCRAM_energy
        self.ic_energy_consumed += Estimate.calc_int_energy(
            "OS", "write", optimal_config, temp_dim, node_output_matrix, node.operation, node.is_y_weight, node.is_x_weight
        )

    def _charge_lut_energy(
        self,
        node: NodeInfo,
        optimal_config: np.ndarray,
        node_output_matrix: Estimate.Matrix,
    ) -> None:
        for input_node in node.dependants:
            if input_node.operation in lut_ops and not input_node.completed:
                input_node.completed = True
                GCRAM_energy, RRAM_energy = Estimate.calc_mem_energy(
                    "OS", "lut", optimal_config, 1, node_output_matrix, node.operation, node.is_y_weight, node.is_x_weight
                )
                self.RRAM_energy_consumed += RRAM_energy
                self.GCRAM_energy_consumed += GCRAM_energy

    def _assign_pes_to_layer(
        self,
        node: NodeInfo,
        layer_matrix: np.ndarray,
        layer_idx: Optional[int],
        optimal_config: np.ndarray,
        output_matrix_shape: Tuple[int, int],
        activation_bw_consumption_per_PE: float,
        weight_bw_consumption_per_PE: float,
    ) -> None:
        count = 0
        last_assigned_pe: Optional[ProcessingElement] = None
        for y, row in enumerate(optimal_config):
            for x, square in enumerate(row):
                if not square or not self.get_free_PEs():
                    continue
                pe = self.get_free_PEs()[0]
                pe.status = PEStatus.BUSY
                pe.current_node = node
                pe.cycles_remaining = node.latency
                pe.activation_bw_consumption = activation_bw_consumption_per_PE
                pe.weight_bw_consumption = weight_bw_consumption_per_PE
                layer_matrix[y, x] = True
                last_assigned_pe = pe
                count += 1

                if pe.is_right_edge(layer_matrix.shape, (y, x)) and pe.is_bottom_edge(layer_matrix.shape, (y, x)):
                    pe.macs_occupied = (output_matrix_shape[0] % node.mac_R) * (output_matrix_shape[1] % node.mac_C)
                elif pe.is_right_edge(layer_matrix.shape, (y, x)):
                    pe.macs_occupied = (output_matrix_shape[1] % node.mac_C) * node.mac_R
                elif pe.is_bottom_edge(layer_matrix.shape, (y, x)):
                    pe.macs_occupied = (output_matrix_shape[0] % node.mac_R) * node.mac_C
                else:
                    pe.macs_occupied = node.mac_C * node.mac_R
        if count == 0:
            return
        logger.debug("Assigned %s PEs to node %s", count, node.node.name)

        if layer_idx is None:
            node.output_stationary_matrix = layer_matrix
        else:
            node.output_stationary_matrix[:, :, layer_idx] = layer_matrix
        if node.start_time == 0:
            node.start_time = self.clock_cycles
        if np.all(node.output_stationary_matrix) and last_assigned_pe is not None:
            last_assigned_pe.final_assignment = True
            self.nodes_ready.remove(node)

    def assign_compute(self, node: NodeInfo):
        """
        Assigns a node to available PEs, differentiates between parallelizable and non-parallelizable operations. 
        Input: node
        Output: none
        """
        if node.exclude:
            node.start_time = self.clock_cycles
            node.end_time = self.clock_cycles
            self.nodes_ready.remove(node)
            self.modify_dependants(node)
            return

        # if the operation can be parallelized, assign to multiple PEs
        if node.operation in parallelizable_ops:
            layer_matrices = self._layer_matrices(node)
            if not layer_matrices:
                return
            logger.info("Assigning node %s (%s)", node.node.name, node.operation)
            node_output_matrix, output_matrix_shape = self._compute_output_matrix_metadata(node)
            temp_dim = node.X1
            for layer_idx, layer_matrix in layer_matrices:
                available_tiles = int((layer_matrix == 0).sum())
                free_pes = len(self.get_free_PEs())
                PEs_used = min(available_tiles, free_pes)
                if PEs_used == 0:
                    continue
                optimal_config = self.optimal_config(layer_matrix, PEs_used)

                fitted_config, act_bw, weight_bw = self._fit_bandwidth_limits(
                    node, layer_matrix, optimal_config, temp_dim, node_output_matrix
                )
                logger.info(
                    "Assign compute -> node %s layer %s | requested act_bw %.2f, weight_bw %.2f",
                    node.node.name,
                    layer_idx,
                    act_bw,
                    weight_bw,
                )
                if fitted_config is None:
                    self.bandwidth_limit_reached = True
                    return
                optimal_config = fitted_config

                node.latency = (
                    Estimate.calc_pe_delay("OS", optimal_config, temp_dim, node_output_matrix, node.operation)
                    + Estimate.calc_mem_writeback_delay(
                        "OS", optimal_config, temp_dim, node_output_matrix, node.operation, node.is_y_weight, node.is_x_weight
                    )
                )

                pe_count = np.sum(optimal_config == 1)
                weight_bw_consumption_per_PE = weight_bw / pe_count
                activation_bw_consumption_per_PE = act_bw / pe_count
                self._update_energy_counters(node, optimal_config, temp_dim, node_output_matrix)
                self._charge_lut_energy(node, optimal_config, node_output_matrix)
                self._assign_pes_to_layer(
                    node,
                    layer_matrix,
                    layer_idx,
                    optimal_config,
                    output_matrix_shape,
                    activation_bw_consumption_per_PE,
                    weight_bw_consumption_per_PE,
                )
           
    def update_PE_array(self):
        """
        Reduces the count of all occupied PE's time remaining value by min(time_remaining_among_PEs); 
        if == 0 sets status to free and calls modify_dependants(completed_node)
        Input: PE_array
        Output: PE_array
        """
        self.bandwidth_limit_reached = False
        busy_pes = [pe.cycles_remaining for pe in self.pe_array if pe.status == PEStatus.BUSY]
        time_increment = min(busy_pes) if busy_pes else 0
        for pe in self.pe_array:
            if pe.status == PEStatus.BUSY:
                pe.cycles_remaining -= time_increment
                if pe.cycles_remaining <= 0:
                    pe.status = PEStatus.FREE
                    pe.weight_bw_consumption = 0
                    pe.activation_bw_consumption = 0
                    # if it's parallelizable 
                    if pe.current_node.operation in parallelizable_ops:
                        # if it is the last PE computing a node
                        if pe.final_assignment:
                            pe.current_node.end_time = self.clock_cycles
                            pe.final_assignment = False
                            self.modify_dependants(pe.current_node)
                            self.node_completed_at_time.append((pe.current_node.node.name, self.clock_cycles))
                    else: 
                        self.modify_dependants(pe.current_node)
                        self.node_completed_at_time.append((pe.current_node.node.name, self.clock_cycles))
        return time_increment

    def modify_dependants(self, node: NodeInfo):
        """
        Removes the parent node from the dependencies list of all nodes who are dependants, 
        then if no dependants left adds node to nodes_ready
        Input: node 
        Output: none
        """
        logger.info("%s completed at time %s", node.node.name, self.clock_cycles)
        if node.output_stationary_matrix is not None:
            logger.info("output matrix shape: %s", node.output_stationary_matrix.shape)
        for dependant in node.dependants:
            dependant.dependencies.remove(node)
            if len(dependant.dependencies) == 0:
                self.nodes_ready.append(dependant)

    def get_refresh_energy(self):
        """
        Calculates the refresh energy consumed by the GCRAM
        Input: none
        Output: refresh energy consumed
        """
        try:
            self.refresh_energy_consumed = 0
            def get_energy(node: NodeInfo, last_matrix_size: int, completed_nodes: list[NodeInfo]):
                matrix_size = last_matrix_size
                if hasattr(node.node, 'meta') and 'val' in node.node.meta and hasattr(node.node.meta['val'], 'size'):
                    matrix_size = 1
                    for dim in node.node.meta['val'].shape:
                        matrix_size *= dim
                storage_time = 0
                for dependant in node.dependants:
                    if dependant not in completed_nodes:
                        completed_nodes.append(dependant)
                        get_energy(dependant, matrix_size, completed_nodes)
                    if  dependant.start_time - node.end_time > storage_time:
                        storage_time = dependant.start_time - node.end_time
                energy = Estimate.calc_refresh_energy(storage_time, matrix_size)
                self.refresh_energy_consumed += energy
                logger.info(
                    "Node %s waited %s cycles storing %s elements -> refresh energy %s",
                    node.node.name,
                    storage_time,
                    matrix_size,
                    energy,
                )
            completed_nodes = []
            for node in self.starting_nodes:
                completed_nodes.append(node)
                for dependant in node.dependants:
                    if dependant not in completed_nodes:
                        completed_nodes.append(dependant)
                        get_energy(dependant, 0, completed_nodes)
        except Exception:
            logger.exception("Failed to compute refresh energy")
            raise



    def simulate(self):
        """
        Main simulation loop:fno
        Loops per clock cycle while nodes_ready > 0 or PE_array not empty
        - decrement PE's and handle completions
        - assigns nodes so as to occupy as many PEs as possible
        Returns: count of clock iterations
        """
        while len(self.nodes_ready) > 0 or not self.PEs_empty(self.pe_array):
            logger.info("Starting new cycle. Current time: %s", self.clock_cycles)
            mac_utilization = self.get_mac_utilization()
            pe_utilization = self.get_pe_utilization()
            weight_bw_consumption, activation_bw_consumption = self.get_current_bandwidth_consumption()
            cycle_time = self.update_PE_array()
            self.mac_utilization_at_time.append((mac_utilization, cycle_time))
            self.pe_utilization_at_time.append((pe_utilization, cycle_time))
            self.weight_bw_consumption_at_time.append((weight_bw_consumption, cycle_time))
            self.activation_bw_consumption_at_time.append((activation_bw_consumption, cycle_time))
            self.clock_cycles += cycle_time
            logger.info("Cycle completed. Cycle took %s", cycle_time)
            logger.info("---------------------------")
            logger.info("Current PEs busy: %s", len([pe for pe in self.pe_array if pe.status == PEStatus.BUSY]))
            while len(self.nodes_ready) > 0 and self.get_free_PEs() != []:
                self.assign_compute(self.nodes_ready[0])
                if self.bandwidth_limit_reached:
                    break
            logger.info("PEs available after assign compute: %s", len(self.get_free_PEs()))
            logger.info("Current bandwidth consumption: %s", self.get_current_bandwidth_consumption())
            logger.info("Bandwidth limit reached: %s", self.bandwidth_limit_reached)
            logger.info("Nodes ready: %s", self.nodes_ready)
            if self.nodes_ready:
                logger.info("Nodes ready[0]: %s", self.nodes_ready[0].node.name)
        logger.info("Starting refresh energy calculation")
        self.get_refresh_energy()
        logger.info("Simulation completed in %s cycles", self.clock_cycles)
        logger.info(
            "Configured bandwidth (GCRAM rd/wr, RRAM rd/wr): (%s, %s, %s, %s). Peak weight/activation usage: (%s, %s)",
            self.GCRAM_read_bw,
            self.GCRAM_write_bw,
            self.RRAM_read_bw,
            self.RRAM_write_bw,
            max(self.weight_bw_consumption_at_time, default=(0, 0)),
            max(self.activation_bw_consumption_at_time, default=(0, 0)),
        )
        total_mem_energy = self.RRAM_energy_consumed + self.GCRAM_energy_consumed
        logger.info(
            "Energy summary -> Refresh: %s, IC: %s, PE: %s, RRAM: %s, GCRAM: %s, Total MEM: %s, Total: %s",
            self.refresh_energy_consumed,
            self.ic_energy_consumed,
            self.pe_energy_consumed,
            self.RRAM_energy_consumed,
            self.GCRAM_energy_consumed,
            total_mem_energy,
            self.refresh_energy_consumed + self.ic_energy_consumed + self.pe_energy_consumed + total_mem_energy,
        )
