from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from hardware_config import load_hardware_specs


@dataclass(frozen=True)
class _EstimateConstants:
    mac_R: int
    mac_C: int
    pe_energy: float
    clk_freq: float
    precision: float
    r_mem_read_energy: float
    r_mem_write_energy: float
    gc_mem_read_energy: float
    gc_mem_write_energy: float
    gc_mem_refresh_energy: float
    gc_mem_refresh_rate: float
    r_mem_read_bw: float
    r_mem_write_bw: float
    gc_mem_read_bw: float
    gc_mem_write_bw: float
    int_read_energy: float
    int_write_energy: float
    r_int_read_bw: float
    gc_int_read_bw: float
    r_int_write_bw: float
    gc_int_write_bw: float


@lru_cache(maxsize=1)
def _load_constants() -> _EstimateConstants:
    system, tech = load_hardware_specs()
    footprint = system["physical"]["die_footprint"]
    logical = system["logical"]
    mem = tech["mem"]
    interconnect = tech["int"]
    return _EstimateConstants(
        mac_R=logical["mac_R"],
        mac_C=logical["mac_C"],
        pe_energy=tech["pe"]["energy"],
        clk_freq=tech["pe"]["clk_freq"],
        precision=tech["pe"]["precision"],
        r_mem_read_energy=mem["RRAM_read_energy"],
        r_mem_write_energy=mem["RRAM_write_energy"],
        gc_mem_read_energy=mem["GCRAM_read_energy"],
        gc_mem_write_energy=mem["GCRAM_write_energy"],
        gc_mem_refresh_energy=mem["GCRAM_refresh_energy"],
        gc_mem_refresh_rate=mem.get("GCRAM_refresh_rate", 1.0),
        r_mem_read_bw=mem["RRAM_read_bw"] * footprint,
        r_mem_write_bw=mem["RRAM_write_bw"] * footprint,
        gc_mem_read_bw=mem["GCRAM_read_bw"] * footprint,
        gc_mem_write_bw=mem["GCRAM_write_bw"] * footprint,
        int_read_energy=interconnect["read_energy"],
        int_write_energy=interconnect["write_energy"],
        r_int_read_bw=interconnect["RRAM_read_bw"] * footprint,
        gc_int_read_bw=interconnect["GCRAM_read_bw"] * footprint,
        r_int_write_bw=interconnect["RRAM_write_bw"] * footprint,
        gc_int_write_bw=interconnect["GCRAM_write_bw"] * footprint,
    )

# Parallelizable operations
parallelizable_ops = ["matmul", "mul", "conv2d", "linear", "add", "sub", "rsub"]

############################################
################ PRIMITIVES ################
############################################

''' Analytical model-based energy and delay estimation'''
class Matrix:
    ''' It is a  matrix not tensor. We will deal with tensor as multiple layers of matrices'''
    def __init__(self, x, y):
        self.x = x
        self.y = y

def get_edge_element(matrix_length, grid_length, len_per_grid):
    return matrix_length - (grid_length-1) * len_per_grid

def get_positions(pe_grid):
    positions = []
    for i, row in enumerate(pe_grid):
        for j, val in enumerate(row):
            if val == 1:
                positions.append((i, j))
    return positions

def calc_mac_count(dataflow, pe_grid, temp_dim, out_matrix):
    ''' count how many macs needed with the dataflow assumption'''
    const = _load_constants()
    R = const.mac_R
    C = const.mac_C
    grid_y = len(pe_grid)
    grid_x = len(pe_grid[0]) if grid_y > 0 else 0
    if grid_x <= 0 or grid_y <= 0:
        raise ValueError("pe_grid dimension is zero")
    if math.ceil(out_matrix.x / C) != grid_x:
        raise ValueError("pe_grid x dimension is mismatched with out_matrix size")
    if math.ceil(out_matrix.y / R) != grid_y:
        raise ValueError("pe_grid y dimension is mismatched with out_matrix size")
    
    element_count  = 0

    if dataflow == "OS":
        positions = get_positions(pe_grid)

        edge_element_x = get_edge_element(out_matrix.x, grid_x, C)
        edge_element_y = get_edge_element(out_matrix.y, grid_y, R)

        for (i, j) in positions:
            if i == grid_y-1 and j == grid_x-1:
                element_count += edge_element_x*edge_element_y
            elif i == grid_y-1:
                element_count += C*edge_element_y
            elif j == grid_x-1:
                element_count += edge_element_x*R
            else:
                element_count += C*R                

        count = element_count * temp_dim
    return count

def count_mem_access(dataflow, access_type, pe_grid, temp_dim, out_matrix, op_type, is_Lmat_weight, is_Rmat_weight):
    '''
    for read, mapping and data reuse has to be considered with R, C, num_PE.
    for write, output matrix size is needed only.
    '''
    const = _load_constants()
    R = const.mac_R
    C = const.mac_C
    grid_y = len(pe_grid)
    grid_x = len(pe_grid[0]) if grid_y > 0 else 0

    act_element_count = 0
    weight_element_count = 0

    if dataflow != "OS":
        raise ValueError("dataflow type is not OS")

    positions = get_positions(pe_grid)
    edge_element_x = get_edge_element(out_matrix.x, grid_x, C)
    edge_element_y = get_edge_element(out_matrix.y, grid_y, R)

    if access_type == "read":
        row_set = {i for i, _ in positions}
        col_set = {j for _, j in positions}

        def _accumulate(indices, max_index, edge_value, base_value, is_weight_flag):
            act = 0
            weight = 0
            for idx in indices:
                length = edge_value if idx == max_index else base_value
                if is_weight_flag:
                    weight += length
                else:
                    act += length
            return act, weight

        if op_type in ["matmul", "conv2d"]:
            row_act, row_weight = _accumulate(row_set, grid_y - 1, edge_element_y, R, is_Lmat_weight)
            col_act, col_weight = _accumulate(col_set, grid_x - 1, edge_element_x, C, is_Rmat_weight)
            act_element_count = row_act + col_act
            weight_element_count = row_weight + col_weight
            act_count = act_element_count * temp_dim
            weight_count = weight_element_count * temp_dim

        elif op_type == "linear":
            row_act, row_weight = _accumulate(row_set, grid_y - 1, edge_element_y, R, is_Lmat_weight)
            col_act, col_weight = _accumulate(col_set, grid_x - 1, edge_element_x, C, is_Rmat_weight)
            act_element_count = row_act + col_act
            weight_element_count = row_weight + col_weight
            act_count = act_element_count * temp_dim
            weight_count = weight_element_count * temp_dim

            # Preserve existing bias-handling side effect (currently unused in count computation)
            for (i, j) in positions:
                if i == grid_y - 1 and j == grid_x - 1:
                    act_element_count += edge_element_x * edge_element_y
                elif i == grid_y - 1:
                    act_element_count += C * edge_element_y
                elif j == grid_x - 1:
                    act_element_count += edge_element_x * R
                else:
                    act_element_count += C * R

        elif op_type in ["add", "sub", "mul", "rsub"]:
            for (i, j) in positions:
                if i == grid_y - 1 and j == grid_x - 1:
                    elements = edge_element_x * edge_element_y
                    if is_Lmat_weight:
                        weight_element_count += elements
                    else:
                        act_element_count += elements
                    if is_Rmat_weight:
                        weight_element_count += elements
                    else:
                        act_element_count += elements
                elif i == grid_y - 1:
                    elements = C * edge_element_y
                    if is_Lmat_weight:
                        weight_element_count += elements
                    else:
                        act_element_count += elements
                    if is_Rmat_weight:
                        weight_element_count += elements
                    else:
                        act_element_count += elements
                elif j == grid_x - 1:
                    elements = edge_element_x * R
                    if is_Lmat_weight:
                        weight_element_count += elements
                    else:
                        act_element_count += elements
                    if is_Rmat_weight:
                        weight_element_count += elements
                    else:
                        act_element_count += elements
                else:
                    elements = C * R
                    if is_Lmat_weight:
                        weight_element_count += elements
                    else:
                        act_element_count += elements
                    if is_Rmat_weight:
                        weight_element_count += elements
                    else:
                        act_element_count += elements

            if temp_dim != 1:
                raise ValueError("temp_dim should be 1 for add, sub, mul, rsub operations.")
            act_count = act_element_count * temp_dim
            weight_count = weight_element_count * temp_dim
        else:
            raise ValueError("op_type is not supported for memory access count.")

        return act_count, weight_count

    elif access_type in ("write", "lut"):
        for (i, j) in positions:
            if i == grid_y - 1 and j == grid_x - 1:
                act_element_count += edge_element_x * edge_element_y
            elif i == grid_y - 1:
                act_element_count += C * edge_element_y
            elif j == grid_x - 1:
                act_element_count += edge_element_x * R
            else:
                act_element_count += C * R

        if weight_element_count != 0:
            raise ValueError("weight_element_count should be zero for write or lut access type.")
        act_count = act_element_count
        weight_count = weight_element_count
        return act_count, weight_count

    else:
        raise ValueError("memory access type is neither read or write.")


########################################
################ ENERGY ################
########################################

def calc_pe_energy(dataflow, pe_grid, temp_dim, out_matrix):
    '''
    Dataflow can be OS, WS, IS which are our proposed fine-grain partitioning.
    Conventional ones are baseOS, baseWS, base IS.
    '''
    const = _load_constants()
    mac_count = calc_mac_count(dataflow, pe_grid, temp_dim, out_matrix)
    energy = const.pe_energy * mac_count
    return energy

def calc_mem_energy(dataflow, access_type, pe_grid, temp_dim, out_matrix, op_type, is_Lmat_weight, is_Rmat_weight):
    '''
    for read, weights from RRAM and activations from GCRAM in precision.
    for writie, actications to GCRAM only in doubled triple precision.
    '''
    const = _load_constants()
    act_count, weight_count = count_mem_access(dataflow, access_type, pe_grid, temp_dim, out_matrix, op_type, is_Lmat_weight, is_Rmat_weight)
    if access_type == "read":
        act_energy = const.gc_mem_read_energy * act_count * const.precision
        weight_energy = const.r_mem_read_energy * weight_count * const.precision
    elif access_type == "write":
        act_energy = const.gc_mem_write_energy * act_count * (const.precision * 3)
        weight_energy = 0
    elif access_type == "lut":
        act_energy = (const.gc_mem_read_energy * (const.precision * 3) + const.gc_mem_write_energy * const.precision) * act_count
        weight_energy = 0
    else:
        raise ValueError("memory access type is neither read or write.")
    return act_energy, weight_energy

def calc_int_energy(dataflow, access_type, pe_grid, temp_dim, out_matrix, op_type, is_Lmat_weight, is_Rmat_weight):
    const = _load_constants()
    act_count, weight_count = count_mem_access(dataflow, access_type, pe_grid, temp_dim, out_matrix, op_type, is_Lmat_weight, is_Rmat_weight)
    count = act_count + weight_count
    if access_type == "read":
        energy = const.int_read_energy * count * const.precision
    elif access_type == "write":
        energy = const.int_write_energy * count * const.precision * 3
    else:
        raise ValueError("memory access type is neither read or write.")
    return energy

def calc_refresh_energy(storage_time, elements_stored):
    """
    provides refresh energy consumption for GCRAM 
    given amount of data stored and time it is stored for
    """
    const = _load_constants()
    refresh_cycles = ((storage_time * const.clk_freq) / 1000) / const.gc_mem_refresh_rate
    if refresh_cycles < 1:
        refresh_cycles = 0
    refresh_energy = refresh_cycles * const.gc_mem_refresh_energy * elements_stored * const.precision
    return refresh_energy

#######################################
################ DELAY ################
#######################################

def calc_pe_delay_internal(dataflow, pe_grid, temp_dim, out_matrix, op_type):
    '''
    delay in clock cycle
    '''
    const = _load_constants()
    R = const.mac_R
    C = const.mac_C
    if dataflow == "OS":
        if op_type in ["matmul", "conv2d"]:
            act_delay = temp_dim 
            weight_delay = temp_dim
        elif op_type == "linear":
            act_delay = temp_dim
            weight_delay = temp_dim + max(R, C)  # bias is added to the weight delay
        elif op_type in ["add", "sub", "mul", "rsub"]:
            act_delay = max(R, C)    # assuming consistent bw
            weight_delay = max(R, C)   # assuming consistent bw
        else:
            raise ValueError("op_type is not supported for PE delay calculation.")
    else:
        raise ValueError("dataflow type is not OS")
    return act_delay, weight_delay

def calc_pe_delay(dataflow, pe_grid, temp_dim, out_matrix, op_type):
    '''
    max of activation and weight delay in clock cycle
    '''
    act_delay, weight_delay = calc_pe_delay_internal(dataflow, pe_grid, temp_dim, out_matrix, op_type)
    return max(act_delay, weight_delay)

def calc_mem_writeback_delay(dataflow, pe_grid, temp_dim, out_matrix, op_type, is_Lmat_weight, is_Rmat_weight):
    '''
    delay in clock cycle of pe
    (bit count / Gbps) * GHz = cycle count
    '''
    const = _load_constants()
    act_count, weight_count = count_mem_access(dataflow, 'write', pe_grid, temp_dim, out_matrix, op_type, is_Lmat_weight, is_Rmat_weight)
    delay = (act_count * const.precision * 3) / min(const.gc_mem_write_bw, const.gc_int_write_bw) * const.clk_freq 
    
    return math.ceil(delay)


def calc_mem_initial_read_delay(dataflow, pe_grid, temp_dim, out_matrix):
    '''
    delay in clock cycle of pe
    (bit count / Gbps) * GHz = cycle count
    even with the best pipelining, after writeback, MAC can not start immediately.
    One cycle to read needed to start MAC operation and then pipelining hide all the memory read delay.
    '''
   
    return 1


#######################################
################ BW ###################
#######################################

def get_bw_requirement(dataflow, access_type, pe_grid, temp_dim, out_matrix, op_type, is_Lmat_weight, is_Rmat_weight):
    '''
    clk_freq of PE in GHz. Reported bw_array is in Gbps.
    Returns peak bandwidth requirement for activations and weights.
    '''
    const = _load_constants()
    act_count, weight_count  = count_mem_access(dataflow, access_type, pe_grid, temp_dim, out_matrix, op_type, is_Lmat_weight, is_Rmat_weight)
    act_delay, weight_delay = calc_pe_delay_internal(dataflow, pe_grid, temp_dim, out_matrix, op_type)
    if access_type == "read":
        act_peak_bw = act_count * const.precision / act_delay * const.clk_freq
        weight_peak_bw = weight_count * const.precision / weight_delay * const.clk_freq
    elif access_type == "write":
        raise ValueError("write access type is not supported for peak bw calculation.")
    else:
        raise ValueError("memory access type is neither read or write.")

    return act_peak_bw, weight_peak_bw
