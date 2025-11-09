import torch
import torch.nn as nn
from torch.fx import GraphModule, Node
from typing import Any, Dict, List, Optional, Tuple, Union

from EDPsim import NodeInfo

try:
    from transformers.modeling_outputs import ModelOutput
except Exception:  # pragma: no cover - transformers might not be available for all tests
    ModelOutput = None  # type: ignore

try:
    from transformers.cache_utils import Cache, DynamicCache
except Exception:  # pragma: no cover - optional dependency
    Cache = None  # type: ignore
    DynamicCache = None  # type: ignore

_CACHE_TYPES = tuple(
    cache_type for cache_type in (Cache, DynamicCache) if cache_type is not None
)


def _is_model_output(obj: Any) -> bool:
    return ModelOutput is not None and isinstance(obj, ModelOutput)


def _collect_tensor_outputs(output: Any) -> List[torch.Tensor]:
    """
    Flattens supported outputs down to tensors, dropping cache/dynamic objects.
    Ensures we only return deterministic tensors to torch.export.
    """
    if isinstance(output, torch.Tensor):
        return [output]

    if output is None:
        return []

    if _CACHE_TYPES and isinstance(output, _CACHE_TYPES):
        return []

    if _is_model_output(output) and hasattr(output, "to_tuple"):
        return _collect_tensor_outputs(output.to_tuple())

    if isinstance(output, dict):
        tensors: List[torch.Tensor] = []
        for value in output.values():
            tensors.extend(_collect_tensor_outputs(value))
        return tensors

    if isinstance(output, (list, tuple)):
        tensors: List[torch.Tensor] = []
        for value in output:
            tensors.extend(_collect_tensor_outputs(value))
        return tensors

    return []


class _DeterministicGraphWrapper(nn.Module):
    """
    Wraps a model to ensure exports only see deterministic tensor outputs.
    It disables cache usage and strips non-tensor outputs such as DynamicCache.
    """

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, *args, **kwargs):
        call_kwargs = dict(kwargs) if kwargs is not None else {}
        # Force deterministic behavior for HF-style models
        call_kwargs.setdefault("use_cache", False)
        call_kwargs.setdefault("return_dict", True)

        outputs = self.model(*args, **call_kwargs)
        tensors = _collect_tensor_outputs(outputs)

        if not tensors:
            raise RuntimeError(
                "Model forward produced no tensor outputs after removing dynamic "
                "objects; cannot create a deterministic GraphModule."
            )

        if len(tensors) == 1:
            return tensors[0]
        return tuple(tensors)


def _prepare_model_for_export(model: nn.Module) -> nn.Module:
    if isinstance(model, _DeterministicGraphWrapper):
        return model
    wrapped = _DeterministicGraphWrapper(model)
    wrapped.train(model.training)
    return wrapped

def export_model(
    model: torch.nn.Module,
    args: Tuple[Any, ...],
    kwargs: Optional[Dict[str, Any]] = None,
    *,
    dynamic_shapes: Optional[Dict[str, Any]] = None,
):
    from transformers.utils.import_utils import is_torch_greater_or_equal

    model = _prepare_model_for_export(model)
    if is_torch_greater_or_equal("2.5"):
        from torch.export import export_for_training

        model = export_for_training(model, args, kwargs, dynamic_shapes=dynamic_shapes).module()
    elif is_torch_greater_or_equal("2.0"):
        from torch._export import capture_pre_autograd_graph

        model = capture_pre_autograd_graph(
            model, args, kwargs, dynamic_shapes=dynamic_shapes
        )
    else:
        raise RuntimeError("Torch version is not supported. Please use torch >= 2.0")
    return model


def unroll_model(model: Any, dummy_inputs: Union[torch.Tensor, dict, tuple, list],
                         dynamic_shapes: Optional[dict] = None) -> GraphModule:
    """
    Convert a PyTorch model to a GraphModule using torch.export
    
    Args:
        model: Any PyTorch model (e.g., MobileBERT, nn.Module, etc.)
        dummy_inputs: Dummy inputs for tracing (tensor, dict, tuple, or list)
        dynamic_shapes: Optional dynamic shapes for export
        
    Returns:
        GraphModule representation of the model
        
    Raises:
        RuntimeError: If conversion fails
    """
    print(f"\n--- Converting {type(model).__name__} to GraphModule ---")
    
    # === Step 1: Prepare the Model ===
    print("Step 1: Preparing model...")
    try:
        model.eval()  # Set to evaluation mode
        print(f"Model type: {type(model)}")
        print(f"Model state: {'eval' if not model.training else 'training'}")
    except Exception as e:
        raise RuntimeError(f"Error preparing model: {e}")

    # === Step 2: Validate Input ===
    print("Step 2: Validating input...")
    try:
        print(f"Input type: {type(dummy_inputs)}")
        print(f"Input content: {dummy_inputs}")
        
        # Handle BatchEncoding objects from transformers
        if hasattr(dummy_inputs, 'data') and isinstance(dummy_inputs.data, dict):
            # This is a BatchEncoding object
            args = tuple(dummy_inputs.data.values())
            kwargs = {}
            print(f"Dummy inputs: BatchEncoding with {len(dummy_inputs.data)} items")
            print(f"Args: {args}")
            print(f"Args types: {[type(arg) for arg in args]}")
        elif isinstance(dummy_inputs, dict):
            args = tuple(dummy_inputs.values())
            kwargs = {}
            print(f"Dummy inputs: dict with {len(dummy_inputs)} items")
            print(f"Args: {args}")
            print(f"Args types: {[type(arg) for arg in args]}")
        elif isinstance(dummy_inputs, (tuple, list)):
            args = tuple(dummy_inputs) if isinstance(dummy_inputs, list) else dummy_inputs
            kwargs = {}
            print(f"Dummy inputs: {type(dummy_inputs)} with {len(args)} items")
        else:
            args = (dummy_inputs,)
            kwargs = {}
            print(f"Dummy inputs: single tensor with shape {dummy_inputs.shape}")
    except Exception as e:
        print(f"Exception details: {type(e).__name__}: {str(e)}")
        import traceback
        traceback.print_exc()
        raise RuntimeError(f"Error validating input: {e}")

    # === Step 3: Export to GraphModule ===
    print("Step 3: Exporting to GraphModule...")
    try:
        # Use the same export function as quantized training
        graph_module = export_model(model, args, kwargs, dynamic_shapes=dynamic_shapes)
        print(f"GraphModule created with {len(list(graph_module.graph.nodes))} nodes")
        return graph_module
        
    except Exception as e:
        raise RuntimeError(f"Error exporting model to GraphModule: {e}")

def node_to_nodeInfo(node: Node, parent: NodeInfo, completed_nodes: list[NodeInfo], operations_to_keep: List[str]):
    """ Converts nodes to nodeInfo recursivley""" 
    # if a Node has already been created we can skip it 
    for past_node in completed_nodes:
        if past_node.node == node:
            past_node.dependencies.append(parent)
            return past_node
        
    # otherwise create a new NodeInfo for every node 
    node_info = NodeInfo(node=node, exclude=False)
    completed_nodes.append(node_info)

    # determine if this node should be excluded using should_remove
    should_exclude = should_remove(node_info, operations_to_keep)
    node_info.exclude = should_exclude

    # establish dependencies 
    if parent is not None:
        node_info.dependencies.append(parent)
    for dependant in node_info.node.users:
        dep_info = node_to_nodeInfo(dependant, node_info, completed_nodes, operations_to_keep)
        if not isinstance(dep_info, NodeInfo):
            raise TypeError(f"Expected dependant to be NodeInfo, received {type(dep_info)} for dependant {dependant}")
        node_info.dependants.append(dep_info)
    
    return node_info

def prune_graph_module(graph_module: GraphModule, 
                      operations_to_keep: List[str]) -> List[NodeInfo]:
    """
    Create NodeInfo objects for every node in the GraphModule with correct include/exclude status
    
    Args:
        graph_module: The GraphModule to prune
        operations_to_keep: List of operation names to keep
        
    Returns:
        List of NodeInfo objects for every node in the graph with exclude markers set
    """

    node_info_list = []
    # iterate through all nodes in graphModule and build linked list of node info
    completed_nodes = []
    for node in graph_module.graph.nodes:
        if list(node.all_input_nodes) == []:
            node_info_list.append(node_to_nodeInfo(node, None, completed_nodes, operations_to_keep))
    return node_info_list



def should_remove(operation: NodeInfo, operations_to_keep: List[str]):
    """
    Determines if we should exclude a given operation     
    Args:
        operation: NodeInfo object to check
        operations_to_keep: List of operation names to keep
    Returns:
        bool: True if operation should be excluded, False if it should be kept
    """
    operation_str = str(operation.operation).lower()
    operations_to_keep_lower = [op.lower() for op in operations_to_keep]
    if operation.operation in operations_to_keep and not hasattr(operation.node.meta['val'], 'shape'):
        return True
    # Return True if operation should be excluded (not found in keep list)
    return not any(op == operation_str for op in operations_to_keep_lower)
