from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM, DynamicCache

try:
    from torch._functorch.predispatch import (
        lazy_load_decompositions,
        _vmap_increment_nesting,
        _vmap_decrement_nesting,
        _add_batch_dim,
        _remove_batch_dim,
    )
except Exception:  # pragma: no cover - optional import
    lazy_load_decompositions = None
    _vmap_increment_nesting = None
    _vmap_decrement_nesting = None
    _add_batch_dim = None
    _remove_batch_dim = None

try:
    from torch._export.serde.serialize import SerializeError
except Exception:  # pragma: no cover - optional import
    SerializeError = RuntimeError


def export_llama_decode_step(
    model_id: str = "meta-llama/Llama-3.2-1B",
    dtype: torch.dtype = torch.float32,
    out_path: str = None,
    batch_size: int = 1,
):
    """
    Exports a Llama single-token decode step with full KV cache.
    Returns the underlying torch.fx.GraphModule.

    Args:
        model_id: HF repo id for the model.
        dtype: torch dtype to load the model with.
        out_path: path to save the exported program. If None, uses "llama_decode_step_b{batch_size}.pt".
        batch_size: must be 1, 2, or 4. The exported program is fixed to this batch size.
    """
    assert batch_size in {1, 2, 4}, "batch_size must be one of {1, 2, 4}"
    if out_path is None:
        out_path = Path(f"llama_decode_step_b{batch_size}.pt2")
    else:
        out_path = Path(out_path)

    # ---- 1) Load model ----
    local_only_kwargs = {"local_files_only": True}

    tokenizer = AutoTokenizer.from_pretrained(model_id, **local_only_kwargs)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        **local_only_kwargs,
    )
    model.eval()

    # ---- 2) Warm-up run to get a real KV cache (batched with the same prompt) ----
    prompt = "The quick brown fox"
    prompts = [prompt] * batch_size  # replicate the same prompt so KV cache length is identical across batch
    # Since all prompts are identical, lengths match and no padding is necessary.
    inputs = tokenizer(prompts, return_tensors="pt")

    with torch.no_grad():
        warm = model(**inputs, use_cache=True)
    past0 = warm.past_key_values

    # Convert to tuple format if it's a Cache object
    if hasattr(past0, "key_cache"):
        past0_tuples = tuple(
            (past0.key_cache[i], past0.value_cache[i]) for i in range(len(past0.key_cache))
        )
    else:
        past0_tuples = past0

    # Next-token input: take the last token of the prompt for each batch item -> [B, 1]
    next_input_ids = inputs["input_ids"][:, -1:].contiguous()  # [B, 1]

    # ---- 3) Wrapper for decode step ----
    class DecodeStep(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m
            self.n_layers = getattr(
                m.config, "num_hidden_layers", getattr(m.config, "n_layer", None)
            )

        def forward(self, input_ids, attention_mask, *flat_past):
            # Rebuild past as DynamicCache object
            past = None
            if flat_past:
                cache = DynamicCache()
                it = iter(flat_past)
                for layer_idx in range(self.n_layers):
                    k = next(it)
                    v = next(it)
                    cache.update(k, v, layer_idx)
                past = cache

            out = self.m(
                input_ids=input_ids,
                attention_mask=attention_mask,  # None is fine for identical-length cached sequences
                past_key_values=past,
                use_cache=True,
            )

            # Extract from cache object if needed
            if hasattr(out.past_key_values, "key_cache"):
                flat_new = []
                for i in range(len(out.past_key_values.key_cache)):
                    flat_new.extend(
                        [out.past_key_values.key_cache[i], out.past_key_values.value_cache[i]]
                    )
            else:
                flat_new = []
                for k, v in out.past_key_values:
                    flat_new.extend([k, v])
            return (out.logits, *flat_new)

    step = DecodeStep(model)

    # Flatten cache for example inputs
    flat_past0 = []
    for k, v in past0_tuples:
        flat_past0.extend([k, v])

    # Create a wrapper module for export that handles the variadic arguments
    class DecodeStepWrapper(nn.Module):
        def __init__(self, decode_step):
            super().__init__()
            self.decode_step = decode_step

        def forward(self, input_ids, flat_past):
            # Unpack the flat_past tuple into individual arguments
            return self.decode_step(input_ids, None, *flat_past)

    # Create wrapper instance
    wrapper_step = DecodeStepWrapper(step)

    # Build args and kwargs for export
    args = (next_input_ids, tuple(flat_past0))
    kwargs = {}

    # Get actual dimensions from our example inputs
    B = next_input_ids.size(0)
    seq_len = next_input_ids.size(1)
    cache_len = past0_tuples[0][0].size(-2)

    print(f"Batch size: {B}, Seq len: {seq_len}, Cache len: {cache_len}")
    print(f"Example KV cache shape (layer 0, K): {past0_tuples[0][0].shape}")

    # ---- 4) Export ----
    if lazy_load_decompositions is not None:
        # Ensure decompositions are materialized before tracing to avoid lazy ops in the graph
        lazy_load_decompositions()

    exported = torch.export.export(
        wrapper_step,
        args=args,
        kwargs=kwargs,
        dynamic_shapes=None,  # keep decode outputs fully static for simulator determinism
        strict=True,
    )

    gm = exported.graph_module
    removed_nodes = False
    if lazy_load_decompositions is not None:
        for node in list(gm.graph.nodes):
            if node.op == "call_function" and node.target is lazy_load_decompositions:
                gm.graph.erase_node(node)
                removed_nodes = True

    functorch_cleanup_targets = tuple(
        fn
        for fn in (
            _vmap_increment_nesting,
            _vmap_decrement_nesting,
            _add_batch_dim,
            _remove_batch_dim,
        )
        if fn is not None
    )
    if functorch_cleanup_targets:
        for node in list(gm.graph.nodes):
            if node.op == "call_function" and node.target in functorch_cleanup_targets:
                # These nodes only mutate global vmap bookkeeping and have no tensor users,
                # but torch.export's serializer cannot handle them yet, so drop them.
                if node.users:
                    continue
                gm.graph.erase_node(node)
                removed_nodes = True

    if removed_nodes:
        gm.graph.lint()
        gm.recompile()

    try:
        torch.export.save(exported, str(out_path))
        print(f"Saved ExportedProgram to {out_path}")
    except SerializeError as err:
        fallback_path = out_path.with_name(out_path.stem + "_exported.pkl")
        torch.save(exported, str(fallback_path))
        print(
            "WARNING: torch.export.save could not serialize the ExportedProgram "
            f"(reason: {err}). Stored a pickled ExportedProgram instead at {fallback_path}."
        )

    # ---- 5) Extract GraphModule ----
    print("=== GraphModule forward signature (truncated) ===")
    max_preview_nodes = 40
    total_nodes = 0
    for total_nodes, node in enumerate(gm.graph.nodes, 1):
        if total_nodes <= max_preview_nodes:
            print(f"{total_nodes:>4}: {node.op} - {node.target}")
        else:
            break
    if total_nodes > max_preview_nodes:
        print(f"... ({total_nodes - max_preview_nodes} more nodes not shown)")
    print(f"Total nodes in graph: {total_nodes}")

    return gm


def analyze_MAC_op_portions(
    gm: torch.fx.GraphModule, Lkv: int = 1, csv_filename: str = "mac_analysis.csv"
):
    """
    Analyze the nodes of the graph and computes their portion of total MAC operations.
    Outputs results to a CSV file with columns: node.name, M, N, K, #MAC_op_count
    """
    import csv

    total_MAC_op_count = 0
    GEMV_mac_op_count = 0

    def compute_MAC_op_count(node: torch.fx.Node, temp_dim: int = 0, Lkv: int = 0):
        if "linear" in node.name:
            return node.meta["val"].shape[1] * node.meta["val"].shape[2] * temp_dim
        elif "scaled_dot_product_attention" in node.name:
            shape = node.meta["val"].shape
            d = shape[1] * shape[3]
            Lq = shape[2]
            MACs = 2 * d * d + 2 * Lkv * d * d + 2 * Lq * Lkv * d
            return MACs
        else:
            return 0

    # Open CSV file for writing
    with open(csv_filename, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["node.name", "M", "N", "K", "#MAC_op_count"])

        for node in gm.graph.nodes:
            if "linear" in node.name:
                temp_dim = node.all_input_nodes[0].meta["val"].shape[-1]
                op_count = compute_MAC_op_count(node, temp_dim=temp_dim)

                # Extract M, N, K dimensions for linear operations
                M = node.meta["val"].shape[1] if len(node.meta["val"].shape) > 1 else 1
                N = node.meta["val"].shape[2] if len(node.meta["val"].shape) > 2 else 1
                K = temp_dim

                # Write row to CSV
                writer.writerow([node.name, M, N, K, op_count])

                if M == 1 or N == 1:
                    GEMV_mac_op_count += op_count
                total_MAC_op_count += op_count

            elif "scaled_dot_product_attention" in node.name:
                op_count = compute_MAC_op_count(node, Lkv=Lkv)

                # For attention, use appropriate dimensions
                shape = node.meta["val"].shape
                M = shape[1] if len(shape) > 1 else 1
                N = shape[2] if len(shape) > 2 else 1
                K = shape[3] if len(shape) > 3 else 1

                # Write row to CSV
                writer.writerow([node.name, M, N, K, op_count])

                if N == 1 or Lkv == 1:
                    GEMV_mac_op_count += op_count
                total_MAC_op_count += op_count

    print(f"MAC analysis results saved to {csv_filename}")
    print("ratio of GEMV MACs to total MACs: ", GEMV_mac_op_count / total_MAC_op_count)
    return total_MAC_op_count, GEMV_mac_op_count


if __name__ == "__main__":
    # Change batch_size to 1, 2, or 4 to export a model with that fixed batch.
    gm = export_llama_decode_step(batch_size=1)
    analyze_MAC_op_portions(gm, Lkv=5)
