#!/usr/bin/env python3
"""
Test script for model conversion and pruning
Tests unroll_model and prune_graph_module functions for different models
"""

import torch
import torch.nn as nn
from transformers import MobileBertModel, MobileBertTokenizer, AutoModelForCausalLM, AutoTokenizer, BertModel, BertTokenizer, AutoImageProcessor, ResNetForImageClassification
import sys
import os
import argparse
import io
import datetime
import csv
# Add EDPsim directory to path for core functionality
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from SimUtilities import unroll_model, prune_graph_module
from EDPsim import EDPsimulator

# Import decode function for Llama3 from local Testing folder
try:
    current_dir = os.path.dirname(os.path.abspath(__file__))  # /pool0/rdavion/EDPsim/Testing
    sys.path.append(current_dir)
    from decoding_graphModule_gen import export_llama_decode_step
    print(f"Successfully imported export_llama_decode_step from {current_dir}")
except ImportError as e:
    print(f"Warning: Could not import export_llama_decode_step: {e}")
    print("Decode functionality will not be available.")
    export_llama_decode_step = None

def create_dummy_inputs(model_name, max_length=128):
    """
    Create dummy inputs for the specified model
    
    Args:
        model_name: Name of the model to create inputs for
        max_length: Maximum sequence length for tokenization
    """
    if model_name.lower() == "mobilebert":
        # Create tokenizer and dummy text for MobileBERT
        tokenizer = MobileBertTokenizer.from_pretrained('google/mobilebert-uncased')
        text = "In the quiet town of Elmridge, where the sun painted golden lines on picket fences and the trees whispered secrets in the wind, lived an old man named Arthur who was known not for his wisdom, but for his peculiar habit of walking backward every morning. No one truly understood why he did it—not his neighbors, not the curious children who followed at a distance, and certainly not the mayor, who once tried to ban the behavior, citing it as a “potential tripping hazard.” Arthur simply smiled when asked, offering only cryptic answers like, “Sometimes, you see better when you're not looking forward.” Most people dismissed it as eccentricity, something tolerated in a town where traditions ran deep and change was slower than the aging clock tower downtown. But what no one knew was that Arthur had once been a brilliant physicist, a man who had nearly cracked the mystery of time itself. His house, tucked between two overgrown oaks, held relics of a life once filled with equations, experiments, and secrets guarded more closely than national treasures. One dusty journal, hidden beneath a false floorboard, contained the heart of his discovery: that time could be navigated not just linearly, but intuitively, if one trained their mind to let go of the now and embrace the entirety of existence as a single, fluid moment. His backward walks weren’t just an old man’s quirk—they were his daily practice of realigning with that concept. Some mornings, he would remember things not yet happened, like the laughter of a grandchild he never had, or the final breath of a friend he hadn’t yet met. On others, he saw the world unfold in reverse: raindrops leaping from puddles, birds flying backward, and conversations unspoken returning to closed mouths. It terrified him at first, then intrigued him, and finally comforted him. For Arthur, time was no longer a prison of cause and effect, but a canvas where all events coexisted, overlapping and shimmering like reflections in rippling water. That understanding made him seem distant, sometimes lost in thought, sometimes smiling at nothing in particular. But he was never truly lost—he had simply found something the rest of the world was still searching for."


        # Tokenize the text
        inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
        
        print(f"Created dummy inputs for MobileBERT:")
        print("tokenizer vocab size: ", tokenizer.vocab_size)
        print("tokenizer max length: ", tokenizer.model_max_length)
        print(f"  attention_mask shape: {inputs['attention_mask'].shape}")
        print(f"  token_type_ids shape: {inputs['token_type_ids'].shape}")
        
        return inputs, tokenizer
        
    elif model_name.lower() == "llama3-1b":
        # Create tokenizer and dummy text for Llama 3.2 1B
        print("Loading Llama 3.2 1B tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained('meta-llama/Llama-3.2-1B')
        
        # Set padding token for Llama 3 tokenizer
        if tokenizer.pad_token is None:
            print("Setting pad_token to eos_token for Llama 3 tokenizer...")
            tokenizer.pad_token = tokenizer.eos_token
            print(f"  pad_token set to: {tokenizer.pad_token}")
        text = "In the quiet town of Elmridge, where the sun painted golden lines on picket fences and the trees whispered secrets in the wind, lived an old man named Arthur who was known not for his wisdom, but for his peculiar habit of walking backward every morning. No one truly understood why he did it—not his neighbors, not the curious children who followed at a distance, and certainly not the mayor, who once tried to ban the behavior, citing it as a “potential tripping hazard.” Arthur simply smiled when asked, offering only cryptic answers like, “Sometimes, you see better when you're not looking forward.” Most people dismissed it as eccentricity, something tolerated in a town where traditions ran deep and change was slower than the aging clock tower downtown. But what no one knew was that Arthur had once been a brilliant physicist, a man who had nearly cracked the mystery of time itself. His house, tucked between two overgrown oaks, held relics of a life once filled with equations, experiments, and secrets guarded more closely than national treasures. One dusty journal, hidden beneath a false floorboard, contained the heart of his discovery: that time could be navigated not just linearly, but intuitively, if one trained their mind to let go of the now and embrace the entirety of existence as a single, fluid moment. His backward walks weren’t just an old man’s quirk—they were his daily practice of realigning with that concept. Some mornings, he would remember things not yet happened, like the laughter of a grandchild he never had, or the final breath of a friend he hadn’t yet met. On others, he saw the world unfold in reverse: raindrops leaping from puddles, birds flying backward, and conversations unspoken returning to closed mouths. It terrified him at first, then intrigued him, and finally comforted him. For Arthur, time was no longer a prison of cause and effect, but a canvas where all events coexisted, overlapping and shimmering like reflections in rippling water. That understanding made him seem distant, sometimes lost in thought, sometimes smiling at nothing in particular. But he was never truly lost—he had simply found something the rest of the world was still searching for."
        
        print(f"Tokenizing text: '{text[:50]}...'")
        try:
            # Tokenize the text
            inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
            
            print(f"Created dummy inputs for Llama 3.2 1B:")
            print(f"  input_ids shape: {inputs['input_ids'].shape}")
            print(f"  attention_mask shape: {inputs['attention_mask'].shape}")
            print(f"  Tokenizer vocab size: {tokenizer.vocab_size}")
            print(f"  Tokenizer pad_token_id: {tokenizer.pad_token_id}")
            print(f"  Tokenizer eos_token_id: {tokenizer.eos_token_id}")
            
            return inputs, tokenizer
            
        except Exception as e:
            import traceback
            import io
            traceback_buffer = io.StringIO()
            traceback.print_exc(file=traceback_buffer)
            print(traceback_buffer.getvalue())
            raise
            
    elif model_name.lower() == "llama3-3b":
        # Create tokenizer and dummy text for Llama 3.2 3B
        print("Loading Llama 3.2 3B tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained('meta-llama/Llama-3.2-3B')
        
        # Set padding token for Llama 3.2 tokenizer
        if tokenizer.pad_token is None:
            print("Setting pad_token to eos_token for Llama 3.2 tokenizer...")
            tokenizer.pad_token = tokenizer.eos_token
            print(f"  pad_token set to: {tokenizer.pad_token}")

        text = "In the quiet town of Elmridge, where the sun painted golden lines on picket fences and the trees whispered secrets in the wind, lived an old man named Arthur who was known not for his wisdom, but for his peculiar habit of walking backward every morning. No one truly understood why he did it—not his neighbors, not the curious children who followed at a distance, and certainly not the mayor, who once tried to ban the behavior, citing it as a “potential tripping hazard.” Arthur simply smiled when asked, offering only cryptic answers like, “Sometimes, you see better when you're not looking forward.” Most people dismissed it as eccentricity, something tolerated in a town where traditions ran deep and change was slower than the aging clock tower downtown. But what no one knew was that Arthur had once been a brilliant physicist, a man who had nearly cracked the mystery of time itself. His house, tucked between two overgrown oaks, held relics of a life once filled with equations, experiments, and secrets guarded more closely than national treasures. One dusty journal, hidden beneath a false floorboard, contained the heart of his discovery: that time could be navigated not just linearly, but intuitively, if one trained their mind to let go of the now and embrace the entirety of existence as a single, fluid moment. His backward walks weren’t just an old man’s quirk—they were his daily practice of realigning with that concept. Some mornings, he would remember things not yet happened, like the laughter of a grandchild he never had, or the final breath of a friend he hadn’t yet met. On others, he saw the world unfold in reverse: raindrops leaping from puddles, birds flying backward, and conversations unspoken returning to closed mouths. It terrified him at first, then intrigued him, and finally comforted him. For Arthur, time was no longer a prison of cause and effect, but a canvas where all events coexisted, overlapping and shimmering like reflections in rippling water. That understanding made him seem distant, sometimes lost in thought, sometimes smiling at nothing in particular. But he was never truly lost—he had simply found something the rest of the world was still searching for."
        
        print(f"Tokenizing text: '{text[:50]}...'")
        try:
            # Tokenize the text
            inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
            
            print(f"Created dummy inputs for Llama 3.2 3B:")
            print(f"  input_ids shape: {inputs['input_ids'].shape}")
            print(f"  attention_mask shape: {inputs['attention_mask'].shape}")
            print(f"  Tokenizer vocab size: {tokenizer.vocab_size}")
            print(f"  Tokenizer pad_token_id: {tokenizer.pad_token_id}")
            print(f"  Tokenizer eos_token_id: {tokenizer.eos_token_id}")
            
            return inputs, tokenizer
            
        except Exception as e:
            import traceback
            import io
            traceback_buffer = io.StringIO()
            traceback.print_exc(file=traceback_buffer)
            print(traceback_buffer.getvalue())
            raise
            
    elif model_name.lower() == "llama2-7b":
        # Create tokenizer and dummy text for Llama 2 7B
        print("Loading Llama 2 7B tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained('meta-llama/Llama-2-7b')
        
        # Set padding token for Llama 2 tokenizer
        if tokenizer.pad_token is None:
            print("Setting pad_token to eos_token for Llama 2 tokenizer...")
            tokenizer.pad_token = tokenizer.eos_token
            print(f"  pad_token set to: {tokenizer.pad_token}")
        text = "In the quiet town of Elmridge, where the sun painted golden lines on picket fences and the trees whispered secrets in the wind, lived an old man named Arthur who was known not for his wisdom, but for his peculiar habit of walking backward every morning. No one truly understood why he did it—not his neighbors, not the curious children who followed at a distance, and certainly not the mayor, who once tried to ban the behavior, citing it as a “potential tripping hazard.” Arthur simply smiled when asked, offering only cryptic answers like, “Sometimes, you see better when you're not looking forward.” Most people dismissed it as eccentricity, something tolerated in a town where traditions ran deep and change was slower than the aging clock tower downtown. But what no one knew was that Arthur had once been a brilliant physicist, a man who had nearly cracked the mystery of time itself. His house, tucked between two overgrown oaks, held relics of a life once filled with equations, experiments, and secrets guarded more closely than national treasures. One dusty journal, hidden beneath a false floorboard, contained the heart of his discovery: that time could be navigated not just linearly, but intuitively, if one trained their mind to let go of the now and embrace the entirety of existence as a single, fluid moment. His backward walks weren’t just an old man’s quirk—they were his daily practice of realigning with that concept. Some mornings, he would remember things not yet happened, like the laughter of a grandchild he never had, or the final breath of a friend he hadn’t yet met. On others, he saw the world unfold in reverse: raindrops leaping from puddles, birds flying backward, and conversations unspoken returning to closed mouths. It terrified him at first, then intrigued him, and finally comforted him. For Arthur, time was no longer a prison of cause and effect, but a canvas where all events coexisted, overlapping and shimmering like reflections in rippling water. That understanding made him seem distant, sometimes lost in thought, sometimes smiling at nothing in particular. But he was never truly lost—he had simply found something the rest of the world was still searching for."
        
        print(f"Tokenizing text: '{text[:50]}...'")
        try:
            # Tokenize the text
            inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
            
            print(f"Created dummy inputs for Llama 2 7B:")
            print(f"  input_ids shape: {inputs['input_ids'].shape}")
            print(f"  attention_mask shape: {inputs['attention_mask'].shape}")
            print(f"  Tokenizer vocab size: {tokenizer.vocab_size}")
            print(f"  Tokenizer pad_token_id: {tokenizer.pad_token_id}")
            print(f"  Tokenizer eos_token_id: {tokenizer.eos_token_id}")
            
            return inputs, tokenizer
            
        except Exception as e:
            import traceback
            import io
            traceback_buffer = io.StringIO()
            traceback.print_exc(file=traceback_buffer)
            print(traceback_buffer.getvalue())
            raise
        
    elif model_name.lower() == "bert":
        # Create tokenizer and dummy text for BERT base
        print("Loading BERT base tokenizer...")
        tokenizer = BertTokenizer.from_pretrained('google-bert/bert-base-uncased')
        
        text = "In the quiet town of Elmridge, where the sun painted golden lines on picket fences and the trees whispered secrets in the wind, lived an old man named Arthur who was known not for his wisdom, but for his peculiar habit of walking backward every morning. No one truly understood why he did it—not his neighbors, not the curious children who followed at a distance, and certainly not the mayor, who once tried to ban the behavior, citing it as a “potential tripping hazard.” Arthur simply smiled when asked, offering only cryptic answers like, “Sometimes, you see better when you're not looking forward.” Most people dismissed it as eccentricity, something tolerated in a town where traditions ran deep and change was slower than the aging clock tower downtown. But what no one knew was that Arthur had once been a brilliant physicist, a man who had nearly cracked the mystery of time itself. His house, tucked between two overgrown oaks, held relics of a life once filled with equations, experiments, and secrets guarded more closely than national treasures. One dusty journal, hidden beneath a false floorboard, contained the heart of his discovery: that time could be navigated not just linearly, but intuitively, if one trained their mind to let go of the now and embrace the entirety of existence as a single, fluid moment. His backward walks weren’t just an old man’s quirk—they were his daily practice of realigning with that concept. Some mornings, he would remember things not yet happened, like the laughter of a grandchild he never had, or the final breath of a friend he hadn’t yet met. On others, he saw the world unfold in reverse: raindrops leaping from puddles, birds flying backward, and conversations unspoken returning to closed mouths. It terrified him at first, then intrigued him, and finally comforted him. For Arthur, time was no longer a prison of cause and effect, but a canvas where all events coexisted, overlapping and shimmering like reflections in rippling water. That understanding made him seem distant, sometimes lost in thought, sometimes smiling at nothing in particular. But he was never truly lost—he had simply found something the rest of the world was still searching for."
        
        print(f"Tokenizing text: '{text[:50]}...'")
        try:
            # Tokenize the text
            inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
            
            print(f"Created dummy inputs for BERT base:")
            print("tokenizer vocab size: ", tokenizer.vocab_size)
            print("tokenizer max length: ", tokenizer.model_max_length)
            print(f"  input_ids shape: {inputs['input_ids'].shape}")
            print(f"  attention_mask shape: {inputs['attention_mask'].shape}")
            print(f"  token_type_ids shape: {inputs['token_type_ids'].shape}")
            
            return inputs, tokenizer
            
        except Exception as e:
            import traceback
            import io
            traceback_buffer = io.StringIO()
            traceback.print_exc(file=traceback_buffer)
            print(traceback_buffer.getvalue())
            raise
            
    elif model_name.lower() == "resnet50":
        # Create processor and dummy image for ResNet-50
        print("Loading ResNet-50 processor...")
        processor = AutoImageProcessor.from_pretrained("microsoft/resnet-50")
        
        # Create a dummy image (3 channels, 224x224 - standard ImageNet size)
        # Use values in range [0, 1] for proper image processing
        dummy_image = torch.rand(3, 224, 224)  # RGB image with values in [0, 1]
        print(f"Created dummy image with shape: {dummy_image.shape}")
        
        try:
            # Process the dummy image
            inputs = processor(dummy_image, return_tensors="pt")
            
            print(f"Created dummy inputs for ResNet-50:")
            print(f"  pixel_values shape: {inputs['pixel_values'].shape}")
            
            return inputs, processor
            
        except Exception as e:
            import traceback
            import io
            traceback_buffer = io.StringIO()
            traceback.print_exc(file=traceback_buffer)
            print(traceback_buffer.getvalue())
            raise
        
    else:
        raise ValueError(f"Unsupported model: {model_name}. Supported models: mobilebert, llama3-1b, llama3-3b, llama2-7b, bert, resnet50")

def load_model(model_name):
    """
    Load the specified model
    """
    try:
        if model_name.lower() == "mobilebert":
            print("Loading MobileBERT model...")
            model = MobileBertModel.from_pretrained('google/mobilebert-uncased')
            print(f"   Model loaded: {type(model).__name__}")
            print(f"   Model parameters: {sum(p.numel() for p in model.parameters()):,}")
            return model
            
        elif model_name.lower() == "llama3-1b":
            print("Loading Llama 3.2 1B model...")
            model = AutoModelForCausalLM.from_pretrained('meta-llama/Llama-3.2-1B')
            print(f"   Model loaded: {type(model).__name__}")
            print(f"   Model parameters: {sum(p.numel() for p in model.parameters()):,}")
            return model
            
        elif model_name.lower() == "llama3-3b":
            print("Loading Llama 3.2 3B model...")
            model = AutoModelForCausalLM.from_pretrained('meta-llama/Llama-3.2-3B')
            print(f"   Model loaded: {type(model).__name__}")
            print(f"   Model parameters: {sum(p.numel() for p in model.parameters()):,}")
            return model
            
        elif model_name.lower() == "llama2-7b":
            print("Loading Llama 2 7B model...")
            model = AutoModelForCausalLM.from_pretrained('meta-llama/Llama-2-7B')
            print(f"   Model loaded: {type(model).__name__}")
            print(f"   Model parameters: {sum(p.numel() for p in model.parameters()):,}")
            return model
            
        elif model_name.lower() == "bert":
            print("Loading BERT base model...")
            model = BertModel.from_pretrained('google-bert/bert-base-uncased')
            print(f"   Model loaded: {type(model).__name__}")
            print(f"   Model parameters: {sum(p.numel() for p in model.parameters()):,}")
            return model
            
        elif model_name.lower() == "resnet50":
            print("Loading ResNet-50 model...")
            model = ResNetForImageClassification.from_pretrained("microsoft/resnet-50")
            print(f"   Model loaded: {type(model).__name__}")
            print(f"   Model parameters: {sum(p.numel() for p in model.parameters()):,}")
            return model
            
        else:
            raise ValueError(f"Unsupported model: {model_name}. Supported models: mobilebert, llama3-1b, llama3-3b, llama2-7b, bert, resnet50")
            
    except Exception as e:
        import traceback
        import io
        traceback_buffer = io.StringIO()
        traceback.print_exc(file=traceback_buffer)
        print(traceback_buffer.getvalue())
        raise

def test_model_conversion(model_name, max_length=128, decode=False):
    """
    Test converting the specified model to GraphModule
    
    Args:
        model_name: Name of the model to test
        max_length: Maximum sequence length for tokenization
        decode: Whether to use decoding phase (only for llama3-1b)
    """
    print("=" * 60)
    print(f"TESTING {model_name.upper()} TO GRAPHMODULE CONVERSION")
    print("=" * 60)
    
    try:
        # Handle decode case for llama3-1b
        if decode and model_name.lower() == "llama3-1b":
            if export_llama_decode_step is None:
                raise ImportError("export_llama_decode_step function is not available. Cannot use decode mode.")
            
            print(f"\n1. Using decode phase for {model_name}...")
            print(f"\n2. Exporting Llama decode step...")
            try:
                graph_module = export_llama_decode_step(batch_size=1)
                print(f"SUCCESS: Model converted to GraphModule using decode phase")
                print(f"   GraphModule type: {type(graph_module)}")
                print(f"   Number of nodes: {len(list(graph_module.graph.nodes))}")
                
                return graph_module
                
            except Exception as e:
                import traceback
                import io
                traceback_buffer = io.StringIO()
                traceback.print_exc(file=traceback_buffer)
                print(traceback_buffer.getvalue())
                raise
        elif decode and model_name.lower() != "llama3-1b":
            raise ValueError(f"Decode mode is only supported for llama3-1b, not {model_name}")
        
        # Regular prefilling case
        # Load model
        print(f"\n1. Loading {model_name} model...")
        model = load_model(model_name)
        
        # Create dummy inputs
        print(f"\n2. Creating dummy inputs...")
        dummy_inputs, tokenizer = create_dummy_inputs(model_name, max_length)
        
        # Convert to GraphModule
        print(f"\n3. Converting to GraphModule...")
        try:
            graph_module = unroll_model(model, dummy_inputs)
        except Exception as e:
            import traceback
            import io
            traceback_buffer = io.StringIO()
            traceback.print_exc(file=traceback_buffer)
            print(traceback_buffer.getvalue())
            raise
        
        print(f"SUCCESS: Model converted to GraphModule")
        print(f"   GraphModule type: {type(graph_module)}")
        print(f"   Number of nodes: {len(list(graph_module.graph.nodes))}")
        
        # Show all nodes
        print(f"\n   All nodes:")
        for i, node in enumerate(graph_module.graph.nodes):
            shape_info = ""
            if hasattr(node, 'meta') and 'val' in node.meta and hasattr(node.meta['val'], 'shape'):
                shape_info = f" (shape: {node.meta['val'].shape})"
            print(f"     {i}: {node.op} - {node.target}{shape_info}")
        
        return graph_module
        
    except Exception as e:
        import traceback
        import io
        traceback_buffer = io.StringIO()
        traceback.print_exc(file=traceback_buffer)
        print(traceback_buffer.getvalue())
        return None

def print_linked_list_and_count(node, visited):
    def _print_linked_list_recursive(node, visited, depth):
        assert hasattr(node, 'node'), f"Expected NodeInfo, got {type(node)} with value {node}"
        indent = '  ' * depth
        node_id = id(node)
        if node_id in visited:
            return
        visited.add(node_id)
        print(f"{indent}- {node.node.op} - {node.node.target} (exclude={node.exclude}) (node_start={node.start_time}) (node_end={node.end_time})")
        for dependant in getattr(node, 'dependants', []):
            _print_linked_list_recursive(dependant, visited, depth + 1)
    _print_linked_list_recursive(node, visited, 0)
    print(f"Total unique nodes visited: {len(visited)}")

def test_graph_pruning(graph_module):
    """
    Test pruning the GraphModule to keep only multiply operations.
    Asserts that only 'mul' and 'matmul' nodes are included.
    """
    print("\n" + "=" * 60)
    print("TESTING GRAPHMODULE PRUNING")
    print("=" * 60)
    try:
        operations_to_keep = ['matmul', 'mul']
        print(f"\n1. Pruning GraphModule to keep operations: {operations_to_keep}")

        node_info_list = prune_graph_module(graph_module, operations_to_keep)

        print(f"\nSUCCESS: GraphModule pruned")
        print(f"   Total nodes: {len(node_info_list)}")

        included_nodes = [node for node in node_info_list if not node.exclude]
        excluded_nodes = [node for node in node_info_list if node.exclude]

        print(f"   Included nodes: {len(included_nodes)}")
        print(f"   Excluded nodes: {len(excluded_nodes)}")

        # Assert all included nodes are of the correct type
        for node_info in included_nodes:
            assert node_info.operation in operations_to_keep, (
                f"Included node with operation {node_info.operation} not in {operations_to_keep}"
            )

        print("All included nodes are multiply operations as expected.")

        # Optionally, check that excluded nodes are not in the keep list
        for node_info in excluded_nodes:
            assert node_info.operation not in operations_to_keep, (
                f"Excluded node with operation {node_info.operation} should not be in {operations_to_keep}"
            )

        print("All excluded nodes are not multiply operations as expected.")

        # Print linked list and count unique nodes for each root node
        visited = set()
        for i, node in enumerate(node_info_list):
            print(f"\nLinked list starting from node_info_list[{i}]:")
            print_linked_list_and_count(node, visited)

        return node_info_list

    except AssertionError as e:
        import traceback
        import io
        traceback_buffer = io.StringIO()
        traceback.print_exc(file=traceback_buffer)
        print(traceback_buffer.getvalue())
        raise
    except Exception as e:
        import traceback
        import io
        traceback_buffer = io.StringIO()
        traceback.print_exc(file=traceback_buffer)
        print(traceback_buffer.getvalue())
        return None

def test_simulator_initialization(graph_module, model_name="mobilebert", **kwargs):
    """
    Test initializing the EDPsimulator with the GraphModule, run simulation, and print intermediary values.
    Also recursively print the linked list structure from nodes_ready.
    """
    print("\n" + "=" * 60)
    print("TESTING SIMULATOR INITIALIZATION AND SIMULATION")
    print("=" * 60)

    if graph_module is None:
        print("Cannot test simulator - no GraphModule provided")
        return None

    try:
        print("Initializing EDPsimulator...")
        try:
            simulator = EDPsimulator(graph_module, **kwargs)
        except Exception as init_error:
            import traceback
            import io
            traceback_buffer = io.StringIO()
            traceback.print_exc(file=traceback_buffer)
            print(traceback_buffer.getvalue())
            raise
        print("Number of nodes ready: ", len(simulator.nodes_ready))
        print("Number of PEs: ", len(simulator.pe_array))
        print("Initial clock cycles: ", simulator.clock_cycles)
        print("Initial total energy consumed: ", simulator.ic_energy_consumed + simulator.pe_energy_consumed + simulator.RRAM_energy_consumed + simulator.GCRAM_energy_consumed)
        print("\nRunning simulation...")
        try:
            simulator.simulate()
            print("Simulation finished.")
        except Exception as sim_error:
            import traceback
            import io
            traceback_buffer = io.StringIO()
            traceback.print_exc(file=traceback_buffer)
            print(traceback_buffer.getvalue())
            raise
        except KeyError as key_error:
            import traceback
            import io
            traceback_buffer = io.StringIO()
            traceback.print_exc(file=traceback_buffer)
            print(traceback_buffer.getvalue())
            raise
        print(f"Final clock cycles: {simulator.clock_cycles}")
        print(f"Final total energy consumed: {simulator.ic_energy_consumed + simulator.pe_energy_consumed + simulator.RRAM_energy_consumed + simulator.GCRAM_energy_consumed}")
        print(simulator.RRAM_energy_consumed, ",", simulator.GCRAM_energy_consumed, ",", simulator.ic_energy_consumed, ",", simulator.pe_energy_consumed, ",", simulator.clock_cycles)

        # print("\nRecursively printing linked list structure from nodes_ready:")
        # visited = set()
        # for i, node in enumerate(simulator.starting_nodes):
        #     print(f"\nLinked list starting from starting_nodes[{i}]:")
        #     print_linked_list_and_count(node, visited)
            
        try:
            import matplotlib.pyplot as plt
            import numpy as np
            if simulator.mac_utilization_at_time:
                mac_util, times = zip(*simulator.mac_utilization_at_time)
                
                # Average the data into 200 data points
                num_points = len(mac_util)
                if num_points > 200:
                    # Calculate the size of each bin
                    bin_size = num_points // 200
                    remainder = num_points % 200
                    
                    # Create averaged data
                    avg_mac_util = []
                    avg_times = []
                    
                    start_idx = 0
                    count = 0
                    for i in range(200):
                        # Adjust bin size for the first 'remainder' bins to distribute extra points
                        current_bin_size = bin_size + (1 if i < remainder else 0)
                        end_idx = start_idx + current_bin_size
                        

                        # Average the values in this bin
                        bin_mac_util = 0
                        latency = 0
                        for i in range(start_idx, end_idx):
                            count += times[i]
                            latency += times[i]
                            bin_mac_util += times[i]*mac_util[i]
                        
                        avg_mac_util.append(bin_mac_util/latency)
                        avg_times.append(count)
                        
                        start_idx = end_idx
                    
                    # Use the averaged data for plotting
                    plot_mac_util = avg_mac_util
                    plot_times = avg_times
                else:
                    # If we have 200 or fewer points, use the original data
                    plot_mac_util = mac_util
                    plot_times = times
                
                plt.figure(figsize=(10, 5))
                
                # Plot MAC Utilization
                plt.step(plot_times, plot_mac_util, marker='o', where='post', label='MAC Utilization', color='blue')
                
                # Plot PE Utilization on the same plot
                if simulator.pe_utilization_at_time:
                    pe_util, pe_times = zip(*simulator.pe_utilization_at_time)
                    
                    # Average the PE utilization data into 200 data points
                    num_points = len(pe_util)
                    if num_points > 200:
                        # Calculate the size of each bin
                        bin_size = num_points // 200
                        remainder = num_points % 200
                        
                        # Create averaged data
                        avg_pe_util = []
                        avg_pe_times = []
                        
                        start_idx = 0
                        count = 0
                        for i in range(200):
                            # Adjust bin size for the first 'remainder' bins to distribute extra points
                            current_bin_size = bin_size + (1 if i < remainder else 0)
                            end_idx = start_idx + current_bin_size
                            
                            # Average the values in this bin
                            bin_pe_util = 0
                            latency = 0
                            for j in range(start_idx, end_idx):
                                count += pe_times[j]
                                latency += pe_times[j]
                                bin_pe_util += pe_times[j]*pe_util[j]
                            
                            avg_pe_util.append(bin_pe_util/latency)
                            avg_pe_times.append(count)
                            
                            start_idx = end_idx
                        
                        # Use the averaged data for plotting
                        plot_pe_util = avg_pe_util
                        plot_pe_times = avg_pe_times
                    else:
                        # If we have 15 or fewer points, use the original data
                        plot_pe_util = pe_util
                        plot_pe_times = pe_times
                    
                    plt.step(plot_pe_times, plot_pe_util, marker='s', where='post', label='PE Utilization', color='red')
                
                # Calculate and print bandwidth utilization average
                if hasattr(simulator, 'bandwidth_consumption_at_time') and simulator.bandwidth_consumption_at_time:
                    bw_consumption, bw_times = zip(*simulator.bandwidth_consumption_at_time)
                    
                    # Calculate weighted average
                    total_time = sum(bw_times)
                    weighted_avg = sum(consumption * time for consumption, time in zip(bw_consumption, bw_times)) / total_time
                    print(f"Bandwidth Consumption Weighted Average: {weighted_avg:.2f} Gbps")
                
                # Calculate and print PE utilization average
                pe_util, pe_times = zip(*simulator.pe_utilization_at_time)
                weighted_avg = sum(util * time for util, time in zip(pe_util, pe_times)) / sum(pe_times)
                print(f"PE Utilization Weighted Average: {weighted_avg:.2f}")
                
                # Print the MAC utilization and PE utilization lists used for plotting (weighted averages)
                print(f"\nMAC Utilization List (weighted averages): {plot_mac_util}")
                print(f"MAC Utilization Times: {plot_times}")
                
                if simulator.pe_utilization_at_time:
                    print(f"PE Utilization List (weighted averages): {plot_pe_util}")
                    print(f"PE Utilization Times: {plot_pe_times}")
                else:
                    print("PE Utilization data not available")
                
                plt.xlabel('Clock Cycles')
                plt.ylabel('Utilization (fraction)')
                plt.title('MAC and PE Utilization Over Time (Averaged)')
                plt.grid(True)
                plt.legend()
                plt.tight_layout()
                
                # Save the plot
                import datetime
                import os
                
                # Create output directory
                output_dir = "simulation_plots"
                os.makedirs(output_dir, exist_ok=True)
                
                # Generate filename with resource utilization, model name, and int_bw
                int_bw_value = getattr(simulator, 'int_bw', 'unknown')
                timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"resource_util_{model_name}_int_bw_{int_bw_value}_{timestamp}.png"
                
                plt.savefig(os.path.join(output_dir, filename), dpi=300, bbox_inches='tight')
                print(f"MAC utilization plot saved as: {output_dir}/{filename}")
                plt.close()
            else:
                print("No MAC utilization data to plot.")
        except ImportError:
            print("matplotlib is not installed. Skipping MAC utilization plot.")

        return simulator

    except Exception as e:
        import traceback
        import io
        traceback_buffer = io.StringIO()
        traceback.print_exc(file=traceback_buffer)
        print(traceback_buffer.getvalue())
        return None


def write_results_to_csv(csv_file, model_name, simulator, simulator_kwargs):
    """
    Write simulation results to CSV file, appending if file exists
    
    Args:
        csv_file: Path to CSV file
        model_name: Name of the model tested
        simulator: EDPsimulator instance with results
        simulator_kwargs: Dictionary of simulator parameters used
    """
    # Calculate total energy
    total_energy = simulator.GCRAM_energy_consumed + simulator.RRAM_energy_consumed + simulator.ic_energy_consumed + simulator.pe_energy_consumed + simulator.refresh_energy_consumed
    
    # Prepare data row
    data = {
        'model': model_name,
        'mem_energy': simulator.RRAM_energy_consumed + simulator.GCRAM_energy_consumed,
        'ic_energy': simulator.ic_energy_consumed,
        'pe_energy': simulator.pe_energy_consumed,
        'refresh_energy': simulator.refresh_energy_consumed,
        'total_energy': total_energy,
        'latency': simulator.clock_cycles,
        'edp': total_energy * simulator.clock_cycles,
        'int_bw': simulator_kwargs.get('int_bw', 'default'),
        'mem_bw': simulator_kwargs.get('mem_bw', 'default'),
        'num_pe': simulator_kwargs.get('num_pe', 'default'),
        'moe': simulator_kwargs.get('MoE', 1),
        'timestamp': datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    
    # Check if file exists to determine if we need to write headers
    file_exists = os.path.exists(csv_file)
    
    # Write to CSV (append mode)
    with open(csv_file, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=data.keys())
        
        # Write header if file is new
        if not file_exists:
            writer.writeheader()
        
        # Write data row
        writer.writerow(data)
    
    print(f"Results written to CSV: {csv_file}")


def main():
    """
    Main test function
    """
    parser = argparse.ArgumentParser(description='Test model conversion and simulation')
    parser.add_argument('--model', type=str, default='mobilebert', 
                       choices=['mobilebert', 'llama3-1b', 'llama3-3b', 'llama2-7b', 'bert', 'resnet50'],
                       help='Model to test (mobilebert, llama3-1b, llama3-3b, llama2-7b, bert, or resnet50)')
    parser.add_argument('--max_length', type=int, default=128,
                       help='Maximum sequence length for tokenization (default: 128)')
    parser.add_argument('--num_pe', type=int, default=None,
                       help='Number of processing elements (default: use system default)')
    parser.add_argument('--int_bw', type=float, default=None,
                       help='Interconnect bandwidth in Gbps (default: use system default)')
    parser.add_argument('--mem_bw', type=float, default=None,
                       help='Memory bandwidth in Gbps (default: use system default)')
    parser.add_argument('--moe', type=int, default=1,
                       help='Number of Mixture of Experts (MoE) [default: 1]')
    parser.add_argument('--csv_output', type=str, default=None,
                       help='CSV file to append results to')
    parser.add_argument('--decode', action='store_true',
                       help='Use decoding phase instead of prefilling (only for llama3-1b). Use as --decode (no value needed)')
    
    args = parser.parse_args()
    
    # Validate decode parameter
    if args.decode and args.model.lower() != "llama3-1b":
        parser.error("--decode flag can only be used with --model llama3-1b")
    
    # Create simulation_logs directory in the Testing folder
    script_dir = os.path.dirname(os.path.abspath(__file__))
    simulation_logs_dir = os.path.join(script_dir, "simulation_logs")
    os.makedirs(simulation_logs_dir, exist_ok=True)
    
    # Capture all printed output
    captured_output = io.StringIO()
    original_stdout = sys.stdout
    sys.stdout = captured_output
    
    try:
        print(f"Model Conversion and Pruning Test for {args.model.upper()}")
        print("=" * 60)
            
        # Test 1: Model conversion
        graph_module = test_model_conversion(args.model, args.max_length, args.decode)
                
        # Test 3: Simulator initialization with custom parameters
        simulator_kwargs = {}
        if args.num_pe is not None:
            simulator_kwargs['num_pe'] = args.num_pe
        if args.int_bw is not None:
            simulator_kwargs['int_bw'] = args.int_bw
        if args.mem_bw is not None:
            simulator_kwargs['mem_bw'] = args.mem_bw
        simulator_kwargs['MoE'] = args.moe
        simulator_kwargs['decode'] = args.decode
        
        final_result = test_simulator_initialization(graph_module, model_name=args.model, **simulator_kwargs)
        
        # Write results to CSV if requested
        if args.csv_output and final_result is not None:
            write_results_to_csv(args.csv_output, args.model, final_result, simulator_kwargs)
        
        # Summary
        print("\n" + "=" * 60)
        print("TEST SUMMARY")
        print("=" * 60)
        
        if graph_module is not None:
            print(f"{args.model.upper()} model conversion: SUCCESS")
        else:
            print(f"{args.model.upper()} model conversion: FAILED")

        if final_result is not None:
            print("Simulator initialization: SUCCESS")
        else:
            print("Simulator initialization: FAILED")
        
        print("\nTest completed!")
        
    finally:
        # Restore original stdout
        sys.stdout = original_stdout
        
        # Save captured output to file
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Create kwargs string for filename
        kwargs_parts = []
        if args.model is not None:
            kwargs_parts.append(f"{args.model}")
        if args.max_length is not None:
            kwargs_parts.append(f"maxlen{args.max_length}")
        if args.num_pe is not None:
            kwargs_parts.append(f"pe{args.num_pe}")
        if args.int_bw is not None:
            kwargs_parts.append(f"int{args.int_bw}")
        if args.mem_bw is not None:
            kwargs_parts.append(f"mem{args.mem_bw}")
        if args.moe is not None:
            kwargs_parts.append(f"moe{args.moe}")
        if args.decode:
            kwargs_parts.append("decode")
        
        kwargs_str = "_".join(kwargs_parts) if kwargs_parts else "default"
        filename = f"simulation_{kwargs_str}_{timestamp}.txt"
        
        with open(os.path.join(simulation_logs_dir, filename), 'w') as f:
            f.write(captured_output.getvalue())
        
        print(f"Simulation log saved as: {simulation_logs_dir}/{filename}")
        
        # Print the captured output to console
        print(captured_output.getvalue())

if __name__ == "__main__":
    main() 