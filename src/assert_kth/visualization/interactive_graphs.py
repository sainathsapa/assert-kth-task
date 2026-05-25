from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

if not os.environ.get("LOKY_MAX_CPU_COUNT"):
    os.environ["LOKY_MAX_CPU_COUNT"] = str(os.cpu_count() or 1)

import numpy as np
import pandas as pd
import torch
from pyvis.network import Network
from sklearn.metrics.pairwise import cosine_similarity

from assert_kth.utils.runtime import ensure_dir, get_logger, load_json, load_activation_bundle, clean_token


def detect_semantic_clusters(embeddings: np.ndarray, n_clusters: int = 8) -> np.ndarray:
    """Group explanation embeddings into semantic communities."""
    if len(embeddings) < n_clusters:
        return np.zeros(len(embeddings), dtype=int)
    unique_embeddings = np.unique(embeddings, axis=0)
    k = min(n_clusters, len(unique_embeddings))
    if k <= 1:
        return np.zeros(len(embeddings), dtype=int)
    # Project to the first principal direction, then quantile-bin to obtain
    # stable cluster ids without iterative clustering dependencies.
    centered = embeddings - embeddings.mean(axis=0, keepdims=True)
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    projection = centered @ vh[0]
    bins = np.quantile(projection, np.linspace(0, 1, k + 1)[1:-1])
    return np.digitize(projection, bins).astype(int)


def get_cluster_themes(explanations: list[str], cluster_labels: np.ndarray) -> dict[int, list[str]]:
    """Extract representative explanations for each cluster."""
    themes = {}
    unique_clusters = np.unique(cluster_labels)
    for cluster_id in unique_clusters:
        indices = np.where(cluster_labels == cluster_id)[0]
        cluster_exps = [explanations[i] for i in indices]
        # Just take the first few as representative for now
        themes[int(cluster_id)] = cluster_exps[:5]
    return themes


def generate_activation_similarity_graph(
    config: dict,
    bundle: Any,
    threshold: float = 0.8,
    max_nodes: int = 60,
) -> str:
    """Nodes: activations, Edges: high cosine similarity. Reduced node cap for performance."""
    logger = get_logger("graph")
    output_dir = ensure_dir(config["paths"]["interactive_graphs_dir"])
    out_path = output_dir / "activation_graph.html"

    # Sample nodes to keep graph responsive
    indices = np.random.choice(len(bundle.activations), min(len(bundle.activations), max_nodes), replace=False)
    activations = bundle.activations[indices]
    tokens = [bundle.tokens[i] for i in indices]
    layers = [int(bundle.layers[i]) for i in indices]
    contexts = [bundle.contexts[i] for i in indices]

    # Load explanations if they exist
    explanations = {}
    try:
        exp_data = load_json(config["paths"]["explanations_json"])
        for item in exp_data:
            explanations[item["index"]] = item
    except FileNotFoundError:
        pass

    net = Network(height="750px", width="100%", bgcolor="#222222", font_color="white", notebook=True, cdn_resources='remote')
    
    # Aggressive stabilization and freeze physics
    net.set_options("""
    {
      "nodes": {
        "font": {"size": 24, "color": "#ffffff", "strokeWidth": 3, "strokeColor": "#111827"}
      },
      "edges": {
        "font": {"size": 16, "color": "#e5e7eb", "strokeWidth": 2, "strokeColor": "#111827"}
      },
      "physics": {
        "stabilization": {"enabled": true, "iterations": 100},
        "forceAtlas2Based": {"gravitationalConstant": -50},
        "solver": "forceAtlas2Based"
      }
    }
    """)

    sim_matrix = cosine_similarity(activations)

    for i in range(len(indices)):
        idx = indices[i]
        token = clean_token(tokens[i])
        exp_item = explanations.get(idx, {})
        expl = exp_item.get("explanation", "N/A")
        neighbors_list = exp_item.get("neighbors", [])
        neighbor_str = "\n".join([f"  - {n[:50]}..." for n in neighbors_list[:3]])
        
        title = (
            f"--- NODE METADATA ---\n"
            f"TOKEN: {token}\n"
            f"LAYER: {layers[i]}\n"
            f"CONTEXT: {contexts[i]}\n\n"
            f"--- GENERATED EXPLANATION ---\n"
            f"\"{expl}\"\n\n"
            f"--- NEAREST NEIGHBORS ---\n"
            f"{neighbor_str}"
        )
        net.add_node(
            int(i),
            label=token,
            title=title,
            color="#3f7cac",
            size=12
        )

    for i in range(len(indices)):
        for j in range(i + 1, len(indices)):
            if sim_matrix[i, j] > threshold:
                net.add_edge(int(i), int(j), value=float(sim_matrix[i, j]), title=f"Similarity: {sim_matrix[i, j]:.2f}")

    net.save_graph(str(out_path))
    logger.info("Saved lightweight activation similarity graph to %s", out_path)
    return str(out_path)


def generate_explanation_semantic_graph(
    config: dict,
    embeddings: np.ndarray,
    explanations: list[dict],
    threshold: float = 0.7,
    max_nodes: int = 80,
) -> str:
    """Nodes: explanations, Edges: embedding similarity. Reduced node cap for performance."""
    logger = get_logger("graph")
    output_dir = ensure_dir(config["paths"]["interactive_graphs_dir"])
    out_path = output_dir / "explanation_graph.html"

    n = min(len(embeddings), max_nodes)
    indices = np.random.choice(len(embeddings), n, replace=False)
    
    sub_embeddings = embeddings[indices]
    sub_exps = [explanations[i] for i in indices]
    
    cluster_labels = detect_semantic_clusters(sub_embeddings)
    
    net = Network(height="750px", width="100%", bgcolor="#222222", font_color="white", notebook=True, cdn_resources='remote')
    
    # Aggressive stabilization and freeze physics
    net.set_options("""
    {
      "nodes": {
        "font": {"size": 24, "color": "#ffffff", "strokeWidth": 3, "strokeColor": "#111827"}
      },
      "edges": {
        "font": {"size": 14, "color": "#e5e7eb", "strokeWidth": 2, "strokeColor": "#111827"}
      },
      "physics": {
        "stabilization": {"enabled": true, "iterations": 100},
        "forceAtlas2Based": {"gravitationalConstant": -50},
        "solver": "forceAtlas2Based"
      }
    }
    """)

    sim_matrix = cosine_similarity(sub_embeddings)
    
    colors = ["#e6194b", "#3cb44b", "#ffe119", "#4363d8", "#f58231", "#911eb4", "#46f0f0", "#f032e6"]

    for i in range(n):
        item = sub_exps[i]
        token = clean_token(item['token'])
        cluster_id = cluster_labels[i]
        title = (
            f"--- NODE METADATA ---\n"
            f"TOKEN: {token}\n"
            f"LAYER: {item['layer']}\n"
            f"CLUSTER: {cluster_id}\n\n"
            f"--- GENERATED EXPLANATION ---\n"
            f"\"{item['explanation']}\"\n\n"
            f"--- CONTEXT ---\n"
            f"{item['context'][:100]}..."
        )
        net.add_node(
            int(i),
            label=f"C{cluster_id} | {token} | L{item['layer']}",
            title=title,
            color=colors[cluster_id % len(colors)],
            size=22 + int(np.sum(sim_matrix[i] > threshold) * 2.0),
            font={"size": 24, "color": "#ffffff", "strokeWidth": 3, "strokeColor": "#111827"},
        )

    for i in range(n):
        for j in range(i + 1, n):
            if sim_matrix[i, j] > threshold:
                similarity = float(sim_matrix[i, j])
                net.add_edge(
                    int(i),
                    int(j),
                    value=similarity,
                    title=f"Similarity: {similarity:.2f}",
                    label=f"{similarity:.2f}",
                    font={"size": 14, "color": "#e5e7eb", "strokeWidth": 2, "strokeColor": "#111827"},
                )

    net.save_graph(str(out_path))
    logger.info("Saved lightweight explanation semantic graph to %s", out_path)
    return str(out_path)


def generate_token_relationship_graph(
    config: dict,
    bundle: Any,
    max_tokens: int = 50,
) -> str:
    """Nodes: tokens, Edges: shared semantic neighborhoods."""
    logger = get_logger("graph")
    output_dir = ensure_dir(config["paths"]["interactive_graphs_dir"])
    out_path = output_dir / "token_graph.html"

    # Aggregate by token
    token_data = pd.DataFrame({
        "token": bundle.tokens,
        "layer": bundle.layers,
        "idx": range(len(bundle.tokens))
    })
    
    # Get top tokens by frequency in the sample
    top_tokens = token_data["token"].value_counts().head(max_tokens).index.tolist()
    
    net = Network(height="700px", width="100%", bgcolor="#222222", font_color="white", notebook=True, cdn_resources='remote')
    net.force_atlas_2based()

    for i, token in enumerate(top_tokens):
        count = token_data[token_data["token"] == token].shape[0]
        layers = token_data[token_data["token"] == token]["layer"].unique().tolist()
        net.add_node(i, label=token, title=f"Token: {token}\nOccurrences: {count}\nLayers: {layers}", color="#ffe119", size=15 + count)

    # Calculate token similarity based on activation neighborhoods
    # (Simplified: connect if they appear in same layers frequently)
    for i in range(len(top_tokens)):
        for j in range(i + 1, len(top_tokens)):
            t1, t2 = top_tokens[i], top_tokens[j]
            l1 = set(token_data[token_data["token"] == t1]["layer"])
            l2 = set(token_data[token_data["token"] == t2]["layer"])
            intersection = l1.intersection(l2)
            if len(intersection) > 0:
                net.add_edge(i, j, value=len(intersection), title=f"Shared Layers: {len(intersection)}")

    net.save_graph(str(out_path))
    logger.info("Saved token relationship graph to %s", out_path)
    return str(out_path)


def generate_cross_layer_transfer_graph(
    config: dict,
    transfer_results: dict[str, Any],
) -> str:
    """Nodes: layers, Edges: transfer performance."""
    logger = get_logger("graph")
    output_dir = ensure_dir(config["paths"]["interactive_graphs_dir"])
    out_path = output_dir / "layer_graph.html"

    net = Network(height="600px", width="100%", bgcolor="#222222", font_color="white", notebook=True, directed=True, cdn_resources='remote')
    net.force_atlas_2based()

    # transfer_results key format: "layer_{center}_to_{neighbor}"
    layers = set()
    for key in transfer_results.keys():
        parts = key.split("_")
        layers.add(int(parts[1]))
        layers.add(int(parts[3]))

    for layer in sorted(layers):
        net.add_node(layer, label=f"L{layer}", title=f"Layer {layer}", color="#4363d8", size=20)

    for key, metrics in transfer_results.items():
        parts = key.split("_")
        src, dst = int(parts[1]), int(parts[3])
        fve = metrics.get("fve", 0)
        if fve > 0:
            net.add_edge(src, dst, value=fve * 10, title=f"FVE: {fve:.4f}", label=f"{fve:.2f}")

    net.save_graph(str(out_path))
    logger.info("Saved cross-layer transfer graph to %s", out_path)
    return str(out_path)


def generate_baseline_comparison_graph(
    config: dict,
    eval_results: dict[str, Any],
) -> str:
    """Nodes: baselines, Edges: metric similarity relationships."""
    logger = get_logger("graph")
    output_dir = ensure_dir(config["paths"]["interactive_graphs_dir"])
    out_path = output_dir / "baseline_graph.html"

    net = Network(height="500px", width="100%", bgcolor="#222222", font_color="white", notebook=True, cdn_resources='remote')
    
    methods = list(eval_results.keys())
    for i, method in enumerate(methods):
        metrics = eval_results[method]["overall"]
        title = "\n".join([f"{k}: {v:.4f}" for k, v in metrics.items()])
        net.add_node(i, label=method, title=title, color="#f58231", size=25)

    # Connect all nodes to show comparison
    for i in range(len(methods)):
        for j in range(i + 1, len(methods)):
            m1 = eval_results[methods[i]]["overall"]["fve"]
            m2 = eval_results[methods[j]]["overall"]["fve"]
            diff = abs(m1 - m2)
            net.add_edge(i, j, value=1 / (diff + 0.1), title=f"FVE Diff: {diff:.4f}")

    net.save_graph(str(out_path))
    logger.info("Saved baseline comparison graph to %s", out_path)
    return str(out_path)


def generate_activation_chain_graph(
    config: dict,
    bundle: Any,
    max_tokens: int = 5,
    max_layers: int = 32,
) -> str:
    """
    Visualizes the sequential 'chain' of activations for specific tokens across layers.
    Optimized for faster loading and smoother UI interaction.
    """
    logger = get_logger("graph")
    output_dir = ensure_dir(config["paths"]["interactive_graphs_dir"])
    out_path = output_dir / "activation_chain_graph.html"

    # Select top tokens by frequency for more meaningful chains
    token_counts = pd.Series(bundle.tokens).value_counts()
    tracked_tokens = token_counts.head(max_tokens).index.tolist()
    
    # Pre-filter bundle data
    token_mask = np.isin(bundle.tokens, tracked_tokens)
    df = pd.DataFrame({
        "token": np.array(bundle.tokens)[token_mask],
        "layer": np.array(bundle.layers)[token_mask],
        "idx": np.where(token_mask)[0]
    })
    
    # Load explanations once
    explanations = {}
    try:
        exp_data = load_json(config["paths"]["explanations_json"])
        # Only keep explanations for indices we care about
        relevant_indices = set(df["idx"])
        for item in exp_data:
            if item["index"] in relevant_indices:
                explanations[item["index"]] = item
    except FileNotFoundError:
        pass

    net = Network(height="800px", width="100%", bgcolor="#1a1a1a", font_color="white", notebook=True, directed=True, cdn_resources='remote')
    
    # Fast layout settings: stabilize quickly then stop physics to reduce CPU usage
    net.set_options("""
    {
      "nodes": {
        "font": {"size": 24, "color": "#ffffff", "strokeWidth": 3, "strokeColor": "#111827"}
      },
      "edges": {
        "font": {"size": 15, "color": "#e5e7eb", "strokeWidth": 2, "strokeColor": "#111827"},
        "arrows": {"to": {"enabled": true, "scaleFactor": 0.8}}
      },
      "physics": {
        "forceAtlas2Based": {
          "gravitationalConstant": -50,
          "centralGravity": 0.01,
          "springLength": 100,
          "springConstant": 0.08
        },
        "maxVelocity": 50,
        "solver": "forceAtlas2Based",
        "stabilization": {
          "enabled": true,
          "iterations": 1000,
          "updateInterval": 25
        }
      }
    }
    """)

    # Define colors for tokens
    colors = ["#FF5733", "#33FF57", "#3357FF", "#F333FF", "#FF33A1", "#33FFF3"]
    token_colors = {t: colors[i % len(colors)] for i, t in enumerate(tracked_tokens)}

    for token in tracked_tokens:
        token_df = df[df["token"] == token].sort_values("layer")
        layers_present = token_df["layer"].unique()
        
        prev_node_id = None
        for layer in sorted(layers_present):
            row = token_df[token_df["layer"] == layer].iloc[0]
            idx = int(row["idx"])
            cleaned_token = clean_token(token)
            node_id = f"{token}_{layer}"
            
            exp_item = explanations.get(idx, {})
            expl = exp_item.get("explanation", "N/A")
            
            title = (
                f"TOKEN: {cleaned_token}\n"
                f"LAYER: {layer}\n"
                f"EXPLANATION: {expl}"
            )
            
            net.add_node(
                node_id,
                label=f"TOKEN {cleaned_token}\nLAYER {layer}",
                title=title,
                color=token_colors[token],
                size=24,
                group=token,
                font={"size": 24, "color": "#ffffff", "strokeWidth": 3, "strokeColor": "#111827"},
            )
            
            if prev_node_id:
                net.add_edge(
                    prev_node_id,
                    node_id,
                    arrowStrikethrough=False,
                    title=f"Flow: {token} L{layer-1} -> L{layer}",
                    label="next",
                    width=2,
                    font={"size": 14, "color": "#e5e7eb", "strokeWidth": 2, "strokeColor": "#111827"},
                )
            
            prev_node_id = node_id

    net.save_graph(str(out_path))
    logger.info("Saved optimized activation chain graph to %s", out_path)
    return str(out_path)


def generate_linked_metadata_graph(
    config: dict,
    bundle: Any,
    max_nodes: int = 100,
) -> str:
    """
    Rich linked-data graph connecting Tokens, Layers, and Explanations.
    """
    logger = get_logger("graph")
    output_dir = ensure_dir(config["paths"]["interactive_graphs_dir"])
    out_path = output_dir / "linked_metadata_graph.html"

    indices = np.random.choice(len(bundle.activations), min(len(bundle.activations), max_nodes), replace=False)
    
    # Load explanations
    explanations = {}
    try:
        exp_data = load_json(config["paths"]["explanations_json"])
        for item in exp_data:
            explanations[item["index"]] = item
    except FileNotFoundError:
        pass

    net = Network(height="800px", width="100%", bgcolor="#0f172a", font_color="white", notebook=True, cdn_resources='remote')
    
    # Fast layout settings: stabilize quickly then stop physics
    net.set_options("""
    {
      "nodes": {
        "font": {"size": 24, "color": "#ffffff", "strokeWidth": 3, "strokeColor": "#0f172a"}
      },
      "edges": {
        "font": {"size": 15, "color": "#e5e7eb", "strokeWidth": 2, "strokeColor": "#0f172a"}
      },
      "physics": {
        "forceAtlas2Based": {
          "gravitationalConstant": -50,
          "centralGravity": 0.01,
          "springLength": 100,
          "springConstant": 0.08
        },
        "maxVelocity": 50,
        "solver": "forceAtlas2Based",
        "stabilization": {
          "enabled": true,
          "iterations": 1000,
          "updateInterval": 25
        }
      }
    }
    """)

    # Node types and colors
    # Token: #fbbf24 (Amber)
    # Layer: #60a5fa (Blue)
    # Explanation: #f87171 (Red)

    added_nodes = set()
    legend_nodes = [
        ("LEGEND_TOKEN", "TOKEN", "#fbbf24", "diamond"),
        ("LEGEND_LAYER", "LAYER", "#60a5fa", "box"),
        ("LEGEND_EXPLANATION", "EXPLANATION", "#f87171", "dot"),
    ]
    for node_id, label, color, shape in legend_nodes:
        net.add_node(
            node_id,
            label=label,
            color=color,
            size=28,
            shape=shape,
            title=f"Legend: {label}",
            x=-650,
            y=80 * len(added_nodes),
            fixed=True,
            font={"size": 26, "color": "#ffffff", "strokeWidth": 3, "strokeColor": "#0f172a"},
        )
        added_nodes.add(node_id)

    for i in indices:
        token = clean_token(bundle.tokens[i])
        layer = int(bundle.layers[i])
        exp_item = explanations.get(i, {})
        expl = exp_item.get("explanation", "N/A")
        
        token_node = f"T_{token}"
        layer_node = f"L_{layer}"
        exp_node = f"E_{i}"

        # Add Token Node
        if token_node not in added_nodes:
            net.add_node(
                token_node,
                label=f"TOKEN\n{token}",
                color="#fbbf24",
                size=26,
                shape="diamond",
                title=f"Token: {token}",
                font={"size": 24, "color": "#ffffff", "strokeWidth": 3, "strokeColor": "#0f172a"},
            )
            added_nodes.add(token_node)
        
        # Add Layer Node
        if layer_node not in added_nodes:
            net.add_node(
                layer_node,
                label=f"LAYER\n{layer}",
                color="#60a5fa",
                size=30,
                shape="box",
                title=f"Model Layer {layer}",
                font={"size": 24, "color": "#ffffff", "strokeWidth": 3, "strokeColor": "#0f172a"},
            )
            added_nodes.add(layer_node)
            
        # Add Explanation Node
        exp_label = expl[:38] + ("..." if len(expl) > 38 else "")
        net.add_node(
            exp_node,
            label=f"EXPLAIN\n{exp_label}",
            color="#f87171",
            size=24,
            title=f"Explanation: {expl}",
            font={"size": 20, "color": "#ffffff", "strokeWidth": 3, "strokeColor": "#0f172a"},
        )
        
        # Add Edges
        net.add_edge(
            token_node,
            exp_node,
            title="is described by",
            label="describes",
            font={"size": 14, "color": "#e5e7eb", "strokeWidth": 2, "strokeColor": "#0f172a"},
        )
        net.add_edge(
            exp_node,
            layer_node,
            title="occurs at",
            label="layer",
            font={"size": 14, "color": "#e5e7eb", "strokeWidth": 2, "strokeColor": "#0f172a"},
        )

    net.save_graph(str(out_path))
    logger.info("Saved linked metadata graph to %s", out_path)
    return str(out_path)


# Global cache for interpretation pipeline to avoid redundant model loading
_INTERPRET_PIPELINE_CACHE = {}


def _extract_interpretation_text(generated_text: str, prompt: str) -> str:
    """Extract one concise interpretation line from the generator output."""
    text = generated_text[len(prompt) :] if generated_text.startswith(prompt) else generated_text
    return text.strip().split("\n")[0]

def interpret_graph_structure(config: dict, graph_name: str, context: str) -> str:
    """Use Qwen to generate a scientific interpretation. Optimized with 4-bit quantization and pipeline caching."""
    import gc
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline, BitsAndBytesConfig
    logger = get_logger("graph_interpret")
    
    model_id = config["model"]["name"]
    
    if model_id not in _INTERPRET_PIPELINE_CACHE:
        logger.info("Loading interpretation model %s with 4-bit quantization...", model_id)
        cache_dir = config["paths"].get("hf_models_cache")
        tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=cache_dir)
        
        # Use 4-bit quantization to save RAM/VRAM if possible, else use float16
        try:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
            model = AutoModelForCausalLM.from_pretrained(
                model_id, 
                cache_dir=cache_dir, 
                quantization_config=bnb_config,
                device_map="auto",
                low_cpu_mem_usage=True
            )
        except Exception as e:
            logger.warning("BitsAndBytes 4-bit loading failed, falling back to float16: %s", e)
            model = AutoModelForCausalLM.from_pretrained(
                model_id, 
                cache_dir=cache_dir, 
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.bfloat16,
                low_cpu_mem_usage=True
            )
            
        device = 0 if torch.cuda.is_available() else -1
        _INTERPRET_PIPELINE_CACHE[model_id] = pipeline(
            "text-generation", 
            model=model, 
            tokenizer=tokenizer, 
            device=device if "quantization_config" not in model.config.to_dict() else None
        )
    
    generator = _INTERPRET_PIPELINE_CACHE[model_id]
    # Keep generation kwargs on the model + pipeline aligned so transformers
    # does not emit max_length/max_new_tokens precedence warnings.
    generator.model.generation_config.max_length = None
    generator.model.generation_config.max_new_tokens = 60
    forward_params = getattr(generator, "_forward_params", {})
    forward_params.pop("max_length", None)
    forward_params["max_new_tokens"] = 60
    
    prompt = (
        f"Context: {context}\n"
        f"Graph Type: {graph_name}\n"
        "Analyze the semantic and topological structure of this graph in the context of mechanistic interpretability. "
        "What does the clustering and connectivity suggest about the model's internal representations?"
        "Provide a concise, publication-quality scientific interpretation (2-3 sentences)."
    )
    
    with torch.no_grad():
        output = generator(prompt, do_sample=False, pad_token_id=generator.tokenizer.eos_token_id)[0]["generated_text"]
    
    interpretation = _extract_interpretation_text(output, prompt)
    
    out_dir = ensure_dir(config["paths"]["graph_interpretations_dir"])
    save_path = out_dir / f"{graph_name}_interpretation.txt"
    save_path.write_text(interpretation, encoding="utf-8")
    
    # Explicit cleanup
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    return interpretation
