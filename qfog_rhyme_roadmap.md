# Technical Roadmap: Offloading QFog Feynman Path Inference to the Rhyme Simulator

## 1. Objective & Scope
Build a Python compiler/transpiler bridge (`qfog_rhyme_bridge`) that ingests a **Quantum Fog (QFog)** `BayesNet` object—specifically targeting the 3-node diamond/collider topology illustrating **Double-Slit Interference and the Monty Hall Problem**—and dynamically generates or executes a `@qpu`-decorated **Rhyme** program on the **Rhyme Simulator**.

**Primary Goal:** Replace QFog's explicit classical Feynman path summation over unobserved internal nodes with native quantum superposition and interference in Rhyme, validating exact numerical parity between QFog’s CPU amplitude engine and Rhyme’s simulator state-vector debugger.

---

## 2. Conceptual & Mathematical Mapping

### 2.1 The Target Topology (Monty Hall / Double-Slit QB-Net)
Both phenomena share a 3-node Directed Acyclic Graph (DAG):
1. **Node A (Source / Prize):** Root node with prior complex amplitude vector $\psi(a)$.
2. **Node B (Slits / Host Action):** Intermediate internal node conditioned on $A$, defined by Conditional Probability Amplitude (CPA) table $\psi(b \mid a)$. **Crucial:** Node B is *unobserved* (hidden), meaning its amplitudes must interfere rather than collapse.
3. **Node C (Detector / Final Outcome):** Leaf node conditioned on $A$ and $B$ (or $B$ alone), defined by CPA table $\psi(c \mid a, b)$. Node C is *measured* to extract outcome probabilities:
   $$P(C=c) = \left| \sum_{a,b} \psi(a)\psi(b \mid a)\psi(c \mid a, b) \right|^2$$

### 2.2 QFog-to-Rhyme Primitive Translation

| QFog Concept | QFog Data Structure | Rhyme Simulator Equivalent |
| :--- | :--- | :--- |
| **Graph Topology** | `BayesNet.nodes` (topologically sorted) | Sequential execution blocks inside a `@qpu` function |
| **Node State Space** | `Node.state_names` (list of strings, size $N$) | `quint` (indexed $0 \dots N-1$) or `qstr` / `qchar` |
| **Prior Amplitudes** $\psi(a)$ | 1D complex NumPy array on root node | `prepare_amplitudes(reg_a, {state: amp, ...})` or `rotate()` / `add_phase()` |
| **Conditional CPA** $\psi(y \mid \text{pa}(y))$ | Multi-dimensional complex NumPy array (`Node.potential`) | Python `if parent == val:` branching controlling `prepare_amplitudes()` / `rotate()` / `add_phase()` |
| **Feynman Path Interference** | Summing complex paths over hidden node $B$ before squaring | Uncomputing/disentangling $B$ or applying an interference mixer (`apply_layers()` / `interfere()`) before measuring $C$ |
| **Evidence Clamping** | `Node.active_states` subset | `observe(var == evidence_val)` or post-selection filtering |
| **Final Readout** | `BayesNet.get_node_probs()` | `measure(target_node)` + Rhyme simulator amplitude inspection |

---

## 3. Repository Structure
Organize the prototype into four focused modules:

```text
qfog_rhyme_bridge/
├── qfog_extractor.py       # Phase 1: Extracts DAG topology, state maps, and CPA tensors from QFog
├── amplitude_utils.py      # Phase 2: Normalizes CPA slices and handles non-unitary sink padding
├── rhyme_codegen.py        # Phase 3: Generates & executes the @qpu Rhyme circuit
└── verify_parity.py        # Phase 4: Compares QFog CPU vs. Rhyme Simulator on Double-Slit/Monty Hall
```

---

## 4. Phased Implementation Plan & Code Stubs

### Phase 1: QFog Graph & CPA Introspection Layer (`qfog_extractor.py`)
**Agent Task:** Extract nodes in topological order, map string state names to `quint` indices `0..N-1`, and extract conditional probability amplitude slices.

```python
# qfog_extractor.py
from dataclasses import dataclass
from typing import Dict, List, Tuple, Any
import numpy as np


@dataclass
class NodeSpec:
    name: str
    state_names: List[str]
    state_to_idx: Dict[str, int]
    parents: List[str]
    # Maps tuple of parent state indices -> dict of {child_state_idx: complex_amplitude}
    cpa_table: Dict[Tuple[int, ...], Dict[int, complex]]
    role: str  # "ROOT", "HIDDEN_INTERNAL", "EVIDENCE", or "TARGET_READOUT"
    evidence_idx: int | None = None


def extract_qfog_network(bnet: Any, target_node_name: str) -> List[NodeSpec]:
    """
    Introspects a QFog BayesNet object and returns a topologically sorted list of NodeSpecs.
    Adapt attribute lookups to match your local QFog fork's BayesNet/Node API.
    """
    # 1. Perform topological sort (parents before children)
    sorted_nodes = _topological_sort(bnet.nodes)
    specs: List[NodeSpec] = []

    for node in sorted_nodes:
        state_names = list(node.state_names)
        state_to_idx = {name: i for i, name in enumerate(state_names)}
        parents = [p.name for p in node.parents]

        # Determine node role for Feynman path execution
        if node.name == target_node_name:
            role = "TARGET_READOUT"
        elif getattr(node, "is_observed", False):
            role = "EVIDENCE"
        elif len(parents) == 0:
            role = "ROOT"
        else:
            role = "HIDDEN_INTERNAL"

        # Extract CPA tensor into a dictionary keyed by parent index tuples
        cpa_table = _extract_cpa_dict(node, state_to_idx)

        specs.append(
            NodeSpec(
                name=node.name,
                state_names=state_names,
                state_to_idx=state_to_idx,
                parents=parents,
                cpa_table=cpa_table,
                role=role,
                evidence_idx=getattr(node, "observed_state_idx", None),
            )
        )
    return specs


def _topological_sort(nodes: List[Any]) -> List[Any]:
    visited = set()
    order = []

    def dfs(n):
        if n.name in visited:
            return
        visited.add(n.name)
        for p in n.parents:
            dfs(p)
        order.append(n)

    for node in nodes:
        dfs(node)
    return order


def _extract_cpa_dict(
    node: Any, state_to_idx: Dict[str, int]
) -> Dict[Tuple[int, ...], Dict[int, complex]]:
    """
    Converts QFog's multi-dimensional potential array into {parent_tuple: {child_idx: complex_amp}}.
    """
    pot = np.asarray(node.potential, dtype=np.complex128)
    cpa_dict: Dict[Tuple[int, ...], Dict[int, complex]] = {}

    if pot.ndim == 1:
        # Root node prior vector
        cpa_dict[()] = {i: complex(pot[i]) for i in range(len(pot)) if abs(pot[i]) > 1e-12}
    else:
        # Parent axes precede the child axis (verify axis order in your QFog fork)
        parent_shape = pot.shape[:-1]
        for pa_indices in np.ndindex(parent_shape):
            slice_1d = pot[pa_indices]
            cpa_dict[pa_indices] = {
                i: complex(slice_1d[i]) for i in range(len(slice_1d)) if abs(slice_1d[i]) > 1e-12
            }
    return cpa_dict
```

---

### Phase 2: Unitary Embedding & Amplitude Normalization (`amplitude_utils.py`)
**Agent Task:** Ensure every CPA column is valid for unitary state preparation in Rhyme. If a QFog CPA column is sub-normalized ($\sum_k |\psi_k|^2 < 1$), route residual probability into a dedicated `SINK` index so Rhyme's `prepare_amplitudes` or rotation sequences preserve exact relative weights.

```python
# amplitude_utils.py
from typing import Dict
import numpy as np


def pad_subnormalized_amplitudes(
    amp_dict: Dict[int, complex], num_valid_states: int
) -> Dict[int, complex]:
    """
    Ensures sum(|amp|^2) == 1.0 by routing any probability deficit into an auxiliary
    sink state at index `num_valid_states`.
    """
    norm_sq = sum(abs(a) ** 2 for a in amp_dict.values())
    if np.isclose(norm_sq, 1.0, atol=1e-9):
        return amp_dict

    if norm_sq > 1.0 + 1e-9:
        raise ValueError(f"CPA column norm squared {norm_sq} exceeds 1.0; cannot embed unitarily.")

    residual = np.sqrt(max(0.0, 1.0 - norm_sq))
    padded = dict(amp_dict)
    padded[num_valid_states] = complex(residual, 0.0)
    return padded
```

---

### Phase 3: Rhyme `@qpu` Code Generator & Simulator Runner (`rhyme_codegen.py`)
**Agent Task:** Generate a clean Rhyme `@qpu` Python file from `List[NodeSpec]` and run it on the Rhyme simulator.

*Note on Interference:* In the Double-Slit / Monty Hall diamond DAG ($A \to B \to C$), if Node $B$ ("which slit") stays entangled with Node $C$ ("screen detector"), measuring $C$ traces out $B$ and destroys interference. To replicate Feynman path summation over unobserved $B$, the generated `@qpu` circuit must either:
1. Uncompute $B$ back to `0` after $C$ is populated (when the $B \to C$ map is reversible), **or**
2. Apply a final Hadamard/Fourier mixing layer (`interfere()` / `apply_layers()`) on $B$ before measuring $C$ and post-selecting $B == 0$ (which projects onto the uniform sum $\sum_b |b\rangle$, mathematically identical to Feynman's $\sum_b \mathcal{A}(b)$).

```python
# rhyme_codegen.py
from typing import List
from qfog_extractor import NodeSpec
from amplitude_utils import pad_subnormalized_amplitudes


def generate_rhyme_program(specs: List[NodeSpec], output_path: str = "generated_qbnet.py") -> str:
    """
    Emits a standalone Rhyme Python script with a @qpu function representing the QB-Net.
    Uses Rhyme's `quint` domain type and `prepare_amplitudes` / `observe` / `measure`.
    """
    lines = [
        "import math",
        "from rhyme import quint, observe, measure, qpu",
        "from rhyme_applications.quantum import prepare_amplitudes, bit_layers, apply_layers",
        "",
        "@qpu",
        "def run_qbnet():",
    ]

    # 1. Allocate quint variables for each node in topological order
    # Add +1 to size to accommodate optional non-unitary sink state
    for spec in specs:
        n_states = len(spec.state_names) + 1
        lines.append(f"    {spec.name} = quint(0, size={n_states})  # States: {spec.state_names}")

    lines.append("")

    # 2. Evolve each node conditioned on its parents
    for spec in specs:
        n_valid = len(spec.state_names)
        lines.append(f"    # --- Layer: {spec.name} ({spec.role}) ---")

        if not spec.parents:
            padded = pad_subnormalized_amplitudes(spec.cpa_table[()], n_valid)
            lines.append(f"    prepare_amplitudes({spec.name}, {repr(padded)})")
        else:
            for idx, (pa_tuple, amp_dict) in enumerate(spec.cpa_table.items()):
                if not amp_dict:
                    continue
                padded = pad_subnormalized_amplitudes(amp_dict, n_valid)
                cond = " and ".join(
                    f"{pa_name} == {pa_val}" for pa_name, pa_val in zip(spec.parents, pa_tuple)
                )
                branch = "if" if idx == 0 else "elif"
                lines.append(f"    {branch} {cond}:")
                lines.append(f"        prepare_amplitudes({spec.name}, {repr(padded)})")

        # Enforce evidence observation immediately if node is clamped
        if spec.role == "EVIDENCE" and spec.evidence_idx is not None:
            lines.append(f"    observe({spec.name} == {spec.evidence_idx})")

        lines.append("")

    # 3. Feynman Path Summation over HIDDEN_INTERNAL nodes:
    # Applying a uniform mixing layer over hidden node B and observing B == 0 projects onto
    # the coherent sum of all internal histories (sum_b |b>) before measuring the target node.
    hidden_nodes = [s for s in specs if s.role == "HIDDEN_INTERNAL"]
    if hidden_nodes:
        lines.append("    # --- Coherent Feynman Path Sum over Unobserved Internal Nodes ---")
        for h_spec in hidden_nodes:
            n_states = len(h_spec.state_names) + 1
            lines.append(
                f"    apply_layers({h_spec.name}, bit_layers({h_spec.name}, range({n_states}.bit_length())))"
            )
            lines.append(f"    observe({h_spec.name} == 0)")
        lines.append("")

    # 4. Measure target readout node
    target = next(s for s in specs if s.role == "TARGET_READOUT")
    lines.append(f"    return measure({target.name})")
    lines.append("")
    lines.append("if __name__ == '__main__':")
    lines.append("    print(run_qbnet())")

    code = "
".join(lines)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(code)
    return output_path
```

---

### Phase 4: Verification & Parity Harness (`verify_parity.py`)
**Agent Task:** Construct the canonical 3-node Double-Slit / Monty Hall network in QFog, compute exact Feynman path probabilities on CPU, execute the generated Rhyme script via `rhyme run`, and assert numerical agreement.

```python
# verify_parity.py
import subprocess
import numpy as np
from qfog_extractor import extract_qfog_network
from rhyme_codegen import generate_rhyme_program


def build_double_slit_monty_hall_qfog(relative_phase: float = np.pi):
    """
    Constructs the minimal 3-node QB-Net (Source A -> Slits/Doors B -> Detector/Outcome C)
    illustrating how Monty Hall transitions into Double-Slit interference via phase shifts.
    Replace dummy implementation below with your QFog BayesNet constructor.
    """
    # TODO: Instantiate actual QFog BayesNet here
    # Node A (Source): |0> with amplitude 1.0
    # Node B (Slit 0, Slit 1): equal superposition [1/sqrt(2), 1/sqrt(2)]
    # Node C (Detector 0, Detector 1):
    #   Given B=0 -> [1/sqrt(2), 1/sqrt(2)]
    #   Given B=1 -> [1/sqrt(2), exp(i * relative_phase) / sqrt(2)]
    raise NotImplementedError("Wire your QFog BayesNet instance here.")


def run_parity_check():
    # Case 1: Constructive/Destructive Interference (relative_phase = pi)
    bnet = build_double_slit_monty_hall_qfog(relative_phase=np.pi)
    qfog_probs = bnet.get_node_probs("C")  # Expected: [1.0, 0.0]

    specs = extract_qfog_network(bnet, target_node_name="C")
    script_path = generate_rhyme_program(specs, output_path="test_double_slit.py")

    # Execute on Rhyme Simulator
    result = subprocess.run(["rhyme", "run", script_path], capture_output=True, text=True, check=True)
    print("Rhyme Simulator Output:\n", result.stdout)
    print("QFog Feynman CPU Probs:\n", qfog_probs)


if __name__ == "__main__":
    run_parity_check()
```

---

## 5. Key Implementation Notes for the Coding Agent
1. **Verify `prepare_amplitudes` Conditional Behavior:** In early-access Rhyme, verify whether `prepare_amplitudes(child, dict)` supports execution inside a quantum `if parent == val:` block directly, or if you should construct a controlled unitary / `Hamiltonian` / `rotate()` sequence when conditioning on `parent`. Consult the Rhyme Language Reference and Rhyme Quantum API if `prepare_amplitudes` restricts conditional contexts.
2. **State Space Sizing (`quint`):** Because Rhyme's `bit_layers` operates across powers of 2 ($2^k$ states), ensure `size` in `quint(0, size=...)` matches a power of 2 (or use `property_layers` / exact `prepare_amplitudes` projection) when applying the uniform Feynman path projection `observe(B == 0)` so normalization constants cancel cleanly across all outcomes of $C$.
3. **Debugger Inspection:** Run `rhyme run test_double_slit.py` in VS Code with the Rhyme extension to inspect the explicit `{state: complex_amplitude}` dictionary at each step and confirm exact amplitude cancellation at `C == 1` when `relative_phase = pi`.
