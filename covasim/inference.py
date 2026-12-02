import subprocess
from collections import defaultdict

import pandas as pd

from .sequence_evolution import decode_sequence


class Inference:
    def __init__(self, fasta_path, prefix, model="JC", iqtree_bin="/home/yutianc/miniforge3/envs/covasim4ww/bin/iqtree",
                 treetime_bin="treetime", verbose=True):
        """
        Parameters
        ----------
        fasta_path   : str    path to the alignment to run IQ-TREE on
        model        : str    substitution model, e.g. "GTR+G", "JC", "HKY+G"
        treetime_bin : str    TreeTime executable; "treetime" uses the one on PATH
        verbose      : bool   print the commands and IQ-TREE/TreeTime output; False hides them (errors still raise)
        """
        self.fasta_path = fasta_path
        self.prefix = prefix
        self.model = model
        self.iqtree_bin = iqtree_bin
        self.treetime_bin = treetime_bin
        self.verbose = verbose

        self.treefile_path = None
        self.state_path = None
        self.treetime_dir = None

    def _run(self, cmd):
        """Run an external command, showing its output only when verbose. If a quiet run fails, the end of
        its output is included in the error so the cause is not lost."""
        if self.verbose:
            print(f"Running: {' '.join(cmd)}")
            subprocess.run(cmd, check=True)
        else:
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode != 0:
                output = (result.stdout + result.stderr)[-3000:]
                raise RuntimeError(f"{' '.join(cmd)}\nfailed with exit code {result.returncode}. End of its output:\n{output}")

    def run_iqtree_asr(self, extra_args=None):
        cmd = [self.iqtree_bin, "-s", self.fasta_path, "-m", self.model, "-asr", "-redo", "-pre", self.prefix]
        if extra_args:
            cmd.extend(extra_args)

        self._run(cmd)

        self.treefile_path = self.prefix + ".treefile"
        self.state_path = self.prefix + ".state"
        if self.verbose:
            print(f"IQ-TREE finished. Tree: {self.treefile_path}, ancestral states: {self.state_path}")

    def run_treetime(self, dates_path, clock_rate=None, reroot="Hu-1", outdir=None, gtr=None, clock_filter=0,
                     extra_args=None):
        """
        Date the IQ-TREE tree with TreeTime. Requires run_iqtree_asr() to have been called first.

        Parameters
        ----------
        dates_path   : str    CSV with columns "name" and "date" (YYYY-MM-DD or decimal year), one row per tip
        clock_rate   : float  substitutions per site per YEAR; None lets TreeTime estimate it, which needs
                              tips sampled on different dates
        reroot       : str    tip to root the tree on (e.g. "Hu-1", which must be in the alignment and tree);
                              None keeps IQ-TREE's root
        outdir       : str    output folder; None uses "<prefix>_treetime"
        gtr          : str    TreeTime substitution model (e.g. "JC69", "HKY85", "GTR"); None converts self.model
        clock_filter : float  drop tips more than this many interquartile ranges off the clock; 0 keeps every tip
        extra_args   : list   further command-line arguments passed straight to TreeTime

        Output files in outdir include dates.tsv (node dates), timetree.nexus, auspice_tree.json
        (dated tree with internal node names) and branch_mutations.txt (mutations on each branch).
        """
        if self.treefile_path is None:
            raise RuntimeError("Call run_iqtree_asr() before run_treetime().")

        if outdir is None:
            outdir = self.prefix + "_treetime"
        if gtr is None:
            # IQ-TREE and TreeTime name the same models differently; rate-variation suffixes like "+G" are dropped
            iqtree_to_treetime = {"JC": "JC69", "K2P": "K80", "K80": "K80", "F81": "F81", "HKY": "HKY85",
                                  "TN": "TN93", "TN93": "TN93", "GTR": "GTR"}
            base_model = self.model.split("+")[0].upper()
            gtr = iqtree_to_treetime.get(base_model, base_model)

        cmd = [self.treetime_bin,
               "--aln",          self.fasta_path,
               "--tree",         self.treefile_path,
               "--dates",        dates_path,
               "--gtr",          gtr,
               "--clock-filter", str(clock_filter),
               "--outdir",       outdir]
        if clock_rate is not None:
            cmd.extend(["--clock-rate", str(clock_rate)])
        if reroot is None:
            cmd.append("--keep-root")
        else:
            cmd.extend(["--reroot", reroot])
        if extra_args:
            cmd.extend(extra_args)

        self._run(cmd)

        self.treetime_dir = outdir
        if self.verbose:
            print(f"TreeTime finished. Output: {self.treetime_dir}")

    def mutations_from_root(self, reference_seq=None, check=True):
        """
        All mutations each node of the IQ-TREE tree carries, relative to the reference at the root.
        Requires run_iqtree_asr() to have been called first. See mutations_on_inferred_tree() for details.

        Parameters
        ----------
        reference_seq : str    reference genome, e.g. Hu-1; None counts mutations from the inferred root instead
        check         : bool   print whether tree and sequence node names match

        Returns
        -------
        DataFrame with one row per (node, mutation): "node" and "mutation" (e.g. "T11463C", 1-based site)
        """
        if self.treefile_path is None or self.state_path is None:
            raise RuntimeError("Call run_iqtree_asr() before mutations_from_root().")
        return mutations_on_inferred_tree(self.treefile_path, self.state_path, self.fasta_path,
                                          reference_seq=reference_seq, check=check)


def mutations_on_inferred_tree(treefile_path, state_path, fasta_path, reference_seq=None, check=True):
    """
    All mutations each node of an IQ-TREE tree carries, relative to the reference at the root.

    Internal-node sequences come from IQ-TREE's ancestral states (.state); tip sequences come from
    the alignment. Mutations are accumulated along each path from the root, starting from the
    root's own differences from the reference.

    Parameters
    ----------
    treefile_path : str    IQ-TREE .treefile
    state_path    : str    IQ-TREE .state (ancestral sequences of internal nodes)
    fasta_path    : str    the alignment IQ-TREE was run on (tip sequences)
    reference_seq : str    reference genome, e.g. Hu-1; None counts mutations from the inferred root instead
    check         : bool   print whether tree and sequence node names match

    Returns
    -------
    DataFrame with one row per (node, mutation): "node" and "mutation" (e.g. "T11463C", 1-based site).
    Nodes with no mutations relative to the reference (e.g. a Hu-1 tip) have no rows.
    """
    from ete3 import Tree  # imported here so the rest of this module works without ete3

    tree = Tree(treefile_path, format=1)
    node_seqs = _load_state_file(state_path)             # internal nodes
    node_seqs.update(_load_tip_sequences(fasta_path))    # tips

    if check:
        tree_names = {n.name for n in tree.traverse() if n.name}
        missing = tree_names - set(node_seqs)
        extra = set(node_seqs) - tree_names
        print(f"Nodes in tree: {len(tree_names)}, with sequences: {len(node_seqs)}")
        if missing:
            print(f"  In tree but no sequence ({len(missing)}): {sorted(missing)[:10]}")
        if extra:
            print(f"  Sequence but not in tree ({len(extra)}): {sorted(extra)[:10]}")
        if not missing and not extra:
            print("  All node names match.")

    # The root's own differences from the reference are the starting point for every path
    root_muts = frozenset()
    if reference_seq is not None:
        ref_sites = {i + 1: base for i, base in enumerate(reference_seq.upper())}  # 1-based, like the .state file
        root_muts = frozenset(_get_mutations(ref_sites, node_seqs[tree.name]))

    # Walk root -> tips, adding the mutations on each branch to everything the parent carries
    carried = {}
    for node in tree.traverse("preorder"):
        if node.is_root():
            current = root_muts
        else:
            parent_muts = carried.get(node.up.name, frozenset())
            branch_muts = []
            if node.up.name in node_seqs and node.name in node_seqs:
                branch_muts = _get_mutations(node_seqs[node.up.name], node_seqs[node.name])
            current = parent_muts | set(branch_muts)
        if node.name:
            carried[node.name] = current

    rows = [{"node": name, "mutation": f"{ref}{site}{alt}"}
            for name, muts in carried.items() for site, ref, alt in muts]
    return pd.DataFrame(rows, columns=["node", "mutation"])


def get_mutation_in_long_df_full_tree(mutation_nodes):
    """
    All mutations each haplotype in the full (ground-truth) tree H carries, relative to the reference.
    Same format as mutations_on_inferred_tree(), so the two can be compared directly.

    Parameters
    ----------
    mutation_nodes : dict   haplotype (frozenset of (site, ref, alt), 0-based site, encoded bases) -> node ID,
                            from build_infection_seq_tree()

    Returns
    -------
    DataFrame with one row per (node, mutation): "node" and "mutation" (e.g. "T11463C", 1-based site).
    The root haplotype (no mutations) has no rows.
    """
    rows = [{"node": node, "mutation": sim_mutation_name(site, ref, alt)}
            for state, node in mutation_nodes.items() for site, ref, alt in state]
    return pd.DataFrame(rows, columns=["node", "mutation"])


def sim_mutation_name(site, ref, alt):
    """Name a mutation from the sim, e.g. (11462, 3, 1) -> "T11463C": decodes the bases and makes the site 1-based."""
    return decode_sequence([ref]) + str(int(site) + 1) + decode_sequence([alt])


def _get_mutations(parent_seq, child_seq):
    """(site, parent base, child base) for every site where the two sequences differ; both are {site: base}."""
    muts = []
    for site, parent_base in parent_seq.items():
        child_base = child_seq.get(site)
        if child_base is not None and child_base != parent_base:
            muts.append((site, parent_base, child_base))
    return sorted(muts)


def _load_state_file(state_path):
    """IQ-TREE .state file as {node: {site: base}}, 1-based sites. Only internal nodes appear here."""
    node_seqs = defaultdict(dict)
    with open(state_path) as f:
        header = None
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            fields = line.split("\t")
            if header is None:
                header = fields  # Node, Site, State, p_A, p_C, ...
                continue
            row = dict(zip(header, fields))
            node_seqs[row["Node"]][int(row["Site"])] = row["State"]
    return node_seqs


def _load_tip_sequences(fasta_path):
    """Alignment as {name: {site: base}}, 1-based sites to match the .state file."""
    from Bio import SeqIO
    tip_seqs = {}
    for record in SeqIO.parse(fasta_path, "fasta"):
        tip_seqs[record.id] = {i + 1: base for i, base in enumerate(str(record.seq).upper())}
    return tip_seqs


