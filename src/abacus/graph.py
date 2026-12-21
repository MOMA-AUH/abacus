from __future__ import annotations

import itertools
import re
import tempfile
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from statistics import mean

import networkx as nx
import numpy as np
from Bio.Align import PairwiseAligner
from Levenshtein import distance as levenshtein_distance

from abacus.config import config
from abacus.external_tools import run_tool
from abacus.locus import Locus
from abacus.read import FilteredRead, Read
from abacus.timing import timed
from abacus.utils import AMBIGUOUS_BASES_DICT, AlignmentType, Haplotype, compute_ref_divergence


def sync_cigar(cigar: str) -> list[str]:
    cigar_pattern = r"(\d+)([MIDNSHPX=])"
    cigar_matches = re.findall(cigar_pattern, cigar)

    res_cigar: list[str] = []

    for item in cigar_matches:
        cigar_len = int(item[0])
        cigar_ops = item[1]

        if cigar_ops in ["M", "=", "X", "D"]:
            # For match, equal, mismatch, and deletion: add operations 1:1
            res_cigar.extend([cigar_ops] * cigar_len)
        elif cigar_ops == "I":
            # For insertion: Add the operation to the last position
            res_cigar[-1] += cigar_ops * cigar_len

    return res_cigar


def sync_with_cigar(input_list: list, cig: str) -> list[list]:
    if not input_list:
        return []

    cigar_pattern = r"(\d+)([MIDNSHPX=])"
    cigar_matches = re.findall(cigar_pattern, cig)

    res_list: list[list] = []
    pos = 0

    for item in cigar_matches:
        cigar_len = int(item[0])
        cigar_ops = item[1]

        if cigar_ops in ["M", "=", "X"]:
            # For match, equal and mismatch: add input list 1:1
            res_list.extend([[itm] for itm in input_list[pos : pos + cigar_len]])
            pos += cigar_len
        elif cigar_ops == "D":
            # For deletion: add empty elements
            res_list.extend([[] for _ in range(cigar_len)])
        elif cigar_ops == "I":
            # For insertion: add elements to the previous position
            res_list[-1].extend(input_list[pos : pos + cigar_len])
            pos += cigar_len

    return res_list


def rescue_boundary(synced: list, trim_start: int) -> list:
    """Trim to `synced[trim_start:]`, merging any insertion folded onto the cut position (index
    trim_start - 1) into the first kept entry instead of discarding it. An insertion right at the
    anchor/satellite boundary can otherwise fold onto the anchor's last position and get trimmed
    away with it.
    """
    if trim_start <= 0 or trim_start > len(synced):
        return synced[trim_start:]
    residue = synced[trim_start - 1][1:]
    kept = synced[trim_start:]
    if not residue:
        return kept
    return [residue + kept[0], *kept[1:]] if kept else [residue]


def _trim_anchor_list(
    synced: list,
    trim_start: int,
    trim_end: int,
    left_query_bases: int | None = None,
    right_query_bases: int | None = None,
    is_cigar: bool = False,
) -> list:
    """Trim both anchors; a query count selects synthetic trimming at that end."""
    for from_right, reference_bases, query_bases in (
        (False, trim_start, left_query_bases),
        (True, trim_end, right_query_bases),
    ):
        # Biological anchors use reference slots; synthetic anchors use known query counts.
        if query_bases is None:
            if not from_right:
                synced = rescue_boundary(synced, reference_bases)
            elif reference_bases > 0:
                synced = synced[:-reference_bases]
            continue
        # Reverse slots and their contents so the same loop can trim either end.
        synced = [entry[::-1] for entry in reversed(synced)] if from_right else synced[:]
        for i, entry in enumerate(synced):
            if query_bases == 0:
                break
            if is_cigar:
                # Deletions consume no query bases. Removed matches become D; removed insertions disappear.
                kept_operations = []
                for op in entry:
                    if op != "D" and query_bases > 0:
                        query_bases -= 1
                        if op != "I":
                            kept_operations.append("D")
                    else:
                        kept_operations.append(op)
                synced[i] = "".join(kept_operations)
            else:
                removed = min(query_bases, len(entry))
                synced[i] = entry[removed:]
                query_bases -= removed

        # Discard anchor reference slots after removing the synthetic query bases.
        kept = synced[reference_bases:]
        if kept:
            # Real query bases may have aligned into anchor reference slots.
            if is_cigar:
                residue = "I" * sum(op != "D" for entry in synced[:reference_bases] for op in entry)
            else:
                residue = kept[0][:0]
                for entry in synced[:reference_bases]:
                    residue += entry
            kept[0] = residue + kept[0]
        synced = [entry[::-1] for entry in reversed(kept)] if from_right else kept

    return synced


ANCHOR_NODES = frozenset({"left_anchor", "left_anchor_overlap", "right_anchor_overlap", "right_anchor"})

# Only simple (single-node, unambiguous) satellite copies can be split.
SATELLITE_COPY_NODE = re.compile(r"^satellite_(\d+)(?:_alt(\d+))?$")

# Global alignment with mismatches cheaper than gaps, for realigning a read along its path
REALIGNER = PairwiseAligner(mode="global", match_score=1, mismatch_score=-1, open_gap_score=-3, extend_gap_score=-2)


def get_reference_sequence_from_path(path: list[str], locus: Locus, graph: nx.DiGraph) -> str:
    """Reconstruct the reference sequence for an alignment path through the graph.

    Concatenates node sequences for all non-anchor nodes and wraps with the full anchors.
    Each node already stores its resolved sequence (ambiguous bases are individual nodes),
    so no post-hoc patching is needed.
    """
    str_region = "".join(graph.nodes[node]["sequence"] for node in path if node not in ANCHOR_NODES)
    return locus.left_anchor + str_region + locus.right_anchor


def split_into_copies(observed: str, motif: str) -> list[str] | None:
    """Split an over-long kmer into repeats of one piece: the motif, or the motif minus one base.

    E.g. motif "CGG", observed "CGCG" -> ["CG", "CG"]. None if no such split exists.
    """
    if len(motif) < 3:
        # Below 3 bases, the one-base-short piece is a single base - too ambiguous to split on.
        return None

    # Full motif first, then each single-base deletion (dedup'd, order arbitrary among these).
    pieces = (motif, *dict.fromkeys(motif[:i] + motif[i + 1 :] for i in range(len(motif))))
    for piece in pieces:
        # Full motif tried first so a tie (e.g. AAAAA: 4 whole copies or 5 one-short) picks fewer copies.
        n, remainder = divmod(len(observed), len(piece))
        if n >= 2 and remainder == 0 and observed == piece * n:
            return [piece] * n
    return None


def read_bases_per_position(reference_row: str, read_row: str) -> tuple[list[list[int]], list[str]]:
    """Return, per reference position of a gapped alignment, the indices of the read bases at it and its CIGAR ops.

    As in the synced lists, an inserted base belongs to the position before it; one before the first position belongs
    to the first.
    """
    bases: list[list[int]] = []
    cigar: list[str] = []
    leading_bases: list[int] = []
    i = 0
    for reference_base, read_base in zip(reference_row, read_row, strict=True):
        if reference_base == "-":
            if bases:
                bases[-1].append(i)
                cigar[-1] += "I"
            else:
                leading_bases.append(i)
            i += 1
        elif read_base == "-":
            bases.append([])
            cigar.append("D")
        else:
            bases.append([i])
            cigar.append("=" if read_base == reference_base else "X")
            i += 1
    bases[0] = leading_bases + bases[0]
    cigar[0] = "I" * len(leading_bases) + cigar[0]
    return bases, cigar


def respread_over_copies(synced: list, start: int, end: int, pieces: list[str], copy_length: int) -> list:
    """Replace one copy's slots in a synced list with one copy per piece.

    A synced list has one slot per graph base; `get_kmer_string` cuts it into copies of
    `copy_length` slots and joins each. Each new copy gets one base per slot, padded with empty
    slots for the bases its piece is short. Works for any synced list (sequence, mod 5mC: str
    slots; qualities: list slots), since `pieces` only sets how many bases go to each copy.

    E.g. motif "CGG" (copy_length 3) observed as "CGCG" -> pieces ["CG", "CG"]:
        sequence: ["C", "G", "CG"]          ->  ["C", "G", "", "C", "G", ""]
        quals:    [[30], [31], [32, 33]]    ->  [[30], [31], [], [32], [33], []]
    """
    # One slot per observed base. Slicing (not indexing) keeps the slot type:
    # "CG" -> "C", "G" and [32, 33] -> [32], [33].
    base_slots = [entry[i : i + 1] for entry in synced[start:end] for i in range(len(entry))]
    empty_slot = base_slots[0][:0]  # "" or []

    new_copies = []
    for piece in pieces:
        new_copies += base_slots[: len(piece)]
        new_copies += [empty_slot] * (copy_length - len(piece))
        base_slots = base_slots[len(piece) :]

    return synced[:start] + new_copies + synced[end:]


@dataclass
class GraphAlignment(Read):
    # Properties of alignment
    query_length: int
    query_start: int
    query_end: int

    path_length: int
    path_start: int
    path_end: int

    path: list[str]

    cigar: str

    graph: nx.DiGraph = field(repr=False)

    # Properties of STR region
    str_sequence: str = field(init=False)
    str_sequence_synced: list[str] = field(init=False)
    str_cigar_synced: list[str] = field(init=False)
    str_mod_5mc_synced: list[str] = field(init=False)
    str_qualities: list[int] = field(init=False)
    mean_str_quality: float = field(init=False)
    q10_str_quality: int = field(init=False)

    reference: str = field(init=False)
    str_reference: str = field(init=False)

    str_ref_divergence: float = field(init=False)

    # Properties of flanking regions
    has_left_anchor: bool = field(init=False)
    has_right_anchor: bool = field(init=False)

    # Alignment type
    type: AlignmentType = field(init=False)

    @classmethod
    def from_gaf_line(cls, read: Read, gaf_line: str, graph: nx.DiGraph) -> GraphAlignment:
        # GAF format: https://github.com/lh3/gfatools/blob/master/doc/rGFA.md#the-graph-alignment-format-gaf
        fields = gaf_line.split("\t")

        query_length = int(fields[1])
        query_start = int(fields[2])
        query_end = int(fields[3])

        path_str = fields[5]

        path_length = int(fields[6])
        path_start = int(fields[7])
        path_end = int(fields[8])

        # Get CIGAR string from tags
        tags = fields[12:]
        cigar = next(tag.split(":")[-1] for tag in tags if tag.startswith("cg"))

        # Count satellites from the mapping
        path = path_str.split(">")[1:]

        return cls(
            # Properties from Read
            name=read.name,
            sequence=read.sequence,
            qualities=read.qualities,
            mod_5mc_probs=read.mod_5mc_probs,
            strand=read.strand,
            n_soft_clipped_left=read.n_soft_clipped_left,
            n_soft_clipped_right=read.n_soft_clipped_right,
            n_left_synthetic_bases=read.n_left_synthetic_bases,
            n_right_synthetic_bases=read.n_right_synthetic_bases,
            locus=read.locus,
            # Properties from GAF
            query_length=query_length,
            query_start=query_start,
            query_end=query_end,
            path=path,
            path_length=path_length,
            path_start=path_start,
            path_end=path_end,
            cigar=cigar,
            graph=graph,
        )

    def __post_init__(self) -> None:
        # Overlap-only anchors require a query end within max_trim; otherwise require
        # the outer anchor. Use graph alignment coordinates, ignoring BAM soft clips.
        self.has_left_anchor = "left_anchor_overlap" in self.path and ("left_anchor" in self.path or self.query_start <= config.max_trim)
        self.has_right_anchor = "right_anchor_overlap" in self.path and (
            "right_anchor" in self.path or self.query_length - self.query_end <= config.max_trim
        )

        # Determine alignment type
        if self.has_left_anchor and self.has_right_anchor:
            self.type = AlignmentType.SPANNING
        elif self.has_left_anchor:
            self.type = AlignmentType.LEFT_FLANKING
        elif self.has_right_anchor:
            self.type = AlignmentType.RIGHT_FLANKING
        else:
            self.type = AlignmentType.NO_ANCHORS

        self.trim_anchors()
        self.realign_deleted_copies()
        self.split_slipped_copies()

        # Get sequence and qualities of the STR region
        self.str_sequence = "".join(self.str_sequence_synced)
        self.str_qualities = [q for sublist in self.str_qualities_synced for q in sublist]
        self.mean_str_quality = mean(self.str_qualities) if self.str_qualities else 0
        self.q10_str_quality = int(np.quantile(self.str_qualities, 0.1)) if self.str_qualities else 0

        # Build STR reference sequence from path
        self.reference = get_reference_sequence_from_path(self.path, self.locus, self.graph)

        # Trim the anchors to get the STR reference sequence
        self.str_reference = self.reference[len(self.locus.left_anchor) : -len(self.locus.right_anchor)]

        # Trim with start and end from alignment
        self.reference = self.reference[self.path_start : self.path_end]

        # Get the error rate of the STR region
        str_cigar = "".join(self.str_cigar_synced)

        # Trim indels from ends of CIGAR string - these are often artefacts of flanking reads
        # Trim max bases/operations equal to the longest satellite
        longest_satellite = max(max(len(seq) for seq in s.sequences) for s in self.locus.satellites)
        str_cigar = re.sub(rf"^[ID]{{1,{longest_satellite}}}|[ID]{{1,{longest_satellite}}}$", "", str_cigar)

        self.str_ref_divergence = compute_ref_divergence(str_cigar)

    def trim_anchors(self) -> None:
        """Extract STR evidence by trimming biological and synthetic anchors."""
        # Get sequence and qualities of the STR region
        # Remove unmapped regions outside of the alignment
        locus_sequence = self.sequence[self.query_start : self.query_end]
        locus_quals = self.qualities[self.query_start : self.query_end]
        locus_mod_5mc_probs = self.mod_5mc_probs[self.query_start : self.query_end]

        locus_cigar_synced = sync_cigar(self.cigar)

        locus_sequence_synced = ["".join(ls) for ls in sync_with_cigar(list(locus_sequence), self.cigar)]
        locus_mod_5mc_synced = ["".join(ls) for ls in sync_with_cigar(list(locus_mod_5mc_probs), self.cigar)]
        locus_quals_synced = sync_with_cigar(locus_quals, self.cigar)

        # Reference slots occupied by the anchors.
        trim_start = (
            config.anchor_len - self.path_start
            if "left_anchor" in self.path
            else config.min_anchor_overlap - self.path_start
            if "left_anchor_overlap" in self.path
            else 0
        )
        trim_end = (
            config.anchor_len - (self.path_length - self.path_end)
            if "right_anchor" in self.path
            else config.min_anchor_overlap - (self.path_length - self.path_end)
            if "right_anchor_overlap" in self.path
            else 0
        )

        # Remove known padding by query count, excluding unaligned query ends.
        left_query_bases = max(0, self.n_left_synthetic_bases - self.query_start) if self.n_left_synthetic_bases else None
        right_query_bases = (
            max(0, self.n_right_synthetic_bases - (self.query_length - self.query_end)) if self.n_right_synthetic_bases else None
        )

        # Existing biological overlap may contain indels; measure it from the alignment.
        if left_query_bases is not None and self.n_left_synthetic_bases < len(self.locus.left_anchor) and trim_start > 0:
            aligned_anchor_bases = sum(len(entry) for entry in locus_sequence_synced[:trim_start])
            # Keep insertions attached to the last anchor slot as terminal repeat evidence.
            # Local hits ending inside the anchor never reach that slot.
            if trim_start <= len(locus_cigar_synced):
                aligned_anchor_bases -= locus_cigar_synced[trim_start - 1].count("I")
            left_query_bases = max(left_query_bases, aligned_anchor_bases)
        if right_query_bases is not None and self.n_right_synthetic_bases < len(self.locus.right_anchor) and trim_end > 0:
            aligned_anchor_bases = sum(len(entry) for entry in locus_sequence_synced[-trim_end:])
            right_query_bases = max(right_query_bases, aligned_anchor_bases)

        # Trim the sequence, qualities, CIGAR, mod 5mC string
        self.str_sequence_synced = _trim_anchor_list(locus_sequence_synced, trim_start, trim_end, left_query_bases, right_query_bases)
        self.str_qualities_synced = _trim_anchor_list(locus_quals_synced, trim_start, trim_end, left_query_bases, right_query_bases)
        self.str_mod_5mc_synced = _trim_anchor_list(locus_mod_5mc_synced, trim_start, trim_end, left_query_bases, right_query_bases)
        self.str_cigar_synced = _trim_anchor_list(
            locus_cigar_synced, trim_start, trim_end, left_query_bases, right_query_bases, is_cigar=True
        )

    def split_slipped_copies(self) -> None:
        """Split over-long satellite copies that are really several copies, so they count right.

        A slipped stretch of short copies (e.g. "CG CG" in a CGG repeat) is cheaper for the aligner
        to pack into one copy with an insertion than to spell out with one deletion per copy - so
        the repeat gets undercounted.

        Each satellite copy in the path is checked: if its observed bases are the motif, or the
        motif minus one base, repeated (`split_into_copies`), it is split into that many copies.
        The synced lists are respread over the new copies and the path node is duplicated, so the
        kmer strings show the extra copies. Anything else - e.g. a genuine insertion, or an
        observed sequence that is itself one of the satellite's alternatives - is left alone.

        Only runs when the synced lists cover the path from the STR start (see `satellite_copies`).

        E.g. motif "CGG", path [CGG, CGG, CGG] observed as "CGG|CGCG|CGG"
        -> path [CGG, CGG, CGG, CGG] observed as "CGG|CG|CG|CGG".
        """
        # Right to left, so a split never shifts a copy still to be visited.
        for path_index, satellite_index, start in reversed(self.satellite_copies()):
            self.split_copy(path_index, satellite_index, start)

    def realign_deleted_copies(self) -> None:
        """Realign the read along its path if the alignment leaves a satellite copy without read bases.

        Where the read doesn't fit the motif, minigraph unrolls the satellite loop to about the
        read's length, but puts the read's bases in insertions and deletes whole copies, which then
        show up as empty kmers. Realigning the read globally to the path's sequence, with mismatches
        cheaper than gaps, spreads its bases over the copies: same path, same count, no empty kmers.
        """
        read_sequence = "".join(self.str_sequence_synced)
        # Nothing to realign without an empty copy, or without repeat bases (0 copies)
        if not read_sequence or not self.has_empty_copy():
            return

        reference = "".join(self.graph.nodes[node]["sequence"] for node in self.path if node not in ANCHOR_NODES)
        alignment = REALIGNER.align(reference, read_sequence)[0]
        bases_per_position, self.str_cigar_synced = read_bases_per_position(alignment[0], alignment[1])

        read_qualities = [quality for qualities in self.str_qualities_synced for quality in qualities]
        read_mod_5mc = "".join(self.str_mod_5mc_synced)
        self.str_sequence_synced = ["".join(read_sequence[i] for i in bases) for bases in bases_per_position]
        self.str_qualities_synced = [[read_qualities[i] for i in bases] for bases in bases_per_position]
        self.str_mod_5mc_synced = ["".join(read_mod_5mc[i : i + 1] for i in bases) for bases in bases_per_position]

    def has_empty_copy(self) -> bool:
        """Whether a satellite copy in the path holds no read bases."""
        for path_index, _, start in self.satellite_copies():
            length = len(self.graph.nodes[self.path[path_index]]["sequence"])
            if not any(self.str_sequence_synced[start : start + length]):
                return True
        return False

    def satellite_copies(self) -> list[tuple[int, int, int]]:
        """Return each simple satellite copy in the path as (path index, satellite index, start in the synced lists).

        Empty unless the synced lists cover the path from the STR start (spanning reads), since copy
        offsets are counted from there.
        """
        str_positions = sum(len(self.graph.nodes[node]["sequence"]) for node in self.path if node not in ANCHOR_NODES)
        if "left_anchor_overlap" not in self.path or str_positions != len(self.str_sequence_synced):
            return []
        copies = []
        position = 0
        for path_index, node in enumerate(self.path):
            if node in ANCHOR_NODES:
                continue
            match = SATELLITE_COPY_NODE.match(node)
            if match:
                copies.append((path_index, int(match[1]), position))
            position += len(self.graph.nodes[node]["sequence"])
        return copies

    def split_copy(self, path_index: int, satellite_index: int, start: int) -> None:
        node = self.path[path_index]
        motif = self.graph.nodes[node]["sequence"]
        end = start + len(motif)

        observed = "".join(self.str_sequence_synced[start:end])
        if len(observed) <= len(motif) or observed in self.locus.satellites[satellite_index].sequences:
            return

        pieces = split_into_copies(observed, motif)
        if pieces is None:
            return

        self.str_sequence_synced = respread_over_copies(self.str_sequence_synced, start, end, pieces, len(motif))
        self.str_qualities_synced = respread_over_copies(self.str_qualities_synced, start, end, pieces, len(motif))
        self.str_mod_5mc_synced = respread_over_copies(self.str_mod_5mc_synced, start, end, pieces, len(motif))
        self.path[path_index : path_index + 1] = [node] * len(pieces)

    def to_dict(self) -> dict:
        return {
            "query_name": self.name,
            "strand": self.strand,
            "read_str_sequence": self.str_sequence,
            "read_str_qualities": self.str_qualities,
            "alignment_type": self.type,
            "mean_str_qual": self.mean_str_quality,
            "q10_str_qual": self.q10_str_quality,
            "str_ref_divergence": self.str_ref_divergence,
        } | self.locus.to_dict()


@dataclass
class ConsensusAlignment(Read):
    """A synthetic alignment for a consensus sequence, built directly from the consensus
    kmers and slot structure — no minigraph remapping needed.

    Provides the same interface as GraphAlignment for the fields downstream consumers use.
    """

    str_sequence: str
    type: AlignmentType
    path: list[str]
    str_ref_divergence: float
    str_qualities: list[int]
    mean_str_quality: float
    q10_str_quality: int

    def to_dict(self) -> dict:
        return {
            "query_name": self.name,
            "strand": self.strand,
            "read_str_sequence": self.str_sequence,
            "read_str_qualities": self.str_qualities,
            "alignment_type": self.type,
            "mean_str_qual": self.mean_str_quality,
            "q10_str_qual": self.q10_str_quality,
            "str_ref_divergence": self.str_ref_divergence,
        } | self.locus.to_dict()


def get_satellite_copy_lengths_from_path(path: list[str], locus: Locus) -> list[list[int]]:
    """Return, per satellite, the ordered list of copy lengths actually traversed in the path.

    Distinguishes which alternative was used for each individual copy - needed to correctly
    chop a synced sequence into per-copy kmers when alternatives have different lengths.
    The total copy count per satellite (previously its own function) is just len() of each list.
    """
    # Filter all sub-satellites with j>0 i.e. satellite_i_1, satellite_i_2, ...
    satellite_copy_lengths: list[list[int]] = []
    for i, satellite in enumerate(locus.satellites):
        prefix = f"satellite_{i}"
        lengths: list[int] = []
        for node in path:
            if not node.startswith(prefix):
                continue
            if len(satellite.sequences) == 1:
                lengths.append(len(satellite.sequences[0]))
                continue
            alt_idx = int(node[len(f"{prefix}_alt") :].split("_")[0])
            lengths.append(len(satellite.sequences[alt_idx]))
        satellite_copy_lengths.append(lengths)
    return satellite_copy_lengths


# TODO: Implement skip connections when creating the graph for alignment of flanking reads, i.e. left flanking needs skip connection for all nodes to the right anchor
def graph_to_gfa(graph: nx.DiGraph) -> str:
    """Convert a NetworkX DiGraph to a GFA-format string.

    Nodes must have a 'sequence' attribute. All edges use forward strand (+) and
    default overlap of '0M'.
    """
    node_lines = [f"S\t{node_id}\t{attrs['sequence']}" for node_id, attrs in graph.nodes(data=True)]
    edge_lines = [f"L\t{src}\t+\t{dst}\t+\t0M" for src, dst in graph.edges()]

    return "\n".join(node_lines) + "\n" + "\n".join(edge_lines)


def _parse_iupac_sequence(sequence: str) -> list[list[str]]:
    """Parse a satellite sequence into segments, expanding IUPAC ambiguous bases.

    Returns a list of segments. Each segment is a list of strings:
    - Single-element: unambiguous sequence chunk, e.g. ["ACGT"]
    - Multi-element: ambiguous position with all possible bases, e.g. ["A", "G"] for R
    """
    segments: list[list[str]] = []
    current = ""
    for base in sequence:
        if base in AMBIGUOUS_BASES_DICT:
            if current:
                segments.append([current])
                current = ""
            segments.append(AMBIGUOUS_BASES_DICT[base])
        else:
            current += base
    if current:
        segments.append([current])
    return segments


def _add_satellite_copy_to_graph(
    graph: nx.DiGraph,
    sub_satellites: list[list[str]],
    node_prefix: str,
    previous_nodes: list[str],
) -> list[str]:
    """Add one copy of a satellite to the graph, returning the frontier (last) node ids.

    For a simple single-segment satellite, one node is added with id = node_prefix.
    For multi-segment or ambiguous satellites, nodes get _k suffixes and possible base suffixes.
    The caller is responsible for adding self-loop edges if needed (repeat graph).
    """
    # Simple case: single unambiguous segment — use node_prefix directly (no _0 suffix)
    if len(sub_satellites) == 1 and len(sub_satellites[0]) == 1:
        graph.add_node(node_prefix, sequence=sub_satellites[0][0])
        for prev in previous_nodes:
            graph.add_edge(prev, node_prefix)
        return [node_prefix]

    # Multi-segment or ambiguous case: chain sub-nodes with _k suffixes
    current_nodes = list(previous_nodes)
    for k, segment in enumerate(sub_satellites):
        node_id_base = f"{'sub_' if k > 0 else ''}{node_prefix}_{k}"
        next_nodes = []

        if len(segment) > 1:
            # Ambiguous position: one node per possible base
            for base in segment:
                node_id = f"{node_id_base}_{base}"
                graph.add_node(node_id, sequence=base)
                for prev in current_nodes:
                    graph.add_edge(prev, node_id)
                next_nodes.append(node_id)
        else:
            graph.add_node(node_id_base, sequence=segment[0])
            for prev in current_nodes:
                graph.add_edge(prev, node_id_base)
            next_nodes.append(node_id_base)

        current_nodes = next_nodes

    return current_nodes


def _get_satellite_first_nodes(sub_satellites: list[list[str]], node_prefix: str) -> list[str]:
    """Return the first node ids of a satellite (used to construct self-loops in repeat graphs)."""
    # Simple case: single unambiguous segment
    if len(sub_satellites) == 1 and len(sub_satellites[0]) == 1:
        return [node_prefix]
    # First segment is ambiguous: one node per base
    if len(sub_satellites[0]) > 1:
        return [f"{node_prefix}_0_{base}" for base in sub_satellites[0]]
    # First segment is unambiguous
    return [f"{node_prefix}_0"]


def _add_break_to_graph(
    graph: nx.DiGraph,
    break_seq: str,
    node_prefix: str,
    previous_nodes: list[str],
) -> list[str]:
    """Add break nodes to the graph, expanding any IUPAC ambiguous bases.

    Reuses _parse_iupac_sequence and _add_satellite_copy_to_graph — no self-loop is
    added since breaks are traversed exactly once. Returns the new frontier node ids.
    """
    sub_segments = _parse_iupac_sequence(break_seq)
    return _add_satellite_copy_to_graph(graph, sub_segments, node_prefix, previous_nodes)


def create_repeat_graph(locus: Locus) -> nx.DiGraph:
    """Build a directed repeat graph for a locus using NetworkX.

    Each satellite is represented as a node (or sub-nodes for IUPAC ambiguity) with a
    self-loop to allow multiple copies. Breaks are single-pass nodes between satellites.
    """
    # TODO: Make this into a parameter so that you can check for anchor -> this means the overlap is big enough
    left_anchor = locus.left_anchor[: -config.min_anchor_overlap]
    left_anchor_overlap = locus.left_anchor[-config.min_anchor_overlap :]
    right_anchor = locus.right_anchor[config.min_anchor_overlap :]
    right_anchor_overlap = locus.right_anchor[: config.min_anchor_overlap]

    graph: nx.DiGraph[str] = nx.DiGraph()
    graph.add_node("left_anchor", sequence=left_anchor)
    graph.add_node("left_anchor_overlap", sequence=left_anchor_overlap)
    graph.add_edge("left_anchor", "left_anchor_overlap")
    previous_nodes = ["left_anchor_overlap"]

    for i, (satellite, pre_break) in enumerate(zip(locus.satellites, locus.breaks, strict=False)):
        if pre_break:
            previous_nodes = _add_break_to_graph(graph, pre_break, f"break_{i}", previous_nodes)

        # Each alternative gets its own set of nodes, all branching from the same
        # previous_nodes and feeding into the same next frontier.
        # Cross-edges between alternatives are added so the aligner can switch
        # between alternatives on each new copy (e.g. CGG→CAA→CGG in one read).
        all_last_nodes: list[str] = []
        all_first_nodes: list[str] = []
        for alt_idx, alt_seq in enumerate(satellite.sequences):
            alt_prefix = f"satellite_{i}" if len(satellite.sequences) == 1 else f"satellite_{i}_alt{alt_idx}"
            sub_satellites = _parse_iupac_sequence(alt_seq)
            last_nodes = _add_satellite_copy_to_graph(graph, sub_satellites, alt_prefix, previous_nodes)
            first_nodes = _get_satellite_first_nodes(sub_satellites, alt_prefix)
            all_last_nodes.extend(last_nodes)
            all_first_nodes.extend(first_nodes)

        # Connect every last node to every first node across all alternatives.
        # This gives both self-loops (same alt → same alt) and cross-alternative
        # transitions (alt0 → alt1, alt1 → alt0), so the aligner can freely mix
        # alternatives within a single repeat run.
        for last, first in itertools.product(all_last_nodes, all_first_nodes):
            graph.add_edge(last, first)

        previous_nodes = previous_nodes + all_last_nodes if satellite.skippable else all_last_nodes

    if locus.breaks[-1]:
        previous_nodes = _add_break_to_graph(graph, locus.breaks[-1], f"break_{len(locus.breaks) - 1}", previous_nodes)

    graph.add_node("right_anchor_overlap", sequence=right_anchor_overlap)
    for prev_node in previous_nodes:
        graph.add_edge(prev_node, "right_anchor_overlap")
    graph.add_node("right_anchor", sequence=right_anchor)
    graph.add_edge("right_anchor_overlap", "right_anchor")

    return graph


def create_linear_graph(locus: Locus, satellite_counts: list[int]) -> nx.DiGraph:
    """Build a directed linear graph for a locus with a fixed number of satellite copies.

    Unlike create_repeat_graph, each satellite copy gets its own node (no self-loops),
    so the graph encodes a specific repeat length per satellite.
    """
    left_anchor = locus.left_anchor[: -config.min_anchor_overlap]
    left_anchor_overlap = locus.left_anchor[-config.min_anchor_overlap :]
    right_anchor = locus.right_anchor[config.min_anchor_overlap :]
    right_anchor_overlap = locus.right_anchor[: config.min_anchor_overlap]

    graph: nx.DiGraph[str] = nx.DiGraph()
    graph.add_node("left_anchor", sequence=left_anchor)
    graph.add_node("left_anchor_overlap", sequence=left_anchor_overlap)
    graph.add_edge("left_anchor", "left_anchor_overlap")
    previous_nodes = ["left_anchor_overlap"]

    for i, (satellite, pre_break) in enumerate(zip(locus.satellites, locus.breaks, strict=False)):
        if pre_break:
            previous_nodes = _add_break_to_graph(graph, pre_break, f"break_{i}", previous_nodes)

        for j in range(satellite_counts[i]):
            # Each copy of each alternative gets its own node; chain copies sequentially
            all_last_nodes = []
            for alt_idx, alt_seq in enumerate(satellite.sequences):
                alt_prefix = f"satellite_{i}_{j}" if len(satellite.sequences) == 1 else f"satellite_{i}_{j}_alt{alt_idx}"
                sub_satellites = _parse_iupac_sequence(alt_seq)
                all_last_nodes.extend(_add_satellite_copy_to_graph(graph, sub_satellites, alt_prefix, previous_nodes))
            previous_nodes = all_last_nodes

    if locus.breaks[-1]:
        previous_nodes = _add_break_to_graph(graph, locus.breaks[-1], f"break_{len(locus.breaks) - 1}", previous_nodes)

    graph.add_node("right_anchor_overlap", sequence=right_anchor_overlap)
    for prev_node in previous_nodes:
        graph.add_edge(prev_node, "right_anchor_overlap")
    graph.add_node("right_anchor", sequence=right_anchor)
    graph.add_edge("right_anchor_overlap", "right_anchor")

    return graph


def get_graph_alignments(reads: list[Read], graph: nx.DiGraph) -> list[GraphAlignment]:
    if not reads:
        return []

    graph_str = graph_to_gfa(graph)

    fastq_str = "".join(read.to_fastq() for read in reads)

    with tempfile.TemporaryDirectory() as _temp_dir:
        input_graph_gfa = Path(_temp_dir) / "graph.gfa"
        input_graph_gfa.write_text(graph_str)

        with timed("minigraph alignment") as t:
            process = run_tool(
                ["minigraph", "-t", "1", "-c", "-j", "0.3", "-x", "lr", "-w", "11", str(input_graph_gfa), "-"],
                input=fastq_str,
            )
            t.info = f"{len(reads)} reads"
        output_string = process.stdout

    def anchor_count(gaf_line: str) -> int:
        path = gaf_line.split("\t")[5]
        return len(set(re.findall(r"[><]([^><]+)", path)) & ANCHOR_NODES)

    gaf_lines_by_read_name: dict[str, str] = {}
    for line in output_string.splitlines():
        if not line:
            continue
        name = line.split("\t", 1)[0]
        previous = gaf_lines_by_read_name.get(name)
        # Prefer more anchor nodes; keep the first hit on ties.
        if previous is None or anchor_count(line) > anchor_count(previous):
            gaf_lines_by_read_name[name] = line

    graph_alignments: list[GraphAlignment] = []
    for read in reads:
        gaf_line = gaf_lines_by_read_name.get(read.name)
        if gaf_line is None:
            continue
        graph_alignments.append(GraphAlignment.from_gaf_line(read=read, gaf_line=gaf_line, graph=graph))

    return graph_alignments


def get_kmer_string(locus: Locus, synced_list: list[str], satellite_copy_lengths: list[list[int]]) -> str:
    # Get breaks
    breaks = locus.breaks

    # Create kmer string
    kmers = []
    pos = 0

    # Add case for easy looping
    satellite_copy_lengths_loop = [*satellite_copy_lengths, []]

    for lengths, brk in zip(satellite_copy_lengths_loop, breaks, strict=True):
        if brk != "":
            # Add observed break
            kmers.append("".join(synced_list[pos : pos + len(brk)]))
            pos += len(brk)

        # Add observed kmers, one per traversed copy, using that copy's actual length
        for length in lengths:
            kmers.append("".join(synced_list[pos : pos + length]))
            pos += length

    return "|".join(kmers)


def get_ambiguous_terminal_length(aln: GraphAlignment, locus: Locus) -> int:
    """Return the terminal run's length if it could be a partial neighbouring repeat."""
    if aln.type not in (AlignmentType.LEFT_FLANKING, AlignmentType.RIGHT_FLANKING):
        return 0

    satellite_copy_lengths = get_satellite_copy_lengths_from_path(aln.path, locus)
    obs_kmers = get_kmer_string(
        locus=locus,
        synced_list=aln.str_sequence_synced,
        satellite_copy_lengths=satellite_copy_lengths,
    ).split("|")
    ref_kmers = get_kmer_string(
        locus=locus,
        synced_list=[*aln.str_reference],
        satellite_copy_lengths=satellite_copy_lengths,
    ).split("|")
    satellite_counts = [len(lengths) for lengths in satellite_copy_lengths]

    # Locate each observed satellite run; break sequences occupy their own kmer entries.
    runs = []
    position = 0
    for count, brk in zip(satellite_counts, locus.breaks, strict=False):
        position += bool(brk)
        if count:
            runs.append((position, position + count))
        position += count
    if len(runs) < 2:
        return 0

    right_flanking = aln.type == AlignmentType.RIGHT_FLANKING
    if right_flanking:
        (start, end), (neighbour_start, _) = runs[:2]
        if start != 0 or end != neighbour_start:
            return 0  # A break separates the runs or occupies the free end.
        neighbour_motif = ref_kmers[neighbour_start]
    else:
        (_, neighbour_end), (start, end) = runs[-2:]
        if end != len(obs_kmers) or start != neighbour_end:
            return 0
        neighbour_motif = ref_kmers[neighbour_end - 1]

    fragment = "".join(obs_kmers[start:end])
    if not 0 < len(fragment) < len(neighbour_motif):
        return 0
    matches = neighbour_motif.endswith(fragment) if right_flanking else neighbour_motif.startswith(fragment)
    return len(fragment) if matches else 0


def graph_align_reads_to_locus(
    reads: list[Read],
    locus: Locus,
) -> tuple[list[GraphAlignment], list[FilteredRead]]:
    # Initialize output lists
    alignments: list[GraphAlignment] = []
    flanking_alignments: list[GraphAlignment] = []
    unmapped_reads: list[FilteredRead] = []

    # Build graph once; reuse for both the initial alignment and flanking remap
    graph = create_repeat_graph(locus)
    graph_alignments = get_graph_alignments(reads, graph)

    # Mark unmapped reads
    mapped_read_names = {aln.name for aln in graph_alignments}
    unmapped_reads.extend(
        [
            FilteredRead.from_read(
                read=r,
                error_flags="unmappable_read",
            )
            for r in reads
            if r.name not in mapped_read_names
        ],
    )

    # Process the results
    for aln in graph_alignments:
        # Filter out reads with errors
        if aln.type == AlignmentType.NO_ANCHORS:
            unmapped_reads.append(
                FilteredRead.from_read(
                    read=aln,
                    error_flags="no_anchors",
                ),
            )
            continue

        # Rescue only flanking reads missing an inner anchor.
        if aln.type in [AlignmentType.LEFT_FLANKING, AlignmentType.RIGHT_FLANKING] and not (
            "left_anchor_overlap" in aln.path and "right_anchor_overlap" in aln.path
        ):
            flanking_alignments.append(aln)
            continue

        # Keep alignments reaching both inner anchors without changing their classification.
        alignments.append(aln)

    # Remap flanking reads to locus
    remapped_flanking_alignments, unmapped_flanking_reads = remap_flanking_alignments_to_locus(
        flanking_alignments,
        locus,
        graph=graph,
    )

    # Add the remapped flanking alignments to the lists
    alignments.extend(remapped_flanking_alignments)
    unmapped_reads.extend(unmapped_flanking_reads)

    # Remove flanking reads that do not visit the STR region
    non_overlapping_reads = []
    overlapping_alignments = []
    for aln in alignments:
        if aln.str_sequence == "" and aln.type in [AlignmentType.LEFT_FLANKING, AlignmentType.RIGHT_FLANKING]:
            non_overlapping_reads.append(aln)
        else:
            overlapping_alignments.append(aln)
    alignments = overlapping_alignments

    # Mark reads that do not overlap the STR region
    unmapped_reads.extend([FilteredRead.from_read(read=aln, error_flags="not_overlapping_str") for aln in non_overlapping_reads])

    return alignments, unmapped_reads


def pad_with_right_anchor(seq: str, right_anchor: str) -> tuple[str, int]:
    # The read may end partway into the anchor; find that overlap so the anchor isn't added twice,
    # which would align the read's part of it as extra satellite copies. Overlaps go up to
    # min_anchor_overlap bases (a longer one makes the read spanning) and are scored as length
    # minus 4x edits, so a long, noisy (ONT) overlap beats a short exact one.
    best_score = 0
    best_overlap = 0
    for i in range(7, min(len(seq), len(right_anchor), config.min_anchor_overlap) + 1):
        score = i - 4 * levenshtein_distance(seq[-i:], right_anchor[:i])
        if score > best_score:
            best_score = score
            best_overlap = i

    return seq + right_anchor[best_overlap:], best_overlap


def pad_with_left_anchor(seq: str, left_anchor: str) -> tuple[str, int]:
    # Mirror of pad_with_right_anchor
    best_score = 0
    best_overlap = 0
    for i in range(7, min(len(seq), len(left_anchor), config.min_anchor_overlap) + 1):
        score = i - 4 * levenshtein_distance(seq[:i], left_anchor[-i:])
        if score > best_score:
            best_score = score
            best_overlap = i

    return left_anchor[: len(left_anchor) - best_overlap] + seq, best_overlap


def remap_flanking_alignments_to_locus(
    flanking_alignments: list[GraphAlignment],
    locus: Locus,
    graph: nx.DiGraph,
) -> tuple[list[GraphAlignment], list[FilteredRead]]:
    # Initialize lists
    synthetic_reads: list[Read] = []
    flanking_direction_map: dict[str, AlignmentType] = {}

    # Create synthetic reads by adding the anchor to the end where it is missing
    for aln in flanking_alignments:
        # Add anchor to the end where it is missing
        if aln.type == AlignmentType.LEFT_FLANKING:
            flanking_direction_map[aln.name] = AlignmentType.LEFT_FLANKING
            sequence, n_overlap = pad_with_right_anchor(aln.sequence, locus.right_anchor)
            added_bases = len(locus.right_anchor) - n_overlap
            qualities = aln.qualities + ([30] * added_bases)
            mod_5mc_probs = aln.mod_5mc_probs + ("!" * added_bases)
        else:
            sequence, n_overlap = pad_with_left_anchor(aln.sequence, locus.left_anchor)
            flanking_direction_map[aln.name] = AlignmentType.RIGHT_FLANKING
            added_bases = len(locus.left_anchor) - n_overlap
            qualities = ([30] * added_bases) + aln.qualities
            mod_5mc_probs = ("!" * added_bases) + aln.mod_5mc_probs

        # Create new "synthetic" spanning read
        synthetic_reads.append(
            Read(
                name=aln.name,
                sequence=sequence,
                qualities=qualities,
                mod_5mc_probs=mod_5mc_probs,
                strand=aln.strand,
                n_soft_clipped_left=0,
                n_soft_clipped_right=0,
                n_left_synthetic_bases=added_bases if aln.type == AlignmentType.RIGHT_FLANKING else 0,
                n_right_synthetic_bases=added_bases if aln.type == AlignmentType.LEFT_FLANKING else 0,
                locus=aln.locus,
            ),
        )

    # Re-map the synthetic reads (reuse the same graph)
    remapped_flanking_reads = get_graph_alignments(synthetic_reads, graph)

    # Initialize lists
    remapped_alignments: list[GraphAlignment] = []
    filtered_alignments: list[FilteredRead] = []

    # Mark unmapped reads
    remapped_flanking_read_names = {aln.name for aln in remapped_flanking_reads}
    unmapped_reads = [read for read in synthetic_reads if read.name not in remapped_flanking_read_names]
    filtered_alignments.extend([FilteredRead.from_read(read=r, error_flags="unmappable_flanking_read") for r in unmapped_reads])

    for aln in remapped_flanking_reads:
        # Reads with errors
        if aln.type != AlignmentType.SPANNING:
            filtered_alignments.append(
                FilteredRead.from_read(
                    read=aln,
                    error_flags="unmappable_flanking_read",
                ),
            )
            continue

        # Flanking reads
        # Fix the alignment type
        aln.type = flanking_direction_map[aln.name]

        # Add to the list
        remapped_alignments.append(aln)

    return remapped_alignments, filtered_alignments


@dataclass
class ReadCall:
    locus: Locus
    alignment: GraphAlignment | ConsensusAlignment
    satellite_count: list[int]

    str_error_rate: float

    # Kmer strings (for visualization)
    obs_kmer_string: str
    ref_kmer_string: str
    mod_5mc_kmer_string: str
    qual_kmer_string: str

    # Grouped read call
    haplotype: Haplotype = Haplotype.NONE
    outlier_reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return self.alignment.to_dict() | {
            "kmer_count": self.satellite_count,
            "kmer_count_str": "-".join(map(str, self.satellite_count)),
            "str_bp_length": len(self.alignment.str_sequence),
            "obs_kmer_string": self.obs_kmer_string,
            "ref_kmer_string": self.ref_kmer_string,
            "mod_5mc_kmer_string": self.mod_5mc_kmer_string,
            "qual_kmer_string": self.qual_kmer_string,
            "str_error_rate": self.str_error_rate,
            "haplotype": self.haplotype,
            "filter_reasons": ";".join(self.outlier_reasons),
        }

    def add_outlier_reason(self, reason: str) -> ReadCall:
        self.add_outlier_reasons([reason])

        return self

    def add_outlier_reasons(self, reasons: list[str]) -> ReadCall:
        self.haplotype = Haplotype.OUTLIER
        self.outlier_reasons.extend(reasons)

        return self

    def add_qc_filter_reason(self, reason: str) -> ReadCall:
        self.haplotype = Haplotype.QC_FILTERED
        self.outlier_reasons.append(reason)

        return self

    def add_qc_filter_reasons(self, reasons: list[str]) -> ReadCall:
        self.haplotype = Haplotype.QC_FILTERED
        self.outlier_reasons.extend(reasons)

        return self

    def copy(self) -> ReadCall:
        return replace(self, outlier_reasons=list(self.outlier_reasons))

    def set_haplotype(self, haplotype: Haplotype) -> ReadCall:
        self.haplotype = haplotype

        return self

    def is_spanning(self) -> bool:
        return self.alignment.type == AlignmentType.SPANNING


def get_read_calls(reads: list[Read], locus: Locus) -> tuple[list[ReadCall], list[FilteredRead]]:
    # Initialize lists
    read_calls: list[ReadCall] = []

    # Align reads to locus
    alignments, unmapped_reads = graph_align_reads_to_locus(reads, locus)

    # Trim ambiguous terminal repeats from flanking reads, and update their satellite counts accordingly
    original_reads = {read.name: read for read in reads}
    trimmed_reads: list[Read] = []
    retained_alignments: list[GraphAlignment] = []
    for aln in alignments:
        ambiguous_length = get_ambiguous_terminal_length(aln, locus)
        if ambiguous_length > 0:
            read = original_reads[aln.name]
            kept = slice(ambiguous_length, None) if aln.type == AlignmentType.RIGHT_FLANKING else slice(None, -ambiguous_length)
            trimmed_read = replace(
                read,
                sequence=read.sequence[kept],
                qualities=read.qualities[kept],
                mod_5mc_probs=read.mod_5mc_probs[kept],
            )
            trimmed_reads.append(trimmed_read)
        else:
            retained_alignments.append(aln)
    alignments = retained_alignments

    # Re-align the trimmed reads to the locus and add them to the alignments
    if trimmed_reads:
        trimmed_alignments, unmapped_trimmed_reads = graph_align_reads_to_locus(trimmed_reads, locus)
        alignments.extend(trimmed_alignments)
        unmapped_reads.extend(unmapped_trimmed_reads)

    # Build the k-mer background once for all reads, instead of per read
    error_rate_k = 11
    kmer_counts, kmer_sets = build_kmer_background(alignments, error_rate_k)

    for aln in alignments:
        # Get per-copy satellite lengths from the mapping, and derive counts from them
        satellite_copy_lengths = get_satellite_copy_lengths_from_path(aln.path, locus)
        satellite_counts = [len(lengths) for lengths in satellite_copy_lengths]

        # Create kmer strings
        ref_kmer_string = get_kmer_string(
            locus=locus,
            synced_list=[*aln.str_reference],
            satellite_copy_lengths=satellite_copy_lengths,
        )
        obs_kmer_string = get_kmer_string(
            locus=locus,
            synced_list=aln.str_sequence_synced,
            satellite_copy_lengths=satellite_copy_lengths,
        )
        mod_5mc_kmer_string = get_kmer_string(
            locus=locus,
            synced_list=aln.str_mod_5mc_synced,
            satellite_copy_lengths=satellite_copy_lengths,
        )
        qual_kmer_string = get_kmer_string(
            locus=locus,
            synced_list=["".join(qual_to_char(qual) for qual in quals) for quals in aln.str_qualities_synced],
            satellite_copy_lengths=satellite_copy_lengths,
        )

        # Estimate error rate
        str_error_rate = estimate_error_rate(aln, kmer_counts, kmer_sets, error_rate_k)

        read_calls.append(
            ReadCall(
                locus=locus,
                alignment=aln,
                satellite_count=satellite_counts,
                obs_kmer_string=obs_kmer_string,
                ref_kmer_string=ref_kmer_string,
                mod_5mc_kmer_string=mod_5mc_kmer_string,
                qual_kmer_string=qual_kmer_string,
                str_error_rate=str_error_rate,
            ),
        )

    return read_calls, unmapped_reads


def build_kmer_background(alignments: list[GraphAlignment], k: int) -> tuple[Counter[str], dict[str, set[str]]]:
    # For each alignment, its set of unique k-mers, plus how many alignments (by name)
    # contain each k-mer - lets estimate_error_rate look up "does some *other* read
    # contain this k-mer" without rebuilding a background set per read.
    kmer_sets: dict[str, set[str]] = {}
    kmer_counts: Counter[str] = Counter()
    for aln in alignments:
        seq = aln.str_sequence
        kmers = {seq[i : i + k] for i in range(len(seq) - k + 1)} if len(seq) >= k else set()
        kmer_sets[aln.name] = kmers
        kmer_counts.update(kmers)
    return kmer_counts, kmer_sets


def estimate_error_rate(aln: GraphAlignment, kmer_counts: Counter[str], kmer_sets: dict[str, set[str]], k: int) -> float:
    read = aln.str_sequence

    # Step 0: Check if the read is empty, or there are no other alignments to compare against
    if not read or len(kmer_sets) <= 1:
        return 0.0

    # Step 1: Get all k-mers from the read of interest
    if len(read) < k:
        return 0.0
    read_kmers = [read[i : i + k] for i in range(len(read) - k + 1)]

    # Step 2: A k-mer is "background" if some other read (by name) also contains it
    own_kmers = kmer_sets[aln.name]
    error_kmers = [kmer for kmer in read_kmers if kmer_counts[kmer] - (kmer in own_kmers) <= 0]
    num_error_kmers = len(error_kmers)

    # Step 3: Estimate erroneous bases. Each base affects (up to) k k-mers
    n_errors = num_error_kmers / k

    # Step 4: Total bases in the read
    total_bases = len(read)

    # Step 5: Per-base error rate
    return n_errors / total_bases


def qual_to_char(qual: int) -> str:
    # Convert quality score to character
    return chr(qual + 33) if qual > 0 else "!"  # ASCII 33 is the lowest quality score
