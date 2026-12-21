from collections import Counter

from numpy import median

from abacus.config import config
from abacus.graph import ReadCall
from abacus.utils import Haplotype


def filter_unsupported_haplotypes(read_calls: list[ReadCall]) -> tuple[list[ReadCall], list[ReadCall]]:
    """Remove groups below minimum support and label a sole surviving group HOM."""
    counts = Counter(read.haplotype for read in read_calls)
    supported, removed = [], []
    for read in read_calls:
        if counts[read.haplotype] < config.min_reads_per_haplotype:
            read.add_outlier_reason("insufficient_haplotype_support")
            removed.append(read)
        else:
            supported.append(read)
    if len({read.haplotype for read in supported}) == 1:
        for read in supported:
            read.set_haplotype(Haplotype.HOM)
    return supported, removed


def filter_low_qual_read_calls(read_calls: list[ReadCall]) -> tuple[list[ReadCall], list[ReadCall]]:
    if not read_calls:
        return [], []

    # Step 0: Initialize read calls
    good_read_calls = read_calls.copy()

    # Step 1: Check individual read calls
    outlier_read_calls: list[ReadCall] = []
    for rc in good_read_calls.copy():
        qc_check(rc)
        # Check if read call is an outlier
        if rc.outlier_reasons:
            # Add it to the outlier list
            outlier_read_calls.append(rc)
            # Remove it from the good read calls
            good_read_calls.remove(rc)

    return good_read_calls, outlier_read_calls


def qc_check(rc: ReadCall) -> None:
    # Check STR quality; an empty STR (0-copy allele) has no bases to check
    if rc.alignment.str_sequence:
        if rc.alignment.mean_str_quality < config.min_mean_str_quality:
            rc.add_qc_filter_reason("filtered_low_mean_str_quality")

        if rc.alignment.q10_str_quality < config.min_q10_str_quality:
            rc.add_qc_filter_reason("filtered_low_q10_str_quality")

    # Check STR error rates
    if rc.str_error_rate > config.max_error_rate:
        rc.add_qc_filter_reason("filtered_high_str_error_rate")


def filter_outlier_qual_read_calls(read_calls: list[ReadCall]) -> tuple[list[ReadCall], list[ReadCall]]:
    if not read_calls:
        return [], []

    # Step 0: Initialize read calls
    good_read_calls = read_calls.copy()
    outlier_read_calls: list[ReadCall] = []

    # Do QC outlier detection pr haplotype group
    for haplotype in (Haplotype.H1, Haplotype.H2, Haplotype.HOM):
        haplotype_read_calls = [rc for rc in read_calls if rc.haplotype == haplotype]

        # Step 1: Check if enough read calls are left for outlier detection
        if len(haplotype_read_calls) <= config.min_n_qc_filtering:
            # If not, continue to next haplotype
            continue

        # Step 2: Find outliers
        mark_qc_outliers(haplotype_read_calls)
        outlier_rcs = [rc for rc in haplotype_read_calls if rc.outlier_reasons]

        # Step 3: If there are more outliers than the maximum allowed removals, remove the ones with lowest quality first
        n_max_removals = len(haplotype_read_calls) - config.min_n_qc_filtering
        if len(outlier_rcs) > n_max_removals:
            outlier_rcs.sort(key=lambda rc: (rc.alignment.q10_str_quality, rc.alignment.mean_str_quality))
            # Reset the outlier reasons for the outliers that will be kept
            for rc in outlier_rcs[n_max_removals:]:
                rc.outlier_reasons = []
            # Keep only the worst outliers up to the maximum allowed removals
            outlier_rcs = outlier_rcs[:n_max_removals]

        # Step 4: Move outliers to outlier list and remove from good read calls
        for outlier_rc in [rc for rc in haplotype_read_calls if rc.outlier_reasons]:
            # Add it to the outlier list
            outlier_read_calls.append(outlier_rc)
            # Remove it from the good read calls
            good_read_calls.remove(outlier_rc)

    return good_read_calls, outlier_read_calls


def mark_qc_outliers(read_calls: list[ReadCall]) -> None:
    if not read_calls:
        return

    # STR quality
    str_qualities = [rc.alignment.mean_str_quality for rc in read_calls]
    str_qual_low, _ = compute_robust_thresholds(str_qualities)
    for rc in read_calls:
        # If the STR quality is below the outlier threshold, and below the tolerance, mark it as qc_filtered
        if rc.alignment.mean_str_quality < str_qual_low and rc.alignment.mean_str_quality < config.tol_mean_str_quality:
            rc.add_qc_filter_reason("outlier_str_quality")

    # Q10 STR quality
    q10_str_qualities = [float(rc.alignment.q10_str_quality) for rc in read_calls]
    q10_str_qual_low, _ = compute_robust_thresholds(q10_str_qualities)
    for rc in read_calls:
        # If the Q10 STR quality is below the outlier threshold, and below the tolerance, mark it as qc_filtered
        if rc.alignment.q10_str_quality < q10_str_qual_low and rc.alignment.q10_str_quality < config.tol_q10_str_quality:
            rc.add_qc_filter_reason("outlier_q10_str_quality")

    # Error rates
    error_rates = [rc.str_error_rate for rc in read_calls]
    _, error_rate_high = compute_robust_thresholds(error_rates)
    for rc in read_calls:
        error_rate = rc.str_error_rate
        # If the error rate is above the outlier threshold, and above the tolerance, mark it as qc_filtered
        if error_rate > error_rate_high and error_rate > config.tol_error_rate:
            rc.add_qc_filter_reason("outlier_error_rate")

    # Reference divergence; only relative to the haplotype's own reads, so an allele that differs from the catalog is kept
    ref_divergences = [rc.alignment.str_ref_divergence for rc in read_calls]
    _, ref_divergence_high = compute_robust_thresholds(ref_divergences)
    for rc in read_calls:
        ref_divergence = rc.alignment.str_ref_divergence
        # If the reference divergence is above the outlier threshold, and above the tolerance, mark it as qc_filtered
        if ref_divergence > ref_divergence_high and ref_divergence > config.tol_ref_divergence:
            rc.add_qc_filter_reason("outlier_ref_divergence")


def detect_length_outliers(grouped_read_calls: list[ReadCall]) -> list[ReadCall]:
    """Length outlier detection within candidate allele groups.

    For each haplotype group (h1, h2, hom), computes the median total base pair count
    (sum of satellite_count[i] * len(satellite.sequences[0]) for each satellite i)
    and robust Tukey-fence thresholds. Reads outside those bounds AND outside
    median * (1 ± tolerance) are tagged as length outliers (Haplotype.OUTLIER).
    """
    length_outliers: list[ReadCall] = []
    tolerance_pct = config.tol_length_outlier_pct
    tolerance_bases = config.tol_length_outlier_bases

    haplotype_groups = {rc.haplotype for rc in grouped_read_calls if rc.haplotype in (Haplotype.H1, Haplotype.H2, Haplotype.HOM)}

    for haplotype in haplotype_groups:
        group = [rc for rc in grouped_read_calls if rc.haplotype == haplotype]

        # Only spanning reads have full STR coverage; flanking reads have partial str_sequence
        # and cannot be meaningfully compared on length
        spanning = [rc for rc in group if rc.is_spanning()]
        non_spanning = [rc for rc in group if not rc.is_spanning()]

        # Remove at most one spanning and one long flanking outlier per group;
        # the caller re-estimates and re-groups before calling again.
        if len(spanning) > config.min_n_length_outlier_detection:
            lengths = [float(len(rc.alignment.str_sequence)) for rc in spanning]
            median_length = float(median(lengths))
            lower_robust, upper_robust = compute_robust_thresholds(lengths)
            lower_tol = min(median_length * (1.0 - tolerance_pct), median_length - tolerance_bases)
            upper_tol = max(median_length * (1.0 + tolerance_pct), median_length + tolerance_bases)

            candidates = [
                (candidate, length)
                for candidate, length in zip(spanning, lengths, strict=True)
                if (length < lower_robust or length > upper_robust) and (length < lower_tol or length > upper_tol)
            ]

            if candidates:
                worst_candidate, _ = max(candidates, key=lambda x: abs(x[1] - median_length))
                worst_candidate.add_outlier_reason("outlier_length")
                length_outliers.append(worst_candidate)
                spanning.remove(worst_candidate)

            # Flanking reads are expected to be shorter than spanning reads (partial coverage),
            # so short flanking reads are fine. But a flanking read that is longer than the
            # spanning distribution upper bound is a true outlier — remove it.
            flanking_lengths = [float(len(rc.alignment.str_sequence)) for rc in non_spanning]
            long_flanking_candidates = [
                (rc, length)
                for rc, length in zip(non_spanning, flanking_lengths, strict=False)
                if length > upper_robust and length > upper_tol
            ]

            if long_flanking_candidates:
                worst_flanking_candidate, _ = max(long_flanking_candidates, key=lambda x: abs(x[1] - median_length))
                worst_flanking_candidate.add_outlier_reason("outlier_length")
                length_outliers.append(worst_flanking_candidate)
                non_spanning.remove(worst_flanking_candidate)

    return length_outliers


def compute_robust_thresholds(x: list[float]) -> tuple[float, float]:
    med = median(x)
    mad = median([abs(xi - med) for xi in x])
    lower_bound = med - 3.5 * mad
    upper_bound = med + 3.5 * mad

    return float(lower_bound), float(upper_bound)
