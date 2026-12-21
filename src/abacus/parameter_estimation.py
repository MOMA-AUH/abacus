from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import log_ndtr, ndtr
from scipy.stats import chi2

from abacus.config import config
from abacus.graph import ReadCall
from abacus.timing import timed
from abacus.utils import AlignmentType


@dataclass
class HeterozygousParameters:
    mean_h1: np.ndarray
    mean_h2: np.ndarray
    unit_var: np.ndarray
    mean_h1_ci_low: np.ndarray
    mean_h1_ci_high: np.ndarray
    mean_h2_ci_low: np.ndarray
    mean_h2_ci_high: np.ndarray


@dataclass
class HomozygousParameters:
    mean: np.ndarray
    unit_var: np.ndarray
    mean_ci_low: np.ndarray
    mean_ci_high: np.ndarray


def discrete_multivariate_normal_logpdf(x: np.ndarray, mean: np.ndarray, unit_var: np.ndarray) -> np.ndarray:
    # Handle empty arrays
    if not x.size:
        return np.array([])

    # Set var to minimum 1e-6
    sd = np.sqrt(mean * unit_var)
    sd = np.maximum(sd, config.min_sd)

    # Initialize logpdf with 0 (log(1))
    logpdf = np.zeros(x.shape[0])

    # Loop through dimensions and calculate logpdf
    for i in range(mean.shape[0]):
        # Extract mean and sd for the current dimension
        x_i = np.round(x[:, i])
        m = mean[i]
        s = sd[i]

        # Get logpdf as "mass" between integers
        logcdf_lower = log_ndtr((x_i - 0.5 - m) / s)
        logcdf_upper = log_ndtr((x_i + 0.5 - m) / s)

        # Substract logcdf_lower from logcdf_upper in log space
        # log(cdf_upper - cdf_lower) = logcdf_upper + log(1 - exp(logcdf_lower - logcdf_upper))
        # Prevent underflow by ensuring the argument to log1p is > -1
        diff = np.minimum(logcdf_lower - logcdf_upper, -1e-15)
        logpdf_i = logcdf_upper + np.log1p(-np.exp(diff))

        # Make sure logpdf_i is not -Inf
        logpdf_i = np.where(logpdf_i == -np.inf, -1e100, logpdf_i)

        # Add to logpdf
        logpdf += logpdf_i

    return logpdf


def flanking_logpdf(x: np.ndarray, mean: np.ndarray, unit_var: np.ndarray, is_left_flank: list[bool]) -> np.ndarray:
    # Handle empty arrays
    if not x.size:
        return np.array([])

    n_reads, n_dims = x.shape
    is_left = np.asarray(is_left_flank, dtype=bool)

    # For every read/dimension, do we have usable count info at-or-after d (x_i[d:]),
    # at-or-before d (x_i[:d+1]), strictly after d (x_i[d+1:]), and strictly before d (x_i[:d])?
    is_nonzero = x != 0
    nonzero_from_d = np.maximum.accumulate(is_nonzero[:, ::-1], axis=1)[:, ::-1]
    nonzero_to_d = np.maximum.accumulate(is_nonzero, axis=1)
    nonzero_after_d = np.concatenate([nonzero_from_d[:, 1:], np.zeros((n_reads, 1), dtype=bool)], axis=1)
    nonzero_before_d = np.concatenate([np.zeros((n_reads, 1), dtype=bool), nonzero_to_d[:, :-1]], axis=1)

    # If left flank and this and all following repeats are 0, skip (mirrored for right flank)
    skip = np.where(is_left[:, None], ~nonzero_from_d, ~nonzero_to_d)
    # Figure out if this is the cut dimension i.e. last dimension with usable count info
    is_cut_dim = np.where(is_left[:, None], ~nonzero_after_d, ~nonzero_before_d)

    # logpdf under the normal distribution for every (read, dim) cell - one vectorized call per
    # dimension instead of one call per read, since mean/var only vary by dimension
    normal_logpdf = np.zeros_like(x, dtype=np.float64)
    for d in range(n_dims):
        normal_logpdf[:, d] = discrete_multivariate_normal_logpdf(x[:, d : d + 1], mean[d : d + 1], unit_var[d : d + 1])

    logpdf = np.zeros_like(x, dtype=np.float64)
    for d in range(n_dims):
        # If this is NOT the cut dimension, simply use the normal distribution
        use_normal = ~skip[:, d] & ~is_cut_dim[:, d]
        logpdf[use_normal, d] = normal_logpdf[use_normal, d]

        # If this is the cut dimension, we need to use the uniform distribution
        use_cut_dim = ~skip[:, d] & is_cut_dim[:, d]
        if not use_cut_dim.any():
            continue
        m = mean[d : d + 1]
        v = unit_var[d : d + 1]

        # Calculate logpdf at mean

        # Calculate sum of unnormalized pdf over support
        split_point = int(np.round(m[0]))
        upper_bound = int(np.ceil(m[0] + 5 * np.sqrt(m[0] * v[0])))

        # 0 to split_point: Use uniform distribution
        # split_point to upper bound: Use normal distribution
        # Sum count probabilities using the normal CDF at the interval edges (±0.5),
        # avoiding a potentially huge array of individual count probabilities.
        s = max(np.sqrt(m[0] * v[0]), config.min_sd)
        norm_const = ndtr((upper_bound + 0.5 - m[0]) / s) - ndtr((split_point - 0.5 - m[0]) / s)

        # Add uniform part:
        norm_pdf_at_split = np.exp(discrete_multivariate_normal_logpdf(np.array([[split_point]]), m, v)).item()
        if split_point > 0:
            norm_const += norm_pdf_at_split * (split_point - 1)

        # For x > mean: Use normal distribution
        above_split = use_cut_dim & (x[:, d] >= split_point)
        logpdf[above_split, d] = normal_logpdf[above_split, d] - np.log(norm_const)
        # For x < mean: Use uniform distribution
        below_split = use_cut_dim & ~above_split
        logpdf[below_split, d] = np.log(norm_pdf_at_split / norm_const)

    # Sum logpdf over repeat dimensions
    return np.sum(logpdf, axis=1)


def split_by_min_sad(sorted_counts: np.ndarray, split_dim: int, min_group_size: int = 2) -> tuple[np.ndarray, np.ndarray]:
    # Split at the point (along split_dim) minimizing the within-group sum of absolute deviations
    # from the median, so a few far-off reads can't outweigh splitting two real clusters.
    # min_group_size guards against a single outlier being carved off as its own "group".
    n = len(sorted_counts)
    if n < 2 * min_group_size:
        half = (n + 1) // 2
        return sorted_counts[:half, :], sorted_counts[-half:, :]

    values = sorted_counts[:, split_dim]
    best_index, best_sad = None, None
    for i in range(min_group_size, n - min_group_size + 1):
        left, right = values[:i], values[i:]
        sad = np.sum(np.abs(left - np.median(left))) + np.sum(np.abs(right - np.median(right)))
        if best_sad is None or sad < best_sad:
            best_index, best_sad = i, sad

    return sorted_counts[:best_index, :], sorted_counts[best_index:, :]


def calculate_initial_estimates(read_calls: list[ReadCall]) -> HeterozygousParameters:
    # Extract counts
    spanning_counts, flanking_counts, _ = unpack_read_calls(read_calls)

    # Handle case with no reads
    if not spanning_counts.size and not flanking_counts.size:
        return HeterozygousParameters(
            mean_h1=np.array([]),
            mean_h2=np.array([]),
            unit_var=np.array([]),
            mean_h1_ci_low=np.array([]),
            mean_h1_ci_high=np.array([]),
            mean_h2_ci_low=np.array([]),
            mean_h2_ci_high=np.array([]),
        )

    # Handle case no spanning reads
    if not spanning_counts.size:
        # Get longest flanking read based on sum of counts
        longest_flanking_idx = np.argmax(np.sum(flanking_counts, axis=1))
        longest_flanking = flanking_counts[longest_flanking_idx]
        mean_h1 = np.maximum(longest_flanking, 1) * 0.9
        mean_h2 = np.maximum(longest_flanking, 1) * 1.1
        return HeterozygousParameters(
            mean_h1=mean_h1,
            mean_h2=mean_h2,
            unit_var=np.full_like(mean_h1, 0.5),
            mean_h1_ci_low=np.full_like(mean_h1, np.nan),
            mean_h1_ci_high=np.full_like(mean_h1, np.nan),
            mean_h2_ci_low=np.full_like(mean_h2, np.nan),
            mean_h2_ci_high=np.full_like(mean_h2, np.nan),
        )

    # If any flanking reads are longer than the max spanning read, add them to the counts
    max_spanning_counts = np.max(spanning_counts, axis=0)
    long_flanking_reads = np.array([x for x in flanking_counts if any(x > max_spanning_counts)])

    # Add long flanking reads to spanning reads
    counts = spanning_counts.copy()
    if long_flanking_reads.size > 0:
        counts = np.concatenate((counts, long_flanking_reads))

    # Sort by the satellite dimension with the most variation across reads
    split_dim = int(np.argmax(np.var(counts, axis=0)))
    idx = np.argsort(counts[:, split_dim])
    sorted_counts = counts[idx, :]

    counts_h1, counts_h2 = split_by_min_sad(sorted_counts, split_dim)

    # Mean
    # Calculate robust mean for each group
    mean_h1 = np.mean(counts_h1, axis=0)
    mean_h2 = np.mean(counts_h2, axis=0)

    median_h1 = np.median(counts_h1, axis=0)
    median_h2 = np.median(counts_h2, axis=0)

    robust_mean_h1 = (mean_h1 + median_h1) / 2
    robust_mean_h2 = (mean_h2 + median_h2) / 2

    # Re-split counts based on distance to closest mean. Note that if equally close, the count is assigned to both groups
    counts_h1 = np.array([x for x in counts if np.linalg.norm(x - robust_mean_h1) <= np.linalg.norm(x - robust_mean_h2)])
    counts_h2 = np.array([x for x in counts if np.linalg.norm(x - robust_mean_h2) <= np.linalg.norm(x - robust_mean_h1)])

    # Re-calculate robust means
    mean_h1 = np.mean(counts_h1, axis=0)
    mean_h2 = np.mean(counts_h2, axis=0)

    median_h1 = np.median(counts_h1, axis=0)
    median_h2 = np.median(counts_h2, axis=0)

    robust_mean_h1 = (mean_h1 + median_h1) / 2
    robust_mean_h2 = (mean_h2 + median_h2) / 2

    # Variance
    sd_h1 = np.sqrt(np.average((counts_h1 - robust_mean_h1) ** 2, axis=0))
    sd_h2 = np.sqrt(np.average((counts_h2 - robust_mean_h2) ** 2, axis=0))

    mad_h1 = np.median(np.abs(counts_h1 - robust_mean_h1), axis=0)
    mad_h2 = np.median(np.abs(counts_h2 - robust_mean_h2), axis=0)

    robust_sd_h1 = (sd_h1 + mad_h1) / 2
    robust_sd_h2 = (sd_h2 + mad_h2) / 2

    # Calculate robust variance
    unit_var_h1 = robust_sd_h1**2 / (robust_mean_h1 + 1e-5)
    unit_var_h2 = robust_sd_h2**2 / (robust_mean_h2 + 1e-5)

    # Use the larger variance of the two groups
    unit_var = np.maximum(unit_var_h1, unit_var_h2)

    # Set minimum variance to prevent zero variance which causes issues with likelihood calculations
    unit_var = np.maximum(unit_var, config.min_var)

    # Make sure mean is at least 0.1
    robust_mean_h1 = np.maximum(robust_mean_h1, 0.1)
    robust_mean_h2 = np.maximum(robust_mean_h2, 0.1)

    # Make sure init means are not too close - if so, move them apart
    means_too_close = abs(robust_mean_h1 - robust_mean_h2) < 1
    robust_mean_h1[means_too_close & (robust_mean_h1 <= robust_mean_h2)] *= 0.9
    robust_mean_h1[means_too_close & (robust_mean_h1 >= robust_mean_h2)] *= 1.1
    robust_mean_h2[means_too_close & (robust_mean_h1 >= robust_mean_h2)] *= 0.9
    robust_mean_h2[means_too_close & (robust_mean_h1 <= robust_mean_h2)] *= 1.1

    return HeterozygousParameters(
        mean_h1=robust_mean_h1,
        mean_h2=robust_mean_h2,
        unit_var=unit_var,
        mean_h1_ci_low=np.full_like(robust_mean_h1, np.nan),
        mean_h1_ci_high=np.full_like(robust_mean_h1, np.nan),
        mean_h2_ci_low=np.full_like(robust_mean_h2, np.nan),
        mean_h2_ci_high=np.full_like(robust_mean_h2, np.nan),
    )


def estimate_mean_spanning(counts: np.ndarray, gamma: np.ndarray) -> np.ndarray:
    # Handle empty arrays
    if not counts.size:
        return np.array([])

    # Handle gamma = 0
    if np.all(gamma == 0):
        return np.zeros(counts.shape[1])

    return np.average(counts, axis=0, weights=gamma)


def estimate_mean_flanking(counts: np.ndarray, gamma: np.ndarray, is_left_flank: list[bool]) -> np.ndarray:
    # Handle empty arrays
    if not counts.size:
        return np.array([])

    # Loop through dimensions and calculate mean
    res = np.zeros(counts.shape[1])
    for i in range(counts.shape[1]):
        counts_i = counts[:, i]

        # Remove zeros from flanking reads
        # Initialize updated counts empty
        updated_counts_i = np.array([])
        for j in range(len(counts_i)):
            # TODO: Use NAN instead of 0 for overhangs
            is_left = is_left_flank[j]
            if (is_left and all(counts_i[: j + 1] == 0)) or (not is_left and all(counts_i[j:] == 0)):
                continue
            updated_counts_i = np.append(updated_counts_i, counts_i[j])

        # Sort counts and gamma
        idx = np.argsort(updated_counts_i)
        updated_counts_i = updated_counts_i[idx]
        gamma_i = gamma[idx]

        # Calculate maximum likelihood estimateas max with probability
        est = 0
        for j in range(len(updated_counts_i)):
            est += updated_counts_i[j] * gamma_i[j] * np.prod(1 - gamma_i[j + 1 :])

        # Add to result
        res[i] = est

    return res


def estimate_heterozygous_parameters(
    read_calls: list[ReadCall],
) -> HeterozygousParameters:
    # No reads - return empty parameters
    if not read_calls:
        return HeterozygousParameters(
            mean_h1=np.array([]),
            mean_h2=np.array([]),
            unit_var=np.array([]),
            mean_h1_ci_low=np.array([]),
            mean_h1_ci_high=np.array([]),
            mean_h2_ci_low=np.array([]),
            mean_h2_ci_high=np.array([]),
        )

    # Step 1: Calculate initial estimates
    with timed("param_est het step1 calculate_initial_estimates"):
        par_init = calculate_initial_estimates(read_calls)

    # Step 2: Refine initial estimates using EM-like updates
    n_refinements = 2
    with timed(f"param_est het step2 refine_initial_estimates ({n_refinements}x)"):
        par_refined = par_init
        for _ in range(n_refinements):
            par_refined = refine_initial_estimates(
                read_calls,
                par_refined.mean_h1,
                par_refined.mean_h2,
                par_refined.unit_var,
            )

    # Step 3: Optimize estimates using L-BFGS-B
    with timed("param_est het step3 optimize_estimates (L-BFGS-B)"):
        par_optim = optimize_estimates(
            read_calls,
            par_refined.mean_h1,
            par_refined.mean_h2,
            par_refined.unit_var,
        )

    # Step 4: Find best integer estimates around optimal estimate
    with timed("param_est het step4 optimize_estimates_integers"):
        par_int = optimize_estimates_integers(
            read_calls,
            par_optim.mean_h1,
            par_optim.mean_h2,
            par_optim.unit_var,
        )

    # Step 5: Calculate confidence intervals
    with timed("param_est het step5 estimate_confidence_intervals"):
        conf_mean_h1_lower, conf_mean_h1_upper, conf_mean_h2_lower, conf_mean_h2_upper = estimate_confidence_intervals_heterozygous(
            read_calls,
            par_int.mean_h1,
            par_int.mean_h2,
            par_int.unit_var,
        )

    return HeterozygousParameters(
        mean_h1=par_int.mean_h1,
        mean_h2=par_int.mean_h2,
        unit_var=par_int.unit_var,
        mean_h1_ci_low=conf_mean_h1_lower,
        mean_h1_ci_high=conf_mean_h1_upper,
        mean_h2_ci_low=conf_mean_h2_lower,
        mean_h2_ci_high=conf_mean_h2_upper,
    )


def optimize_estimates_integers(
    read_calls: list[ReadCall],
    mean_h1_optim: np.ndarray,
    mean_h2_optim: np.ndarray,
    unit_var_optim: np.ndarray,
) -> HeterozygousParameters:
    # Unpack read calls
    spanning_counts, flanking_counts, is_left_flank = unpack_read_calls(read_calls)

    # Get initial estimates
    dim = mean_h1_optim.shape[0]

    ranges_h1 = []
    for i in range(dim):
        start = np.floor(mean_h1_optim[i])
        start = np.maximum(start, 0)
        end = np.ceil(mean_h1_optim[i]) + 1
        ranges_h1.append(np.arange(start, end, 1))

    ranges_h2 = []
    for i in range(dim):
        start = np.floor(mean_h2_optim[i])
        start = np.maximum(start, 0)
        end = np.ceil(mean_h2_optim[i]) + 1
        ranges_h2.append(np.arange(start, end, 1))

    # Create grids - all combinations of min and max values
    mean_grid_h1 = np.array(np.meshgrid(*ranges_h1)).T.reshape(-1, dim)
    mean_grid_h2 = np.array(np.meshgrid(*ranges_h2)).T.reshape(-1, dim)

    # Define bounds for optimization
    unit_var_bound = (config.min_var, None)

    # Rank grid combinations cheaply by log likelihood at the shared (continuous-optimum)
    # unit_var, without re-optimizing unit_var for every combination. Only the best
    # combination is then refined with L-BFGS-B.
    best_log_likelihood = -np.inf
    best_mean_h1 = mean_grid_h1[0]
    best_mean_h2 = mean_grid_h2[0]
    for mean_h1_int, mean_h2_int in product(mean_grid_h1, mean_grid_h2):
        log_likelihood = calculate_log_likelihood_heterozygous(
            spanning_counts=spanning_counts,
            flanking_counts=flanking_counts,
            is_left_flank=is_left_flank,
            mean_h1=mean_h1_int,
            mean_h2=mean_h2_int,
            unit_var=unit_var_optim,
        )
        if log_likelihood > best_log_likelihood:
            best_log_likelihood = log_likelihood
            best_mean_h1 = mean_h1_int
            best_mean_h2 = mean_h2_int

    # Refine unit_var for the best combination only
    def objective(x: np.ndarray) -> float:
        return -calculate_log_likelihood_heterozygous(
            spanning_counts=spanning_counts,
            flanking_counts=flanking_counts,
            is_left_flank=is_left_flank,
            mean_h1=best_mean_h1,
            mean_h2=best_mean_h2,
            unit_var=np.array(x[:dim]),
        )

    optim_res = minimize(
        fun=objective,
        x0=unit_var_optim,
        method="L-BFGS-B",
        bounds=[unit_var_bound] * dim,
    )
    best_unit_var = np.array(optim_res.x[:dim])

    return HeterozygousParameters(
        mean_h1=best_mean_h1,
        mean_h2=best_mean_h2,
        unit_var=best_unit_var,
        mean_h1_ci_low=np.full_like(best_mean_h1, np.nan),
        mean_h1_ci_high=np.full_like(best_mean_h1, np.nan),
        mean_h2_ci_low=np.full_like(best_mean_h2, np.nan),
        mean_h2_ci_high=np.full_like(best_mean_h2, np.nan),
    )


def optimize_estimates(
    read_calls: list[ReadCall],
    mean_h1_init: np.ndarray,
    mean_h2_init: np.ndarray,
    unit_var_init: np.ndarray,
) -> HeterozygousParameters:
    # Unpack read calls
    spanning_counts, flanking_counts, is_left_flank = unpack_read_calls(read_calls)

    # Define bounds for optimization
    mean_bound = (0, None)
    unit_var_bound = (config.min_var, None)

    # Make sure initial estimates are within bounds
    mean_h1_init = np.clip(mean_h1_init, mean_bound[0], mean_bound[1])
    mean_h2_init = np.clip(mean_h2_init, mean_bound[0], mean_bound[1])
    unit_var_init = np.clip(unit_var_init, unit_var_bound[0], unit_var_bound[1])

    # Optimize log likelihood to find best mean
    dim = mean_h1_init.shape[0]

    def objective(x: np.ndarray) -> float:
        return -calculate_log_likelihood_heterozygous(
            spanning_counts=spanning_counts,
            flanking_counts=flanking_counts,
            is_left_flank=is_left_flank,
            mean_h1=np.array(x[:dim]),
            mean_h2=np.array(x[dim : 2 * dim]),
            unit_var=np.array(x[2 * dim : 3 * dim]),
        )

    optim_res = minimize(
        fun=objective,
        x0=np.concatenate((mean_h1_init, mean_h2_init, unit_var_init)),
        method="L-BFGS-B",
        bounds=[mean_bound] * dim * 2 + [unit_var_bound] * dim,
    )

    # Split optimized result into mean_h1, mean_h2, and unit_var
    mean_h1_optim = np.array(optim_res.x[:dim])
    mean_h2_optim = np.array(optim_res.x[dim : 2 * dim])
    unit_var_optim = np.array(optim_res.x[2 * dim : 3 * dim])

    return HeterozygousParameters(
        mean_h1=mean_h1_optim,
        mean_h2=mean_h2_optim,
        unit_var=unit_var_optim,
        mean_h1_ci_low=np.full_like(mean_h1_optim, np.nan),
        mean_h1_ci_high=np.full_like(mean_h1_optim, np.nan),
        mean_h2_ci_low=np.full_like(mean_h2_optim, np.nan),
        mean_h2_ci_high=np.full_like(mean_h2_optim, np.nan),
    )


def refine_initial_estimates(
    read_calls: list[ReadCall],
    mean_h1: np.ndarray,
    mean_h2: np.ndarray,
    unit_var: np.ndarray,
) -> HeterozygousParameters:
    # Unpack read calls
    spanning_counts, flanking_counts, is_left_flank = unpack_read_calls(read_calls)

    # Get grouping probabilities
    gamma_h1_spanning, gamma_h2_spanning = calculate_grouping_probabilities_spanning(
        spanning_counts,
        mean_h1,
        mean_h2,
        unit_var,
    )
    gamma_h1_flanking, gamma_h2_flanking = calculate_grouping_probabilities_flanking(
        flanking_counts,
        is_left_flank,
        mean_h1,
        mean_h2,
        unit_var,
    )

    # Get initial estimates from spanning reads
    mean_h1_spanning_init = estimate_mean_spanning(spanning_counts, gamma_h1_spanning)
    mean_h2_spanning_init = estimate_mean_spanning(spanning_counts, gamma_h2_spanning)

    # Get initial estimates from flanking reads
    mean_h1_flanking_init = estimate_mean_flanking(flanking_counts, gamma_h1_flanking, is_left_flank)
    mean_h2_flanking_init = estimate_mean_flanking(flanking_counts, gamma_h2_flanking, is_left_flank)

    # Get initial estimates
    if spanning_counts.size and flanking_counts.size:
        # Use max as initial estimates
        mean_h1_refined = np.maximum(mean_h1_spanning_init, mean_h1_flanking_init)
        mean_h2_refined = np.maximum(mean_h2_spanning_init, mean_h2_flanking_init)
    elif spanning_counts.size:
        # Get initial estimates from spanning reads only
        mean_h1_refined = mean_h1_spanning_init
        mean_h2_refined = mean_h2_spanning_init
    else:
        # Get initial estimates from flanking reads only
        mean_h1_refined = mean_h1_flanking_init
        mean_h2_refined = mean_h2_flanking_init

    # If spanning reads are present, use them to refine variance estimates - else use initial estimates
    if spanning_counts.size:
        unit_var_refined = estimate_unit_variance(spanning_counts, gamma_h1_spanning, gamma_h2_spanning, mean_h1_refined, mean_h2_refined)
    else:
        unit_var_refined = unit_var

    return HeterozygousParameters(
        mean_h1=mean_h1_refined,
        mean_h2=mean_h2_refined,
        unit_var=unit_var_refined,
        mean_h1_ci_low=np.full_like(mean_h1_refined, np.nan),
        mean_h1_ci_high=np.full_like(mean_h1_refined, np.nan),
        mean_h2_ci_low=np.full_like(mean_h2_refined, np.nan),
        mean_h2_ci_high=np.full_like(mean_h2_refined, np.nan),
    )


def calculate_grouping_probabilities_spanning(
    spanning_counts: np.ndarray,
    mean_h1: np.ndarray,
    mean_h2: np.ndarray,
    unit_var: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    gamma_h1_spanning = np.log(0.5) + discrete_multivariate_normal_logpdf(spanning_counts, mean_h1, unit_var)
    gamma_h2_spanning = np.log(0.5) + discrete_multivariate_normal_logpdf(spanning_counts, mean_h2, unit_var)

    total_logp_spanning = np.logaddexp(gamma_h1_spanning, gamma_h2_spanning)

    gamma_h1_spanning = np.exp(gamma_h1_spanning - total_logp_spanning)
    gamma_h2_spanning = np.exp(gamma_h2_spanning - total_logp_spanning)

    return gamma_h1_spanning, gamma_h2_spanning


def calculate_grouping_probabilities_flanking(
    flanking_counts: np.ndarray,
    is_left_flank: list[bool],
    mean_h1: np.ndarray,
    mean_h2: np.ndarray,
    unit_var: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    gamma_h1_flanking = np.log(0.5) + flanking_logpdf(flanking_counts, mean_h1, unit_var, is_left_flank)
    gamma_h2_flanking = np.log(0.5) + flanking_logpdf(flanking_counts, mean_h2, unit_var, is_left_flank)

    total_logp_flanking = np.logaddexp(gamma_h1_flanking, gamma_h2_flanking)

    gamma_h1_flanking = np.exp(gamma_h1_flanking - total_logp_flanking)
    gamma_h2_flanking = np.exp(gamma_h2_flanking - total_logp_flanking)

    return gamma_h1_flanking, gamma_h2_flanking


def estimate_unit_variance(
    spanning_counts: np.ndarray,
    gamma_h1_spanning: np.ndarray,
    gamma_h2_spanning: np.ndarray,
    new_mean_h1_spanning: np.ndarray,
    new_mean_h2_spanning: np.ndarray,
) -> np.ndarray:
    # Handle empty arrays
    if not spanning_counts.size:
        return np.array([])

    # Estimate unit variance
    # H1
    # Handle gamma = 0
    if np.all(gamma_h1_spanning == 0):
        unit_var_h1 = np.zeros(spanning_counts.shape[1])
    else:
        var_h1 = np.average(((spanning_counts - new_mean_h1_spanning) ** 2), axis=0, weights=gamma_h1_spanning)
        unit_var_h1 = var_h1 / (new_mean_h1_spanning + 1e-5)

    # H2
    # Handle gamma = 0
    if np.all(gamma_h2_spanning == 0):
        unit_var_h2 = np.zeros(spanning_counts.shape[1])
    else:
        var_h2 = np.average(((spanning_counts - new_mean_h2_spanning) ** 2), axis=0, weights=gamma_h2_spanning)
        unit_var_h2 = var_h2 / (new_mean_h2_spanning + 1e-5)

    # Combine variance estimates
    h1_ratio = np.average(gamma_h1_spanning)
    return h1_ratio * unit_var_h1 + (1 - h1_ratio) * unit_var_h2


def unpack_read_calls(
    read_calls: list[ReadCall],
) -> tuple[np.ndarray, np.ndarray, list[bool]]:
    # Split read calls into flanking and spanning reads
    spanning_reads = [r for r in read_calls if r.alignment.type == AlignmentType.SPANNING]
    flanking_reads = [r for r in read_calls if r.alignment.type != AlignmentType.SPANNING]

    # Get counts from reads
    spanning_counts = np.array([r.satellite_count for r in spanning_reads])
    flanking_counts = np.array([r.satellite_count for r in flanking_reads])

    # Get is_left_flank boolean
    is_left_flank = [r.alignment.type == AlignmentType.LEFT_FLANKING for r in flanking_reads]

    return spanning_counts, flanking_counts, is_left_flank


def estimate_homozygous_parameters(
    read_calls: list[ReadCall],
) -> HomozygousParameters:
    # Unpack read calls
    spanning_counts, flanking_counts, is_left_flank = unpack_read_calls(read_calls)

    # Handle case with no reads
    if not spanning_counts.size and not flanking_counts.size:
        return HomozygousParameters(
            mean=np.array([]),
            unit_var=np.array([]),
            mean_ci_low=np.array([]),
            mean_ci_high=np.array([]),
        )

    # Step 1: Get initial estimates
    # Handle case no spanning reads
    if spanning_counts.size:
        # If any flanking reads are longer than the median spanning read, add them to the counts
        max_spanning_counts = np.max(spanning_counts, axis=0)
        long_flanking_reads = np.array([x for x in flanking_counts if any(x > max_spanning_counts)])

        # Add long flanking reads to spanning reads
        counts = spanning_counts.copy()
        if long_flanking_reads.size > 0:
            counts = np.concatenate((counts, long_flanking_reads))

        # Calculate initial estimates
        mean_init = np.average(counts, axis=0)
        unit_var_init = np.average((counts - mean_init) ** 2, axis=0) / (mean_init + 1e-5)
    else:
        # A single longest flanking read only ever informs the dimensions it itself reaches - with
        # directional coverage (e.g. left reads reaching satellite 1, right reads reaching satellite
        # 3), no single read reflects every dimension. Pool every flanking read's evidence per
        # dimension instead, the same way the heterozygous estimate's refinement step does.
        mean_init = np.maximum(estimate_mean_flanking(flanking_counts, np.ones(len(flanking_counts)), is_left_flank), 1)
        unit_var_init = np.full_like(mean_init, 0.5)

    # Step 2: Optimize estimates
    with timed("param_est hom step2 optimize_homozygous_estimates"):
        mean_optim, unit_var_optim = optimize_homozygous_estimates(
            spanning_counts,
            flanking_counts,
            is_left_flank,
            mean_init,
            unit_var_init,
        )

    # Step 3: Optimize estimates with integer means
    with timed("param_est hom step3 optimize_estimates_integers_homozygous"):
        mean_int, unit_var_int = optimize_estimates_integers_homozygous(
            spanning_counts,
            flanking_counts,
            is_left_flank,
            mean_optim,
            unit_var_optim,
        )

    # Step 4: Calculate confidence intervals
    with timed("param_est hom step4 estimate_confidence_intervals"):
        mean_ci_low, mean_ci_high = estimate_confidence_intervals_homozygous(
            read_calls,
            mean_int,
            unit_var_int,
        )

    return HomozygousParameters(
        mean=mean_int,
        unit_var=unit_var_int,
        mean_ci_low=mean_ci_low,
        mean_ci_high=mean_ci_high,
    )


def optimize_estimates_integers_homozygous(
    spanning_counts: np.ndarray,
    flanking_counts: np.ndarray,
    is_left_flank: list[bool],
    mean_optim: np.ndarray,
    unit_var_optim: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    dim = mean_optim.shape[0]

    mean_ranges = []
    for i in range(dim):
        start = np.floor(mean_optim[i]) - 1
        start = np.maximum(start, 0)
        end = np.ceil(mean_optim[i]) + 1
        mean_ranges.append(np.arange(start, end, 1))

    # Create grids - all combinations of min and max values
    mean_grid = np.array(np.meshgrid(*mean_ranges)).T.reshape(-1, dim)

    # Define bounds for optimization
    unit_var_bound = (config.min_var, None)

    # Rank grid points cheaply by log likelihood at the shared (continuous-optimum)
    # unit_var, without re-optimizing unit_var for every grid point. Only the best
    # grid point is then refined with L-BFGS-B.
    best_log_likelihood = -np.inf
    best_mean = mean_grid[0]
    for mean_int in mean_grid:
        log_likelihood = calculate_log_likelihood_homozygous(
            spanning_counts=spanning_counts,
            flanking_counts=flanking_counts,
            is_left_flank=is_left_flank,
            mean=mean_int,
            unit_var=unit_var_optim,
        )
        if log_likelihood > best_log_likelihood:
            best_log_likelihood = log_likelihood
            best_mean = mean_int

    # Refine unit_var for the best grid point only
    def objective(x: np.ndarray) -> float:
        return -calculate_log_likelihood_homozygous(
            spanning_counts=spanning_counts,
            flanking_counts=flanking_counts,
            is_left_flank=is_left_flank,
            mean=best_mean,
            unit_var=np.array(x[:dim]),
        )

    optim_res = minimize(
        fun=objective,
        x0=unit_var_optim,
        method="L-BFGS-B",
        bounds=[unit_var_bound] * dim,
    )
    best_unit_var = np.array(optim_res.x[:dim])

    return best_mean, best_unit_var


def optimize_homozygous_estimates(
    spanning_counts: np.ndarray,
    flanking_counts: np.ndarray,
    is_left_flank: list[bool],
    mean_init: np.ndarray,
    unit_var_init: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    # Define bounds for optimization
    mean_bound = (0, None)
    unit_var_bound = (config.min_var, None)

    # Make sure initial estimates are within bounds
    mean_init = np.clip(mean_init, mean_bound[0], mean_bound[1])
    unit_var_init = np.clip(unit_var_init, unit_var_bound[0], unit_var_bound[1])

    # Optimize log likelihood to find best mean
    dim = mean_init.shape[0]

    def objective(x: np.ndarray) -> float:
        return -calculate_log_likelihood_homozygous(
            spanning_counts=spanning_counts,
            flanking_counts=flanking_counts,
            is_left_flank=is_left_flank,
            mean=np.array(x[:dim]),
            unit_var=np.array(x[dim : 2 * dim]),
        )

    optim_res = minimize(
        fun=objective,
        x0=np.concatenate((mean_init, unit_var_init)),
        method="L-BFGS-B",
        bounds=[mean_bound] * dim + [unit_var_bound] * dim,
    )

    # Split optimized result into mean_h1, mean_h2, and unit_var
    mean = np.array(optim_res.x[:dim])
    unit_var = np.array(optim_res.x[dim : 2 * dim])
    return mean, unit_var


def estimate_confidence_intervals_heterozygous(
    read_calls: list[ReadCall],
    mean_h1: np.ndarray,
    mean_h2: np.ndarray,
    unit_var: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # Handle empty arrays
    if not read_calls:
        return np.array([]), np.array([]), np.array([]), np.array([])

    # Unpack read calls
    spanning_counts, flanking_counts, is_left_flank = unpack_read_calls(read_calls)

    # Find where log likelihood ratio is equal to chi2(0.95, 1)
    chi2_val = np.float64(chi2.ppf(0.95, 1))

    # Alternative hypothesis log likelihood - fixed at the optimum, independent of x and i
    ll_alt = calculate_log_likelihood_heterozygous(spanning_counts, flanking_counts, is_left_flank, mean_h1, mean_h2, unit_var)

    def find_confidence_interval(mean: np.ndarray, is_h1: bool) -> tuple[np.ndarray, np.ndarray]:
        conf_lower = np.full(mean.shape, np.nan)
        conf_upper = np.full(mean.shape, np.nan)

        for i in range(mean.shape[0]):
            # Define objective function
            def objective(x: np.float64, i: int) -> np.float64:
                # Null hypothesis
                mean_null = mean.copy()
                mean_null[i] = x
                ll_null = calculate_log_likelihood_heterozygous(
                    spanning_counts,
                    flanking_counts,
                    is_left_flank,
                    mean_null if is_h1 else mean_h1,
                    mean_h2 if is_h1 else mean_null,
                    unit_var,
                )
                # Test statistic
                q_val = -2 * (ll_null - ll_alt)

                return q_val - chi2_val

            # Find lower bound
            if objective(np.float64(0), i) < 0:
                conf_lower[i] = 0
            else:
                a = mean[i]
                while objective(a, i) < 0:
                    a = a / 2
                b = mean[i]
                conf_lower[i] = brentq(objective, a, b, args=(i,))

            # Find upper bound
            a = mean[i]
            b = a
            conf_upper[i] = np.inf
            for j in range(1, 20):
                b = a + 2**j
                if objective(b, i) > 0:
                    conf_upper[i] = brentq(objective, a, b, args=(i,))
                    break

        return conf_lower, conf_upper

    conf_mean_h1_lower, conf_mean_h1_upper = find_confidence_interval(mean_h1, True)
    conf_mean_h2_lower, conf_mean_h2_upper = find_confidence_interval(mean_h2, False)

    return conf_mean_h1_lower, conf_mean_h1_upper, conf_mean_h2_lower, conf_mean_h2_upper


def estimate_confidence_intervals_homozygous(
    read_calls: list[ReadCall],
    mean: np.ndarray,
    unit_var: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    # Handle empty arrays
    if not read_calls:
        return np.array([]), np.array([])

    # Unpack read calls
    spanning_counts, flanking_counts, is_left_flank = unpack_read_calls(read_calls)

    # Find where log likelihood ratio is equal to chi2(0.95, 1)
    chi2_val = np.float64(chi2.ppf(0.95, 1))

    def find_confidence_interval(mean: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        conf_lower = np.full(mean.shape, np.nan)
        conf_upper = np.full(mean.shape, np.nan)

        # Alternative hypothesis log likelihood - fixed at the optimum, independent of x and i
        ll_alt = calculate_log_likelihood_homozygous(
            spanning_counts,
            flanking_counts,
            is_left_flank,
            mean,
            unit_var,
        )

        for i in range(mean.shape[0]):
            # Define objective function
            def objective(x: np.float64, i: int) -> np.float64:
                # Null hypothesis
                mean_null = mean.copy()
                mean_null[i] = x
                ll_null = calculate_log_likelihood_homozygous(
                    spanning_counts,
                    flanking_counts,
                    is_left_flank,
                    mean_null,
                    unit_var,
                )
                # Test statistic
                q_val = -2 * (ll_null - ll_alt)

                return q_val - chi2_val

            # Find lower bound
            if objective(np.float64(0), i) < 0:
                conf_lower[i] = 0
            else:
                a = mean[i]
                while objective(a, i) < 0:
                    a = a / 2
                b = mean[i]
                conf_lower[i] = brentq(objective, a, b, args=(i,))

            # Find upper bound
            a = mean[i]
            b = a
            conf_upper[i] = np.inf
            for j in range(1, 20):
                b = a + 2**j
                if objective(b, i) > 0:
                    conf_upper[i] = brentq(objective, a, b, args=(i,))
                    break

        return conf_lower, conf_upper

    # Calculate heterozygous confidence intervals
    conf_mean_lower, conf_mean_upper = find_confidence_interval(mean)

    return conf_mean_lower, conf_mean_upper


def calculate_log_likelihood_homozygous(
    spanning_counts: np.ndarray,
    flanking_counts: np.ndarray,
    is_left_flank: list[bool],
    mean: np.ndarray,
    unit_var: np.ndarray,
) -> np.float64:
    logpdf_spanning = discrete_multivariate_normal_logpdf(spanning_counts, mean, unit_var)
    logpdf_flanking = flanking_logpdf(flanking_counts, mean, unit_var, is_left_flank)
    return np.float64(np.sum(logpdf_spanning) + np.sum(logpdf_flanking))


def calculate_log_likelihood_heterozygous(
    spanning_counts: np.ndarray,
    flanking_counts: np.ndarray,
    is_left_flank: list[bool],
    mean_h1: np.ndarray,
    mean_h2: np.ndarray,
    unit_var: np.ndarray,
) -> np.float64:
    # Calculate logpdf for spanning reads
    logpdf_h1_spanning = np.log(0.5) + discrete_multivariate_normal_logpdf(spanning_counts, mean_h1, unit_var)
    logpdf_h2_spanning = np.log(0.5) + discrete_multivariate_normal_logpdf(spanning_counts, mean_h2, unit_var)

    logpdf_spanning = np.logaddexp(logpdf_h1_spanning, logpdf_h2_spanning)

    # Calculate logpdf for flanking reads
    logpdf_h1_flanking = np.log(0.5) + flanking_logpdf(flanking_counts, mean_h1, unit_var, is_left_flank)
    logpdf_h2_flanking = np.log(0.5) + flanking_logpdf(flanking_counts, mean_h2, unit_var, is_left_flank)

    logpdf_flanking = np.logaddexp(logpdf_h1_flanking, logpdf_h2_flanking)

    # Sum logpdfs
    return np.float64(np.sum(logpdf_spanning) + np.sum(logpdf_flanking))
