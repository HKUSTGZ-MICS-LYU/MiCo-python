import tqdm
import random
import itertools
import numpy as np

import copy

def random_sample(n_samples: int, qtypes:list, dims:int):
    X = np.random.choice(qtypes, (n_samples, dims)).tolist()
    return X

def random_sample_min_max(n_samples: int, qtypes: list, dims: int):
    X = []
    # Max Bitwidth Result
    max_bw = max(qtypes)
    X.append([max_bw] * dims)
    if n_samples - 1 > 0:
        min_bw = min(qtypes)
        X.append([min_bw] * dims)
    if n_samples - 2 > 0:
        X += np.random.choice(qtypes, (n_samples-2, dims)).tolist()
    return X

def grid_sample(n_samples: int, qtypes: list, dims: int):
    
    X = []
    # Max Bitwidth Result
    max_bw = max(qtypes)
    X.append([max_bw] * dims)
    if n_samples - 1 > 0:
        min_bw = min(qtypes)
        X.append([min_bw] * dims)

    remain = n_samples - 2
    n_layers = dims // 2
    layers_per_sample = 0
    if remain > 0:
        # layers to be covered per initial sample
        layers_per_sample = n_layers // remain
    if layers_per_sample == 0:
        layers_per_sample = 1
    
    layer_idxs = []

    qtypes_l_max = [q for q in qtypes if q != max_bw]

    # Random Bitwidth Results
    while len(X) < n_samples:
        x = [max_bw] * dims
        layer_sel = []
        if len(layer_idxs) == 0:
            layer_idxs = list(range(n_layers))
            random.shuffle(layer_idxs)
        for i in range(layers_per_sample):
            if len(layer_idxs) == 0:
                break
            idx = layer_idxs.pop()
            layer_sel.append(idx)

        for sel in layer_sel:

            x[sel] = random.choice(qtypes_l_max)
            x[sel+n_layers] = random.choice(qtypes_l_max)

        if x not in X:
            X.append(x)
    return X

def dist_to_roi(x, constr_func, roi_lb, roi_ub):
    constr = constr_func(x)
    lb = roi_lb
    ub = roi_ub
    
    # Strictly prioritize valid samples (<= ub)
    if constr > ub:
        # Penalty for invalid samples: huge value + distance
        return 1e6 + (constr - ub)
    
    # For valid samples
    if constr >= lb:
        return 0.0 # Inside ROI
    else:
        return lb - constr # Valid but too efficient (too small), penalize slightly

def near_constr_sample(n_samples: int, qtypes: list, dims: int,
                       constr_func=None, constr_value=None, roi=0.2, 
                       initial_pop=None,
                       pbar=False):
    if constr_func is None:
        return random_sample(n_samples, qtypes)
    
    pop = []
    score = []
    for q in qtypes:
        pop.append([q] * dims)
    if initial_pop is not None:
        pop += initial_pop
    max_value = constr_func([max(qtypes)] * dims)
    cur_ratio = constr_value / max_value
    assert cur_ratio > roi, f"ROI is too large! Current Ratio: {cur_ratio}, ROI: {roi}"
    roi_lb = (cur_ratio - roi) * max_value
    roi_ub = constr_value

    # Get initial score
    for x in pop:
        score.append(dist_to_roi(x, constr_func, roi_lb, roi_ub))

    gen = 0
    n_layers = dims // 2

    min_scheme = [min(qtypes)] * dims
    min_scheme[0] = max(qtypes)
    min_scheme[n_layers] = max(qtypes)
    min_scheme[n_layers - 1] = max(qtypes)
    min_scheme[-1] = max(qtypes)

    if constr_func is not None:
        keep_first_last = constr_func(min_scheme) < constr_value
        min_scheme[n_layers - 1] = min(qtypes)
        min_scheme[-1] = min(qtypes)
        keep_first = constr_func(min_scheme) < constr_value
    else:
        keep_first_last = True
        keep_first = True

    crossover_ratio = 0.25
    mutation_ratio = 0.1
    keep_ratio = 0.75

    pop_bar = tqdm.tqdm(total=n_samples, disable=not pbar)

    while True:
        # Generate Next Generation
        while len(pop) < n_samples*2:
            pair = random.sample(pop, 2)
            sample = copy.deepcopy(pair[0])
            for i in range(dims):
                if random.random() < crossover_ratio:
                    sample[i] = pair[1][i]
                    
            for i in range(dims):
                if random.random() < mutation_ratio:
                    q = random.choice(qtypes)
                    sample[i] = q

            # Heuristic: Keep First and Last Layer at High Bitwidth
            if keep_first_last:
                if random.random() < keep_ratio:
                    sample[0] = max(qtypes)
                if random.random() < keep_ratio:
                    sample[n_layers] = max(qtypes)
                if random.random() < keep_ratio:
                    sample[n_layers - 1] = max(qtypes)
                if random.random() < keep_ratio:
                    sample[-1] = max(qtypes)
            elif keep_first:
                if random.random() < keep_ratio:
                    sample[0] = max(qtypes)
                if random.random() < keep_ratio:
                    sample[n_layers] = max(qtypes)

            # Heuristic: Swap Activation and Weight Bitwidth
            # for i in range(n_layers):
            #     # if Weight Bitwidth is more than Activation Bitwidth
            #     if sample[i] > sample[i+n_layers]:
            #         if random.random() < (1.0 - sample[i+n_layers]/ sample[i]):
            #             bitwidth = sample[i]
            #             sample[i] = sample[i+n_layers]
            #             sample[i+n_layers] = bitwidth
            
            if sample in pop:
                continue

            pop.append(sample)
            score.append(dist_to_roi(sample, constr_func, roi_lb, roi_ub))
            # Count how many samples are within ROI
            in_roi_count = sum(1 for s in score if s == 0.0)
            pop_bar.n = in_roi_count
            pop_bar.refresh()
            if in_roi_count >= n_samples:
                break

        # rank to get near to constraint
        sorted_pairs = sorted(zip(score, pop), key=lambda pair: pair[0])
        # sort by score and eliminate population to keep only near constraint samples
        score = [pair[0] for pair in sorted_pairs[:n_samples]]
        pop = [pair[1] for pair in sorted_pairs[:n_samples]]

        if dist_to_roi(pop[-1], constr_func, roi_lb, roi_ub) == 0.0:
            break
        
        gen += 1

        if gen > 100:
            print("Warning: Near Constraint Sample Timeout")
            # Only discard truly invalid samples (those with huge distance)
            end_idx = len(pop)
            for i in range(len(pop)):
                if dist_to_roi(pop[i], constr_func, roi_lb, roi_ub) > 1e5:
                    end_idx = i
                    break
            pop = pop[:end_idx]
            break

    return pop


def _validate_choice_space(choices_by_dim):
    choices = [list(values) for values in choices_by_dim]
    if not choices or any(len(values) == 0 for values in choices):
        raise ValueError("choices_by_dim must contain at least one non-empty dimension")
    return choices


def random_sample_mixed(n_samples: int, choices_by_dim):
    """Sample a vector where each dimension can have its own choices."""
    choices = _validate_choice_space(choices_by_dim)
    return [
        [random.choice(values) for values in choices]
        for _ in range(max(0, int(n_samples)))
    ]


def random_sample_min_max_mixed(n_samples: int, choices_by_dim):
    """Sample mixed spaces and include low/high endpoint configurations."""
    choices = _validate_choice_space(choices_by_dim)
    count = max(0, int(n_samples))
    if count == 0:
        return []
    high = [max(values) for values in choices]
    low = [min(values) for values in choices]
    samples = [high]
    if count > 1:
        samples.append(low)
    while len(samples) < count:
        candidate = [random.choice(values) for values in choices]
        if candidate not in samples:
            samples.append(candidate)
    return samples


def grid_sample_mixed(n_samples: int, choices_by_dim):
    """Build an orthogonal endpoint/one-dimension-at-a-time population."""
    choices = _validate_choice_space(choices_by_dim)
    count = max(0, int(n_samples))
    if count == 0:
        return []
    high = [max(values) for values in choices]
    low = [min(values) for values in choices]
    samples = [high]
    if count > 1:
        samples.append(low)
    dim_order = list(range(len(choices)))
    random.shuffle(dim_order)
    cursor = 0
    while len(samples) < count:
        dim = dim_order[cursor % len(dim_order)]
        cursor += 1
        alternatives = [value for value in choices[dim] if value != high[dim]]
        if not alternatives:
            alternatives = choices[dim]
        candidate = list(high)
        candidate[dim] = alternatives[(cursor - 1) % len(alternatives)]
        if candidate not in samples:
            samples.append(candidate)
        elif cursor > count * len(choices) * 4:
            candidate = [random.choice(values) for values in choices]
            if candidate not in samples:
                samples.append(candidate)
    return samples


def near_constr_sample_mixed(
    n_samples: int,
    choices_by_dim,
    constr_func=None,
    constr_value=None,
    roi=0.2,
    initial_pop=None,
    pbar=False,
):
    """Genetically sample arbitrary mixed precision/pruning dimensions near a constraint."""
    choices = _validate_choice_space(choices_by_dim)
    count = max(0, int(n_samples))
    if count == 0:
        return []
    if constr_func is None:
        return random_sample_mixed(count, choices)
    if constr_value is None:
        raise ValueError("constr_value is required for constrained sampling")

    def distance(sample, lower, upper):
        value = constr_func(sample)
        if value > upper:
            return 1e6 + value - upper
        if value >= lower:
            return 0.0
        return lower - value

    high = [max(values) for values in choices]
    max_value = constr_func(high)
    if max_value <= 0:
        return random_sample_mixed(count, choices)
    cur_ratio = constr_value / max_value
    if cur_ratio <= roi:
        raise ValueError(f"ROI is too large: current ratio={cur_ratio}, ROI={roi}")
    roi_lb = (cur_ratio - roi) * max_value
    roi_ub = constr_value

    pop = [high]
    low = [min(values) for values in choices]
    if low not in pop:
        pop.append(low)
    if initial_pop is not None:
        for sample in initial_pop:
            sample = list(sample)
            if len(sample) == len(choices) and sample not in pop:
                pop.append(sample)
    scores = [distance(sample, roi_lb, roi_ub) for sample in pop]
    max_attempts = max(100, count * 100)
    attempts = 0
    while len(pop) < max(count * 2, count + 1) and attempts < max_attempts:
        attempts += 1
        if len(pop) >= 2:
            left, right = random.sample(pop, 2)
        else:
            left = right = pop[0]
        candidate = [
            right[index] if random.random() < 0.25 else left[index]
            for index in range(len(choices))
        ]
        for index, values in enumerate(choices):
            if random.random() < 0.1:
                candidate[index] = random.choice(values)
        if candidate in pop:
            continue
        pop.append(candidate)
        scores.append(distance(candidate, roi_lb, roi_ub))

    ranked = sorted(zip(scores, pop), key=lambda item: item[0])
    return [sample for _, sample in ranked[:count]]
