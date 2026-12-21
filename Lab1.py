import argparse
import numpy as np
import matplotlib.pyplot as plt

def build_parser():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--seed", type=int, default=42)
    common.add_argument("--progress_every", type=int, default=100, help="Print progress every N steps/calls; 0 disables progress lines")
    common.add_argument("--log", type=str, default=None, help="Duplicate output to this file as well")
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)

    p_ga = sub.add_parser("ga", parents=[common], help="Evolutionary algorithm mode (5d-vectors)")
    p_ga.add_argument("--p_min", type=float, default=0.0, help="Probability of saving worst candidate")
    p_ga.add_argument("--size", type=int, default=100, help="Population max size")
    p_ga.add_argument("--steps", type=int, default=1000, help="Number of algorithm steps")
    p_ga.add_argument("--tries", type=int, default=20, help="Number of attempts")
    p_ga.add_argument("--alpha", type=float, default=0.75, help="Power of crossover")
    p_ga.add_argument("--beta_max", type=float, default=0.5, help="Starting power of mutation")
    p_ga.add_argument("--beta_min", type=float, default=0.01, help="Ending power of mutation")
    p_ga.add_argument("--budget", type=int, default=None, help="Fixed number of function evaluations; if set, overrides --steps")

    p_rand = sub.add_parser("random", parents=[common], help="Random search mode (for baselining)")
    p_rand.add_argument("--limit", type=int, default=50000, help="Limit of function calls")
    p_rand.add_argument("--tries", type=int, default=20, help="Number of attempts")

    p_viz = sub.add_parser("viz2d", parents=[common], help="2D visualization mode")
    p_viz.add_argument("--p_min", type=float, default=0.0, help="Probability of electing worst candidate")
    p_viz.add_argument("--size", type=int, default=100, help="Population max size")
    p_viz.add_argument("--steps", type=int, default=1000, help="Number of algorithm steps")
    p_viz.add_argument("--alpha", type=float, default=0.75, help="Power of crossover")
    p_viz.add_argument("--beta_max", type=float, default=0.5, help="Starting power of mutation")
    p_viz.add_argument("--beta_min", type=float, default=0.01, help="Ending power of mutation")
    p_viz.add_argument("--interval", type=int, default=120, help="speed of animation")

    return parser

def main():
    parser = build_parser()
    args = parser.parse_args()

    if getattr(args, "log", None):
        class _Tee:
            def __init__(self, *streams):
                self._streams = streams
            def write(self, data):
                for s in self._streams:
                    try:
                        s.write(data)
                    except Exception:
                        pass
                return len(data)
            def flush(self):
                for s in self._streams:
                    try:
                        s.flush()
                    except Exception:
                        pass
        import sys
        f = open(args.log, "w", encoding="utf-8", buffering=1)
        sys.stdout = _Tee(sys.__stdout__, f)
        sys.stderr = _Tee(sys.__stderr__, f)

    if args.mode == "ga":
        run_ga(args)
    elif args.mode == "random":
        run_random(args)
    elif args.mode == "viz2d":
        run_viz2d(args)

def schwefel(x):
    x = np.array(x)
    d = len(x)
    return 418.9829 * d - np.sum(x * np.sin(np.sqrt(np.abs(x))))

def resample_best(eval_trace, best_trace, grid):
    idx = np.searchsorted(eval_trace, grid, side="right") - 1
    out = np.full(grid.shape, np.inf, dtype=float)
    mask = idx >= 0
    out[mask] = best_trace[idx[mask]]
    return out

def mutate(child, rng, a, b, beta=0.1):
    noise = rng.normal(loc=0.0, scale=(b-a)*beta/3, size=child.shape)
    mutated = child + noise

    mutated = np.where(mutated < a, 2*a - mutated, mutated)
    mutated = np.where(mutated > b, 2*b - mutated, mutated)
    mutated = np.clip(mutated, a, b)
    return mutated

def crossover(p1, p2, rng, a, b, alpha=0.5):
    pmin = np.minimum(p1, p2)
    pmax = np.maximum(p1, p2)
    d = pmax - pmin
    lo = np.clip(pmin - alpha * d, a, b)
    hi = np.clip(pmax + alpha * d, a, b)
    c1 = rng.uniform(lo, hi)
    c2 = rng.uniform(lo, hi)
    return c1, c2

def select(population, fitness, rng,
                     p_max=1.0, p_min=0.25):
    m = population.shape[0]
    order = np.argsort(fitness)
    ranks = np.empty(m, dtype=int)
    ranks[order] = np.arange(m)

    p = p_max - (p_max - p_min) * ranks / (m - 1)
    survive = rng.random(m) < p
    if survive.all():
        survive[order[-1]] = False

    return population[survive], fitness[survive], survive

def nextgen(population, fitness, rng, a, b,
            target_size=100,
            p_max=1.0, p_min=0.25,
            alpha=0.75, beta=0.1,
            max_new=None):
    survivors, surv_fit, _ = select(
        population, fitness, rng, p_max, p_min
    )
    n_surv = len(survivors)
    n_new = target_size - n_surv

    if max_new is not None:
        n_new = min(n_new, max(0, max_new))

    if n_new <= 0:
        return survivors, surv_fit, 0

    n_pairs = (n_new + 1) // 2

    parent_idx = rng.choice(n_surv, size=2 * n_pairs, replace=True)
    parents = survivors[parent_idx]

    children = []
    for k in range(n_pairs):
        p1 = parents[2 * k]
        p2 = parents[2 * k + 1]
        c1, c2 = crossover(p1, p2, rng, a, b, alpha)
        c1 = mutate(c1, rng, a, b, beta)
        c2 = mutate(c2, rng, a, b, beta)
        children.append(c1)
        children.append(c2)

    children = np.array(children[:n_new])

    new_population = np.vstack([survivors, children])
    new_fitness = np.concatenate([
        surv_fit,
        np.apply_along_axis(schwefel, axis=1, arr=children)
    ])

    return new_population, new_fitness, children.shape[0]

def evolution(rng, a, b,
              target_size=100, target_steps=2500,
              p_max=1.0, p_min=0.25,
              alpha=0.75,
              beta_max=0.95, beta_min=0.05,
              budget=None,
              progress_every=100):

    if budget is not None and budget < target_size:
        raise ValueError("Budget must be at least population size.")

    population = rng.uniform(low=a, high=b, size=(target_size, 5))
    fitness = np.apply_along_axis(schwefel, axis=1, arr=population)
    evals_cnt = target_size
    best = float(np.min(fitness))
    eval_trace = [evals_cnt]
    best_trace = [best]

    if progress_every > 0:
        print(f"  init: pop={target_size} evals={evals_cnt} "
              f"best={best:.6f}", flush=True)

    beta_all = np.linspace(beta_max, beta_min, num=target_steps)
    i = 0

    while True:
        if budget is not None:
            if evals_cnt >= budget:
                break
            beta = beta_max - (beta_max - beta_min) * evals_cnt / budget
            max_new = budget - evals_cnt
        else:
            if i >= target_steps:
                break
            beta = beta_all[min(i, target_steps - 1)]
            max_new = None

        population, fitness, evals_add = nextgen(
            population, fitness, rng, a, b,
            target_size, p_max, p_min,
            alpha, beta, max_new=max_new
        )
        if evals_add == 0:
            break

        evals_cnt += evals_add
        gen_best = float(np.min(fitness))
        best = min(best, gen_best)
        eval_trace.append(evals_cnt)
        best_trace.append(best)
        i += 1

        if progress_every > 0 and (
            i % progress_every == 0
            or (budget is not None and evals_cnt >= budget)
        ):
            if budget is not None:
                pct = 100.0 * evals_cnt / budget
                print(f"  step {i:5d} | evals {evals_cnt:7d}/{budget} "
                      f"({pct:5.1f}%) | gen_best {gen_best:.6f} | "
                      f"best {best:.6f}", flush=True)
            else:
                print(f"  step {i:5d}/{target_steps} | "
                      f"evals {evals_cnt:7d} | "
                      f"gen_best {gen_best:.6f} | best {best:.6f}",
                      flush=True)

    best_idx = int(np.argmin(fitness))
    return (population[best_idx], best,
            np.array(eval_trace), np.array(best_trace), evals_cnt)

def run_ga(args):
    seed = args.seed
    a, b = -500.0, 500.0
    p_max, p_min = 1.0, args.p_min
    size, steps, attempts = args.size, args.steps, args.tries
    alpha, beta_max, beta_min = args.alpha, args.beta_max, args.beta_min

    if size < 30:
        raise ValueError("Population size must be at least 30.")

    traces = []
    for i in range(attempts):
        rng_i = np.random.default_rng(seed + i)
        print(f"[GA] attempt {i+1}/{attempts} "
              f"(size={size}, budget={args.budget})", flush=True)

        best_x, best_f, eval_trace, best_trace, evals_cnt = evolution(
            rng_i, a, b, size, steps,
            p_max=p_max, p_min=p_min,
            alpha=alpha,
            beta_max=beta_max, beta_min=beta_min,
            budget=args.budget,
            progress_every=args.progress_every
        )
        traces.append((eval_trace, best_trace))
        print(f"  -> attempt {i+1}: best={best_f:.6f} "
              f"evals={evals_cnt}", flush=True)

    # график по числу вызовов функции (см. ответ на вопрос 2)
    B = args.budget if args.budget is not None else min(et[-1] for et, _ in traces)
    grid = np.linspace(size, B, 1000)

    def resample(et, bt):
        idx = np.searchsorted(et, grid, side="right") - 1
        out = np.full(grid.shape, np.inf)
        m = idx >= 0
        out[m] = bt[idx[m]]
        return out

    curves = np.vstack([resample(et, bt) for et, bt in traces])
    plt.plot(grid, np.max(curves, axis=0), label="Max", color="red")
    plt.plot(grid, np.mean(curves, axis=0), label="Mean", color="blue", linestyle="--")
    plt.plot(grid, np.min(curves, axis=0), label="Min", color="green")
    plt.title("Evolution Algorithm (by function calls)")
    plt.xlabel("Function calls")
    plt.ylabel("Best-so-far fitness")
    plt.legend()
    plt.grid(True)
    plt.savefig(f"{getattr(args, "log", None)}.png", dpi=150)
    plt.show()

def run_random(args):
    seed = args.seed
    a, b = -500.0, 500.0
    limit, attempts = args.limit, args.tries

    traces = []
    for i in range(attempts):
        rng_i = np.random.default_rng(seed + i)
        print(f"[Random] attempt {i+1}/{attempts} "
              f"(limit={limit})", flush=True)

        population = rng_i.uniform(low=a, high=b, size=(limit, 5))
        fitness = np.apply_along_axis(schwefel, axis=1, arr=population)
        best_trace = np.minimum.accumulate(fitness)
        eval_trace = np.arange(1, limit + 1)

        if args.progress_every > 0:
            step = args.progress_every
            for k in range(step, limit, step):
                pct = 100.0 * k / limit
                print(f"  calls {k:7d}/{limit} ({pct:5.1f}%) | "
                      f"best {best_trace[k-1]:.6f}", flush=True)

        traces.append((eval_trace, best_trace))
        print(f"  -> attempt {i+1}: best={best_trace[-1]:.6f}", flush=True)

    grid = np.linspace(1, limit, 1000)

    def resample(et, bt):
        idx = np.searchsorted(et, grid, side="right") - 1
        out = np.full(grid.shape, np.inf)
        m = idx >= 0
        out[m] = bt[idx[m]]
        return out

    curves = np.vstack([resample(et, bt) for et, bt in traces])
    plt.plot(grid, np.max(curves, axis=0), label="Max", color="red")
    plt.plot(grid, np.mean(curves, axis=0), label="Mean", color="blue", linestyle="--")
    plt.plot(grid, np.min(curves, axis=0), label="Min", color="green")
    plt.title("Random Search (by function calls)")
    plt.xlabel("Function calls")
    plt.ylabel("Best-so-far fitness")
    plt.legend()
    plt.grid(True)
    plt.savefig(f"{getattr(args, "log", None)}.png", dpi=150)
    plt.show()

def run_viz2d(args):
    seed = args.seed
    a, b = -500.0, 500.0
    p_max, p_min = 1.0, args.p_min
    size, steps = args.size, args.steps
    alpha, beta_max, beta_min = args.alpha, args.beta_max, args.beta_min
    interval = args.interval

    rng_i = np.random.default_rng(seed)
    population = rng_i.uniform(low=a, high=b, size=(size, 2))
    fitness = np.apply_along_axis(schwefel, axis=1, arr=population)

    fig, ax = plt.subplots()
    sc = ax.scatter(population[:, 0], population[:, 1], c=fitness, cmap='viridis', s=10)
    plt.colorbar(sc)
    plt.xlim(a, b)
    plt.ylim(a, b)
    plt.title("Evolution Algorithm Visualization (2D)")
    plt.xlabel("X-axis")
    plt.ylabel("Y-axis")

    beta_all = np.linspace(beta_max, beta_min, num=steps)

    for i in range(steps):
        population, fitness, _ = nextgen(population, fitness, rng_i, a, b, size, p_max, p_min, alpha, beta_all[i])
        sc.set_offsets(population)
        sc.set_array(fitness)
        ax.set_title(f"Step {i+1}/{steps}")
        plt.pause(interval / 1000.0)

    plt.show()

if __name__ == "__main__":
    main()

