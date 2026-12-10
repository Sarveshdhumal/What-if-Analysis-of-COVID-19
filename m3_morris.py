#!/usr/bin/env python3
"""
M3 -- Global sensitivity analysis (Method of Morris) with Covasim
Data Driven Modeling and Simulation, WS 26/27

Part A: Method of Morris (own implementation) for six Covasim parameters.
        Output of interest: cumulative number of deaths at the end of the simulation.
        Every design point is simulated with several replications (the mean is used).
Part B: What is worse -- a variant with higher lethality or higher contagiousness?
        Direct comparison with 20 replications per scenario, with and without distancing.

Usage
-----
  python m3_morris.py --pop-size 3000 --trajectories 4 --reps 2 --compare-reps 4 --outdir test   # quick test
  python m3_morris.py --parallel --cpus 16                                                      # full run
  python m3_morris.py --plot-only                                                               # redo analysis/plots

Install:  pip install covasim==4.0.2 scipy matplotlib pandas
"""

import argparse
import os
import time

import numpy as np
import pandas as pd
import covasim as cv
from scipy import stats

# ----------------------------------------------------------------------------
# Parameters of the sensitivity analysis
# ----------------------------------------------------------------------------
# name: (label, low, high, expected impact on deaths, covasim default)
PARAMS = {
    'beta':            ('transmission probability beta',          0.008, 0.024, 'strong',   0.016),
    'rel_death_prob':  ('relative probability of death',          0.5,   1.5,   'strong',   1.0),
    'rel_severe_prob': ('relative probability of severe disease', 0.5,   1.5,   'medium',   1.0),
    'asymp_factor':    ('relative infectiousness, asymptomatic',  0.5,   1.0,   'medium',   1.0),
    'exp2inf_mean':    ('mean time exposed -> infectious (days)', 3.0,   6.0,   'small?',   4.5),
    'pop_infected':    ('initially infected agents',              10,    40,    'small',    20),
}


def make_sim(values, args, seed, interventions=None, label=None):
    """Build a Covasim simulation for a dict of parameter values."""
    dur = cv.make_pars()['dur']  # full default dict (a partial dict would replace all other durations)
    pars = dict(
        pop_size=args.pop_size,
        pop_type='hybrid',
        start_day='2020-03-01',
        n_days=args.n_days,
        rand_seed=seed,
        verbose=0,
        pop_infected=20,
    )
    for name, val in values.items():
        if name == 'exp2inf_mean':
            dur['exp2inf']['par1'] = float(val)
        elif name == 'pop_infected':
            pars['pop_infected'] = int(round(val))
        else:
            pars[name] = float(val)
    pars['dur'] = dur
    return cv.Sim(pars, interventions=interventions or [], label=label)


def run_sims(sims, args, chunk=400):
    """Run simulations (in chunks, parallel if requested); keep the seeds we set."""
    deaths, infections, times = [], [], []
    for i in range(0, len(sims), chunk):
        part = sims[i:i + chunk]
        msim = cv.MultiSim(part, reseed=False)
        msim.run(parallel=args.parallel, n_cpus=args.cpus, keep_people=False, verbose=0)
        for s in msim.sims:
            deaths.append(s.results['cum_deaths'].values[-1])
            infections.append(s.results['cum_infections'].values[-1])
            times.append(s.elapsed)
        print(f'    {min(i + chunk, len(sims))}/{len(sims)} simulations done', flush=True)
    return np.array(deaths), np.array(infections), np.array(times)


# ----------------------------------------------------------------------------
# Method of Morris (own implementation)
# ----------------------------------------------------------------------------

def morris_design(k, r, p, rng):
    """Generate r trajectories with k+1 points each in the unit cube [0,1]^k.

    The parameter space is a grid with p levels per parameter; each step changes one
    parameter by +-delta, delta = p / (2 (p-1)) (Morris 1991).
    Returns X (r, k+1, k), order (r, k) = parameter changed in each step,
    steps (r, k) = signed change (in unit space) of that parameter.
    """
    levels = np.arange(p) / (p - 1)
    delta = p / (2.0 * (p - 1))
    X = np.zeros((r, k + 1, k))
    order = np.zeros((r, k), dtype=int)
    steps = np.zeros((r, k))
    for t in range(r):
        x = rng.choice(levels, size=k)
        X[t, 0] = x
        order[t] = rng.permutation(k)
        for j, i in enumerate(order[t]):
            up = x[i] + delta <= 1 + 1e-9
            down = x[i] - delta >= -1e-9
            if up and down:
                sign = rng.choice([-1.0, 1.0])
            else:
                sign = 1.0 if up else -1.0
            x = x.copy()
            x[i] += sign * delta
            steps[t, j] = sign * delta
            X[t, j + 1] = x
    return X, order, steps


def elementary_effects(Y, order, steps, k):
    """Y: (r, k+1) model output at the trajectory points. Returns EE (r, k)."""
    r = Y.shape[0]
    EE = np.zeros((r, k))
    for t in range(r):
        for j, i in enumerate(order[t]):
            EE[t, i] = (Y[t, j + 1] - Y[t, j]) / steps[t, j]
    return EE


def morris_indices(EE, n_boot=2000, conf=0.90, rng=None):
    """mu, mu*, sigma and a bootstrap confidence interval for mu*."""
    rng = rng or np.random.default_rng(0)
    r = EE.shape[0]
    mu = EE.mean(axis=0)
    mu_star = np.abs(EE).mean(axis=0)
    sigma = EE.std(axis=0, ddof=1)
    boots = np.array([np.abs(EE[rng.integers(0, r, r)]).mean(axis=0) for _ in range(n_boot)])
    lo = np.quantile(boots, (1 - conf) / 2, axis=0)
    hi = np.quantile(boots, 1 - (1 - conf) / 2, axis=0)
    return mu, mu_star, sigma, lo, hi


def run_morris(args, names):
    k = len(names)
    rng = np.random.default_rng(args.seed)
    X, order, steps = morris_design(k, args.trajectories, args.levels, rng)
    lows = np.array([PARAMS[n][1] for n in names])
    highs = np.array([PARAMS[n][2] for n in names])
    V = lows + X * (highs - lows)  # actual parameter values (r, k+1, k)

    n_points = args.trajectories * (k + 1)
    print(f'Morris design: {k} parameters, {args.trajectories} trajectories, {n_points} design points, '
          f'{args.reps} replications each = {n_points * args.reps} simulations', flush=True)

    sims = []
    for t in range(args.trajectories):
        for j in range(k + 1):
            values = dict(zip(names, V[t, j]))
            for rep in range(args.reps):
                # same seeds for all design points (common random numbers)
                sims.append(make_sim(values, args, seed=args.seed + rep))

    t0 = time.perf_counter()
    deaths, infections, times = run_sims(sims, args)
    wall = time.perf_counter() - t0

    shape = (args.trajectories, k + 1, args.reps)
    return dict(names=np.array(names), X=X, V=V, order=order, steps=steps,
                deaths=deaths.reshape(shape), infections=infections.reshape(shape),
                run_times=times, wall=np.array(wall), pop_size=np.array(args.pop_size))


def analyse_morris(res, args):
    names = list(res['names'])
    k = len(names)
    Y = res['deaths'].mean(axis=2)  # mean over replications -> (r, k+1)
    EE = elementary_effects(Y, res['order'], res['steps'], k)
    mu, mu_star, sigma, lo, hi = morris_indices(EE)
    df = pd.DataFrame(dict(
        parameter=names,
        label=[PARAMS[n][0] for n in names],
        low=[PARAMS[n][1] for n in names],
        high=[PARAMS[n][2] for n in names],
        expected=[PARAMS[n][3] for n in names],
        mu=mu, mu_star=mu_star, mu_star_lo90=lo, mu_star_hi90=hi, sigma=sigma,
        sigma_over_mu_star=sigma / np.where(mu_star > 0, mu_star, np.nan),
    )).sort_values('mu_star', ascending=False)
    df.to_csv(os.path.join(args.outdir, 'morris_indices.csv'), index=False)
    np.savetxt(os.path.join(args.outdir, 'morris_elementary_effects.csv'), EE, delimiter=',',
               header=','.join(names), comments='')

    # latex table
    lines = [r'\begin{tabular}{@{}lrrrr@{}}', r'\toprule',
             r'Parameter & $\mu^*$ & 90\,\% CI of $\mu^*$ & $\sigma$ & $\mu$\\', r'\midrule']
    for _, row in df.iterrows():
        nm = row['parameter'].replace('_', r'\_')
        lines.append(f"\\texttt{{{nm}}} & {row['mu_star']:.0f} & [{row['mu_star_lo90']:.0f}, {row['mu_star_hi90']:.0f}] & "
                     f"{row['sigma']:.0f} & {row['mu']:.0f}\\\\")
    lines += [r'\bottomrule', r'\end{tabular}']
    with open(os.path.join(args.outdir, 'morris_table.tex'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    return df, EE


def plot_morris(df, args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    # Morris plot: mu* vs sigma
    ax = axes[0]
    ax.scatter(df['mu_star'], df['sigma'], s=40, color='C0')
    for _, row in df.iterrows():
        ax.annotate(row['parameter'], (row['mu_star'], row['sigma']), textcoords='offset points',
                    xytext=(5, 4), fontsize=8)
    lim = max(df['mu_star'].max(), df['sigma'].max()) * 1.05
    ax.plot([0, lim], [0, lim], 'k:', lw=0.8, label=r'$\sigma=\mu^*$')
    ax.plot([0, lim], [0, 0.5 * lim], 'k--', lw=0.6, label=r'$\sigma=0.5\,\mu^*$')
    ax.set_xlabel(r'$\mu^*$ (mean absolute elementary effect on deaths)')
    ax.set_ylabel(r'$\sigma$ (standard deviation of elementary effects)')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    # bar chart with confidence interval
    ax = axes[1]
    d = df.iloc[::-1]
    err = [d['mu_star'] - d['mu_star_lo90'], d['mu_star_hi90'] - d['mu_star']]
    ax.barh(d['parameter'], d['mu_star'], xerr=err, color='C0', alpha=0.8, capsize=3)
    ax.set_xlabel(r'$\mu^*$ with 90 % bootstrap interval')
    ax.grid(alpha=0.3, axis='x')
    fig.suptitle(f'Morris screening, output: cumulative deaths '
                 f'({args.trajectories} trajectories, {args.reps} replications per point, {args.pop_size:,} agents)',
                 fontsize=10)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(args.outdir, f'morris_plot.{ext}'), dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Part B: lethality vs contagiousness
# ----------------------------------------------------------------------------

def variant_scenarios(factor):
    return {
        'baseline':       ('Original virus',                       dict()),
        'contagious':     (f'Contagiousness x{factor}',            dict(beta=0.016 * factor)),
        'lethal':         (f'Lethality x{factor}',                 dict(rel_death_prob=factor)),
        'both':           (f'Both x{factor}',                      dict(beta=0.016 * factor, rel_death_prob=factor)),
    }


def run_compare(args):
    scen = variant_scenarios(args.factor)
    contexts = {'none': ('No interventions', lambda: []),
                'dist': ('Distancing -40 % from day 30', lambda: [cv.change_beta(days=30, changes=0.6)])}
    out = {}
    t0 = time.perf_counter()
    for cname, (clabel, make_iv) in contexts.items():
        for sname, (slabel, values) in scen.items():
            print(f'  compare: {cname} / {sname}', flush=True)
            sims = [make_sim(values, args, seed=args.seed + rep, interventions=make_iv()) for rep in range(args.compare_reps)]
            msim = cv.MultiSim(sims, reseed=False)
            msim.run(parallel=args.parallel, n_cpus=args.cpus, keep_people=False, verbose=0)
            out[f'{cname}__{sname}__cum_deaths'] = np.array([s.results['cum_deaths'].values for s in msim.sims])
            out[f'{cname}__{sname}__cum_infections'] = np.array([s.results['cum_infections'].values for s in msim.sims])
    out['compare_wall'] = np.array(time.perf_counter() - t0)
    out['factor'] = np.array(args.factor)
    return out


def mean_ci(arr, conf=0.90):
    n = arr.shape[0]
    mean = arr.mean(axis=0)
    h = stats.t.ppf(0.5 + conf / 2, n - 1) * arr.std(axis=0, ddof=1) / np.sqrt(n)
    return mean, mean - h, mean + h


def analyse_compare(cmp, args):
    scen = variant_scenarios(args.factor)
    ctx_labels = {'none': 'No interventions', 'dist': 'Distancing -40 % from day 30'}
    rows = []
    for c in ctx_labels:
        base_d = cmp[f'{c}__baseline__cum_deaths'][:, -1].mean()
        for s, (slabel, _) in scen.items():
            d = cmp[f'{c}__{s}__cum_deaths'][:, -1]
            i = cmp[f'{c}__{s}__cum_infections'][:, -1]
            n = len(d)
            h = lambda x: stats.t.ppf(0.95, n - 1) * x.std(ddof=1) / np.sqrt(n)
            rows.append(dict(context=ctx_labels[c], scenario=slabel,
                             deaths_mean=d.mean(), deaths_ci=h(d),
                             infections_mean=i.mean(), infections_ci=h(i),
                             deaths_vs_baseline=d.mean() / base_d))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.outdir, 'compare_summary.csv'), index=False)

    lines = [r'\begin{tabular}{@{}llrrr@{}}', r'\toprule',
             r'Context & Scenario & Deaths & Infections & Deaths vs.\ baseline\\', r'\midrule']
    for _, row in df.iterrows():
        lines.append(f"{row['context']} & {row['scenario'].replace('x', '$\\times$')} & "
                     f"{row['deaths_mean']:.0f}$\\pm${row['deaths_ci']:.0f} & "
                     f"{row['infections_mean']:.0f}$\\pm${row['infections_ci']:.0f} & "
                     f"{row['deaths_vs_baseline']:.2f}\\\\")
    lines += [r'\bottomrule', r'\end{tabular}']
    with open(os.path.join(args.outdir, 'compare_table.tex'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    return df


def plot_compare(cmp, args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    scen = variant_scenarios(args.factor)
    ctx_labels = {'none': 'No interventions', 'dist': 'Distancing -40 % from day 30'}
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for row, key in enumerate(('cum_deaths', 'cum_infections')):
        for col, c in enumerate(ctx_labels):
            ax = axes[row, col]
            for i, (s, (slabel, _)) in enumerate(scen.items()):
                arr = cmp[f'{c}__{s}__{key}']
                mean, lo, hi = mean_ci(arr)
                days = np.arange(arr.shape[1])
                ax.plot(days, mean, color=f'C{i}', lw=1.5, label=slabel)
                ax.fill_between(days, lo, hi, color=f'C{i}', alpha=0.25, lw=0)
            ax.set_title(ctx_labels[c], fontsize=9)
            ax.set_xlabel('Day')
            ax.set_ylabel('Cumulative deaths' if key == 'cum_deaths' else 'Cumulative infections')
            ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    n = cmp['none__baseline__cum_deaths'].shape[0]
    fig.suptitle(f'Higher lethality vs higher contagiousness (factor {args.factor}); '
                 f'mean of {n} runs with 90 % confidence band', fontsize=10)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(args.outdir, f'compare_plot.{ext}'), dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pop-size', type=int, default=20000, help='number of agents')
    ap.add_argument('--n-days', type=int, default=150, help='simulation length in days')
    ap.add_argument('--trajectories', type=int, default=20, help='Morris trajectories r')
    ap.add_argument('--levels', type=int, default=4, help='number of grid levels p (even)')
    ap.add_argument('--reps', type=int, default=10, help='replications per Morris design point')
    ap.add_argument('--compare-reps', type=int, default=20, help='replications per scenario in part B (>= 20)')
    ap.add_argument('--factor', type=float, default=1.5, help='increase factor for lethality / contagiousness')
    ap.add_argument('--params', nargs='*', default=list(PARAMS), help='parameters to include in part A')
    ap.add_argument('--seed', type=int, default=1, help='base random seed')
    ap.add_argument('--parallel', action='store_true', help='run simulations in parallel')
    ap.add_argument('--cpus', type=int, default=None, help='number of CPU cores when --parallel')
    ap.add_argument('--outdir', default='m3_results', help='output directory')
    ap.add_argument('--skip-compare', action='store_true', help='skip part B')
    ap.add_argument('--plot-only', action='store_true', help='re-analyse and re-plot saved results')
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    print(f'Covasim {cv.__version__}; {args.pop_size:,} agents, {args.n_days} days, parallel={args.parallel}')
    raw_m = os.path.join(args.outdir, 'morris_raw.npz')
    raw_c = os.path.join(args.outdir, 'compare_raw.npz')

    t_total = time.perf_counter()
    # Part A
    if args.plot_only:
        res = dict(np.load(raw_m, allow_pickle=True))
        # take the settings from the saved results, not from the command line
        args.pop_size = int(res['pop_size'])
        args.trajectories, args.reps = res['deaths'].shape[0], res['deaths'].shape[2]
    else:
        print('Part A: Method of Morris')
        res = run_morris(args, args.params)
        np.savez_compressed(raw_m, **res)
    df, EE = analyse_morris(res, args)
    plot_morris(df, args)
    pd.set_option('display.width', 200)
    print(df[['parameter', 'expected', 'mu', 'mu_star', 'mu_star_lo90', 'mu_star_hi90', 'sigma']].round(1).to_string(index=False))

    # Part B
    if not args.skip_compare:
        if args.plot_only:
            cmp = dict(np.load(raw_c))
            args.factor = float(cmp['factor'])
        else:
            print('Part B: lethality vs contagiousness')
            cmp = run_compare(args)
            np.savez_compressed(raw_c, **cmp)
        dfc = analyse_compare(cmp, args)
        plot_compare(cmp, args)
        print(dfc.round(2).to_string(index=False))

    total = time.perf_counter() - t_total
    if not args.plot_only:
        rt = res['run_times']
        with open(os.path.join(args.outdir, 'timing.txt'), 'w') as f:
            f.write(f'Total time: {total:.1f} s\n')
            f.write(f'Morris simulations: {rt.size}, wall-clock {float(res["wall"]):.1f} s, '
                    f'mean run time {rt.mean():.2f} s\n')
            if not args.skip_compare:
                f.write(f'Comparison: wall-clock {float(cmp["compare_wall"]):.1f} s\n')
        print(f'Total time: {total:.1f} s')
    print(f'Outputs written to {args.outdir}/')


if __name__ == '__main__':
    main()
