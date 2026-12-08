'''
Helper functions for analysing sequence evolution in a finished sim, and for building a contact network with a
chosen degree distribution.

Rebuild each infection's genome from the infection log, count who carried each mutation, and track how common
each mutation was in the infectious pool over time. Requires pars['evo_pars']['enable'] = True and a sim run
with evo_pars['store_infection_log'] = True.
'''

import numpy as np
import pandas as pd

from .base import Layer
from .sequence_evolution import _apply_branch_mutations
from .inference import sim_mutation_name

__all__ = ['infection_table', 'mutation_carriers', 'mutation_prevalence', 'set_contacts']


def set_contacts(sim, k=20, degree='constant', layer='a', seed=None):
    """Replace one contact layer with a network of a chosen degree distribution.

    Both choices place the same number of edges (pop_size * k / 2), so the mean number of contacts is k either
    way and only the spread differs. Covasim's own network draws each agent's degree from a Poisson, so
    degree='poisson' reproduces the default behaviour and degree='constant' is the homogeneous comparison.

    Call it after sim.initialize() and before sim.run(). For MultiSim, call it from an intervention guarded by
    `if sim.t == 0`, so every replicate builds its own network from its own seed.

    Args:
        sim (Sim):      an initialized sim
        k (int):        mean number of contacts per agent; pop_size * k must be even when degree='constant'
        degree (str):   'constant' gives every agent exactly k contacts (a random k-regular graph);
                        'poisson' places the edges uniformly at random, giving Poisson-distributed degrees
        layer (str):    which contact layer to replace
        seed (int):     seed for the graph; None uses the sim's rand_seed

    Returns:
        the sim, with sim.people.contacts[layer] replaced
    """
    import networkx as nx   # optional dependency, imported here as elsewhere in Covasim

    n = int(sim['pop_size'])
    if seed is None:
        seed = sim['rand_seed']
    seed = int(seed)   # MultiSim increments rand_seed into a numpy int, which networkx will not accept

    if degree == 'constant':
        if (n * k) % 2:
            raise ValueError(f'pop_size * k must be even for a {k}-regular graph, but got {n} * {k}')
        graph = nx.random_regular_graph(d=k, n=n, seed=seed)
    elif degree == 'poisson':
        graph = nx.gnm_random_graph(n=n, m=int(n * k / 2), seed=seed)
    else:
        raise ValueError(f"degree must be 'constant' or 'poisson', not {degree}")

    p1, p2 = np.array(graph.edges()).T
    sim.people.contacts[layer] = Layer(p1=p1, p2=p2, beta=np.ones(len(p1)), label=layer)
    return sim


def infection_table(sim):
    """One row per infection: 'event', 'target', 'day' (infection day), 'infectious_start' (first day infectious),
    'infectious_end' (recovery/death day; n_days+1 if still infectious), 'mutations' (frozenset of names vs. Hu-1),
    'n_mutations' and 'genome_fitness' (sum of log-fitness).

    Dates come from each infection_log entry, not people.date_*, which only keep an agent's latest infection.
    The agent is infectious on days infectious_start <= d < infectious_end, matching sim.results['n_infectious']."""
    tracker = sim.sequence_tracker
    # The fitness table may be attached for transmission (tracker.fitness_model), for mutation acceptance only
    # (tracker.model.fitness_model, when evo_pars['fitness_model'] is None), or not at all
    fitness = tracker.fitness_model or getattr(tracker.model, 'fitness_model', None)
    lookup  = fitness.lookup if fitness is not None else {}   # no table: every mutation scores 0
    ref     = tracker.reference
    people  = sim.people
    n_days  = sim['n_days']
    carried = {}   # agent -> mutation set (site, ref_nt, alt_nt) of their latest infection
    rows    = []
    for entry in people.infection_log:
        source, target, day = entry['source'], int(entry['target']), float(entry['date'])
        parent = carried.get(int(source), frozenset()) if source is not None else frozenset()
        muts   = _apply_branch_mutations(parent, entry.get('branch_mutations', []), ref)
        carried[target] = muts
        start = max(entry['date_infectious'], day + 1)   # state is updated at the start of each day, so never the infection day
        end   = np.nanmin([entry['date_recovered'], entry['date_dead'], n_days + 1])
        rows.append(dict(event=f'{target}_{day:g}', target=target, day=day, infectious_start=float(start), infectious_end=float(end),
                         mutations=frozenset(sim_mutation_name(s, r, a) for s, r, a in muts),
                         n_mutations=len(muts),
                         genome_fitness=sum(lookup.get((s + 1, a), 0.0) for s, _r, a in muts)))
    return pd.DataFrame(rows)


def mutation_carriers(infections):
    """Number of distinct people who ever carried each mutation (an agent infected twice with it counts once),
    sorted from most to fewest carriers; ties are broken by genome site.

    Args:
        infections (DataFrame): output of infection_table()

    Returns:
        Series indexed by mutation name, values = number of people carrying it
    """
    pairs = pd.DataFrame([(m, target) for target, muts in zip(infections['target'], infections['mutations']) for m in muts],
                         columns=['mutation', 'target'])
    counts = pairs.groupby('mutation')['target'].nunique().rename('n_people').reset_index()
    counts['site'] = counts['mutation'].str[1:-1].astype(int)
    counts = counts.sort_values(['n_people', 'site'], ascending=[False, True])
    return counts.set_index('mutation')['n_people']


def mutation_prevalence(infections, n_days, mutations=None, top=5):
    """Daily share of the infectious pool carrying each mutation:
    (n infectious agents carrying it) / (n infectious agents).

    Args:
        infections (DataFrame): output of infection_table()
        n_days (int): last day
        mutations (list): mutations to track
        top (int): top n mutations when `mutations` is None, rank by number of times they appear in the transmission (reinfection will be counted twice)

    Returns:
        DataFrame indexed by day, one column per mutation (share of infectious agents), plus 'n_active'
        (size of the infectious pool; equals sim.results['n_infectious'])
    """
    if mutations is None:
        mutations = list(mutation_carriers(infections).index[:top])
    days   = np.arange(n_days + 1)
    active = (infections['infectious_start'].values[None, :] <= days[:, None]) & (days[:, None] < infections['infectious_end'].values[None, :])
    n_active = active.sum(axis=1)
    # Build every column first and make the frame once: adding them one at a time fragments the frame, which
    # pandas warns about and which is slow when there are thousands of mutations
    columns = {}
    for m in mutations:
        has = infections['mutations'].apply(lambda muts: m in muts).values
        columns[m] = np.where(n_active > 0, (active & has[None, :]).sum(axis=1) / np.maximum(n_active, 1), np.nan)
    columns['n_active'] = n_active
    return pd.DataFrame(columns, index=pd.Index(days, name='day'))
