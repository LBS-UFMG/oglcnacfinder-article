# %%
import os

import numpy as np
import pandas as pd

os.chdir(os.environ.get('OGLCNACFINDER_DATA', '.'))

# ---------------------------------------------------------------------------
# Top-k hit rate by the size of a protein and by how much of it is already known (reviewer 2,
# point 2). The hit rate of a protein rises with the number of sites it carries and falls
# with the number of serines and threonines it offers, so the rate of a set mixes those two
# things. This notebook keeps them apart: every protein is counted with the number of sites
# reported for it and the number of candidates it carries, and any grouping of either is read
# afterwards from the same per protein table.
#   Two conventions are carried side by side. The first is the one of the manuscript, where a
# serine or threonine of a modified protein with no localised site is left out of the ranking
# altogether. The second is what a user of the web server gets, where such a residue is
# ranked with the rest, can take a place among the first k and can never count as a hit, its
# state being unknown. The difference between the two is the price of that ignorance.
#   This cell only gathers the inputs and says what is missing: the masked residues of the
# test set carry no score, since notebook 05 scored the test split without them.
# ---------------------------------------------------------------------------
OUT_DIR = 'data_processed/topk_stratification'
EXT_DIR = 'data_processed/external_validation'
POOLED = 'All studies pooled'
os.makedirs(OUT_DIR, exist_ok=True)

sites = pd.read_parquet('data_processed/embeddings/sites.parquet')
test_scores = pd.read_parquet('data_processed/final_model/test_scores.parquet')
labels = pd.read_parquet(f'{EXT_DIR}/labels_and_scores.parquet')
overlap = pd.read_parquet(f'{EXT_DIR}/protein_overlap.parquet').set_index('seq_id')
homolog = (overlap['same_protein'] | overlap['homolog_30']).astype(bool)

test_sites = sites[sites['split'] == 'test']
scored_test = set(map(tuple, test_scores[['protein_id', 'position']].to_numpy()))
missing = test_sites[~test_sites.set_index(['protein_id', 'position']).index.isin(scored_test)]
print(f'test split: {len(test_sites):,} S/T on {test_sites["protein_id"].nunique():,} proteins, '
      f'{len(test_scores):,} of them scored, {len(missing):,} not scored '
      f'({", ".join(sorted(missing["label"].unique()))})')

pooled = labels[labels['unit'] == POOLED]
print(f'external studies pooled: {len(pooled):,} S/T on {pooled["seq_id"].nunique():,} proteins, '
      f'{int(pooled["probability"].notna().sum()):,} of them scored, '
      f'{int((pooled["label"] == "masked").sum()):,} masked')

# How many proteins carry a site, which are the ones the hit rate is measured on
print('\nproteins with at least one reported site, and what they offer')
rows = []
for name, frame, protein, label in [('test split', test_sites, 'protein_id', 'label'),
                                    ('external studies pooled', pooled, 'seq_id', 'label')]:
    with_site = frame[frame[protein].isin(
        frame.loc[frame[label] == 'positive', protein].unique())]
    by_protein = with_site.groupby(protein, observed=True)[label].agg(
        positives=lambda v: int((v == 'positive').sum()),
        masked=lambda v: int((v == 'masked').sum()), candidates='size')
    rows.append({'set': name, 'proteins': len(by_protein),
                 'median positives': by_protein['positives'].median(),
                 'median S/T, masked included': by_protein['candidates'].median(),
                 'median S/T, masked excluded':
                     (by_protein['candidates'] - by_protein['masked']).median(),
                 'proteins with a masked S/T': int((by_protein['masked'] > 0).sum()),
                 'largest number of positives': int(by_protein['positives'].max()),
                 'largest number of S/T': int(by_protein['candidates'].max())})
print(pd.DataFrame(rows).to_string(index=False, float_format='{:.1f}'.format))

# %%
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm.auto import tqdm

# ---------------------------------------------------------------------------
# The masked residues of the test split, scored (reviewer 2, point 2). Notebook 05 scored the
# test split without them, since they are excluded from every measure of performance, and
# notebook 14 kept that exclusion. A user of the web server submits a sequence and gets every
# serine and threonine ranked, so the second convention of this notebook needs their scores.
#   The features are the ones notebook 02 wrote, the classifier and the calibration are the
# ones of the final model, and the whole test split is scored here rather than the masked part
# alone, so that the residues already scored by notebook 05 serve as the check: their logits
# must come out the same.
# ---------------------------------------------------------------------------
FINAL_DIR, FEAT_DIR = 'data_processed/final_model', 'data_processed/features'
ROWS = 50000                                            # sites scored per step

final = torch.load(f'{FINAL_DIR}/final_model.pt', map_location='cpu')
assert final['plm'] == 'ESM2-150M' and final['window'] == 'pm20'
clf = nn.Sequential(nn.Linear(len(final['mean']), final['config']['hidden']), nn.ReLU(),
                    nn.Dropout(final['config']['dropout']),
                    nn.Linear(final['config']['hidden'], 1))
clf.load_state_dict(final['state'])
clf = clf.eval()
PLATT_A, PLATT_B = final['platt']['a'], final['platt']['b']

assert json.load(open(f'{FEAT_DIR}/{final["plm"]}/features.json'))['shape'][0] == len(sites)
target = np.load(f'{FEAT_DIR}/{final["plm"]}/target.npy', mmap_mode='r')
window_mean = np.load(f'{FEAT_DIR}/{final["plm"]}/mean_{final["window"]}.npy', mmap_mode='r')

where = np.flatnonzero((sites['split'] == 'test').to_numpy())
logit = np.empty(len(where), dtype=np.float32)
with torch.no_grad():
    for first in tqdm(range(0, len(where), ROWS), desc='scoring the test split'):
        rows = where[first:first + ROWS]
        features = torch.from_numpy(np.concatenate([np.asarray(target[rows]),
                                                    np.asarray(window_mean[rows])], axis=1))
        logit[first:first + ROWS] = clf((features - final['mean'])
                                        / final['std']).squeeze(1).numpy()

scored = sites.iloc[where][['protein_id', 'position', 'residue', 'label']].reset_index(drop=True)
scored['logit'] = logit
# float64 in the calibration, as in notebook 05
scored['probability'] = 1 / (1 + np.exp(-(PLATT_A * scored['logit'].astype(np.float64) + PLATT_B)))

check = scored.merge(test_scores[['protein_id', 'position', 'logit', 'probability']],
                     on=['protein_id', 'position'], suffixes=('', ' stored'))
assert len(check) == len(test_scores), 'a stored test site was not scored again'
difference = np.abs(check['logit'] - check['logit stored']).max()
print(f'{len(check):,} sites already scored by notebook 05 came out the same, '
      f'largest difference {difference:.1e}')
assert difference < 1e-4

scored.to_parquet(f'{FINAL_DIR}/test_split_scores.parquet', index=False)
print(f'{len(scored):,} S/T of the test split scored, '
      f'{int((scored["label"] == "masked").sum()):,} of them masked, written to '
      f'{FINAL_DIR}/test_split_scores.parquet')

# %%
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

# ---------------------------------------------------------------------------
# One row per protein, in both conventions (reviewer 2, point 2). A protein with at least one
# reported site carries the number of sites reported for it, the number of candidates it
# offers and, for each k, the probability that at least one of its sites is among the k
# highest ranked candidates. Ties at the k-th score are broken at random and the expectation
# over every order of the tied candidates is computed exactly, as in notebook 12.
#   Convention 'localised only': a serine or threonine of a modified protein with no localised
# site is left out of the ranking and out of the count, as in the manuscript.
#   Convention 'every candidate': it is ranked with the rest and counted, and can never be a
# hit, its state being unknown. This is what the web server gives a user.
#   Nothing is averaged here. The strata, the random baselines and the intervals are read off
# this table in the cells below, which is what lets any grouping be tried without scoring
# anything again.
# ---------------------------------------------------------------------------
K_VALUES = list(range(1, 21))

def p_none(n, m, r):
    """Probability that r candidates drawn without replacement from n, m of them reported,
    contain no reported site."""
    p = 1.0
    for i in range(r):
        p *= (n - m - i) / (n - i)
        if p <= 0:
            return 0.0
    return p

def hits_of(score, reported):
    """Expected hit at each k, the candidates sorted once rather than once per k."""
    order = np.argsort(-score, kind='stable')
    score, reported = score[order], reported[order]
    found = np.concatenate([[0], np.cumsum(reported)])
    out = []
    for k in K_VALUES:
        place = min(k, len(score))
        threshold = score[place - 1]
        above = int(np.searchsorted(-score, -threshold, side='left'))
        tied = int(np.searchsorted(-score, -threshold, side='right')) - above
        if found[above] > 0:
            out.append(1.0)
            continue
        tied_reported = int(found[above + tied] - found[above])
        out.append(1.0 - p_none(tied, tied_reported, place - above))
    return out

def per_protein(frame, protein, name, convention):
    """Every protein of the set that carries a reported site, in one convention."""
    rows = []
    for protein_id, part in tqdm(frame.groupby(protein, observed=True, sort=False),
                                 desc=f'{name}, {convention}', leave=False):
        reported = (part['label'] == 'positive').to_numpy()
        if not reported.any():
            continue
        rows.append({'set': name, 'convention': convention, 'protein': protein_id,
                     'positives': int(reported.sum()), 'candidates': len(reported),
                     'masked': int((part['label'] == 'masked').sum()),
                     **{f'hit@{k}': value
                        for k, value in zip(K_VALUES, hits_of(part['probability'].to_numpy(),
                                                              reported))}})
    return pd.DataFrame(rows)

# The sets: the test split, then each external unit with and without its homologous proteins
test_split = pd.read_parquet(f'{FINAL_DIR}/test_split_scores.parquet')
SETS = [('Test set', test_split, 'protein_id')]
for unit in labels['unit'].unique():
    part = labels[labels['unit'] == unit]
    SETS.append((f'{unit}, all proteins', part, 'seq_id'))
    SETS.append((f'{unit}, homologs removed',
                 part[~part['seq_id'].map(homolog).fillna(False).to_numpy(bool)], 'seq_id'))

tables = []
for name, frame, protein in SETS:
    tables.append(per_protein(frame[frame['label'] != 'masked'], protein, name,
                              'localised only'))
    tables.append(per_protein(frame, protein, name, 'every candidate'))
proteins = pd.concat(tables, ignore_index=True)
proteins.to_parquet(f'{OUT_DIR}/topk_per_protein.parquet', index=False)

# The same proteins must appear in both conventions, since masked residues change what is
# ranked and never whether a protein carries a site
counted = proteins.groupby(['set', 'convention'], observed=True)['protein'].nunique().unstack()
assert (counted['localised only'] == counted['every candidate']).all(), counted

print(f'{len(proteins):,} rows over {len(SETS)} sets and two conventions, '
      f'{proteins["protein"].nunique():,} distinct proteins')
summary = (proteins.groupby(['set', 'convention'], observed=True)
           .agg(proteins=('protein', 'size'), positives=('positives', 'median'),
                candidates=('candidates', 'median'), masked=('masked', 'sum'),
                **{'hit@10': ('hit@10', 'mean')}))
print(summary.to_string(float_format='{:.3f}'.format))

# %%
import numpy as np
import pandas as pd
from scipy.stats import hypergeom

# ---------------------------------------------------------------------------
# The tensor (reviewer 2, point 2). Every protein carries two numbers, how many sites are
# reported for it and how many candidates it offers, and twenty values, its expected hit at
# each k. Counting proteins and summing their hits over the pairs of those two numbers gives
# a tensor whose entry (i, j, k) holds the proteins with i reported sites and j candidates,
# and the hits they contribute at k. A hit rate is a ratio, so the two are kept apart: any
# margin is the sum of hits over the sum of proteins, and the full table, the table by
# reported sites and the table by candidates all come from the same arrays.
#   Each protein also carries what random choice would give it, k candidates drawn without
# replacement from its j, which is the baseline the reviewer asks for. It is averaged over
# the same groups as the observed rate, so every cell and every margin carries its own.
#   The axes are kept raw here. Grouping them is a decision of the cell below, which can be
# changed without touching anything computed here.
# ---------------------------------------------------------------------------
HITS = [f'hit@{k}' for k in K_VALUES]
RANDOM = [f'random@{k}' for k in K_VALUES]

for k, column in zip(K_VALUES, RANDOM):
    proteins[column] = 1 - hypergeom.pmf(0, proteins['candidates'], proteins['positives'],
                                         np.minimum(k, proteins['candidates']))
assert (proteins[RANDOM] >= 0).all().all() and (proteins[RANDOM] <= 1).all().all()
proteins.to_parquet(f'{OUT_DIR}/topk_per_protein.parquet', index=False)

# The tensor in long form: one row per set, convention, number of reported sites and number
# of candidates, with the proteins counted and their hits summed
tensor = (proteins.groupby(['set', 'convention', 'positives', 'candidates'], observed=True)
          .agg(proteins=('protein', 'size'),
               **{column: (column, 'sum') for column in HITS + RANDOM}).reset_index())
tensor.to_csv(f'{OUT_DIR}/topk_tensor.csv', index=False)
print(f'{len(tensor):,} filled cells of the tensor, over {proteins["set"].nunique()} sets '
      f'and two conventions')

def margin(over, name):
    """Sum the tensor over one of its two protein axes and turn the sums into rates."""
    kept = [column for column in ('positives', 'candidates') if column != over]
    summed = (tensor.groupby(['set', 'convention'] + kept, observed=True)
              [['proteins'] + HITS + RANDOM].sum().reset_index())
    for column in HITS + RANDOM:
        summed[column] = summed[column] / summed['proteins']
    summed.to_csv(f'{OUT_DIR}/topk_by_{name}.csv', index=False)
    return summed

by_positives = margin('candidates', 'positives')
by_candidates = margin('positives', 'candidates')

def dense(name, convention):
    """The tensor of one set as an array, for the sets small enough to look at whole."""
    part = tensor[(tensor['set'] == name) & (tensor['convention'] == convention)]
    shape = (int(part['positives'].max()) + 1, int(part['candidates'].max()) + 1, len(K_VALUES))
    hits, counted = np.zeros(shape), np.zeros(shape[:2])
    rows = (part['positives'].to_numpy(), part['candidates'].to_numpy())
    hits[rows] = part[HITS].to_numpy()
    counted[rows] = part['proteins'].to_numpy()
    return hits, counted

hits, counted = dense('Test set', 'localised only')
print(f'test set, localised only: tensor of {hits.shape}, {int(counted.sum()):,} proteins, '
      f'hit rate at k = 10 over the whole set '
      f'{hits[:, :, K_VALUES.index(10)].sum() / counted.sum():.3f}')

print('\nby the number of reported sites, test set, both conventions, at k = 10')
shown = by_positives[by_positives['set'] == 'Test set']
print(shown[['convention', 'positives', 'proteins', 'hit@10', 'random@10']].head(20).to_string(
    index=False, float_format='{:.3f}'.format))

# %%
import io
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm

# ---------------------------------------------------------------------------
# The strata, with their baselines and their intervals (reviewer 2, point 2). The axes of the
# tensor are grouped here, and only here: the reported sites by their number, 1, 2, 3 or
# more, as the reviewer counts them, and the candidates by the quartiles of each set, so that
# every stratum holds a quarter of its proteins and the boundaries are reported rather than
# chosen. Changing either grouping costs nothing but this cell.
#   A protein is the unit: the sites of one protein are ranked together and are not
# independent of each other, so a replicate resamples proteins and rebuilds the rates of
# every stratum, and the interval is the percentile interval of those replicates. The random
# baseline of a stratum is the mean over its proteins of what k candidates drawn without
# replacement would give, so it carries the same mixture of protein sizes as the stratum
# itself.
# ---------------------------------------------------------------------------
B, SEED, QUARTILES = 2000, 0, 4
POSITIVE_BINS, POSITIVE_LABELS = [1, 2, 3, np.inf], ['1', '2', '3 or more']
K_MAIN = 10
FIG_DIR = 'results/figures/topk_stratification'
SHOWN = ['Test set', 'All studies pooled, homologs removed', 'Lei 2025, homologs removed']
COLOURS = ['#2a78d6', '#d9730d', '#5b3a8e', '#8a8984']
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8,
                     'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8,
                     'lines.linewidth': 2, 'axes.linewidth': 2, 'xtick.major.width': 2,
                     'ytick.major.width': 2})

def quartile_labels(values):
    """Edges of the quartiles of a set, written as the labels of the strata."""
    edges = np.unique(np.quantile(values, np.linspace(0, 1, QUARTILES + 1)))
    edges[0], edges[-1] = edges[0] - 0.5, edges[-1] + 0.5
    # pd.cut leaves the lower edge open, so a stratum starts one candidate above it
    labels = [f'{int(np.ceil(edges[i] + 0.5)) if i == 0 else int(np.floor(edges[i])) + 1} to '
              f'{int(np.floor(edges[i + 1]))}' for i in range(len(edges) - 1)]
    return edges, labels

rows = []
for (name, convention), part in tqdm(proteins.groupby(['set', 'convention'], observed=True),
                                     desc='strata'):
    part = part.reset_index(drop=True)
    edges, labels = quartile_labels(part['candidates'].to_numpy())
    groupings = {
        'reported sites': pd.cut(part['positives'], POSITIVE_BINS, labels=POSITIVE_LABELS,
                                 right=False),
        'candidates': pd.cut(part['candidates'], edges, labels=labels)}
    hits = part[HITS].to_numpy()
    baseline = part[RANDOM].to_numpy()
    n_proteins = len(part)

    for grouping, cut in groupings.items():
        codes = cut.cat.codes.to_numpy()
        names = list(cut.cat.categories)
        groups = len(names)
        assert (codes >= 0).all(), 'a protein fell outside every stratum'

        index = (codes[:, None] * len(K_VALUES) + np.arange(len(K_VALUES))).ravel()
        generator = np.random.default_rng(SEED)
        draws = np.empty((B, groups, len(K_VALUES)))
        for replicate in range(B):
            times = np.bincount(generator.integers(0, n_proteins, n_proteins),
                                minlength=n_proteins).astype(np.float64)
            summed = np.bincount(index, weights=(times[:, None] * hits).ravel(),
                                 minlength=groups * len(K_VALUES)).reshape(groups, -1)
            counted = np.bincount(codes, weights=times, minlength=groups)[:, None]
            with np.errstate(invalid='ignore'):
                draws[replicate] = np.where(counted > 0, summed / np.maximum(counted, 1), np.nan)

        for place, label in enumerate(names):
            here = codes == place
            if not here.any():
                continue
            for column, (k, hit, random) in enumerate(zip(K_VALUES, HITS, RANDOM)):
                observed = hits[here, column].mean()
                expected = baseline[here, column].mean()
                rows.append({'set': name, 'convention': convention, 'grouping': grouping,
                             'stratum': label, 'proteins': int(here.sum()),
                             'median candidates': float(part.loc[here, 'candidates'].median()),
                             'k': k, 'hit rate': observed,
                             'ci low': np.nanpercentile(draws[:, place, column], 2.5),
                             'ci high': np.nanpercentile(draws[:, place, column], 97.5),
                             'random': expected, 'enrichment': observed / expected})

stratified = pd.DataFrame(rows)
stratified.to_csv(f'{OUT_DIR}/topk_stratified.csv', index=False)
print(f'{len(stratified):,} rows: {stratified["set"].nunique()} sets, two conventions, '
      f'two groupings, {len(K_VALUES)} values of k')

def save_figure(fig, name):
    """PDF (vector, for the LaTeX manuscript) and RGB TIFF at 300 dpi (production format)."""
    assert abs(fig.get_size_inches()[0] * 25.4 - 180) < 1e-6
    fig.savefig(f'{FIG_DIR}/{name}.pdf')
    buffer = io.BytesIO()
    fig.savefig(buffer, format='png', dpi=300)
    Image.open(buffer).convert('RGB').save(f'{FIG_DIR}/{name}.tif', dpi=(300, 300))

CONVENTIONS = ['localised only', 'every candidate']
for name in SHOWN:
    if name not in set(stratified['set']):
        print(f'{name} is not among the sets')
        continue
    fig, axes = plt.subplots(2, 2, figsize=(180 / 25.4, 150 / 25.4), layout='constrained',
                             sharey=True)
    for row, grouping in enumerate(['reported sites', 'candidates']):
        for column, convention in enumerate(CONVENTIONS):
            ax = axes[row, column]
            part = stratified[(stratified['set'] == name)
                              & (stratified['grouping'] == grouping)
                              & (stratified['convention'] == convention)]
            for colour, (label, line) in zip(COLOURS, part.groupby('stratum', observed=True,
                                                                   sort=False)):
                line = line.sort_values('k')
                ax.plot(line['k'], line['hit rate'], color=colour,
                        label=f'{label} ({int(line["proteins"].iloc[0]):,})')
                ax.fill_between(line['k'], line['ci low'], line['ci high'], color=colour,
                                alpha=0.2, linewidth=0)
                ax.plot(line['k'], line['random'], color=colour, linestyle=':', linewidth=1.5)
            ax.axvline(K_MAIN, color='#c8c7c2', linewidth=1, zorder=0)
            ax.set_title(f'({"ABCD"[2 * row + column]}) by {grouping}, {convention}', loc='left')
            ax.set_xticks(range(0, 21, 5))
            ax.set_ylim(0, 1)
            ax.legend(frameon=False, loc='lower right', title=f'{grouping} (proteins)',
                      title_fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel('k')
    for ax in axes[:, 0]:
        ax.set_ylabel('share of proteins with a site among the top k')
    fig.suptitle(f'{name}: dotted lines are k candidates drawn at random', x=0.01, ha='left',
                 fontsize=8)
    save_figure(fig, f'figure_topk_{name.split(",")[0].replace(" ", "_").lower()}')
    plt.show()

print(f'\nat k = {K_MAIN}')
shown = stratified[(stratified['k'] == K_MAIN) & stratified['set'].isin(SHOWN)]
print(shown[['set', 'convention', 'grouping', 'stratum', 'proteins', 'median candidates',
             'hit rate', 'ci low', 'ci high', 'random', 'enrichment']].to_string(
    index=False, float_format='{:.3f}'.format))
