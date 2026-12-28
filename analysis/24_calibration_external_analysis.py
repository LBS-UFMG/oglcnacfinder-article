# %%
import os

import numpy as np
import pandas as pd

os.chdir(os.environ.get('OGLCNACFINDER_DATA', '.'))

# ---------------------------------------------------------------------------
# What the calibrated score means outside the dataset it was calibrated on (reviewer 2,
# point 3). The calibration of the final model was fitted on the validation split, whose
# proteins all carry at least one reported site and whose other serines and threonines are
# counted as negatives although they were never shown to be unmodified. A score is therefore
# a probability under that convention, not a probability of being modified, and the observed
# rate in a bin is a lower bound. This notebook measures that rate on the external studies,
# where the proteins, the enrichment chemistry and the localisation differ from the ones the
# calibration saw, with and without the proteins that resemble the ones the model was fitted
# on.
#   This cell gathers the sets and counts what falls above the two thresholds the review
# names: the operating cut-off of the model and the one the web server uses to mark a residue
# as a candidate. A bin can only say something where it holds residues, so these counts
# decide what the cells below can report.
# ---------------------------------------------------------------------------
OUT_DIR = 'data_processed/calibration_external'
EXT_DIR = 'data_processed/external_validation'
FINAL_DIR = 'data_processed/final_model'
POOLED = 'All studies pooled'
os.makedirs(OUT_DIR, exist_ok=True)

CUTOFF, CANDIDATE = 0.0821, 0.16                               # as reported in the manuscript

labels = pd.read_parquet(f'{EXT_DIR}/labels_and_scores.parquet')
overlap = pd.read_parquet(f'{EXT_DIR}/protein_overlap.parquet').set_index('seq_id')
homolog = (overlap['same_protein'] | overlap['homolog_30']).astype(bool)
test_split = pd.read_parquet(f'{FINAL_DIR}/test_split_scores.parquet').rename(
    columns={'protein_id': 'seq_id'})

# One frame per set, masked residues left out: their state is unknown, so they can be
# neither a success nor a failure of the calibration
SETS = [('Test set', test_split)]
for unit in labels['unit'].unique():
    part = labels[labels['unit'] == unit]
    SETS.append((f'{unit}, all proteins', part))
    SETS.append((f'{unit}, homologs removed',
                 part[~part['seq_id'].map(homolog).fillna(False).to_numpy(bool)]))
SETS = [(name, frame[frame['label'] != 'masked'].reset_index(drop=True)) for name, frame in SETS]

rows = []
for name, frame in SETS:
    reported = (frame['label'] == 'positive').to_numpy()
    probability = frame['probability'].to_numpy()
    above_cutoff, above_candidate = probability >= CUTOFF, probability >= CANDIDATE
    rows.append({'set': name, 'proteins': frame['seq_id'].nunique(), 'residues': len(frame),
                 'reported': int(reported.sum()), 'reported rate (%)': 100 * reported.mean(),
                 f'residues >= {CUTOFF}': int(above_cutoff.sum()),
                 f'reported among them (%)': 100 * reported[above_cutoff].mean()
                 if above_cutoff.any() else np.nan,
                 f'residues >= {CANDIDATE}': int(above_candidate.sum()),
                 f'reported among those (%)': 100 * reported[above_candidate].mean()
                 if above_candidate.any() else np.nan})

counts = pd.DataFrame(rows)
counts.to_csv(f'{OUT_DIR}/counts_by_set.csv', index=False)
with pd.option_context('display.width', 200):
    print(counts.to_string(index=False, float_format='{:.2f}'.format))

# %%
import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

# ---------------------------------------------------------------------------
# Observed rate against predicted probability, on every set (reviewer 2, point 3). Two
# binnings are built from the same residues. The first splits each set into bins of equal
# count, as Figure S1 does, which gives a curve whose points carry the same weight. The
# second uses fixed edges that include the two thresholds of the manuscript, which makes the
# sets comparable and puts a boundary exactly where the review asks.
#   The serines and threonines of one protein are ranked and scored together and are not
# independent, so the interval of a bin comes from resampling proteins, not from a binomial
# formula. The counts of a protein inside a bin are accumulated once, which turns a replicate
# into a product with those counts.
#   The rate in a bin is a lower bound: a residue counts as negative when no study reported
# it, which is not the same as being unmodified.
# ---------------------------------------------------------------------------
B, SEED, N_BINS = 2000, 0, 10
CANDIDATE = 0.16          # top 1% of human S/T, notebook 14; the web server marks candidates here
FIXED_EDGES = [0.0, 0.0821, CANDIDATE, 0.3, 0.5, 1.0]

final = torch.load(f'{FINAL_DIR}/final_model.pt', map_location='cpu')
CUTOFF = float(final['cutoff']['probability'])
assert abs(CUTOFF - FIXED_EDGES[1]) < 5e-5, (CUTOFF, FIXED_EDGES[1])
FIXED_EDGES[1] = CUTOFF
print(f'operating cut-off {CUTOFF:.4f}, candidate threshold {CANDIDATE:.2f}')

def binned(name, frame, edges, kind):
    """One row per bin: residues, proteins, mean predicted probability and observed rate."""
    probability = frame['probability'].to_numpy()
    reported = (frame['label'] == 'positive').to_numpy().astype(np.float64)
    place = np.clip(np.searchsorted(edges, probability, side='right') - 1, 0, len(edges) - 2)
    protein = pd.factorize(frame['seq_id'])[0]
    n_proteins, bins = protein.max() + 1, len(edges) - 1

    # Accumulated per protein and bin, so that a replicate is a product with these counts
    cell = protein * bins + place
    residues = np.bincount(cell, minlength=n_proteins * bins).reshape(n_proteins, bins)
    found = np.bincount(cell, weights=reported, minlength=n_proteins * bins).reshape(n_proteins, bins)
    predicted = np.bincount(cell, weights=probability,
                            minlength=n_proteins * bins).reshape(n_proteins, bins)

    generator = np.random.default_rng(SEED)
    draws = np.empty((B, bins))
    error = np.empty(B)
    for replicate in range(B):
        times = np.bincount(generator.integers(0, n_proteins, n_proteins),
                            minlength=n_proteins).astype(np.float64)
        counted, hit, expected = times @ residues, times @ found, times @ predicted
        with np.errstate(invalid='ignore', divide='ignore'):
            rate = np.where(counted > 0, hit / np.maximum(counted, 1), np.nan)
            mean_predicted = np.where(counted > 0, expected / np.maximum(counted, 1), np.nan)
        draws[replicate] = rate
        weight = counted / counted.sum()
        error[replicate] = np.nansum(weight * np.abs(rate - mean_predicted))

    counted, hit, expected = residues.sum(axis=0), found.sum(axis=0), predicted.sum(axis=0)
    rows = []
    for index in range(bins):
        if counted[index] == 0:
            continue
        rows.append({'set': name, 'binning': kind, 'bin': index + 1,
                     'from': edges[index], 'to': edges[index + 1],
                     'residues': int(counted[index]),
                     'proteins': int((residues[:, index] > 0).sum()),
                     'reported': int(hit[index]),
                     'mean predicted': expected[index] / counted[index],
                     'observed': hit[index] / counted[index],
                     'ci low': np.nanpercentile(draws[:, index], 2.5),
                     'ci high': np.nanpercentile(draws[:, index], 97.5)})
    summary = {'set': name, 'binning': kind,
               'mean absolute difference': np.nansum(
                   (counted / counted.sum()) * np.abs(hit / np.maximum(counted, 1)
                                                      - expected / np.maximum(counted, 1))),
               'ci low': np.percentile(error, 2.5), 'ci high': np.percentile(error, 97.5)}
    return rows, summary

rows, summaries = [], []
for name, frame in tqdm(SETS, desc='sets'):
    equal_count = np.unique(np.quantile(frame['probability'].to_numpy(),
                                        np.linspace(0, 1, N_BINS + 1)))
    equal_count[0], equal_count[-1] = 0.0, 1.0
    for edges, kind in [(list(equal_count), 'equal count'), (FIXED_EDGES, 'fixed edges')]:
        part, summary = binned(name, frame, np.asarray(edges, dtype=float), kind)
        rows += part
        summaries.append(summary)

calibration = pd.DataFrame(rows)
calibration.to_csv(f'{OUT_DIR}/calibration_bins.csv', index=False)
agreement = pd.DataFrame(summaries)
agreement.to_csv(f'{OUT_DIR}/calibration_summary.csv', index=False)

print('\nhow far the observed rate sits from the predicted probability, weighted by residues')
print(agreement[agreement['binning'] == 'equal count'].to_string(index=False,
                                                                float_format='{:.4f}'.format))
print('\nfixed edges, the two thresholds among them')
shown = calibration[(calibration['binning'] == 'fixed edges')
                    & calibration['set'].isin(['Test set', 'All studies pooled, all proteins',
                                               'All studies pooled, homologs removed'])]
print(shown[['set', 'from', 'to', 'residues', 'proteins', 'reported', 'mean predicted',
             'observed', 'ci low', 'ci high']].to_string(index=False,
                                                         float_format='{:.4f}'.format))

# %%
import io

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

# ---------------------------------------------------------------------------
# The calibration read as a figure (reviewer 2, point 3), drawn as the supplementary figure
# of the manuscript is: residues sorted by calibrated probability and split into bins of
# equal count, each bin at its mean probability against the share of its residues that a
# study reported, on log scales and again on linear ones, with the diagonal of perfect
# calibration.
#   The interval is the one of this notebook, from resampling proteins, and not the binomial
# interval of that figure, since the residues of one protein are scored and reported
# together. A bin whose observed share is zero cannot be drawn on a log scale and is left out
# of the left panels alone, which the output below names.
#   A point under the diagonal says the model gives a residue a higher probability than the
# share of such residues that the studies report, which is what incomplete reporting of sites
# produces.
#   The drawing is a function, since the cell below repeats it on the proteins that carry a
# localised site.
# ---------------------------------------------------------------------------
FIG_DIR = 'results/figures/calibration_external'
GREY, LIGHT = '#8a8984', '#c8c7c2'
COLOURS = ['#2a78d6', '#d9730d', '#5b3a8e', '#8a8984', '#1b1b1b']
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8,
                     'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8,
                     'lines.linewidth': 2, 'axes.linewidth': 2, 'xtick.major.width': 2,
                     'ytick.major.width': 2, 'axes.spines.top': False,
                     'axes.spines.right': False})

def save_figure(fig, name):
    """PDF (vector, for the LaTeX manuscript) and RGB TIFF at 300 dpi (production format)."""
    assert abs(fig.get_size_inches()[0] * 25.4 - 180) < 1e-6
    fig.savefig(f'{FIG_DIR}/{name}.pdf')
    buffer = io.BytesIO()
    fig.savefig(buffer, format='png', dpi=300)
    Image.open(buffer).convert('RGB').save(f'{FIG_DIR}/{name}.tif', dpi=(300, 300))

def draw_calibration(calibration, sets, name):
    """The four panels of one collection of sets, and the bins the log panels cannot show."""
    size_of = {unit: (len(frame), frame['seq_id'].nunique()) for unit, frame in sets}
    rows = [('Test set and the external studies pooled',
             ['Test set', 'All studies pooled, all proteins',
              'All studies pooled, homologs removed']),
            ('Each study, homologs removed',
             [unit for unit, _ in sets if unit.endswith('homologs removed')
              and not unit.startswith('All studies')])]
    equal = calibration[calibration['binning'] == 'equal count']
    shown = equal[equal['set'].isin([unit for _, units in rows for unit in units])]
    zoom = float(np.ceil(20 * max(shown['mean predicted'].max(), shown['ci high'].max())) / 20)
    low = 0.5 * min(shown.loc[shown['observed'] > 0, 'observed'].min(),
                    shown['mean predicted'].min())
    high = 2 * max(shown['mean predicted'].max(), shown['ci high'].max())

    def draw(ax, unit, colour, label, logarithmic):
        part = equal[equal['set'] == unit].sort_values('mean predicted')
        if logarithmic:
            part = part[part['observed'] > 0]
        ax.errorbar(part['mean predicted'], part['observed'],
                    yerr=[part['observed'] - part['ci low'].clip(
                        lower=low if logarithmic else 0),
                          part['ci high'] - part['observed']],
                    color=colour, marker='o', markersize=4, linewidth=1.5, elinewidth=1,
                    capsize=0, label=label)

    fig, axes = plt.subplots(2, 2, figsize=(180 / 25.4, 160 / 25.4), layout='constrained')
    for row, (title, units) in enumerate(rows):
        for column, logarithmic in enumerate([True, False]):
            ax = axes[row, column]
            if logarithmic:
                ax.plot([low, high], [low, high], color=GREY, linewidth=1, zorder=0)
                ax.set(xscale='log', yscale='log', xlim=(low, high), ylim=(low, high))
            else:
                ax.plot([0, zoom], [0, zoom], color=GREY, linewidth=1, zorder=0)
                ax.set(xlim=(0, zoom), ylim=(0, zoom))
                for threshold, style in [(CUTOFF, '--'), (CANDIDATE, ':')]:
                    ax.axvline(threshold, color=LIGHT, linewidth=1, linestyle=style, zorder=0)
            for colour, unit in zip(COLOURS, units):
                label = (unit.replace(', homologs removed', '').replace(', all proteins', ', all')
                         if row else unit.replace('All studies pooled', 'Pooled'))
                draw(ax, unit, colour, f'{label} ({size_of[unit][1]:,} proteins)', logarithmic)
            ax.set_aspect('equal')
            ax.set_title(f'({"ABCD"[2 * row + column]}) {title}, '
                         f'{"log scales" if logarithmic else f"0 to {zoom:g}"}', loc='left')
            ax.set_xlabel('Mean calibrated probability')
            ax.set_ylabel('Share reported as a site')
            if not logarithmic:
                ax.legend(frameon=False, loc='upper left')
    fig.suptitle('Bars: 95% interval from resampling proteins. Dashed: the operating cut-off. '
                 'Dotted: the candidate threshold', x=0.01, ha='left', fontsize=8)
    save_figure(fig, name)
    plt.show()

    dropped = shown[shown['observed'] <= 0]
    if len(dropped):
        print('bins left out of the log panels, their observed share being zero')
        print(dropped[['set', 'bin', 'from', 'to', 'residues', 'mean predicted']].to_string(
            index=False, float_format='{:.4f}'.format))

draw_calibration(calibration, SETS, 'figure_calibration_external')

print('\nbins above the candidate threshold, by set')
high_bins = calibration[(calibration['binning'] == 'fixed edges')
                        & (calibration['from'] >= CANDIDATE)]
print(high_bins[['set', 'from', 'to', 'residues', 'proteins', 'reported', 'mean predicted',
                 'observed', 'ci low', 'ci high']].to_string(index=False,
                                                             float_format='{:.4f}'.format))

# %%
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

# ---------------------------------------------------------------------------
# The same reading on the proteins that carry a localised site (reviewer 2, point 3). A unit
# holds every protein a study reports as modified, and a report that was never localised to
# one residue leaves its protein with no site at all: 563 of the 3,138 pooled proteins are of
# that kind. Their serines and threonines all count as negatives here, while the calibration
# was fitted on validation proteins that each carry at least one localised site.
#   Restricting the sets to proteins with a localised site therefore separates two causes of
# the gap seen above: sites missed inside a protein that is otherwise mapped, and proteins
# whose sites were never mapped at all. Everything else is unchanged, the same bins, the same
# resampling of proteins and the same figure.
# ---------------------------------------------------------------------------
LOCALISED = []
for name, frame in SETS:
    with_site = frame.loc[frame['label'] == 'positive', 'seq_id'].unique()
    LOCALISED.append((name, frame[frame['seq_id'].isin(with_site)].reset_index(drop=True)))

print('proteins kept, and residues')
print(pd.DataFrame([{'set': name,
                     'proteins before': before['seq_id'].nunique(),
                     'proteins kept': after['seq_id'].nunique(),
                     'residues before': len(before), 'residues kept': len(after),
                     'reported rate (%)': 100 * (after['label'] == 'positive').mean()}
                    for (name, before), (_, after) in zip(SETS, LOCALISED)]).to_string(
    index=False, float_format='{:.2f}'.format))

rows, summaries = [], []
for name, frame in tqdm(LOCALISED, desc='sets'):
    equal_count = np.unique(np.quantile(frame['probability'].to_numpy(),
                                        np.linspace(0, 1, N_BINS + 1)))
    equal_count[0], equal_count[-1] = 0.0, 1.0
    for edges, kind in [(list(equal_count), 'equal count'), (FIXED_EDGES, 'fixed edges')]:
        part, summary = binned(name, frame, np.asarray(edges, dtype=float), kind)
        rows += part
        summaries.append(summary)

calibration_localised = pd.DataFrame(rows)
calibration_localised.to_csv(f'{OUT_DIR}/calibration_bins_localised.csv', index=False)
agreement_localised = pd.DataFrame(summaries)
agreement_localised.to_csv(f'{OUT_DIR}/calibration_summary_localised.csv', index=False)

draw_calibration(calibration_localised, LOCALISED, 'figure_calibration_external_localised')

print('\nhow far the observed rate sits from the predicted probability, against the sets above')
both = (agreement[agreement['binning'] == 'equal count'][['set', 'mean absolute difference']]
        .merge(agreement_localised[agreement_localised['binning'] == 'equal count']
               [['set', 'mean absolute difference', 'ci low', 'ci high']],
               on='set', suffixes=(', every protein', ', localised site')))
print(both.to_string(index=False, float_format='{:.4f}'.format))

print('\nbins above the candidate threshold, proteins with a localised site')
high_bins = calibration_localised[(calibration_localised['binning'] == 'fixed edges')
                                  & (calibration_localised['from'] >= CANDIDATE)]
print(high_bins[['set', 'from', 'to', 'residues', 'proteins', 'reported', 'mean predicted',
                 'observed', 'ci low', 'ci high']].to_string(index=False,
                                                             float_format='{:.4f}'.format))
