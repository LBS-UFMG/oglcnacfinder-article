# %%
import os

import numpy as np
import pandas as pd

os.chdir(os.environ.get('OGLCNACFINDER_DATA', '.'))

# ---------------------------------------------------------------------------
# Serine and threonine sites counted apart (reviewer 1, point 2). The residue of each site
# of the dataset is given by the site table of notebook 02. For the external studies it is
# read from the sequence, since the label tables carry only the position. Masked residues,
# serines and threonines of a modified protein with no reported site, are counted but kept
# out of the positive rate, as in the rest of the study.
# ---------------------------------------------------------------------------
OUT_DIR, EXT_DIR = 'data_processed/residue_type', 'data_processed/external_validation'
SPLITS, RESIDUES, LABELS = ['train', 'val', 'test'], ['S', 'T'], ['positive', 'negative', 'masked']
POOLED = 'All studies pooled'
os.makedirs(OUT_DIR, exist_ok=True)

def counted(frame, unit_column):
    """Sites of each unit and residue, by label, with the rate among the unmasked ones."""
    table = (frame.pivot_table(index=[unit_column, 'residue'], columns='label', aggfunc='size',
                               fill_value=0).reindex(columns=LABELS, fill_value=0))
    table['unmasked'] = table['positive'] + table['negative']
    table['positive rate (%)'] = 100 * table['positive'] / table['unmasked']
    return table.reset_index()

sites = pd.read_parquet('data_processed/embeddings/sites.parquet')
assert set(sites['residue']) == set(RESIDUES), sites['residue'].unique()
dataset_counts = counted(sites, 'split')
dataset_counts['split'] = pd.Categorical(dataset_counts['split'], SPLITS, ordered=True)
dataset_counts = dataset_counts.sort_values(['split', 'residue'])

labels = pd.read_parquet(f'{EXT_DIR}/labels_and_scores.parquet')
sequence_of = pd.read_parquet('data_processed/external_proteins.parquet').set_index('seq_id')['sequence']
labels['residue'] = [sequence_of[s][p - 1] for s, p in zip(labels['seq_id'], labels['position'])]
assert set(labels['residue']) == set(RESIDUES), labels['residue'].unique()
external_counts = counted(labels, 'unit')

for name, table in [('dataset', dataset_counts), ('external', external_counts)]:
    table.to_csv(f'{OUT_DIR}/counts_{name}.csv', index=False)
    print(f'\n{name}')
    print(table.to_string(index=False, float_format='{:.2f}'.format))

whole = sites[sites['label'] != 'masked']
share = whole.groupby('residue')['label'].apply(lambda v: (v == 'positive').mean())
print(f'\nWhole dataset: {share["S"] * 100:.2f}% of serines and {share["T"] * 100:.2f}% of '
      f'threonines are positive, and serines are '
      f'{(whole["residue"] == "S").mean() * 100:.1f}% of the S/T')

# %%
import io
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests
from tqdm.auto import tqdm

# ---------------------------------------------------------------------------
# Sequence around the sites of each residue type (reviewer 1, point 2). For every serine and
# threonine, the WINDOW residues on each side are counted by position, over the same context
# the model is given, 20 residues on each side. Two comparisons are shown as log2
# enrichments: modified against unmodified serines, and the same for threonines. Positions
# that fall outside the protein are counted as absent and leave the frequencies of that
# position to the sites that have a residue there. Masked residues are left out everywhere.
#   The sites of one protein share a sequence context, so the uncertainty of each ratio is
# taken by resampling proteins, as in the comparisons of notebook 21, and not by a test that
# treats every site as independent. Counts are accumulated per protein once, which turns a
# replicate into one product of a vector of protein multiplicities with that table. A cell
# whose interval crosses zero is left blank in the figure, so that colour means a difference
# beyond resampling noise. The p-values are corrected within each panel by Benjamini and
# Hochberg, since a panel is a screen of 40 x 20 cells rather than a few planned tests.
#   The steps are written as functions and the reading is run by run_panels, since the cells
# below repeat it on the splits taken apart, on the external studies, and on the residues the
# model calls modified in place of the ones reported by experiment. Every run is kept in
# RESULTS, which the last cell of the series compares.
#   Frontiers figure rules: 180 mm wide, text >= 8 pt, no red or green, PDF and RGB TIFF at
#   300 dpi. The scale is purple to orange, which is read the same under colour blindness.
# ---------------------------------------------------------------------------
WINDOW = 20
AAS = 'ACDEFGHIKLMNPQRSTVWY'
B, SEED, ALPHA, DEPTH = 2000, 0, 0.05, 10
OUT_DIR, FIG_DIR = 'data_processed/residue_type', 'results/figures/residue_type'
OFFSETS = np.arange(-WINDOW, WINDOW + 1)
POSITIONS, LETTERS = 2 * WINDOW + 1, len(AAS)
# Amino acids are numbered 0 to 19 and everything else, the padding included, falls in bin 20
INDEX_OF = np.full(256, LETTERS, dtype=np.int64)
INDEX_OF[np.frombuffer(AAS.encode('ascii'), dtype=np.uint8)] = np.arange(LETTERS)
# The site itself is always a serine or a threonine, so it carries no comparison and is left
# out of the correction rather than counted as a test.
TESTED = np.ones((POSITIONS, LETTERS), dtype=bool)
TESTED[WINDOW] = False
RESULTS = {}
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8, 'xtick.labelsize': 8,
                     'ytick.labelsize': 8, 'legend.fontsize': 8, 'lines.linewidth': 2,
                     'axes.linewidth': 2, 'xtick.major.width': 2, 'ytick.major.width': 2})

def windows_of(sequence_of, protein_ids, positions, expected=None):
    """Residues around each site, the protein of each site, and how many proteins there are.

    The sequences are concatenated once, separated by WINDOW placeholders, so that a window
    can be cut with one indexing operation and can never run from one protein into the next.
    """
    blocks, start, offset = [], {}, 0
    for protein_id, sequence in sequence_of.items():
        blocks.append('-' * WINDOW)
        offset += WINDOW
        start[protein_id] = offset
        blocks.append(sequence)
        offset += len(sequence)
    blocks.append('-' * WINDOW)
    residues = np.frombuffer(''.join(blocks).encode('ascii'), dtype=np.uint8)

    protein_ids = pd.Index(protein_ids)
    centre = protein_ids.map(start).to_numpy() + np.asarray(positions) - 1
    if expected is not None:
        assert (residues[centre] == np.frombuffer(''.join(expected).encode('ascii'),
                                                  dtype=np.uint8)).all(), 'the window is off by one'
    proteins = pd.Index(sequence_of.index)
    return (residues[centre[:, None] + OFFSETS[None, :]], proteins.get_indexer(protein_ids),
            len(proteins))

def counts_per_protein(neighbourhood, protein_of, n_proteins, rows):
    """Table of protein by position by amino acid, counted over the given sites."""
    window, who = neighbourhood[rows], protein_of[rows]
    table = np.zeros((n_proteins, POSITIONS, LETTERS), dtype=np.float32)
    for position in range(POSITIONS):
        flat = who * (LETTERS + 1) + INDEX_OF[window[:, position]]
        counted = np.bincount(flat, minlength=n_proteins * (LETTERS + 1))
        table[:, position, :] = counted.reshape(n_proteins, LETTERS + 1)[:, :LETTERS]
    return table

def frequencies(counted):
    """Fraction of each amino acid at each position, with half a count added as in a logo."""
    counted = counted + 0.5
    return counted / counted.sum(axis=-1, keepdims=True)

def panel_maps(tables, panels):
    """log2 ratio of the two frequency tables of each panel."""
    frequency = {name: frequencies(table) for name, table in tables.items()}
    return {title: np.log2(frequency[above] / frequency[below]) for title, above, below, _ in panels}

def bootstrap_panels(groups, panels, n_proteins, generator, desc):
    """Point maps and B resampled maps, one draw of the proteins serving every panel."""
    point = panel_maps({name: table.sum(axis=0) for name, (table, _) in groups.items()}, panels)
    flat = {name: table.reshape(n_proteins, POSITIONS * LETTERS)
            for name, (table, _) in groups.items()}
    draws = {title: np.empty((B, POSITIONS, LETTERS), dtype=np.float32) for title in point}
    for replicate in tqdm(range(B), desc=desc):
        times = np.bincount(generator.integers(0, n_proteins, n_proteins),
                            minlength=n_proteins).astype(np.float32)
        resampled = {name: (times @ table).reshape(POSITIONS, LETTERS)
                     for name, table in flat.items()}
        for title, value in panel_maps(resampled, panels).items():
            draws[title][replicate] = value
    return point, draws

def summarise(point, draws):
    """For every cell of every panel: the ratio, a 95% interval and a corrected p-value."""
    out = {}
    for title, d in draws.items():
        below, above = (d <= 0).mean(axis=0), (d >= 0).mean(axis=0)
        p = np.maximum(2 * np.minimum(below, above), 1 / B)
        adjusted = np.full(p.shape, np.nan)
        adjusted[TESTED] = multipletests(p[TESTED], method='fdr_bh')[1]
        out[title] = {'log2 ratio': point[title], 'ci low': np.percentile(d, 2.5, axis=0),
                      'ci high': np.percentile(d, 97.5, axis=0), 'p adjusted': adjusted}
    return out

def save_figure(fig, name):
    """PDF (vector, for the LaTeX manuscript) and RGB TIFF at 300 dpi (production format)."""
    assert abs(fig.get_size_inches()[0] * 25.4 - 180) < 1e-6
    fig.savefig(f'{FIG_DIR}/{name}.pdf')
    buffer = io.BytesIO()
    fig.savefig(buffer, format='png', dpi=300)
    Image.open(buffer).convert('RGB').save(f'{FIG_DIR}/{name}.tif', dpi=(300, 300))

def draw_panels(summary, panels, groups, name, height_mm=120):
    """One heatmap per panel, with the cells that carry no difference left blank."""
    colours = plt.get_cmap('PuOr_r').copy()
    colours.set_bad('#f2f2f0')
    fig, axes = plt.subplots(len(panels), 1, figsize=(180 / 25.4, height_mm / 25.4),
                             layout='constrained', squeeze=False)
    for letter, ax, (title, above, below, direction) in zip('ABCDEFGH', axes.ravel(), panels):
        shown = summary[title]['log2 ratio'].copy()
        shown[WINDOW] = np.nan                              # the site itself
        image = ax.imshow(shown.T, cmap=colours, vmin=-1.5, vmax=1.5, aspect='auto')
        ax.set_title(f'({letter}) {title} ({groups[above][1]:,} and {groups[below][1]:,} sites)',
                     loc='left')
        ax.set_xticks(range(0, POSITIONS, 4), [f'{o:+d}' if o else '0' for o in OFFSETS[::4]])
        ax.set_yticks(range(LETTERS), list(AAS))
        ax.tick_params(length=0)
        fig.colorbar(image, ax=ax, label='log2 ratio', pad=0.01)
    axes.ravel()[-1].set_xlabel('Position relative to the site')
    save_figure(fig, name)
    plt.show()

def table_of(summary, panels, groups, **fields):
    """One row per panel, position and amino acid, with the counts and the frequencies."""
    rows = []
    for title, above, below, _ in panels:
        counted = {name: groups[name][0].sum(axis=0) for name in (above, below)}
        frequency = {name: frequencies(table) for name, table in counted.items()}
        for position in range(POSITIONS):
            if position == WINDOW:
                continue
            for letter in range(LETTERS):
                rows.append({**fields, 'comparison': title,
                             'position': int(OFFSETS[position]), 'amino acid': AAS[letter],
                             'above': above, 'below': below,
                             'count above': int(counted[above][position, letter]),
                             'count below': int(counted[below][position, letter]),
                             'frequency above': frequency[above][position, letter],
                             'frequency below': frequency[below][position, letter],
                             **{field: values[position, letter]
                                for field, values in summary[title].items()}})
    return pd.DataFrame(rows)

SHOWN = ['position', 'amino acid', 'count above', 'count below', 'frequency above',
         'frequency below', 'log2 ratio', 'ci low', 'ci high', 'p adjusted']

def report(frame, panels):
    """Counts of the cells that differ, then the strongest of them in each direction.

    Only the cells that survive the correction are listed, and the ratio is given in both
    directions, since ranking by the absolute value alone favours the rare amino acids, where
    a small change of counts is a large ratio. Every cell is in the file written beside it.
    """
    different = frame[frame['p adjusted'] < ALPHA]
    print(f'cells with a difference (p < {ALPHA} after correction), of {(POSITIONS - 1) * LETTERS} '
          f'per panel:')
    print(different.groupby('comparison').size().to_string())
    print(f"\nof them, {(different['log2 ratio'].abs() >= 0.5).sum()} differ at least 1.4-fold "
          f"and {(different['log2 ratio'].abs() >= 1).sum()} at least twofold")
    for title, above, below, _ in panels:
        panel = different[different['comparison'] == title].sort_values('log2 ratio',
                                                                       ascending=False)
        print(f'\n{title}: {above} against {below}')
        for part, label in [(panel[panel['log2 ratio'] > 0].head(DEPTH),
                             'more frequent in the first group'),
                            (panel[panel['log2 ratio'] < 0].tail(DEPTH).iloc[::-1],
                             'more frequent in the second group')]:
            print(f'  {label}')
            print(part[SHOWN].to_string(index=False, float_format='{:.3f}'.format)
                  if len(part) else '  none')

def run_panels(key, sequence_of, protein_ids, positions, residue, modified, source, name):
    """The two panels of one set of sites, under one definition of a modified residue.

    key names the run in RESULTS and in the written table, source says where the labels come
    from, experiment or model, and modified is the boolean that separates the two groups of
    each panel. Everything else is the same for every run, so the runs can be compared cell
    by cell.
    """
    # Only the proteins that carry a site of this set, so that resampling and the jackknife
    # of the cell below run over them and not over the whole sequence table.
    sequence_of = sequence_of.loc[pd.Index(protein_ids).unique()]
    window, protein_of, n_proteins = windows_of(sequence_of, protein_ids, positions, residue)
    groups, panels = {}, []
    for letter, kind in [('S', 'serines'), ('T', 'threonines')]:
        for state, mask in [('modified', modified), ('unmodified', ~modified)]:
            rows = (residue == letter) & mask
            groups[f'{state} {letter}'] = (counts_per_protein(window, protein_of, n_proteins, rows),
                                           int(rows.sum()))
        panels.append((f'Modified against unmodified {kind}, {key}',
                       f'modified {letter}', f'unmodified {letter}',
                       f'more frequent around modified {kind}'))

    point, draws = bootstrap_panels(groups, panels, n_proteins, np.random.default_rng(SEED),
                                    f'resampling proteins, {key}')
    summary = summarise(point, draws)
    draw_panels(summary, panels, groups, name)
    frame = table_of(summary, panels, groups, set=key, labels=source)
    frame.to_csv(f'{OUT_DIR}/{name.replace("figure_", "")}.csv', index=False)
    RESULTS[key] = {'groups': groups, 'panels': panels, 'point': point, 'draws': draws,
                    'summary': summary, 'table': frame, 'proteins': n_proteins,
                    'protein_of': protein_of, 'labels': source}
    print(f'{key}: {sum(count for _, count in groups.values()):,} sites that are not masked, '
          f'on {len(set(protein_of)):,} proteins')
    report(frame, panels)

# --- the whole dataset, labels from experiment -----------------------------------------
sequence_of = pd.read_parquet('data_processed/atlas5_proteins.parquet').set_index(
    'protein_id')['sequence']
unmasked = sites[sites['label'] != 'masked'].reset_index(drop=True)
run_panels('whole dataset', sequence_of, unmasked['protein_id'], unmasked['position'].to_numpy(),
           unmasked['residue'].to_numpy(), (unmasked['label'] == 'positive').to_numpy(),
           'experiment', 'figure_sequence_context')

# %%
# ---------------------------------------------------------------------------
# The same reading on the training split alone (reviewer 1, point 2). The cell above counts
# the whole dataset, where the sites the model was fitted on are the majority. Taking the
# splits apart lets the signature of the sites the model saw be compared with the signature
# of the sites held out and with the one of the external studies, and gives the experimental
# half of the comparison with the residues the model calls, which the cells below count on
# the same three sets. The validation split is left out of every run, since it is neither
# training nor an independent test: it was used to fit the calibration.
# ---------------------------------------------------------------------------
train = unmasked[unmasked['split'] == 'train'].reset_index(drop=True)
run_panels('training split', sequence_of, train['protein_id'], train['position'].to_numpy(),
           train['residue'].to_numpy(), (train['label'] == 'positive').to_numpy(),
           'experiment', 'figure_sequence_context_train')

# %%
# ---------------------------------------------------------------------------
# The same reading on the test split (reviewer 1, point 2). These sites were held out of
# training and of the calibration, so the signature counted here is the one of sites the
# model never saw, and it is the experimental half of the comparison with the residues the
# model calls on the same split.
# ---------------------------------------------------------------------------
test = unmasked[unmasked['split'] == 'test'].reset_index(drop=True)
run_panels('test split', sequence_of, test['protein_id'], test['position'].to_numpy(),
           test['residue'].to_numpy(), (test['label'] == 'positive').to_numpy(),
           'experiment', 'figure_sequence_context_test')

# %%
# ---------------------------------------------------------------------------
# The same reading on the external studies (reviewer 1, point 2). The five studies pooled
# are sites collected and curated outside Atlas 5.0, so they say whether the signature of the
# cells above is a property of the curated dataset or of the modification. The proteins are
# not filtered against the ones of the dataset, since the question is the provenance of the
# sites, not whether the sequence is unseen.
# ---------------------------------------------------------------------------
external_sequence_of = pd.read_parquet('data_processed/external_proteins.parquet').set_index(
    'seq_id')['sequence']
pooled = labels[(labels['unit'] == POOLED) & (labels['label'] != 'masked')].reset_index(drop=True)
assert not pooled.duplicated(['seq_id', 'position']).any(), 'a pooled site appears twice'

run_panels('external studies', external_sequence_of, pooled['seq_id'],
           pooled['position'].to_numpy(), pooled['residue'].to_numpy(),
           (pooled['label'] == 'positive').to_numpy(), 'experiment',
           'figure_sequence_context_external')

# %%
import torch

# ---------------------------------------------------------------------------
# The same reading on the training split, with the residues the model calls modified in
# place of the ones reported by experiment (reviewer 1, point 2). Every site of the dataset
# carries the calibrated probability of the final model, computed in notebook 14 from the
# features of notebook 02, and a residue counts as modified when that probability reaches
# the operating cut-off of the model. On this split the model was fitted on the labels it is
# being read against, so the panel describes what it learned rather than what it generalises,
# which is why the same reading is repeated below on the test split and on the external
# studies.
# ---------------------------------------------------------------------------
OUR_CUTOFF = torch.load('data_processed/final_model/final_model.pt',
                        map_location='cpu')['cutoff']['probability']
atlas_scores = pd.read_parquet('data_processed/final_model/atlas_site_scores.parquet')[
    ['protein_id', 'position', 'probability']]

called_train = train.merge(atlas_scores, on=['protein_id', 'position'], how='left',
                           validate='one_to_one')
assert called_train['probability'].notna().all(), 'a training site has no score'

run_panels('training split, model', sequence_of, called_train['protein_id'],
           called_train['position'].to_numpy(), called_train['residue'].to_numpy(),
           (called_train['probability'] >= OUR_CUTOFF).to_numpy(), 'model',
           'figure_sequence_context_train_model')

# %%
# ---------------------------------------------------------------------------
# The same reading on the test split, with the residues the model calls modified (reviewer 1,
# point 2). These sites were held out, so this panel is the one that says what the model acts
# on when it generalises. The scores come from the same table as the cell above, which
# notebook 14 checked against the test scores stored by notebook 05, so the three model
# panels of this series rest on one source.
# ---------------------------------------------------------------------------
called_test = test.merge(atlas_scores, on=['protein_id', 'position'], how='left',
                         validate='one_to_one')
assert called_test['probability'].notna().all(), 'a test site has no score'

run_panels('test split, model', sequence_of, called_test['protein_id'],
           called_test['position'].to_numpy(), called_test['residue'].to_numpy(),
           (called_test['probability'] >= OUR_CUTOFF).to_numpy(), 'model',
           'figure_sequence_context_test_model')

# %%
# ---------------------------------------------------------------------------
# The same reading on the external studies, with the residues the model calls modified
# (reviewer 1, point 2). The scores are the ones notebook 05 computed for every S/T of the
# external proteins, and the cut-off is the one applied above, so a call means the same thing
# in all three model panels.
# ---------------------------------------------------------------------------
called_pooled = (pooled['probability'] >= OUR_CUTOFF).to_numpy()
if 'called' in pooled:
    assert (called_pooled == pooled['called'].to_numpy(bool)).all(), \
        'the cut-off does not reproduce the stored call'

run_panels('external studies, model', external_sequence_of, pooled['seq_id'],
           pooled['position'].to_numpy(), pooled['residue'].to_numpy(), called_pooled, 'model',
           'figure_sequence_context_external_model')

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests
from tqdm.auto import tqdm

# ---------------------------------------------------------------------------
# What the model acts on, against what experiment reports (reviewer 1, point 2). Each of the
# three sets above was read twice, once with the labels of experiment and once with the
# residues the model calls, over the same sites and the same proteins. The two readings are
# put side by side here and measured by the correlation of their 800 cells, which says how
# far the model acts on the signature the experiments describe.
#   A replicate of the resampling repeats about a third of the proteins, so both maps of a
# replicate are noisier than the maps of the whole set and their correlation is pulled
# towards zero, which would put the interval below the value instead of around it. The
# interval is taken instead by leaving out one protein at a time, which never repeats a
# protein. The difference of the two maps, cell by cell, is taken inside each replicate,
# where the two readings move together, and is written to the table rather than drawn.
# ---------------------------------------------------------------------------
PAIRS = [('training split', 'training split, model'),
         ('test split', 'test split, model'),
         ('external studies', 'external studies, model')]
KINDS = [('S', 'serines'), ('T', 'threonines')]

def maps_of(counted):
    """The log2 ratio map of each residue type, from counts summed over proteins."""
    return {letter: np.log2(frequencies(counted[f'modified {letter}'])
                            / frequencies(counted[f'unmodified {letter}']))
            for letter, _ in KINDS}

rows, agreement = [], []
for measured, called in PAIRS:
    first, second = RESULTS[measured], RESULTS[called]
    n_proteins = first['proteins']
    assert second['proteins'] == n_proteins, 'the two runs of a set hold different proteins'
    runs = {'experiment': first, 'model': second}
    totals = {source: {name: table.sum(axis=0) for name, (table, _) in run['groups'].items()}
              for source, run in runs.items()}

    left_out = {letter: [] for letter, _ in KINDS}
    for index in tqdm(range(n_proteins), desc=f'leaving out one protein, {measured}'):
        without = {source: maps_of({name: total - runs[source]['groups'][name][0][index]
                                    for name, total in totals[source].items()})
                   for source in runs}
        for letter, _ in KINDS:
            a, b = without['experiment'][letter][TESTED], without['model'][letter][TESTED]
            left_out[letter].append((np.corrcoef(a, b)[0, 1], spearmanr(a, b).statistic))

    for index, (letter, kind) in enumerate(KINDS):
        measured_title, called_title = first['panels'][index][0], second['panels'][index][0]
        measured_map, called_map = first['point'][measured_title], second['point'][called_title]
        a, b = measured_map[TESTED], called_map[TESTED]
        estimate = np.array([np.corrcoef(a, b)[0, 1], spearmanr(a, b).statistic])
        values = np.array(left_out[letter])
        error = np.sqrt((n_proteins - 1) / n_proteins
                        * ((values - values.mean(axis=0)) ** 2).sum(axis=0))
        agreement.append({'set': measured, 'residue': letter,
                          'sites experiment reports': first['groups'][f'modified {letter}'][1],
                          'sites the model calls': second['groups'][f'modified {letter}'][1],
                          'Pearson': estimate[0],
                          'Pearson ci low': np.clip(estimate[0] - 1.96 * error[0], -1, 1),
                          'Pearson ci high': np.clip(estimate[0] + 1.96 * error[0], -1, 1),
                          'Spearman': estimate[1],
                          'Spearman ci low': np.clip(estimate[1] - 1.96 * error[1], -1, 1),
                          'Spearman ci high': np.clip(estimate[1] + 1.96 * error[1], -1, 1)})

        # Where the two readings differ, taken inside each replicate
        change = called_map - measured_map
        draws = second['draws'][called_title] - first['draws'][measured_title]
        below, above = (draws <= 0).mean(axis=0), (draws >= 0).mean(axis=0)
        p = np.maximum(2 * np.minimum(below, above), 1 / B)
        adjusted = np.full(p.shape, np.nan)
        adjusted[TESTED] = multipletests(p[TESTED], method='fdr_bh')[1]
        for position in range(POSITIONS):
            if position == WINDOW:
                continue
            for column in range(LETTERS):
                rows.append({'set': measured, 'residue': letter,
                             'position': int(OFFSETS[position]), 'amino acid': AAS[column],
                             'log2 ratio, experiment': measured_map[position, column],
                             'log2 ratio, model': called_map[position, column],
                             'difference': change[position, column],
                             'ci low': np.percentile(draws[:, position, column], 2.5),
                             'ci high': np.percentile(draws[:, position, column], 97.5),
                             'p adjusted': adjusted[position, column]})

comparison = pd.DataFrame(rows)
comparison.to_csv(f'{OUT_DIR}/sequence_context_comparison.csv', index=False)
agreement_table = pd.DataFrame(agreement).set_index(['set', 'residue'])
agreement_table.to_csv(f'{OUT_DIR}/sequence_context_agreement.csv')
print('agreement of the two readings of each set')
print(agreement_table.to_string(float_format='{:.3f}'.format))

# --- one figure per residue type, the two readings of each set side by side -------------
colours = plt.get_cmap('PuOr_r').copy()
colours.set_bad('#f2f2f0')
for index, (letter, kind) in enumerate(KINDS):
    fig, axes = plt.subplots(len(PAIRS), 2, figsize=(180 / 25.4, 180 / 25.4),
                             layout='constrained')
    for panel, (row, (measured, called)) in enumerate(zip(axes, PAIRS)):
        value = agreement_table.loc[(measured, letter)]
        for column, (key, source) in enumerate([(measured, 'experiment reports'),
                                                (called, 'the model calls')]):
            ax, run = row[column], RESULTS[key]
            title = run['panels'][index][0]
            shown = run['point'][title].copy()
            shown[WINDOW] = np.nan                          # the site itself
            image = ax.imshow(shown.T, cmap=colours, vmin=-1.5, vmax=1.5, aspect='auto')
            ax.set_xticks(range(0, POSITIONS, 8), [f'{o:+d}' if o else '0' for o in OFFSETS[::8]])
            ax.set_yticks(range(LETTERS), list(AAS))
            ax.tick_params(length=0)
            caption = f'({"ABCDEF"[2 * panel + column]}) {measured}, {kind} {source}'
            if column:
                caption += (f'\nPearson {value["Pearson"]:.3f} ({value["Pearson ci low"]:.3f}'
                            f' to {value["Pearson ci high"]:.3f})')
            ax.set_title(caption, loc='left')
    for ax in axes[-1]:
        ax.set_xlabel('Position relative to the site')
    fig.colorbar(image, ax=axes, label=f'log2 ratio, orange is more frequent around the {kind} '
                                       f'of the group', pad=0.01, shrink=0.6)
    save_figure(fig, f'figure_sequence_context_comparison_{letter}')
    plt.show()

different = comparison[comparison['p adjusted'] < ALPHA]
print(f'\ncells where the two readings differ (p < {ALPHA} after correction), of '
      f'{(POSITIONS - 1) * LETTERS} per set and residue type:')
print(different.groupby(['set', 'residue']).size().to_string())
for measured, _ in PAIRS:
    for letter, _ in KINDS:
        part = different[(different['set'] == measured)
                         & (different['residue'] == letter)].sort_values('difference',
                                                                         ascending=False)
        print(f'\n{measured}, {letter}: where the model asks for more, then for less')
        if len(part):
            print(part.head(DEPTH).to_string(index=False, float_format='{:.3f}'.format))
            print(part.tail(DEPTH).iloc[::-1].to_string(index=False, float_format='{:.3f}'.format))
        else:
            print('  none')

# %%
import subprocess

subprocess.run('pip install -q logomaker', shell=True, check=True)

import logomaker
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# The same maps drawn as sequence logos (reviewer 1, point 2). A logo of the modified sites
# alone would draw the amino acid composition of the proteins rather than the preference of
# the modification, since the sites carry no strong consensus. What is drawn here is the
# enrichment already computed above: the height of a letter is the log2 ratio of its
# frequency at that position between the two groups of the panel, so letters above the line
# are more frequent around the modified residues and letters below are less frequent, and
# the height of a stack is how far that position departs from the unmodified residues of the
# same type. Every cell is drawn, as in the heatmaps.
#   Colours group the amino acids by chemistry and avoid red and green, which the journal
# does not accept.
# ---------------------------------------------------------------------------
COLOUR_OF = {}
for group, colour in [('AVLIMFW', '#2a78d6'),     # hydrophobic
                      ('P', '#1b1b1b'),           # proline, drawn apart since it carries the signal
                      ('STNQYCG', '#8a8984'),     # polar and small
                      ('DE', '#5b3a8e'),          # acidic
                      ('KRH', '#d9730d')]:        # basic
    COLOUR_OF.update({letter: colour for letter in group})
assert set(COLOUR_OF) == set(AAS), 'an amino acid has no colour'

def draw_logos(runs, letter, kind, name, height_mm=None):
    """One logo per run, all on the same vertical scale so that they can be compared."""
    index = 0 if letter == 'S' else 1
    frames = []
    for key, caption in runs:
        run = RESULTS[key]
        frame = pd.DataFrame(run['point'][run['panels'][index][0]], index=OFFSETS, columns=list(AAS))
        frame.loc[0] = 0.0                                  # the site itself carries no comparison
        frames.append((frame, caption))

    limit = max(max(frame[frame > 0].sum(axis=1).max(), -frame[frame < 0].sum(axis=1).min())
                for frame, _ in frames)
    height_mm = height_mm or 30 * len(frames) + 10
    fig, axes = plt.subplots(len(frames), 1, figsize=(180 / 25.4, height_mm / 25.4),
                             layout='constrained', squeeze=False)
    for panel, (ax, (frame, caption)) in enumerate(zip(axes.ravel(), frames)):
        logomaker.Logo(frame, ax=ax, color_scheme=COLOUR_OF, flip_below=False,
                       stack_order='big_on_top', show_spines=False)
        ax.set_ylim(-limit * 1.05, limit * 1.05)
        ax.axhline(0, color='#1b1b1b', linewidth=1)
        ax.set_xticks(range(-WINDOW, WINDOW + 1, 4))
        ax.set_ylabel('log2 ratio')
        ax.set_title(f'({"ABCDEFGH"[panel]}) {caption}', loc='left')
    axes.ravel()[-1].set_xlabel(f'Position relative to the {kind[:-1]}')
    save_figure(fig, name)
    plt.show()

SERIES = [('training split', 'training split, what experiment reports'),
          ('training split, model', 'training split, what the model calls'),
          ('test split', 'test split, what experiment reports'),
          ('test split, model', 'test split, what the model calls'),
          ('external studies', 'external studies, what experiment reports'),
          ('external studies, model', 'external studies, what the model calls')]

for letter, kind in [('S', 'serines'), ('T', 'threonines')]:
    draw_logos([('whole dataset', f'whole dataset, modified against unmodified {kind}')],
               letter, kind, f'figure_logo_dataset_{letter}', height_mm=45)
    draw_logos(SERIES, letter, kind, f'figure_logo_{letter}')

# %%
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score
from statsmodels.stats.multitest import multipletests
from tqdm.auto import tqdm

# ---------------------------------------------------------------------------
# Performance of O-GlcNAcFinder on serine and on threonine sites apart (reviewer 1, point 2),
# on the test set and on each external unit. Each residue type is measured on its own sites,
# and their difference says whether the model does better on one of them.
#   The design is that of notebook 21: proteins are resampled, not sites, 2,000 times from a
# fixed seed, and the same draw serves both residue types, since a protein carries sites of
# both. Calls use the cut-off chosen on the validation set. Masked residues are left out.
# ---------------------------------------------------------------------------
OURS = 'O-GlcNAcFinder'
METRIC_ORDER = ('AUROC', 'AUPRC', 'MCC', 'SN', 'SP', 'PPV', 'ACC')

OUR_CUTOFF = torch.load('data_processed/final_model/final_model.pt',
                        map_location='cpu')['cutoff']['probability']

def metrics(y, score, called):
    """AUROC, AUPRC, MCC, sensitivity, specificity, precision and accuracy.

    AUROC and AUPRC are taken from a single ordering of the scores, with tied scores grouped
    as scikit-learn does, instead of one sort for each. The values are those of roc_auc_score
    and average_precision_score, checked below.
    """
    y = np.asarray(y).astype(np.int8)
    order = np.argsort(-score, kind='stable')
    y_sorted = y[order]
    true_positive, false_positive = np.cumsum(y_sorted), np.cumsum(1 - y_sorted)
    last = np.r_[np.flatnonzero(np.diff(score[order])), len(y) - 1]   # one point per distinct score
    true_positive, false_positive = true_positive[last], false_positive[last]
    positive, negative = int(true_positive[-1]), int(false_positive[-1])
    recall = np.r_[0, true_positive] / positive
    fall_out = np.r_[0, false_positive] / negative
    auroc = float(np.sum(np.diff(fall_out) * (recall[1:] + recall[:-1]) / 2))
    precision = true_positive / (true_positive + false_positive)
    auprc = float(np.sum(np.diff(np.r_[0, true_positive]) / positive * precision))
    tp = int((called & (y == 1)).sum())
    fp = int((called & (y == 0)).sum())
    fn, tn = positive - tp, negative - fp
    denominator = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {'AUROC': auroc, 'AUPRC': auprc,
            'MCC': (tp * tn - fp * fn) / denominator if denominator else 0.0,
            'SN': tp / max(tp + fn, 1), 'SP': tn / max(tn + fp, 1),
            'PPV': tp / max(tp + fp, 1), 'ACC': (tp + tn) / max(len(y), 1)}

_generator = np.random.default_rng(SEED)
_y = (_generator.random(20000) < 0.02).astype(int)
_score = np.round(_generator.random(20000), 4)
_called = _score >= 0.9
_point = metrics(_y, _score, _called)
assert abs(_point['AUROC'] - roc_auc_score(_y, _score)) < 1e-9
assert abs(_point['AUPRC'] - average_precision_score(_y, _score)) < 1e-9
assert abs(_point['MCC'] - matthews_corrcoef(_y, _called)) < 1e-9

def by_residue_type(frame, generator, bar, desc):
    """Metrics on each residue type, and draws of their difference, resampling proteins."""
    y, residue = frame['y'].to_numpy(), frame['residue'].to_numpy()
    score, called = frame['probability'].to_numpy(), frame['called'].to_numpy(bool)
    index_of = pd.Series(np.arange(len(y))).groupby(frame['protein'].to_numpy()).apply(np.array)
    ids = index_of.index.to_numpy()

    def values(take):
        """None if a residue type loses one of its classes in this draw."""
        out = {}
        for letter in 'ST':
            rows = take[residue[take] == letter]
            if len(rows) == 0 or y[rows].sum() in (0, len(rows)):
                return None
            out[letter] = metrics(y[rows], score[rows], called[rows])
        return out

    point = values(np.arange(len(y)))
    assert point is not None, f'{desc}: a residue type has no positive or no negative site'
    draws = {metric: [] for metric in METRIC_ORDER}
    bar.set_description(desc)
    for _ in range(B):
        bar.update(1)
        take = np.concatenate(index_of.loc[generator.choice(ids, len(ids), replace=True)].to_numpy())
        drawn = values(take)
        if drawn is None:
            continue
        for metric in METRIC_ORDER:
            draws[metric].append(drawn['S'][metric] - drawn['T'][metric])
    return point, draws, len(ids)

def rows_of(point, draws, frame, unit, n_proteins):
    """One row per metric: the two values, their difference, an interval and a p-value."""
    out = []
    for metric in METRIC_ORDER:
        d = np.array(draws[metric])
        below, above = float((d <= 0).mean()), float((d >= 0).mean())
        out.append({'unit': unit, 'metric': metric, 'proteins': n_proteins, 'sites': len(frame),
                    'serines': int((frame['residue'] == 'S').sum()),
                    'threonines': int((frame['residue'] == 'T').sum()),
                    'positive S': int(frame['y'][frame['residue'] == 'S'].sum()),
                    'positive T': int(frame['y'][frame['residue'] == 'T'].sum()),
                    'S': point['S'][metric], 'T': point['T'][metric],
                    'difference': point['S'][metric] - point['T'][metric],
                    'ci low': float(np.percentile(d, 2.5)), 'ci high': float(np.percentile(d, 97.5)),
                    'p': max(2 * min(below, above), 1 / len(d)), 'replicates': len(d)})
    return out

# Test set: every unmasked test site with the score of the final model
test = sites[(sites['split'] == 'test') & (sites['label'] != 'masked')].merge(
    pd.read_parquet('data_processed/final_model/test_scores.parquet')[
        ['protein_id', 'position', 'probability']], on=['protein_id', 'position'],
    how='left', validate='one_to_one')
assert test['probability'].notna().all(), 'test sites without a score'
UNITS = [('Test set', pd.DataFrame({'y': (test['label'] == 'positive').astype(int).to_numpy(),
                                    'residue': test['residue'].to_numpy(),
                                    'protein': test['protein_id'].to_numpy(),
                                    'probability': test['probability'].to_numpy(),
                                    'called': test['probability'].to_numpy() >= OUR_CUTOFF}))]

external = labels[labels['label'] != 'masked']
for unit in external['unit'].unique():
    part = external[external['unit'] == unit]
    UNITS.append((unit, pd.DataFrame({'y': (part['label'] == 'positive').astype(int).to_numpy(),
                                      'residue': part['residue'].to_numpy(),
                                      'protein': part['seq_id'].to_numpy(),
                                      'probability': part['probability'].to_numpy(),
                                      'called': part['called'].to_numpy(bool)})))

generator = np.random.default_rng(SEED)
rows = []
with tqdm(total=B * len(UNITS), desc='serine against threonine') as bar:
    for unit, frame in UNITS:
        point, draws, n_proteins = by_residue_type(frame, generator, bar, f'{OURS} | {unit[:24]}')
        rows += rows_of(point, draws, frame, unit, n_proteins)

by_residue = pd.DataFrame(rows)
by_residue['p adjusted'] = np.nan
for _, group in by_residue.groupby('metric'):
    by_residue.loc[group.index, 'p adjusted'] = multipletests(group['p'], method='holm')[1]
by_residue.to_csv(f'{OUT_DIR}/by_residue.csv', index=False)

for metric in METRIC_ORDER:
    print(f'\n{metric}')
    print(by_residue[by_residue['metric'] == metric][
        ['unit', 'proteins', 'positive S', 'positive T', 'S', 'T', 'difference', 'ci low',
         'ci high', 'p adjusted']].to_string(index=False, float_format='{:.3f}'.format))

# %%
import os
import time

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm
from transformers import AutoTokenizer, EsmModel

# ---------------------------------------------------------------------------
# Which residues the prediction rests on (reviewer 1, point 4). The classifier reads the
# embedding of the target residue and the mean embedding of its +-20 window, so there is no
# input for a single neighbour and no gradient can be attributed to one. The contribution of
# a residue is therefore measured by changing it: one residue is replaced, the window is
# embedded again and every site it covers is scored again. The effect is the change of the
# logit, the scale the model works on, before the calibration that compresses it.
#   REPLACEMENTS holds what a residue is replaced with. The mask token of ESM-2 denies the
# model the identity without putting another residue in its place, which an amino acid would
# do, and alanine in particular, since alanine belongs to the signature of these sites. A
# list of amino acids answers the other question, which residue the model wants there.
#   Each window is tokenised once and a mutated copy is that token sequence with one token
# changed, so a mutation never alters the length and the copies of a window are scored in
# batches. One mutated window serves every site it covers, so the work is counted in mutated
# windows, not in sites. PROTEINS limits how many test proteins are scanned, so that the
# rate can be measured before the scan is run in full.
#   A residue outside the +-20 window of a site can still change its embeddings, since ESM-2
# is contextual, but those pairs are not recorded here.
#   Each protein is written as it finishes and a protein already written is skipped, so a
# run that is cut short carries on from where it stopped when the cell is run again.
# ---------------------------------------------------------------------------
PROTEINS, SAMPLE_SEED = 100, 0                 # None for every test protein
REPLACEMENTS = list('ACDEFGHIKLMNPQRSTVWY')    # or ['<mask>'], which denies the identity
ESM_PATH, MAX_TOKENS = 'facebook/esm2_t30_150M_UR50D', 65536   # as in notebooks 02 and 05
MAX_RES, OVERLAP, K = 1022, 256, 20
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
KIND = 'mask' if REPLACEMENTS == ['<mask>'] else f'{len(REPLACEMENTS)}_residues'
SCAN_DIR = f'{OUT_DIR}/occlusion/{KIND}_{"all" if PROTEINS is None else PROTEINS}_proteins'
os.makedirs(SCAN_DIR, exist_ok=True)

final = torch.load('data_processed/final_model/final_model.pt', map_location='cpu')
state = final['state']
clf = torch.nn.Sequential(torch.nn.Linear(state['0.weight'].shape[1], state['0.weight'].shape[0]),
                          torch.nn.ReLU(), torch.nn.Dropout(0.0),
                          torch.nn.Linear(state['0.weight'].shape[0], 1))
clf.load_state_dict(state)
clf.to(DEVICE).eval()
f_mean = torch.as_tensor(final['mean'], dtype=torch.float32, device=DEVICE)
f_std = torch.as_tensor(final['std'], dtype=torch.float32, device=DEVICE)

tokenizer = AutoTokenizer.from_pretrained(ESM_PATH)
esm = EsmModel.from_pretrained(ESM_PATH, add_pooling_layer=False).to(DEVICE).eval()
TOKEN_OF = {name: (tokenizer.mask_token_id if name == '<mask>'
                   else tokenizer.convert_tokens_to_ids(name)) for name in REPLACEMENTS}
assert all(token is not None and token != tokenizer.unk_token_id for token in TOKEN_OF.values()), TOKEN_OF

def window_starts(length):
    """0-based start of each window, as in notebook 02: the fewest windows of MAX_RES
    residues overlapping by at least OVERLAP, spaced evenly from the first to the last."""
    if length <= MAX_RES:
        return [0]
    n = int(np.ceil((length - OVERLAP) / (MAX_RES - OVERLAP)))
    return [round(i * (length - MAX_RES) / (n - 1)) for i in range(n)]

def logits_of(base, mutations, offsets):
    """Logit of the sites at the given offsets, for the window itself and for each mutation.

    A mutation is the index of a residue in the window and the token to put in its place.
    The features are those of notebook 02: the embedding of the site and the mean embedding
    of its +-20 neighbours, cut at the window edge.
    """
    length = base.shape[0] - 2
    index = torch.as_tensor(offsets, device=DEVICE)
    low, high = torch.clamp(index - K, min=0), torch.clamp(index + K + 1, max=length)
    copies = [None] + list(mutations)
    out = np.empty((len(copies), len(offsets)), dtype=np.float32)
    step = max(1, MAX_TOKENS // (length + 2))
    for first in range(0, len(copies), step):
        part = copies[first:first + step]
        tokens = base.repeat(len(part), 1)
        for row, change in enumerate(part):
            if change is not None:
                tokens[row, change[0] + 1] = change[1]
        with torch.no_grad():
            hidden = esm(input_ids=tokens,
                         attention_mask=torch.ones_like(tokens)).last_hidden_state[:, 1:length + 1]
            cumulative = torch.cumsum(hidden.float(), dim=1)
            cumulative = torch.cat([torch.zeros_like(cumulative[:, :1]), cumulative], dim=1)
            window_mean = (cumulative[:, high] - cumulative[:, low]) / (high - low)[None, :, None]
            features = torch.cat([hidden[:, index].float(), window_mean], dim=2)
            out[first:first + step] = clf((features - f_mean) / f_std).squeeze(2).cpu().numpy()
    return out

# The test proteins, and the window each of their sites is scored in. A sample is drawn
# from the test proteins that carry at least one reported site, since a protein without one
# contributes nothing to the comparison, and it is drawn at random from a fixed seed, so the
# proteins are not chosen by how the model scores them.
atlas = pd.read_parquet('data_processed/atlas5_proteins.parquet')
atlas = atlas[atlas['split'] == 'test'].reset_index(drop=True)
every = len(atlas)
if PROTEINS is not None:
    with_site = set(sites.loc[sites['label'] == 'positive', 'protein_id'])
    atlas = (atlas[atlas['protein_id'].isin(with_site)]
             .sample(PROTEINS, random_state=SAMPLE_SEED).sort_values('protein_id')
             .reset_index(drop=True))
    print(f'{len(atlas)} of the {len(with_site)} test proteins with a reported site')
label_of = sites.set_index(['protein_id', 'position'])['label']
stored = pd.read_parquet('data_processed/final_model/test_scores.parquet').set_index(
    ['protein_id', 'position'])

def shard_of(protein_id):
    """File of one protein, with the characters an identifier may carry made safe."""
    return f'{SCAN_DIR}/' + ''.join(c if c.isalnum() or c in '-_.' else '_' for c in protein_id) + '.parquet'

done, mutated_windows, checked, started = 0, 0, [], time.perf_counter()
for protein_id, sequence in tqdm(list(zip(atlas['protein_id'], atlas['sequence'])), desc='proteins'):
    if os.path.exists(shard_of(protein_id)):
        continue
    rows = []
    length = len(sequence)
    windows = [(start + 1, min(length, MAX_RES)) for start in window_starts(length)]
    for first_position, window_length in windows:
        last_position = first_position + window_length - 1
        # Each site is scored in the window where it is most central, as in notebook 02
        here = [p for p in range(first_position, last_position + 1) if sequence[p - 1] in 'ST'
                and max(((f, min(p - f, f + n - 1 - p)) for f, n in windows if f <= p <= f + n - 1),
                        key=lambda item: item[1])[0] == first_position]
        if not here:
            continue
        offsets = [p - first_position for p in here]
        base = tokenizer(sequence[first_position - 1:last_position],
                         return_tensors='pt')['input_ids'][0].to(DEVICE)

        mutations, changes = [], []
        for position in sorted({p for site in here
                                for p in range(max(site - K, first_position),
                                               min(site + K, last_position) + 1)}):
            for replacement in REPLACEMENTS:
                if replacement == sequence[position - 1]:
                    continue
                mutations.append((position - first_position, TOKEN_OF[replacement]))
                changes.append((position, replacement))
        values = logits_of(base, mutations, offsets)
        baseline, mutated_logits = values[0], values[1:]
        mutated_windows += len(mutations)

        for site, before in zip(here, baseline):
            if (protein_id, site) in stored.index and 'logit' in stored.columns:
                checked.append(abs(float(before) - float(stored.at[(protein_id, site), 'logit'])))
        for (position, replacement), mutated in zip(changes, mutated_logits):
            for site, before, after in zip(here, baseline, mutated):
                if abs(position - site) > K:
                    continue
                rows.append({'protein_id': protein_id, 'position': site,
                             'residue': sequence[site - 1],
                             'label': label_of.get((protein_id, site), 'unknown'),
                             'offset': position - site, 'replaced': sequence[position - 1],
                             'replacement': replacement, 'baseline logit': float(before),
                             'mutated logit': float(after), 'change': float(after - before)})

    pd.DataFrame(rows).to_parquet(shard_of(protein_id), index=False)
    done += 1

scan = pd.concat([pd.read_parquet(shard_of(protein_id)) for protein_id in atlas['protein_id']],
                 ignore_index=True)

seconds = time.perf_counter() - started
if checked:
    print(f'baseline against the stored test logits: largest difference {max(checked):.4f}')
print(f'{len(atlas)} proteins, {len(atlas) - done} of them already written, {len(scan):,} '
      f'rescored pairs in all')
if done:
    print(f'{done} proteins scanned now: {mutated_windows:,} mutated windows in '
          f'{seconds / 60:.1f} minutes ({mutated_windows / seconds:.1f} windows per second), '
          f'so the {every} test proteins would take {seconds / done * every / 3600:.1f} hours '
          f'with these replacements')

# %%
import glob

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

# ---------------------------------------------------------------------------
# How much each position of the window matters (reviewer 1, point 4). The scan gives, for
# every site and every position of its window, the logit of the model when that position
# carries each of the other 19 amino acids, the protein's own residue supplying the
# twentieth value with a change of zero. The spread of those 20 values is how much the
# prediction at that site depends on that position, whatever the identity put there, and the
# mean spread over sites, read against the offset, says which neighbourhood the model reads.
#   The site itself, offset 0, is left out: 18 of its 20 replacements turn the site into a
# residue the pipeline never scores, so their logits are not comparable with the ones of a
# neighbouring position. The exchange of the acceptor, serine for threonine and the reverse,
# is read apart in the cell below.
#   The sites of one protein share a sequence and a window, so the interval comes from
# resampling proteins, as everywhere in this notebook, and the sums are accumulated per
# protein once so that a replicate is a product with those sums.
# ---------------------------------------------------------------------------
SCAN_DIR = f'{OUT_DIR}/occlusion/20_residues_100_proteins'
REPLACED = 20                                  # amino acids put at a position, the original one included

shards = sorted(glob.glob(f'{SCAN_DIR}/*.parquet'))
scan = pd.concat([pd.read_parquet(path, columns=['protein_id', 'position', 'residue', 'label',
                                                 'offset', 'replaced', 'replacement', 'change'])
                  for path in tqdm(shards, desc='reading the scan')], ignore_index=True)
scan = scan[(scan['label'] != 'masked') & (scan['offset'] != 0)]
assert (scan['offset'] != 0).all(), 'a mutation of the site itself is still in the scan'
for column in ('protein_id', 'residue', 'label', 'replaced', 'replacement'):
    scan[column] = scan[column].astype('category')          # ten million rows of short strings
print(f'{len(scan):,} rescored pairs on {scan["protein_id"].nunique()} proteins, '
      f'{len(scan.groupby(["protein_id", "position"])):,} sites, offset 0 left out')

# The spread of the 20 values at each site and offset, from their sum and their sum of squares
scan['square'] = scan['change'] ** 2
site = scan.groupby(['protein_id', 'position', 'residue', 'label', 'offset'], observed=True).agg(
    total=('change', 'sum'), squares=('square', 'sum'), counted=('change', 'size')).reset_index()
assert (site['counted'] == REPLACED - 1).all(), 'a position does not carry 19 replacements'
mean = site['total'] / REPLACED                              # the original residue adds a zero
site['spread'] = np.sqrt(np.maximum(site['squares'] / REPLACED - mean ** 2, 0))

GROUPINGS = [('residue type', {'S': 'serines', 'T': 'threonines'}, 'residue'),
             ('site', {'positive': 'sites reported by experiment',
                       'negative': 'sites not reported'}, 'label')]
COLOURS = ['#2a78d6', '#8a8984']

rows = []
for kind, names, column in GROUPINGS:
    for value, caption in names.items():
        part = site[site[column] == value]
        # observed=True so that only the proteins that carry such a site are resampled
        per_protein = (part.groupby(['protein_id', 'offset'], observed=True)['spread']
                       .agg(['sum', 'size']).unstack('offset', fill_value=0.0))
        totals = per_protein['sum'].to_numpy()
        counts = per_protein['size'].to_numpy().astype(np.float64)
        offsets = per_protein['sum'].columns.to_numpy()
        n_proteins = len(per_protein)

        generator = np.random.default_rng(SEED)
        draws = np.empty((B, len(offsets)))
        for replicate in range(B):
            times = np.bincount(generator.integers(0, n_proteins, n_proteins),
                                minlength=n_proteins).astype(np.float64)
            draws[replicate] = (times @ totals) / (times @ counts)
        point = totals.sum(axis=0) / counts.sum(axis=0)
        for index, offset in enumerate(offsets):
            rows.append({'grouping': kind, 'group': caption, 'offset': int(offset),
                         'mean spread': point[index],
                         'ci low': np.percentile(draws[:, index], 2.5),
                         'ci high': np.percentile(draws[:, index], 97.5),
                         'sites': int(counts.sum(axis=0)[index]), 'proteins': n_proteins})

profile = pd.DataFrame(rows)
profile.to_csv(f'{OUT_DIR}/scan_profile.csv', index=False)

fig, axes = plt.subplots(len(GROUPINGS), 1, figsize=(180 / 25.4, 120 / 25.4), layout='constrained',
                         sharey=True)
for panel, (ax, (kind, names, _)) in enumerate(zip(axes, GROUPINGS)):
    for colour, caption in zip(COLOURS, names.values()):
        # Reindexed on every offset, so the line breaks at the site instead of crossing it
        part = profile[profile['group'] == caption].set_index('offset').reindex(OFFSETS)
        ax.plot(OFFSETS, part['mean spread'], color=colour, label=caption)
        ax.fill_between(OFFSETS, part['ci low'], part['ci high'], color=colour, alpha=0.25,
                        linewidth=0)
    ax.set_title(f'({"AB"[panel]}) by {kind}', loc='left')
    ax.set_ylabel('mean spread of the logit')
    ax.set_xticks(range(-WINDOW, WINDOW + 1, 4))
    ax.legend(frameon=False, loc='upper right')
axes[-1].set_xlabel('Position relative to the site')
save_figure(fig, 'figure_substitution_profile')
plt.show()

print('\nthe positions the prediction depends on most, by group')
for caption, part in profile.groupby('group', sort=False):
    strongest = part.sort_values('mean spread', ascending=False).head(8)
    print(f'\n{caption}')
    print(strongest[['offset', 'mean spread', 'ci low', 'ci high', 'sites']].to_string(
        index=False, float_format='{:.4f}'.format))

# %%
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

# ---------------------------------------------------------------------------
# Which amino acid the model wants at each position (reviewer 1, point 4). The cell above
# reads how much a position matters, whatever is put there. Here the identity is read: at
# each position of the window, the twenty amino acids give twenty logits for a site, and the
# deviation of one of them from their mean is how far that residue raises or lowers the
# prediction against a neutral choice at that position. Averaged over sites it gives one
# value per position and amino acid.
#   The logit is a log odds in natural logarithm, so the deviation divided by the logarithm
# of 2 is a log2 odds ratio, the same unit as the enrichment maps of the cells above, which
# lets the two be read side by side.
#   The site itself is left out for the reason given above, and the interval again comes from
# resampling proteins. A screen of 40 by 20 cells needs a p-value that can fall far below
# 0.05, and a resampled p can never fall under 1 over the number of replicates, so this cell
# uses REPLICATES rather than B. A replicate here is one product with a table of a hundred
# rows, which is why that many are affordable.
# ---------------------------------------------------------------------------
REPLICATES = 20000
RESIDUE_OF = {letter: index for index, letter in enumerate(AAS)}
OFFSET_OF = {int(offset): index for index, offset in enumerate(OFFSETS)}
TESTED_SCAN = np.ones((POSITIONS, LETTERS), dtype=bool)
TESTED_SCAN[WINDOW] = False                                  # the site itself

proteins = pd.Index(sorted(site['protein_id'].unique()))
PROTEIN_OF = {protein_id: index for index, protein_id in enumerate(proteins)}
n_proteins = len(proteins)

# The mean of the twenty values at each site and position, from the sums of the cell above
site_mean = (site.set_index(['protein_id', 'position', 'offset'])['total'] / REPLACED)
key = pd.MultiIndex.from_frame(scan[['protein_id', 'position', 'offset']])
deviation = scan['change'].to_numpy() - site_mean.reindex(key).to_numpy()
assert not np.isnan(deviation).any(), 'a mutation has no site mean'

protein_index = np.asarray(scan['protein_id'].map(PROTEIN_OF), dtype=np.int64)
offset_index = np.asarray(scan['offset'].map(OFFSET_OF), dtype=np.int64)
put_index = np.asarray(scan['replacement'].map(RESIDUE_OF), dtype=np.int64)

total = np.zeros((n_proteins, POSITIONS, LETTERS))
number = np.zeros((n_proteins, POSITIONS, LETTERS))
np.add.at(total, (protein_index, offset_index, put_index), deviation)
np.add.at(number, (protein_index, offset_index, put_index), 1.0)

# The residue the protein already carries is the twentieth value, whose change is zero, so
# its deviation is minus the mean of the twenty
own = scan.drop_duplicates(['protein_id', 'position', 'offset'])[
    ['protein_id', 'position', 'offset', 'replaced']]
own_mean = site_mean.reindex(pd.MultiIndex.from_frame(
    own[['protein_id', 'position', 'offset']])).to_numpy()
assert not np.isnan(own_mean).any(), 'a site and position has no mean'
own_where = (np.asarray(own['protein_id'].map(PROTEIN_OF), dtype=np.int64),
             np.asarray(own['offset'].map(OFFSET_OF), dtype=np.int64),
             np.asarray(own['replaced'].map(RESIDUE_OF), dtype=np.int64))
np.add.at(total, own_where, -own_mean)
np.add.at(number, own_where, 1.0)

BITS = np.log(2)
flat_total = total.reshape(n_proteins, POSITIONS * LETTERS)
flat_number = number.reshape(n_proteins, POSITIONS * LETTERS)

def preference_of(summed, counted):
    """Mean deviation of each cell, as a log2 odds ratio, blank where nothing was counted."""
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(counted > 0, summed / np.maximum(counted, 1), np.nan).reshape(
            POSITIONS, LETTERS) / BITS

point = preference_of(flat_total.sum(axis=0), flat_number.sum(axis=0))
generator = np.random.default_rng(SEED)
draws = np.empty((REPLICATES, POSITIONS, LETTERS))
for replicate in range(REPLICATES):
    times = np.bincount(generator.integers(0, n_proteins, n_proteins),
                        minlength=n_proteins).astype(np.float64)
    draws[replicate] = preference_of(times @ flat_total, times @ flat_number)

with np.errstate(invalid='ignore'):
    below, above = np.nanmean(draws <= 0, axis=0), np.nanmean(draws >= 0, axis=0)
p = np.maximum(2 * np.minimum(below, above), 1 / REPLICATES)
tested = TESTED_SCAN & np.isfinite(point)
adjusted = np.full(p.shape, np.nan)
adjusted[tested] = multipletests(p[tested], method='fdr_bh')[1]

# The row of the site itself holds no draw at all, which nanpercentile reports as a warning
warnings.filterwarnings('ignore', message='All-NaN slice encountered')

rows = []
for position in range(POSITIONS):
    if position == WINDOW:
        continue
    for column in range(LETTERS):
        rows.append({'position': int(OFFSETS[position]), 'amino acid': AAS[column],
                     'log2 odds ratio': point[position, column],
                     'ci low': np.nanpercentile(draws[:, position, column], 2.5),
                     'ci high': np.nanpercentile(draws[:, position, column], 97.5),
                     'p adjusted': adjusted[position, column],
                     'sites': int(number.sum(axis=0)[position, column])})
preference = pd.DataFrame(rows)
preference.to_csv(f'{OUT_DIR}/scan_preferences.csv', index=False)

colours = plt.get_cmap('PuOr_r').copy()
colours.set_bad('#f2f2f0')
fig, ax = plt.subplots(figsize=(180 / 25.4, 70 / 25.4), layout='constrained')
shown = point.copy()
shown[WINDOW] = np.nan
image = ax.imshow(shown.T, cmap=colours, vmin=-0.5, vmax=0.5, aspect='auto')
ax.set_title('What the model asks for: the logit when an amino acid is put at a position, '
             'against the mean of the twenty', loc='left')
ax.set_xticks(range(0, POSITIONS, 4), [f'{o:+d}' if o else '0' for o in OFFSETS[::4]])
ax.set_yticks(range(LETTERS), list(AAS))
ax.tick_params(length=0)
ax.set_xlabel('Position relative to the site')
fig.colorbar(image, ax=ax, label='log2 odds ratio, orange raises the prediction', pad=0.01)
save_figure(fig, 'figure_substitution_preferences')
plt.show()

print(f'{int((preference["p adjusted"] < ALPHA).sum())} of {(POSITIONS - 1) * LETTERS} cells '
      f'differ from the mean of their position (p < {ALPHA} after correction)')
print('\nwhat raises the prediction most, then what lowers it most')
ordered = preference[preference['p adjusted'] < ALPHA].sort_values('log2 odds ratio',
                                                                   ascending=False)
for part in (ordered.head(DEPTH), ordered.tail(DEPTH).iloc[::-1]):
    print(part.to_string(index=False, float_format='{:.4f}'.format) if len(part) else '  none')

# %%
import logomaker
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# What the model asks for, drawn as a logo (reviewer 1, point 4). The map of the cell above
# holds, for each position of the window and each amino acid, how far the logit moves when
# that residue is put there against the mean of the twenty, in log2 odds. Those values are
# letter heights here, so a letter above the line raises the prediction and a letter below
# lowers it, and the figure can be read against the logo of the reported sites, which is
# drawn in the same units from counts rather than from mutations.
#   The site itself is left at zero, its mutations being the exchange of the acceptor, which
# is read apart.
# ---------------------------------------------------------------------------
PREFERENCE_COLOURS = {}
for group, colour in [('AVLIMFW', '#2a78d6'),     # hydrophobic
                      ('P', '#1b1b1b'),           # proline, drawn apart since it carries the signal
                      ('STNQYCG', '#8a8984'),     # polar and small
                      ('DE', '#5b3a8e'),          # acidic
                      ('KRH', '#d9730d')]:        # basic
    PREFERENCE_COLOURS.update({letter: colour for letter in group})
assert set(PREFERENCE_COLOURS) == set(AAS), 'an amino acid has no colour'

frame = pd.DataFrame(point, index=OFFSETS, columns=list(AAS)).fillna(0.0)
frame.loc[0] = 0.0                                  # the acceptor is read apart
limit = max(frame[frame > 0].sum(axis=1).max(), -frame[frame < 0].sum(axis=1).min())

fig, ax = plt.subplots(figsize=(180 / 25.4, 55 / 25.4), layout='constrained')
logomaker.Logo(frame, ax=ax, color_scheme=PREFERENCE_COLOURS, flip_below=False,
               stack_order='big_on_top', show_spines=False)
ax.set_ylim(-limit * 1.05, limit * 1.05)
ax.axhline(0, color='#1b1b1b', linewidth=1)
ax.set_xticks(range(-WINDOW, WINDOW + 1, 4))
ax.set_ylabel('log2 odds ratio')
ax.set_xlabel('Position relative to the site')
ax.set_title('What the model asks for: the change of the logit when an amino acid is put at a '
             'position, against the mean of the twenty', loc='left')
save_figure(fig, 'figure_logo_preferences')
plt.show()

strongest = (preference.assign(size=lambda f: f['log2 odds ratio'].abs())
             .sort_values('size', ascending=False).drop(columns='size').head(12))
print('the twelve letters the logo draws tallest')
print(strongest[['position', 'amino acid', 'log2 odds ratio', 'ci low', 'ci high',
                 'p adjusted']].to_string(index=False, float_format='{:.4f}'.format))

# %%
import pandas as pd

# ---------------------------------------------------------------------------
# The cells of the preference map that the manuscript reports (reviewer 1, point 4). With
# 12,500 sites behind each cell, 729 of the 800 differ from the mean of their position, so
# significance separates almost nothing and the size of the effect is what matters. The rule
# here is fixed and stated in the table: the TOP cells that raise the prediction most and the
# TOP that lower it most, ranked by the mean change itself. Ties are broken by position and
# then by amino acid, so the selection is the same whenever the cell is run.
#   The full map stays in scan_preferences.csv, which the data record carries.
# ---------------------------------------------------------------------------
TOP = 10

preference = pd.read_csv(f'{OUT_DIR}/scan_preferences.csv')
ordered = preference.sort_values(['log2 odds ratio', 'position', 'amino acid'],
                                 ascending=[False, True, True])
selected = pd.concat([ordered.head(TOP).assign(direction='raises the prediction'),
                      ordered.tail(TOP).iloc[::-1].assign(direction='lowers the prediction')],
                     ignore_index=True)
selected = selected[['direction', 'position', 'amino acid', 'log2 odds ratio', 'ci low',
                     'ci high', 'p adjusted', 'sites']]
selected.to_csv(f'{OUT_DIR}/scan_preferences_reported.csv', index=False)

print(f'{len(preference):,} cells in the map, {int((preference["p adjusted"] < ALPHA).sum()):,} '
      f'of them with p < {ALPHA} after correction')
print(f'the {TOP} strongest in each direction, written to scan_preferences_reported.csv')
print(selected.to_string(index=False, float_format='{:.4f}'.format))

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from tqdm.auto import tqdm

# ---------------------------------------------------------------------------
# What the model asks for, against what the sites of those proteins show (reviewer 1, point
# 4). The cell above reads the model by changing residues, which gives, for each position and
# amino acid, a log2 odds ratio of the prediction. The same proteins also carry reported
# sites, and counting their windows as in the first cells gives, for the same position and
# amino acid, a log2 ratio of frequencies. The two are built from different things, one from
# the behaviour of the model under mutation and one from the sequences of the sites, so their
# agreement says whether the model acts on the signature the data carries.
#   The counting is restricted to the scanned proteins, so that both maps rest on the same
# sequences. The site itself is left out of both, and the interval of the correlation comes
# from leaving out one protein at a time, as in the comparison cell above.
# ---------------------------------------------------------------------------
scanned_sites = sites[sites['protein_id'].isin(proteins) & (sites['label'] != 'masked')]
scanned_sequences = sequence_of.loc[proteins]
window, protein_of, counted_proteins = windows_of(scanned_sequences, scanned_sites['protein_id'],
                                                  scanned_sites['position'].to_numpy(),
                                                  scanned_sites['residue'].to_numpy())
assert counted_proteins == n_proteins, 'the counted proteins are not the scanned ones'
assert list(scanned_sequences.index) == list(proteins), 'the proteins are in a different order'

counts = {name: counts_per_protein(window, protein_of, n_proteins,
                                   (scanned_sites['label'] == name).to_numpy())
          for name in ('positive', 'negative')}
print(f'{n_proteins} scanned proteins carry {len(scanned_sites):,} sites that are not masked, '
      f'{int((scanned_sites["label"] == "positive").sum()):,} of them reported')

def counted_of(tables):
    """log2 ratio of the frequencies around reported and unreported sites."""
    return np.log2(frequencies(tables['positive']) / frequencies(tables['negative']))

def agreement(first, second):
    """Pearson and Spearman over the cells that carry a comparison."""
    a, b = first[TESTED_SCAN], second[TESTED_SCAN]
    keep = np.isfinite(a) & np.isfinite(b)
    return np.corrcoef(a[keep], b[keep])[0, 1], spearmanr(a[keep], b[keep]).statistic

counted_map = counted_of({name: table.sum(axis=0) for name, table in counts.items()})
estimate = np.array(agreement(counted_map, point))

left_out = []
for index in tqdm(range(n_proteins), desc='leaving out one protein'):
    without_counts = counted_of({name: table.sum(axis=0) - table[index]
                                 for name, table in counts.items()})
    without_model = preference_of(flat_total.sum(axis=0) - flat_total[index],
                                  flat_number.sum(axis=0) - flat_number[index])
    left_out.append(agreement(without_counts, without_model))
left_out = np.array(left_out)
error = np.sqrt((n_proteins - 1) / n_proteins
                * ((left_out - left_out.mean(axis=0)) ** 2).sum(axis=0))
for index, name in enumerate(('Pearson', 'Spearman')):
    print(f'{name} correlation of what the model asks for with what the sites show: '
          f'{estimate[index]:.3f} (95% interval '
          f'{np.clip(estimate[index] - 1.96 * error[index], -1, 1):.3f} to '
          f'{np.clip(estimate[index] + 1.96 * error[index], -1, 1):.3f})')

rows = []
for position in range(POSITIONS):
    if position == WINDOW:
        continue
    for column in range(LETTERS):
        rows.append({'position': int(OFFSETS[position]), 'amino acid': AAS[column],
                     'log2 odds ratio, model': point[position, column],
                     'log2 ratio, counted': counted_map[position, column],
                     'p adjusted, model': adjusted[position, column],
                     'count around reported sites':
                         int(counts['positive'].sum(axis=0)[position, column]),
                     'count around unreported sites':
                         int(counts['negative'].sum(axis=0)[position, column])})
against = pd.DataFrame(rows)
against.to_csv(f'{OUT_DIR}/scan_model_against_counts.csv', index=False)

# --- the 800 cells, one against the other ----------------------------------------------
fig, ax = plt.subplots(figsize=(180 / 25.4, 110 / 25.4), layout='constrained')
ax.axhline(0, color='#c8c7c2', linewidth=1)
ax.axvline(0, color='#c8c7c2', linewidth=1)
ax.scatter(against['log2 ratio, counted'], against['log2 odds ratio, model'], s=10,
           color='#2a78d6', alpha=0.5, linewidth=0)
named = against.reindex(against['log2 odds ratio, model'].abs().sort_values(
    ascending=False).index).head(DEPTH)
for _, row in named.iterrows():
    ax.annotate(f'{row["amino acid"]} {row["position"]:+d}',
                (row['log2 ratio, counted'], row['log2 odds ratio, model']),
                textcoords='offset points', xytext=(4, 3), fontsize=8)
ax.set_xlabel('log2 ratio of frequencies around the reported sites of these proteins')
ax.set_ylabel('log2 odds ratio of the model\nwhen the residue is put there')
ax.set_title(f'What the model asks for against what the sites show, {n_proteins} proteins, '
             f'{int(TESTED_SCAN.sum()):,} positions and amino acids\n'
             f'Pearson {estimate[0]:.3f}, Spearman {estimate[1]:.3f}', loc='left')
save_figure(fig, 'figure_model_against_counts')
plt.show()

print('\nthe cells the model asks for most strongly, with what the sites show there')
print(named[['position', 'amino acid', 'log2 odds ratio, model', 'log2 ratio, counted',
             'count around reported sites']].to_string(index=False,
                                                       float_format='{:.3f}'.format))

# %%
import os
import time

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm
from transformers import AutoTokenizer, EsmModel

# ---------------------------------------------------------------------------
# The acceptor exchanged on every site of the test set and of the external studies (reviewer
# 1, points 2 and 4). The scan above answers what the model asks for around a site, at the
# price of 820 rescored copies per site, which is why it runs on a sample of proteins. The
# question here needs one copy per site: the serine of a site is turned into a threonine, or
# the threonine into a serine, and nothing else of the sequence is touched. The change of the
# logit is then the preference of the model between the two acceptors in the very same
# context, which no counting of sequences can give, since a site is one residue or the other
# and never both.
#   Windows, features and the classifier are those of notebooks 02 and 05, as in the scan
# above, and the baseline is the unmutated protein. The baselines are compared with the
# logits those notebooks stored, which checks that this cell reproduces the pipeline.
#   Each protein is written as it finishes and a protein already written is skipped, so a run
# that is cut short carries on when the cell is run again.
# ---------------------------------------------------------------------------
ESM_PATH, MAX_TOKENS = 'facebook/esm2_t30_150M_UR50D', 65536   # as in notebooks 02 and 05
MAX_RES, OVERLAP, K = 1022, 256, 20
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
OTHER_ACCEPTOR = {'S': 'T', 'T': 'S'}

final = torch.load('data_processed/final_model/final_model.pt', map_location='cpu')
state = final['state']
clf = torch.nn.Sequential(torch.nn.Linear(state['0.weight'].shape[1], state['0.weight'].shape[0]),
                          torch.nn.ReLU(), torch.nn.Dropout(0.0),
                          torch.nn.Linear(state['0.weight'].shape[0], 1))
clf.load_state_dict(state)
clf.to(DEVICE).eval()
f_mean = torch.as_tensor(final['mean'], dtype=torch.float32, device=DEVICE)
f_std = torch.as_tensor(final['std'], dtype=torch.float32, device=DEVICE)

tokenizer = AutoTokenizer.from_pretrained(ESM_PATH)
esm = EsmModel.from_pretrained(ESM_PATH, add_pooling_layer=False).to(DEVICE).eval()
TOKEN_OF = {name: tokenizer.convert_tokens_to_ids(name) for name in 'ST'}
assert all(token is not None and token != tokenizer.unk_token_id
           for token in TOKEN_OF.values()), TOKEN_OF

def window_starts(length):
    """0-based start of each window, as in notebook 02: the fewest windows of MAX_RES
    residues overlapping by at least OVERLAP, spaced evenly from the first to the last."""
    if length <= MAX_RES:
        return [0]
    n = int(np.ceil((length - OVERLAP) / (MAX_RES - OVERLAP)))
    return [round(i * (length - MAX_RES) / (n - 1)) for i in range(n)]

def logits_of(base, mutations, offsets):
    """Logit of the sites at the given offsets, for the window itself and for each mutation.

    A mutation is the index of a residue in the window and the token to put in its place.
    The features are those of notebook 02: the embedding of the site and the mean embedding
    of its +-20 neighbours, cut at the window edge.
    """
    length = base.shape[0] - 2
    index = torch.as_tensor(offsets, device=DEVICE)
    low, high = torch.clamp(index - K, min=0), torch.clamp(index + K + 1, max=length)
    copies = [None] + list(mutations)
    out = np.empty((len(copies), len(offsets)), dtype=np.float32)
    step = max(1, MAX_TOKENS // (length + 2))
    for first in range(0, len(copies), step):
        part = copies[first:first + step]
        tokens = base.repeat(len(part), 1)
        for row, change in enumerate(part):
            if change is not None:
                tokens[row, change[0] + 1] = change[1]
        with torch.no_grad():
            hidden = esm(input_ids=tokens,
                         attention_mask=torch.ones_like(tokens)).last_hidden_state[:, 1:length + 1]
            cumulative = torch.cumsum(hidden.float(), dim=1)
            cumulative = torch.cat([torch.zeros_like(cumulative[:, :1]), cumulative], dim=1)
            window_mean = (cumulative[:, high] - cumulative[:, low]) / (high - low)[None, :, None]
            features = torch.cat([hidden[:, index].float(), window_mean], dim=2)
            out[first:first + step] = clf((features - f_mean) / f_std).squeeze(2).cpu().numpy()
    return out

# The two sets: the proteins, the label of each site and the logits already stored for them
test_proteins = pd.read_parquet('data_processed/atlas5_proteins.parquet')
test_proteins = test_proteins[test_proteins['split'] == 'test'][['protein_id', 'sequence']]
external_proteins = pd.read_parquet('data_processed/external_proteins.parquet')[
    ['seq_id', 'sequence']].rename(columns={'seq_id': 'protein_id'})
pooled_labels = labels[labels['unit'] == POOLED]

SETS = [('test split', test_proteins,
         sites.set_index(['protein_id', 'position'])['label'],
         pd.read_parquet('data_processed/final_model/test_scores.parquet').set_index(
             ['protein_id', 'position'])['logit']),
        ('external studies', external_proteins,
         pooled_labels.set_index(['seq_id', 'position'])['label'],
         pd.read_parquet('data_processed/final_model/external_scores.parquet').set_index(
             ['seq_id', 'position'])['logit'])]

def scan_set(name, proteins, label_of, stored):
    """Every S/T of every protein of one set, with its acceptor exchanged."""
    directory = f'{OUT_DIR}/occlusion/exchange_{name.split()[0]}'
    os.makedirs(directory, exist_ok=True)

    def shard_of(protein_id):
        return f'{directory}/' + ''.join(
            c if c.isalnum() or c in '-_.' else '_' for c in protein_id) + '.parquet'

    done, exchanged_sites, checked, started = 0, 0, [], time.perf_counter()
    for protein_id, sequence in tqdm(list(zip(proteins['protein_id'], proteins['sequence'])),
                                     desc=f'proteins, {name}'):
        if os.path.exists(shard_of(protein_id)):
            continue
        rows, length = [], len(sequence)
        windows = [(start + 1, min(length, MAX_RES)) for start in window_starts(length)]
        for first_position, window_length in windows:
            last_position = first_position + window_length - 1
            # Each site is scored in the window where it is most central, as in notebook 02
            here = [p for p in range(first_position, last_position + 1)
                    if sequence[p - 1] in 'ST'
                    and max(((f, min(p - f, f + n - 1 - p)) for f, n in windows
                             if f <= p <= f + n - 1), key=lambda item: item[1])[0] == first_position]
            if not here:
                continue
            offsets = [p - first_position for p in here]
            base = tokenizer(sequence[first_position - 1:last_position],
                             return_tensors='pt')['input_ids'][0].to(DEVICE)
            # One mutated copy per site, each carrying the exchange of that site alone
            mutations = [(offset, TOKEN_OF[OTHER_ACCEPTOR[sequence[site - 1]]])
                         for site, offset in zip(here, offsets)]
            values = logits_of(base, mutations, offsets)
            baseline = values[0]
            exchanged_sites += len(mutations)

            for place, (site, before) in enumerate(zip(here, baseline)):
                after = float(values[1 + place, place])        # the copy that carries this site
                if (protein_id, site) in stored.index:
                    checked.append(abs(float(before) - float(stored.at[(protein_id, site)])))
                rows.append({'protein_id': protein_id, 'position': site,
                             'residue': sequence[site - 1],
                             'label': label_of.get((protein_id, site), 'unknown'),
                             'replacement': OTHER_ACCEPTOR[sequence[site - 1]],
                             'baseline logit': float(before), 'mutated logit': after,
                             'change': after - float(before)})

        # Written beside the file and renamed, so an interrupted write never leaves a shard
        # that looks finished
        pd.DataFrame(rows).to_parquet(shard_of(protein_id) + '.part', index=False)
        os.replace(shard_of(protein_id) + '.part', shard_of(protein_id))
        done += 1

    frame = pd.concat([pd.read_parquet(shard_of(protein_id))
                       for protein_id in proteins['protein_id']], ignore_index=True)
    seconds = time.perf_counter() - started
    if checked:
        print(f'{name}: baseline against the stored logits, largest difference {max(checked):.4f}')
    print(f'{name}: {len(proteins):,} proteins, {len(proteins) - done:,} of them already written, '
          f'{len(frame):,} sites exchanged in all')
    if done:
        print(f'{name}: {exchanged_sites:,} sites exchanged now in {seconds / 60:.1f} minutes '
              f'({exchanged_sites / seconds:.1f} sites per second)')
    return frame.assign(set=name)

exchange_scan = pd.concat([scan_set(name, proteins, label_of, stored)
                           for name, proteins, label_of, stored in SETS], ignore_index=True)
print(f'\n{len(exchange_scan):,} sites exchanged over the two sets, '
      f'{int((exchange_scan["label"] != "masked").sum()):,} of them not masked')

# %%
import glob

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

# ---------------------------------------------------------------------------
# The acceptor itself (reviewer 1, points 2 and 4). The scan above turned the serine of every
# site into a threonine, and every threonine into a serine, leaving the rest of the sequence
# alone, on the whole test set and on all the external proteins. The change of the logit is
# the preference of the model between the two acceptors in one and the same context, which no
# counting of sequences can give, since a site is one residue or the other and never both.
#   Sites reported by a study and sites not reported are read apart, and each set is read on
# its own. Residues whose state is unknown are left out: the masked ones, and the residues of
# the external proteins that no study put in a unit. The interval comes from resampling
# proteins, as everywhere in this notebook. The eight comparisons of the first table are
# planned, not a screen, so the correction is the one of Holm, applied within each table.
#   The external studies are read again one by one below, since the enrichment chemistry and
# the organism differ between them, and a protein may belong to more than one study.
# ---------------------------------------------------------------------------
EXCHANGE_DIRS = {'Test set': f'{OUT_DIR}/occlusion/exchange_test',
                 'External studies': f'{OUT_DIR}/occlusion/exchange_external'}
LABEL_OF = {'positive': 'reported by experiment', 'negative': 'not reported'}
BITS = np.log(2)

frames = []
for name, directory in EXCHANGE_DIRS.items():
    shards = sorted(glob.glob(f'{directory}/*.parquet'))
    assert shards, f'no shard under {directory}'
    part = pd.concat([pd.read_parquet(path) for path in tqdm(shards, desc=f'reading {name}')],
                     ignore_index=True)
    frames.append(part.assign(set=name))
exchange = pd.concat(frames, ignore_index=True)
known = exchange['label'].isin(list(LABEL_OF))
print(f'{len(exchange):,} sites exchanged, {int((~known).sum()):,} of them left out for a state '
      f'that is masked or outside every study')
exchange = exchange[known].reset_index(drop=True)
assert (exchange['replacement'] == exchange['residue'].map({'S': 'T', 'T': 'S'})).all(), \
    'a site was not exchanged for the other acceptor'
assert not exchange.duplicated(['set', 'protein_id', 'position']).any(), 'a site appears twice'
print(f'{len(exchange):,} kept, on {exchange["protein_id"].nunique():,} distinct proteins')

def measured(frame, **fields):
    """Mean change of the logit over the sites of a group, resampling its proteins."""
    per_protein = frame.groupby('protein_id', observed=True)['change'].agg(['sum', 'size'])
    totals = per_protein['sum'].to_numpy()
    counts = per_protein['size'].to_numpy().astype(np.float64)
    n_proteins = len(per_protein)

    generator = np.random.default_rng(SEED)
    draws = np.empty(B)
    for replicate in range(B):
        times = np.bincount(generator.integers(0, n_proteins, n_proteins),
                            minlength=n_proteins).astype(np.float64)
        draws[replicate] = (times @ totals) / (times @ counts)
    point = totals.sum() / counts.sum()
    return {**fields, 'sites': int(counts.sum()), 'proteins': n_proteins,
            'change of the logit': point, 'log2 odds ratio': point / BITS,
            'ci low': np.percentile(draws, 2.5) / BITS,
            'ci high': np.percentile(draws, 97.5) / BITS,
            'p': max(2 * min((draws <= 0).mean(), (draws >= 0).mean()), 1 / B)}

def holm(frame):
    """Holm correction within one table of planned comparisons."""
    p = frame['p'].to_numpy()
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    adjusted[order] = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]).clip(max=1)
    return frame.assign(**{'p adjusted': adjusted})

rows = []
for (name, residue, label), part in tqdm(exchange.groupby(['set', 'residue', 'label'],
                                                          observed=True), desc='comparisons'):
    rows.append(measured(part, set=name, exchange=f'{residue} to {"T" if residue == "S" else "S"}',
                         site=f'{residue} sites {LABEL_OF[label]}'))
exchanged = holm(pd.DataFrame(rows))
exchanged.to_csv(f'{OUT_DIR}/scan_exchange.csv', index=False)

# The external studies one by one: a protein may belong to several, so each unit is taken from
# the label table rather than from the shards
units = labels[labels['unit'] != POOLED][['unit', 'seq_id', 'position', 'label']].rename(
    columns={'seq_id': 'protein_id'})
by_study = exchange[exchange['set'] == 'External studies'].drop(columns='label').merge(
    units, on=['protein_id', 'position'], how='inner')
by_study = by_study[by_study['label'].isin(list(LABEL_OF))]
rows = []
for (unit, residue, label), part in tqdm(by_study.groupby(['unit', 'residue', 'label'],
                                                          observed=True), desc='studies'):
    rows.append(measured(part, set=unit,
                         exchange=f'{residue} to {"T" if residue == "S" else "S"}',
                         site=f'{residue} sites {LABEL_OF[label]}'))
per_study = holm(pd.DataFrame(rows))
per_study.to_csv(f'{OUT_DIR}/scan_exchange_by_study.csv', index=False)

# --- the eight values, with their intervals --------------------------------------------
COLOUR_OF_LABEL = {'reported by experiment': '#2a78d6', 'not reported': '#8a8984'}
ordered = exchanged.sort_values(['set', 'exchange', 'site'],
                                ascending=[True, True, False]).reset_index(drop=True)
fig, ax = plt.subplots(figsize=(180 / 25.4, 95 / 25.4), layout='constrained')
ax.axvline(0, color='#1b1b1b', linewidth=1)
for place, row in ordered.iterrows():
    kind = 'reported by experiment' if 'reported by experiment' in row['site'] else 'not reported'
    ax.plot([row['ci low'], row['ci high']], [place, place], color=COLOUR_OF_LABEL[kind],
            solid_capstyle='butt')
    ax.plot(row['log2 odds ratio'], place, 'o', color=COLOUR_OF_LABEL[kind], markersize=8)
ax.set_yticks(range(len(ordered)),
              [f'{row["set"]}, {row["exchange"]}, {row["site"].split(" sites ")[1]}\n'
               f'({row["sites"]:,} sites on {row["proteins"]:,} proteins)'
               for _, row in ordered.iterrows()])
ax.set_ylim(len(ordered) - 0.5, -0.5)
ax.set_xlabel('log2 odds ratio of the exchange, the rest of the sequence untouched')
fig.suptitle('What the model makes of the acceptor itself', x=0.01, ha='left', fontsize=8)
save_figure(fig, 'figure_acceptor_exchange')
plt.show()

print('\nthe acceptor exchanged, the rest of the sequence untouched')
print('a positive value means the model scores the site higher with the new residue')
print(exchanged.to_string(index=False, float_format='{:.4f}'.format))
print('\nthe same, one external study at a time')
print(per_study.to_string(index=False, float_format='{:.4f}'.format))
