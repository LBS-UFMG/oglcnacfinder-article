# %%
import os

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score

os.chdir(os.environ.get('OGLCNACFINDER_DATA', '.'))

# ---------------------------------------------------------------------------
# Pooled comparison without the Drosophila study (reviewer 2): the pooled unit of
# notebook 12 rebuilt from the four other studies, with the same filter (proteins
# neither model had seen), the same scores and the same metrics.
# ---------------------------------------------------------------------------
OUT_DIR, TOOLS_DIR = 'data_processed/external_validation', 'data_processed/other_tools'
FLY, POOLED, NEW = 'Lei 2025', 'All studies pooled', 'All studies pooled without Lei 2025'
MIN_POSITIVES = 15
RANK = {'positive': 2, 'masked': 1, 'negative': 0}

labels = pd.read_parquet(f'{OUT_DIR}/labels_and_scores.parquet')
studies = [u for u in labels['unit'].unique() if u != POOLED]
assert FLY in studies, studies

# The new unit: every protein reported by the four other studies, with the best label of a
# site across them, exactly as the pooled unit is built from all five
others = labels[labels['unit'].isin([u for u in studies if u != FLY])]
best = (others.assign(rank=others['label'].map(RANK)).sort_values('rank', ascending=False)
        .drop_duplicates(['seq_id', 'position']).drop(columns='rank').assign(unit=NEW))
labels = pd.concat([labels, best], ignore_index=True)

scored = labels[labels['label'] != 'masked'][['unit', 'seq_id', 'position', 'label',
                                              'probability', 'called']].copy()
scored['y'] = (scored['label'] == 'positive').astype(int)
key = ['seq_id', 'position']

def merged(df, cols):
    out = scored[['unit'] + key].merge(df[key + cols], on=key, how='left', validate='many_to_one')
    assert out[cols].notna().all().all(), 'sites without a score'
    return out

model_cols = {'Our model': (scored['probability'].to_numpy(), scored['called'].to_numpy(bool))}
lm = merged(pd.read_parquet(f'{TOOLS_DIR}/LM-OGlcNAc-Site/external_scores.parquet'),
            ['score_layer33', 'call_layer33'])
model_cols['LM-OGlcNAc-Site'] = (lm['score_layer33'].to_numpy(), lm['call_layer33'].to_numpy() == 1)
pdl = pd.read_parquet(f'{TOOLS_DIR}/O-GlcNAcPRED-DL/external_scores.parquet')
pdl_score = np.full(len(scored), np.nan)
for unit in scored['unit'].unique():
    rows = (scored['unit'] == unit).to_numpy()
    runs = (pdl.groupby(key, as_index=False)['score'].mean() if unit in (POOLED, NEW)
            else pdl[pdl['study'] == unit])
    pdl_score[rows] = scored.loc[rows, key].merge(runs[key + ['score']], on=key, how='left',
                                                  validate='one_to_one')['score'].to_numpy()
assert np.isfinite(pdl_score).all()
model_cols['O-GlcNAcPRED-DL'] = (pdl_score, pdl_score >= 0.5)
stack = merged(pd.read_parquet(f'{TOOLS_DIR}/Stack-OglyPred-PLM/external_scores.parquet'), ['score', 'called'])
model_cols['Stack-OglyPred-PLM'] = (stack['score'].to_numpy(), stack['called'].to_numpy(bool))
seber = merged(pd.read_parquet(f'{TOOLS_DIR}/Seber/external_scores.parquet'),
               ['score_rnn600_75', 'score_rnn225'])
model_cols['RNN-[600,75] (Seber)'] = (seber['score_rnn600_75'].to_numpy(),
                                      seber['score_rnn600_75'].to_numpy() >= 0.60)
model_cols['RNN-225 (Seber and Braatz)'] = (seber['score_rnn225'].to_numpy(),
                                            seber['score_rnn225'].to_numpy() >= 0.60)
bsb = merged(pd.read_parquet(f'{TOOLS_DIR}/BSB2025/external_scores.parquet'), ['score', 'called'])
model_cols['BSB 2025 (Arcanjo et al.)'] = (bsb['score'].to_numpy(), bsb['called'].to_numpy(bool))

overlap = pd.read_parquet(f'{OUT_DIR}/tool_overlap.parquet').set_index('seq_id')
HOMOLOG = {'LM-OGlcNAc-Site': ['homolog_LM-OGlcNAc-Site'], 'Stack-OglyPred-PLM': ['homolog_Stack-OglyPred-PLM'],
           'RNN-[600,75] (Seber)': ['homolog_Seber'], 'RNN-225 (Seber and Braatz)': ['homolog_Seber'],
           'BSB 2025 (Arcanjo et al.)': ['homolog_BSB 2025'],
           'O-GlcNAcPRED-DL': ['homolog_O-GlcNAcPRED-DL human', 'homolog_O-GlcNAcPRED-DL mouse']}
homolog_ours = scored['seq_id'].map(overlap['homolog_ours']).to_numpy(bool)

rows = []
for tool in [m for m in model_cols if m != 'Our model']:
    homolog_tool = scored['seq_id'].map(overlap[HOMOLOG[tool]].any(axis=1)).to_numpy(bool)
    for unit in (POOLED, NEW):
        keep = (scored['unit'] == unit).to_numpy() & ~homolog_ours & ~homolog_tool
        y = scored.loc[keep, 'y'].to_numpy()
        row = {'tool': tool, 'unit': unit, 'proteins': scored.loc[keep, 'seq_id'].nunique(),
               'sites': int(keep.sum()), 'positive': int(y.sum()),
               'drawn': bool(y.sum() >= MIN_POSITIVES)}
        for who, (score, called) in [('tool', model_cols[tool]), ('ours', model_cols['Our model'])]:
            row[f'AUROC {who}'] = roc_auc_score(y, score[keep])
            row[f'AUPRC {who}'] = average_precision_score(y, score[keep])
            row[f'MCC {who}'] = matthews_corrcoef(y, called[keep])
        rows.append(row)

result = pd.DataFrame(rows)
result.to_csv(f'{OUT_DIR}/metrics_pooled_without_fly.csv', index=False)
print(result[['tool', 'unit', 'proteins', 'positive', 'AUROC tool', 'AUROC ours']]
      .to_string(index=False, float_format='{:.3f}'.format))
print(f'\nOurs higher in {(result["AUROC ours"] > result["AUROC tool"]).sum()} of {len(result)} comparisons')

# %%
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score
from statsmodels.stats.multitest import multipletests
from tqdm.auto import tqdm

# ---------------------------------------------------------------------------
# Shared definitions of the comparisons below (reviewer 1, point 1 and reviewer 2, point 1).
# Proteins are resampled, not sites, because the sites of one protein share a sequence
# context. Metrics computed at a cut-off use each model's own cut-off. Each cell makes its
# own generator from SEED, so a result does not depend on how many cells ran before it.
# ---------------------------------------------------------------------------
B, SEED = 2000, 0
METRIC_ORDER = ('AUROC', 'AUPRC', 'MCC', 'SN', 'SP', 'PPV', 'ACC')

def metrics(y, score, called):
    """AUROC, AUPRC, MCC, sensitivity, specificity, precision and accuracy.

    AUROC and AUPRC are taken from a single ordering of the scores, with tied scores grouped
    as scikit-learn does, instead of one sort for each. The values are those of roc_auc_score
    and average_precision_score, checked below, and the bootstrap runs about four times
    faster, which matters because the comparisons below draw millions of resampled sites.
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

# The two implementations are compared once, on random scores with ties, so that the faster
# one is not trusted on its own.
_generator = np.random.default_rng(SEED)
_y = (_generator.random(20000) < 0.02).astype(int)
_score = np.round(_generator.random(20000), 4)
_called = _score >= 0.9
_ours = metrics(_y, _score, _called)
_sklearn = {'AUROC': roc_auc_score(_y, _score), 'AUPRC': average_precision_score(_y, _score),
            'MCC': matthews_corrcoef(_y, _called)}
assert all(abs(_ours[m] - v) < 1e-9 for m, v in _sklearn.items()), _ours

def paired_bootstrap(y, proteins, arrays, generator, bar, desc):
    """Point values of both models and bootstrap draws of the difference, ours minus the tool.

    One progress bar is shared by every comparison of a cell, so the run leaves a single line
    of output instead of one bar per comparison.
    """
    point = {who: metrics(y, *arrays[who]) for who in arrays}
    index_of = pd.Series(np.arange(len(y))).groupby(proteins).apply(np.array)
    ids = index_of.index.to_numpy()
    draws = {m: [] for m in point['ours']}
    bar.set_description(desc)
    for _ in range(B):
        bar.update(1)
        take = np.concatenate(index_of.loc[generator.choice(ids, len(ids), replace=True)].to_numpy())
        yb = y[take]
        if yb.sum() == 0 or yb.sum() == len(yb):
            continue
        for metric, value in metrics(yb, *[a[take] for a in arrays['ours']]).items():
            draws[metric].append(value - metrics(yb, *[a[take] for a in arrays['tool']])[metric])
    return point, draws, len(ids)

def rows_of(point, draws, **fields):
    """One row per metric: both values, the difference, a 95% interval and a bootstrap p-value."""
    out = []
    for metric in point['ours']:
        d = np.array(draws[metric])
        below, above = float((d <= 0).mean()), float((d >= 0).mean())
        out.append({**fields, 'metric': metric, 'ours': point['ours'][metric],
                    'tool value': point['tool'][metric],
                    'difference': point['ours'][metric] - point['tool'][metric],
                    'ci low': float(np.percentile(d, 2.5)), 'ci high': float(np.percentile(d, 97.5)),
                    'p': max(2 * min(below, above), 1 / len(d)), 'replicates': len(d)})
    return out

def holm(frame, within=()):
    """Holm correction of the p-values across the tools of each group of comparisons."""
    frame['p adjusted'] = np.nan
    for _, group in frame.groupby(list(within) + ['metric']):
        frame.loc[group.index, 'p adjusted'] = multipletests(group['p'], method='holm')[1]
    return frame

def show(frame, columns):
    """One table per metric, in the order of METRIC_ORDER."""
    for metric in METRIC_ORDER:
        print(f'\n{metric}')
        view = frame[frame['metric'] == metric]
        print(view[columns].to_string(index=False, float_format='{:.3f}'.format))

# %%
import numpy as np
import pandas as pd
import torch

# ---------------------------------------------------------------------------
# Test set, the comparisons of Table 2. Each tool keeps the subset of notebook 15, that is
# the test proteins with no homolog (30% identity or more) among the proteins that tool was
# trained on, so the values of O-GlcNAcFinder differ between comparisons. Every tool is
# called at its own published cut-off and O-GlcNAcFinder at the cut-off chosen on the
# validation set. The metrics and the bootstrap design are those of the cell above.
# ---------------------------------------------------------------------------
TOOLS_DIR, SUM_DIR = 'data_processed/other_tools', 'data_processed/benchmark_summary'

OUR_CUTOFF = torch.load('data_processed/final_model/final_model.pt',
                        map_location='cpu')['cutoff']['probability']
ours = pd.read_parquet('data_processed/final_model/test_scores.parquet')[
    ['protein_id', 'position', 'probability']]
key = ['protein_id', 'position']

# (name in the paper, scores file, score column, call rule, overlap file, homolog column)
TOOLS = [
    ('LM-OGlcNAc-Site', 'LM-OGlcNAc-Site/test_scores.parquet', 'score_layer33',
     lambda df: df['call_layer33'].to_numpy() == 1,
     'LM-OGlcNAc-Site/training_data_git/test_protein_overlap_snapshot.csv', 'homolog_30'),
    ('O-GlcNAcPRED-DL', 'O-GlcNAcPRED-DL/test_scores.parquet', 'score_matched',
     lambda df: df['score_matched'].to_numpy() >= 0.5,
     'O-GlcNAcPRED-DL/training_data_server/test_protein_overlap_server.csv', 'matched'),
    ('RNN-[600,75] (Seber)', 'Seber/test_scores.parquet', 'score_rnn600_75',
     lambda df: df['score_rnn600_75'].to_numpy() >= 0.60,
     'Seber/test_protein_overlap.csv', 'homolog_30'),
    ('RNN-225 (Seber and Braatz)', 'Seber/test_scores.parquet', 'score_rnn225',
     lambda df: df['score_rnn225'].to_numpy() >= 0.60,
     'Seber/test_protein_overlap.csv', 'homolog_30'),
    ('Stack-OglyPred-PLM', 'Stack-OglyPred-PLM/test_scores.parquet', 'score',
     lambda df: df['score'].to_numpy() > 0.5,   # their rule: > 0.5
     'Stack-OglyPred-PLM/test_protein_overlap.csv', 'homolog_30'),
    ('BSB 2025 (Arcanjo et al.)', 'BSB2025/test_scores.parquet', 'score',
     lambda df: df['score'].to_numpy() >= 0.5,
     'BSB2025/test_protein_overlap.csv', 'homolog_30'),
]

def test_scores_of(score_file, overlap_file, homolog_col):
    """Scores of a tool and of O-GlcNAcFinder on the same test sites, and the homolog flag."""
    scores = pd.read_parquet(f'{TOOLS_DIR}/{score_file}').drop(columns='probability', errors='ignore')
    scores = scores.merge(ours, on=key, how='left', validate='one_to_one')
    assert scores['probability'].notna().all(), f'{score_file}: test sites without our score'
    flags = pd.read_csv(f'{TOOLS_DIR}/{overlap_file}').set_index('protein_id')
    if homolog_col == 'matched':
        # O-GlcNAcPRED-DL has one model per species, so each site is filtered by the training
        # data of the model that scored it, as in notebook 07.
        mouse = (scores['matched_model'] == 'mouse').to_numpy()
        homolog = np.where(mouse, scores['protein_id'].map(flags['homolog_30_mouse']).to_numpy(bool),
                           scores['protein_id'].map(flags['homolog_30_human']).to_numpy(bool))
    else:
        homolog = scores['protein_id'].map(flags[homolog_col]).to_numpy(bool)
    return scores, homolog

generator = np.random.default_rng(SEED)
rows = []
with tqdm(total=B * len(TOOLS), desc='test set') as bar:
    for tool, score_file, score_col, call_rule, overlap_file, homolog_col in TOOLS:
        scores, homolog = test_scores_of(score_file, overlap_file, homolog_col)
        keep = np.flatnonzero(~homolog)
        y = scores['label'].to_numpy()[keep]
        arrays = {'ours': (scores['probability'].to_numpy()[keep],
                           (scores['probability'].to_numpy() >= OUR_CUTOFF)[keep]),
                  'tool': (scores[score_col].to_numpy()[keep], call_rule(scores)[keep])}
        point, draws, n_proteins = paired_bootstrap(y, scores['protein_id'].to_numpy()[keep],
                                                    arrays, generator, bar, f'{tool[:26]} | test')
        rows += rows_of(point, draws, tool=tool, proteins=n_proteins, sites=len(keep),
                        positive=int(y.sum()))

bootstrap_test = holm(pd.DataFrame(rows))
bootstrap_test.to_csv(f'{SUM_DIR}/bootstrap_test.csv', index=False)
show(bootstrap_test, ['tool', 'proteins', 'positive', 'ours', 'tool value', 'difference',
                      'ci low', 'ci high', 'p adjusted'])

# %%
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Test set by organism, the comparisons of Table 3. Each tool trained on one organism or
# group is compared with O-GlcNAcFinder on the test proteins of that organism or group,
# with the homolog filter of that tool. The mammalian organisms are those looked up in
# NCBI Taxonomy in notebook 08.
# ---------------------------------------------------------------------------
MAMMALS = set(pd.read_csv(f'{TOOLS_DIR}/Seber/test_organisms_ncbi.csv').query('mammal')['organism'])

# (name in the paper, scores file, score column, call rule, overlap file, homolog column, organisms)
ORGANISM_TOOLS = [
    ('O-GlcNAcPRED-DL, human', 'O-GlcNAcPRED-DL/test_scores.parquet', 'score_human',
     lambda df: df['score_human'].to_numpy() >= 0.5,
     'O-GlcNAcPRED-DL/training_data_server/test_protein_overlap_server.csv', 'homolog_30_human',
     'Homo sapiens', {'Homo sapiens'}),
    ('O-GlcNAcPRED-DL, mouse', 'O-GlcNAcPRED-DL/test_scores.parquet', 'score_mouse',
     lambda df: df['score_mouse'].to_numpy() >= 0.5,
     'O-GlcNAcPRED-DL/training_data_server/test_protein_overlap_server.csv', 'homolog_30_mouse',
     'Mus musculus', {'Mus musculus'}),
    ('RNN-[600,75] (Seber)', 'Seber/test_scores.parquet', 'score_rnn600_75',
     lambda df: df['score_rnn600_75'].to_numpy() >= 0.60,
     'Seber/test_protein_overlap.csv', 'homolog_30', 'mammals', MAMMALS),
    ('RNN-225 (Seber and Braatz)', 'Seber/test_scores.parquet', 'score_rnn225',
     lambda df: df['score_rnn225'].to_numpy() >= 0.60,
     'Seber/test_protein_overlap.csv', 'homolog_30', 'mammals', MAMMALS),
    ('Stack-OglyPred-PLM', 'Stack-OglyPred-PLM/test_scores.parquet', 'score',
     lambda df: df['score'].to_numpy() > 0.5,   # their rule: > 0.5
     'Stack-OglyPred-PLM/test_protein_overlap.csv', 'homolog_30', 'Homo sapiens', {'Homo sapiens'}),
]

generator = np.random.default_rng(SEED)
rows = []
with tqdm(total=B * len(ORGANISM_TOOLS), desc='by organism') as bar:
    for (tool, score_file, score_col, call_rule, overlap_file, homolog_col, group_name,
         organisms) in ORGANISM_TOOLS:
        scores, homolog = test_scores_of(score_file, overlap_file, homolog_col)
        keep = np.flatnonzero(scores['organism'].isin(organisms).to_numpy() & ~homolog)
        y = scores['label'].to_numpy()[keep]
        arrays = {'ours': (scores['probability'].to_numpy()[keep],
                           (scores['probability'].to_numpy() >= OUR_CUTOFF)[keep]),
                  'tool': (scores[score_col].to_numpy()[keep], call_rule(scores)[keep])}
        point, draws, n_proteins = paired_bootstrap(y, scores['protein_id'].to_numpy()[keep],
                                                    arrays, generator, bar,
                                                    f'{tool[:26]} | {group_name}')
        rows += rows_of(point, draws, tool=tool, organisms=group_name, proteins=n_proteins,
                        sites=len(keep), positive=int(y.sum()))

bootstrap_organism = holm(pd.DataFrame(rows))
bootstrap_organism.to_csv(f'{SUM_DIR}/bootstrap_test_by_organism.csv', index=False)
show(bootstrap_organism, ['tool', 'organisms', 'proteins', 'positive', 'ours', 'tool value',
                          'difference', 'ci low', 'ci high', 'p adjusted'])

# %%
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# External studies, the comparisons of Figure 3 and Figure 4. Each tool is compared with
# O-GlcNAcFinder in each study and in the two pooled units, under two filters: all proteins
# of the study, where a tool may have been trained on some of them, and the proteins neither
# model had seen. The first is what reviewer 2 asks about, since the higher MCC of RNN-225
# is on the unfiltered set. Sets with fewer than MIN_POSITIVES positive sites are left out,
# as in the figures. The pooled unit without the Drosophila study is only reported with the
# filter, since it exists to answer reviewer 2 point 4b.
# ---------------------------------------------------------------------------
FILTERS = ['all proteins', 'proteins neither model had seen']

# The comparisons are listed first, so the number of them is known before the run starts.
comparisons = []
for tool in [m for m in model_cols if m != 'Our model']:
    homolog_tool = scored['seq_id'].map(overlap[HOMOLOG[tool]].any(axis=1)).to_numpy(bool)
    for unit in scored['unit'].unique():
        for kept in FILTERS:
            if unit == NEW and kept == 'all proteins':
                continue
            in_unit = (scored['unit'] == unit).to_numpy()
            if kept == 'proteins neither model had seen':
                in_unit = in_unit & ~homolog_ours & ~homolog_tool
            keep = np.flatnonzero(in_unit)
            if scored['y'].to_numpy()[keep].sum() >= MIN_POSITIVES:
                comparisons.append((tool, unit, kept, keep))
print('comparisons:', len(comparisons))

generator = np.random.default_rng(SEED)
rows = []
with tqdm(total=B * len(comparisons), desc='external studies') as bar:
    for tool, unit, kept, keep in comparisons:
        y = scored['y'].to_numpy()[keep]
        arrays = {who: (s[keep], c[keep]) for who, (s, c) in
                  [('ours', model_cols['Our model']), ('tool', model_cols[tool])]}
        point, draws, n_proteins = paired_bootstrap(
            y, scored['seq_id'].to_numpy()[keep], arrays, generator, bar,
            f'{tool[:18]} | {unit[-14:]} | {kept[:9]}')
        rows += rows_of(point, draws, tool=tool, unit=unit, subset=kept, proteins=n_proteins,
                        sites=len(keep), positive=int(y.sum()))

bootstrap_external = holm(pd.DataFrame(rows), within=('unit', 'subset'))
bootstrap_external.to_csv(f'{OUT_DIR}/bootstrap_external.csv', index=False)
show(bootstrap_external, ['tool', 'unit', 'subset', 'proteins', 'positive', 'ours',
                          'tool value', 'difference', 'ci low', 'ci high', 'p adjusted'])

# %%
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Every model on the same sites (reviewer 1, point 1: "on the same test datasets"). The
# comparisons above give each tool its own subset, because the homolog filter of each tool
# removes different proteins, so the models cannot be ranked against one another. Here all
# seven models are measured on two sets that no model was trained on, the sets used for the
# top-k comparison of all models: the test sites kept by the filter of every tool, and the
# pooled external proteins with less than 30% identity to the training data of every model.
# ---------------------------------------------------------------------------
TOOL_NAMES = [tool for tool, *_ in TOOLS]
assert set(TOOL_NAMES) == set(model_cols) - {'Our model'}, 'the two cells name the tools differently'

def common_test_sites():
    """Test sites kept by the filter of every tool, with the scores and calls of each."""
    frame = None
    for tool, score_file, score_col, call_rule, overlap_file, homolog_col in TOOLS:
        scores, homolog = test_scores_of(score_file, overlap_file, homolog_col)
        kept = scores.loc[~homolog, key + ['label', 'probability']].copy()
        kept[f'score {tool}'] = scores.loc[~homolog, score_col].to_numpy()
        kept[f'called {tool}'] = call_rule(scores)[~homolog]
        frame = kept if frame is None else frame.merge(
            kept.drop(columns=['label', 'probability']), on=key, how='inner', validate='one_to_one')
    return frame

def common_external_sites():
    """Pooled external sites of the proteins no model was trained on, with every model's score."""
    homolog_any = homolog_ours.copy()
    for tool in HOMOLOG:
        homolog_any |= scored['seq_id'].map(overlap[HOMOLOG[tool]].any(axis=1)).to_numpy(bool)
    keep = np.flatnonzero((scored['unit'] == POOLED).to_numpy() & ~homolog_any)
    score_ours, called_ours = model_cols['Our model']
    assert np.array_equal(called_ours[keep], score_ours[keep] >= OUR_CUTOFF), \
        'the stored calls of O-GlcNAcFinder do not match its cut-off'
    frame = scored.iloc[keep][['seq_id', 'position', 'y']].copy()
    for tool in TOOL_NAMES:
        score, called = model_cols[tool]
        frame[f'score {tool}'] = score[keep]
        frame[f'called {tool}'] = called[keep]
    frame['probability'], frame['label'] = model_cols['Our model'][0][keep], frame['y']
    return frame

test_common, external_common = common_test_sites(), common_external_sites()
SETS = [('Test set', test_common, 'protein_id'),
        ('All studies pooled', external_common, 'seq_id')]
for name, frame, _ in SETS:
    print(f'{name}: {len(frame):,} S/T, {int(frame["label"].sum()):,} positive')

generator = np.random.default_rng(SEED)
rows = []
with tqdm(total=B * len(SETS) * len(TOOL_NAMES), desc='all models on the same sites') as bar:
    for name, frame, protein_column in SETS:
        y = frame['label'].to_numpy()
        ours_arrays = (frame['probability'].to_numpy(),
                       frame['probability'].to_numpy() >= OUR_CUTOFF)
        for tool in TOOL_NAMES:
            arrays = {'ours': ours_arrays,
                      'tool': (frame[f'score {tool}'].to_numpy(),
                               frame[f'called {tool}'].to_numpy(bool))}
            point, draws, n_proteins = paired_bootstrap(y, frame[protein_column].to_numpy(), arrays,
                                                        generator, bar, f'{tool[:26]} | {name[:14]}')
            rows += rows_of(point, draws, set=name, tool=tool, proteins=n_proteins,
                            sites=len(frame), positive=int(y.sum()))

bootstrap_common = holm(pd.DataFrame(rows), within=('set',))
bootstrap_common.to_csv(f'{SUM_DIR}/bootstrap_all_models_same_sites.csv', index=False)

# The value of O-GlcNAcFinder is the same in every row of a set, since the sites are the same.
for name, _, _ in SETS:
    one_set = bootstrap_common[bootstrap_common['set'] == name]
    assert one_set.groupby('metric')['ours'].nunique().eq(1).all(), name

show(bootstrap_common, ['set', 'tool', 'proteins', 'positive', 'ours', 'tool value', 'difference',
                        'ci low', 'ci high', 'p adjusted'])

# %%
import io
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import average_precision_score, precision_recall_curve

# ---------------------------------------------------------------------------
# Precision-recall curves (reviewer 1, point 1). The first figure puts every model on the
# same sites, the two sets of the cell above, so the curves can be read against one another.
# The second gives one panel per tool on that tool's own subset, the sites of Table 2, where
# a curve may only be compared with the other curve of its panel. The horizontal line is the
# precision of a classifier with no skill, the fraction of positive sites of the panel.
#   Frontiers figure rules: 180 mm wide, text >= 8 pt and lines >= 2 pt at final size, solid
#   lines only, no red or green, PDF and RGB TIFF at 300 dpi.
# ---------------------------------------------------------------------------
FIG_DIR = 'results/figures/benchmark'
OUR_COLOUR, REF_COLOUR, BASE_COLOUR = '#2a78d6', '#8a8984', '#4a4945'
TOOL_COLOURS = {'LM-OGlcNAc-Site': '#d9730d', 'O-GlcNAcPRED-DL': '#00707f',
                'RNN-[600,75] (Seber)': '#b5179e', 'RNN-225 (Seber and Braatz)': '#7a4a1e',
                'Stack-OglyPred-PLM': '#4a3aa7', 'BSB 2025 (Arcanjo et al.)': '#8a8984'}
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8, 'xtick.labelsize': 8,
                     'ytick.labelsize': 8, 'legend.fontsize': 8, 'lines.linewidth': 2,
                     'axes.linewidth': 2, 'xtick.major.width': 2, 'ytick.major.width': 2,
                     'axes.spines.top': False, 'axes.spines.right': False})

def save_figure(fig, name, width_mm=180):
    """PDF (vector, for the LaTeX manuscript) and RGB TIFF at 300 dpi (production format)."""
    assert abs(fig.get_size_inches()[0] * 25.4 - width_mm) < 1e-6
    fig.savefig(f'{FIG_DIR}/{name}.pdf')
    buffer = io.BytesIO()
    fig.savefig(buffer, format='png', dpi=300)
    Image.open(buffer).convert('RGB').save(f'{FIG_DIR}/{name}.tif', dpi=(300, 300))

def curve(ax, y, score, colour, label):
    precision, recall, _ = precision_recall_curve(y, score)
    ax.plot(recall, precision, color=colour,
            label=f'{label} ({average_precision_score(y, score):.3f})')

# All models on the same sites, one panel per set
fig, axes = plt.subplots(1, 2, figsize=(180 / 25.4, 80 / 25.4), layout='constrained')
for ax, letter, (name, frame, _) in zip(axes, 'AB', SETS):
    y = frame['label'].to_numpy()
    curve(ax, y, frame['probability'].to_numpy(), OUR_COLOUR, 'O-GlcNAcFinder')
    for tool in TOOL_NAMES:
        curve(ax, y, frame[f'score {tool}'].to_numpy(), TOOL_COLOURS[tool], tool)
    ax.axhline(y.mean(), color=BASE_COLOUR)
    ax.set_title(f'({letter}) {name}', loc='left')
    ax.set_xlim(0, 1)
    ax.set_ylim(bottom=0)
    ax.set_xlabel('Recall')
axes[0].set_ylabel('Precision')
axes[1].legend(frameon=False, loc='upper right')
save_figure(fig, 'figure_pr_curves_same_sites')
plt.show()

def pairwise_figure(cases, name):
    """One panel per tool, each with the two curves on the sites of that comparison."""
    fig, axes = plt.subplots(2, 3, figsize=(180 / 25.4, 120 / 25.4), layout='constrained')
    for ax, letter, (tool, y, score_ours, score_tool) in zip(axes.ravel(), 'ABCDEF', cases):
        curve(ax, y, score_ours, OUR_COLOUR, 'O-GlcNAcFinder')
        curve(ax, y, score_tool, REF_COLOUR, tool)
        ax.axhline(y.mean(), color=BASE_COLOUR)
        ax.set_title(f'({letter}) {tool}', loc='left')
        ax.set_xlim(0, 1)
        ax.set_ylim(bottom=0)
        # The title names the tool, so the areas are written out instead of a legend, which
        # at this panel size runs over the axis
        for place, (colour, label, score) in enumerate(
                [(OUR_COLOUR, 'O-GlcNAcFinder', score_ours), (REF_COLOUR, 'this tool', score_tool)]):
            ax.text(0.97, 0.93 - 0.12 * place,
                    f'{label} {average_precision_score(y, score):.3f}',
                    transform=ax.transAxes, ha='right', va='top', color=colour)
    for ax in axes[-1]:
        ax.set_xlabel('Recall')
    for ax in axes[:, 0]:
        ax.set_ylabel('Precision')
    save_figure(fig, name)
    plt.show()

# Test set: the subset and score column of each tool, as in Table 2
test_cases = []
for tool, score_file, score_col, call_rule, overlap_file, homolog_col in TOOLS:
    scores, homolog = test_scores_of(score_file, overlap_file, homolog_col)
    keep = np.flatnonzero(~homolog)
    test_cases.append((tool, scores['label'].to_numpy()[keep],
                       scores['probability'].to_numpy()[keep], scores[score_col].to_numpy()[keep]))

pairwise_figure(test_cases, 'figure_pr_curves_test_pairwise')

# External studies pooled, on the proteins neither model had seen
external_cases = []
for tool in TOOL_NAMES:
    homolog_tool = scored['seq_id'].map(overlap[HOMOLOG[tool]].any(axis=1)).to_numpy(bool)
    keep = np.flatnonzero((scored['unit'] == POOLED).to_numpy() & ~homolog_ours & ~homolog_tool)
    external_cases.append((tool, scored['y'].to_numpy()[keep],
                           model_cols['Our model'][0][keep], model_cols[tool][0][keep]))

pairwise_figure(external_cases, 'figure_pr_curves_external_pairwise')
