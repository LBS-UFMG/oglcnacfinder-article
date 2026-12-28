# %%
import hashlib
import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch

os.chdir(os.environ.get('OGLCNACFINDER_DATA', '.'))

# ---------------------------------------------------------------------------
# Timing benchmark: a length-stratified subset of the external proteins, scored
# by every tool on one GPU, with feature extraction and inference timed apart.
#   This cell only draws the subset and records the environment.
#   LM-OGlcNAc-Site embeds one 1,021-residue window per protein of at most 1,021
#   residues, and one window per serine or threonine of a longer protein
#   (MAX_LEN in scripts/lm_oglcnac_site_external.py), so its cost is estimated
#   from the window count, not from the number of proteins.
# ---------------------------------------------------------------------------
OUT_DIR = 'data_processed/timing'
SEED = 0                      # fixed, so the subset can be drawn again
PER_BIN = 10
BINS = [(0, 200), (200, 400), (400, 700), (700, 1022), (1022, 2000), (2000, np.inf)]
MAX_LEN = 1021                # longest sequence LM-OGlcNAc-Site passes to the pLMs
LM_WINDOWS_PER_SECOND = 162490 / 139168.0   # measured in the full run (Table S9)
os.makedirs(OUT_DIR, exist_ok=True)

proteins = pd.read_parquet('data_processed/external_proteins.parquet', columns=['seq_id', 'sequence'])
proteins = proteins.sort_values('seq_id').reset_index(drop=True)
proteins['length'] = proteins['sequence'].str.len()
proteins['st_sites'] = proteins['sequence'].str.count('[ST]')
# Upper bound on the windows LM-OGlcNAc-Site embeds: windows of a long protein that
# share a start are embedded once, which this count does not subtract.
proteins['lm_windows'] = np.where(proteins['length'] <= MAX_LEN, 1, proteins['st_sites'])

rng = np.random.default_rng(SEED)
parts = []
for low, high in BINS:
    in_bin = proteins[(proteins['length'] >= low) & (proteins['length'] < high)]
    assert len(in_bin) >= PER_BIN, f'bin {low}-{high}: only {len(in_bin)} proteins'
    chosen = in_bin.iloc[np.sort(rng.choice(len(in_bin), PER_BIN, replace=False))].copy()
    chosen['length_bin'] = f'{low}-{high if np.isfinite(high) else ""}'
    parts.append(chosen)
subset = pd.concat(parts, ignore_index=True)

subset.to_parquet(f'{OUT_DIR}/subset.parquet', index=False)
with open(f'{OUT_DIR}/subset.fasta', 'w') as f:
    for r in subset.itertuples():
        f.write(f'>{r.seq_id}\n{r.sequence}\n')

environment = {'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__,
               'cuda': torch.version.cuda, 'date': datetime.now(timezone.utc).strftime('%Y-%m-%d'),
               'seed': SEED, 'per_bin': PER_BIN,
               'subset_sha256': hashlib.sha256(','.join(subset['seq_id']).encode()).hexdigest()}
json.dump(environment, open(f'{OUT_DIR}/environment.json', 'w'), indent=1)
print(json.dumps(environment, indent=1))

summary = subset.groupby('length_bin', sort=False).agg(
    proteins=('seq_id', 'size'), median_length=('length', 'median'),
    st_sites=('st_sites', 'sum'), lm_windows=('lm_windows', 'sum'))
summary['lm_minutes'] = summary['lm_windows'] / LM_WINDOWS_PER_SECOND / 60
print(summary.to_string(float_format='{:,.0f}'.format))
print(f'\nTotal: {summary["proteins"].sum()} proteins, {summary["st_sites"].sum():,} S/T, '
      f'{summary["lm_windows"].sum():,} windows at most for LM-OGlcNAc-Site '
      f'({summary["lm_minutes"].sum() / 60:.1f} h at the rate of the full run)')

# %%
import json
import subprocess
import sys
import time

subprocess.run([sys.executable, '-m', 'pip', 'install', '-q',
                'git+https://github.com/LBS-UFMG/oglcnacfinder@v0.26.1116'], check=True)

import numpy as np
import pandas as pd
import torch
from oglcnacfinder.scoring import Predictor, assign_windows, window_features

# ---------------------------------------------------------------------------
# O-GlcNAcFinder on the subset. Feature extraction is the ESM-2 150M forward pass
# over the windows of a protein, inference the window features, the classifier and
# the Platt scaling. Both are timed with the CUDA stream synchronised, after a
# warm-up pass. The subset is scored protein by protein, for the dependence on
# length, and then in a single call, as the runs of the article were scored.
# ---------------------------------------------------------------------------
TIMING_DIR = 'data_processed/timing'
TOOL, SLUG = 'O-GlcNAcFinder', 'oglcnacfinder'

environment = json.load(open(f'{TIMING_DIR}/environment.json'))
assert torch.cuda.get_device_name(0) == environment['gpu'], 'another GPU than the one recorded'
subset = pd.read_parquet(f'{TIMING_DIR}/subset.parquet')

start = time.perf_counter()
predictor = Predictor(progress=False)
load_seconds = time.perf_counter() - start

def timed_score(ids, seqs):
    """Seconds spent in feature extraction and in inference for one call of the scoring code."""
    windows, sites = assign_windows(ids, seqs)
    seq_of = dict(zip(ids, seqs))
    window_seqs = [seq_of[p][f - 1:f - 1 + n]
                   for p, f, n in zip(windows['protein_id'], windows['first_position'], windows['length'])]
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    M = predictor.embed(window_seqs, int(windows['length'].sum()), windows['row'].to_numpy())
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    length_of_window = dict(zip(windows['row'], windows['length']))
    offsets, logit = sites['offset'].to_numpy(), np.empty(len(sites), dtype=np.float32)
    for row0, idx in sites.groupby('window_row').indices.items():
        block = np.asarray(M[row0:row0 + length_of_window[row0]])
        logit[idx] = predictor.classify(window_features(block, offsets[idx]))
    probability = 1 / (1 + np.exp(-(predictor.platt_a * logit.astype(np.float64) + predictor.platt_b)))
    torch.cuda.synchronize()
    return t1 - t0, time.perf_counter() - t1, probability

first = subset.iloc[0]
timed_score([first.seq_id], [first.sequence])          # warm-up, discarded

rows = []
for r in subset.itertuples():
    features, inference, _ = timed_score([r.seq_id], [r.sequence])
    rows.append({'tool': TOOL, 'seq_id': r.seq_id, 'length': r.length, 'st_sites': r.st_sites,
                 'length_bin': r.length_bin, 'features_s': features, 'inference_s': inference})
per_protein = pd.DataFrame(rows)
per_protein.to_parquet(f'{TIMING_DIR}/per_protein_{SLUG}.parquet', index=False)

features, inference, _ = timed_score(list(subset['seq_id']), list(subset['sequence']))
summary = {'tool': TOOL, 'gpu': environment['gpu'], 'proteins': len(subset),
           'st_sites': int(subset['st_sites'].sum()), 'load_seconds': load_seconds,
           'per_protein_features_s': float(per_protein['features_s'].sum()),
           'per_protein_inference_s': float(per_protein['inference_s'].sum()),
           'one_call_features_s': features, 'one_call_inference_s': inference}
json.dump(summary, open(f'{TIMING_DIR}/summary_{SLUG}.json', 'w'), indent=1)
print(json.dumps(summary, indent=1))
print(per_protein.groupby('length_bin', sort=False)[['features_s', 'inference_s']].mean().to_string())

# %%
import ast
import hashlib
import json
import os
import subprocess
import sys
import time

import pandas as pd
import torch

# ---------------------------------------------------------------------------
# The two RNNs of Seber and colleagues on the subset. Their Predict.py scores one
# +-20-residue window per serine or threonine, so the cost of a protein is its number
# of sites times the cost of one window. Each model is run on a single window, which
# measures process start and model loading, and then on every window of the subset.
# ---------------------------------------------------------------------------
TIMING_DIR = 'data_processed/timing'
REPO_URL = 'https://github.com/PedroSeber/O-GlcNAcylation_Prediction'
MODELS = {
    'RNN-[600,75]': {'commit': '8d97344c70ab08be008c6bfd9aa507c42d6c279d', 'dir': '/content/seber_2025',
                     'file': 'RNN-[600,75]_20-window_dict.pt', 'key': 'rnn600_75',
                     'sha256': '811a962372499e50553d5ec3c3d95e61b38baf7387701dcd6b0cb225f73b8eab'},
    'RNN-225': {'commit': 'b5629d55f51ba9bbd4728fcec944baf61c837162', 'dir': '/content/seber_2023',
                'file': 'RNN-225_20-window_dict.pt', 'key': 'rnn225',
                'sha256': 'f9eaadb43c6e48c9d1579cd5f0f62fd6f7b6af754d6bdf376695e66556f3fb44'},
}
WORK = '/content/seber_timing'

environment = json.load(open(f'{TIMING_DIR}/environment.json'))
assert torch.cuda.get_device_name(0) == environment['gpu'], 'another GPU than the one recorded'
subset = pd.read_parquet(f'{TIMING_DIR}/subset.parquet')
os.makedirs(WORK, exist_ok=True)

for name, m in MODELS.items():
    if not os.path.exists(m['dir']):
        subprocess.run(f'git clone -q {REPO_URL} {m["dir"]}', shell=True, check=True)
    subprocess.run(f'git -C {m["dir"]} checkout -q {m["commit"]}', shell=True, check=True)
    with open(f'{m["dir"]}/{m["file"]}', 'rb') as f:
        assert hashlib.sha256(f.read()).hexdigest() == m['sha256'], f'{name}: model file differs'

# Their windowing function, taken unchanged from one_hot_encode_csv.py
ohe_src = open(f'{MODELS["RNN-[600,75]"]["dir"]}/one_hot_encode_csv.py', encoding='utf-8').read()
node = next(n for n in ast.parse(ohe_src).body if isinstance(n, ast.FunctionDef) and n.name == 'get_nearby_AA')
exec(ast.get_source_segment(ohe_src, node))

rows = []
for r in subset.itertuples():
    for i, aa in enumerate(r.sequence):
        if aa in 'ST':
            rows.append({'seq_id': r.seq_id, 'position': i + 1, 'window': get_nearby_AA(r.sequence, i, 20)})
sites = pd.DataFrame(rows)
assert len(sites) == int(subset['st_sites'].sum())

def run_predict(model, windows, tag):
    """Wall-clock seconds of one Predict.py run on the given windows."""
    path = f'{WORK}/{tag}.csv'
    pd.DataFrame({'Sequences': list(windows)}).to_csv(path, index=False)
    start = time.perf_counter()
    subprocess.run([sys.executable, 'Predict.py', path], cwd=model['dir'], check=True, capture_output=True)
    return time.perf_counter() - start

summaries = []
for name, m in MODELS.items():
    # two windows: their Predict.py squeezes a one-row table to a scalar and fails on it
    load = min(run_predict(m, sites['window'].iloc[:2], f'load_{m["key"]}') for _ in range(3))
    total = run_predict(m, sites['window'], f'subset_{m["key"]}')
    summaries.append({'tool': name, 'gpu': environment['gpu'], 'proteins': len(subset),
                      'st_sites': len(sites), 'load_seconds': load, 'scoring_seconds': total - load,
                      'total_seconds': total, 'seconds_per_window': (total - load) / len(sites)})
    json.dump(summaries[-1], open(f'{TIMING_DIR}/summary_{m["key"]}.json', 'w'), indent=1)

print(pd.DataFrame(summaries).to_string(index=False, float_format='{:.4f}'.format))

# %%
import ast
import hashlib
import json
import os
import subprocess
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from transformers import AutoModelForMaskedLM, AutoTokenizer

# ---------------------------------------------------------------------------
# The model of Arcanjo et al. (2025) on the subset. Feature extraction is the ESM-2 8M
# forward pass over whole proteins; inference is the classifier on the site rows. As in
# analysis/11, every protein is embedded at full length: proteins of at most 1,022
# residues in batches of 32, longer proteins one at a time, since padding a batch to the
# longest protein would materialise an attention table beyond the GPU's memory.
# ---------------------------------------------------------------------------
TIMING_DIR = 'data_processed/timing'
TOOL, SLUG = 'Arcanjo et al. (2025)', 'bsb2025'
REPO_URL, REPO_COMMIT = 'https://github.com/LBS-UFMG/OGlcNAc', 'c1d6d351b1339562337fe1d7fc6b68462158d2ba'
REPO = '/content/OGlcNAc_BSB2025'
WEIGHTS_SHA256 = 'a12fd6cdeff644b7972dc7a86b75cbb4cfcae491fa0ac2b7ef6e1f055305921c'
MAX_RES, BATCH = 1022, 32

environment = json.load(open(f'{TIMING_DIR}/environment.json'))
assert torch.cuda.get_device_name(0) == environment['gpu'], 'another GPU than the one recorded'
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
device = 'cuda'

if not os.path.exists(REPO):
    subprocess.run(f'git clone -q {REPO_URL} {REPO}', shell=True, check=True)
subprocess.run(f'git -C {REPO} checkout -q {REPO_COMMIT}', shell=True, check=True)
weights = f'{REPO}/models/model_MLP_320_18_1_with_dropout_epoch_47_weights.pth'
with open(weights, 'rb') as f:
    assert hashlib.sha256(f.read()).hexdigest() == WEIGHTS_SHA256, 'weights file differs'

start = time.perf_counter()
train_src = open(f'{REPO}/04_training.py', encoding='utf-8').read()
node = next(n for n in ast.parse(train_src).body if isinstance(n, ast.ClassDef) and n.name == 'SimpleMLP')
exec(ast.get_source_segment(train_src, node))
classifier = SimpleMLP(320, 18, 1, 0.5)
classifier.load_state_dict(torch.load(weights, map_location=device))
classifier = classifier.to(device).eval()
tokenizer = AutoTokenizer.from_pretrained('facebook/esm2_t6_8M_UR50D')
esm_model = AutoModelForMaskedLM.from_pretrained('facebook/esm2_t6_8M_UR50D').to(device).eval()
load_seconds = time.perf_counter() - start

def site_embeddings(sequences, positions, batch):
    """Site embeddings, as in analysis/11: ESM-2 8M, last hidden layer, batches of `batch`
    sequences padded to the longest in the batch."""
    seqs = list(dict.fromkeys(sequences))
    site_rows = {}
    for k, s in enumerate(sequences):
        site_rows.setdefault(s, []).append(k)
    out = np.empty((len(sequences), esm_model.config.hidden_size), dtype=np.float32)
    for i in range(0, len(seqs), batch):
        batch_seqs = seqs[i:i + batch]
        inputs = tokenizer(batch_seqs, return_tensors='pt', padding=True).to(device)
        with torch.no_grad():
            hidden = esm_model(**inputs, output_hidden_states=True).hidden_states[-1]
        for seq in batch_seqs:
            for j in site_rows[seq]:
                out[j] = hidden[batch_seqs.index(seq), positions[j], :].cpu().numpy()
    return out

def timed_score(frame):
    """Seconds in feature extraction and in inference, and the number of sites scored.

    As in analysis/11, proteins of at most 1,022 residues are embedded in batches of 32 and
    longer proteins one at a time, without padding.
    """
    sequences, positions = [], []
    for r in frame.itertuples():
        for i, aa in enumerate(r.sequence):
            if aa in 'ST':
                sequences.append(r.sequence)
                positions.append(i + 1)
    positions = np.array(positions)
    long_site = np.array([len(s) > MAX_RES for s in sequences])
    embeddings = np.empty((len(sequences), esm_model.config.hidden_size), dtype=np.float32)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for mask, batch in [(~long_site, BATCH), (long_site, 1)]:
        if mask.any():
            embeddings[mask] = site_embeddings([s for s, m in zip(sequences, mask) if m],
                                               positions[mask], batch)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    with torch.no_grad():
        classifier(torch.from_numpy(embeddings).to(device)).squeeze(1).cpu().numpy()
    torch.cuda.synchronize()
    return t1 - t0, time.perf_counter() - t1, len(sequences)

subset = pd.read_parquet(f'{TIMING_DIR}/subset.parquet')
scored = subset.reset_index(drop=True)
timed_score(scored.iloc[[0]])        # warm-up, discarded

rows = []
for r in scored.itertuples():
    features, inference, n = timed_score(scored.iloc[[r.Index]])
    rows.append({'tool': TOOL, 'seq_id': r.seq_id, 'length': r.length, 'st_sites': n,
                 'length_bin': r.length_bin, 'features_s': features, 'inference_s': inference})
per_protein = pd.DataFrame(rows)
per_protein.to_parquet(f'{TIMING_DIR}/per_protein_{SLUG}.parquet', index=False)

features, inference, n_sites = timed_score(scored)
summary = {'tool': TOOL, 'gpu': environment['gpu'], 'proteins': len(scored), 'st_sites': n_sites,
           'load_seconds': load_seconds, 'per_protein_features_s': float(per_protein['features_s'].sum()),
           'per_protein_inference_s': float(per_protein['inference_s'].sum()),
           'one_call_features_s': features, 'one_call_inference_s': inference,
           'note': f'proteins longer than {MAX_RES} residues embedded one per batch, as in analysis/11'}
json.dump(summary, open(f'{TIMING_DIR}/summary_{SLUG}.json', 'w'), indent=1)
print(json.dumps(summary, indent=1))
print(per_protein.groupby('length_bin', sort=False)[['features_s', 'inference_s']].mean().to_string())

# %%
import ast
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import tensorflow as tf

# ---------------------------------------------------------------------------
# O-GlcNAcPRED-DL on the subset: two ensembles of five CNN-BiLSTM models on 29-residue
# windows centred on each serine or threonine. Their scripts encode the windows
# (AAindex and word2vec) and score them in one pass, with one scaler fitted on the
# input file, so the run cannot be split per protein or per stage; the cost of a
# protein is its number of sites times the cost of one window.
# ---------------------------------------------------------------------------
TIMING_DIR = 'data_processed/timing'
TOOL, SLUG = 'O-GlcNAcPRED-DL', 'oglcnacpred_dl'
REPO_URL, REPO_COMMIT = 'https://github.com/hufengzhu/O-GlcNAcPRED-DL-master', '2e953b33672abbe002ea163d7a52e4b2f42bf3a8'
REPO, PKG, WORK = '/content/O-GlcNAcPRED-DL', '/content/ogp_pkg', '/content/ogp_timing'

environment = json.load(open(f'{TIMING_DIR}/environment.json'))
subprocess.run(f'pip install -q "tf-keras~={tf.__version__.rsplit(".", 1)[0]}.0" gensim biopython nltk',
               shell=True, check=True)
os.makedirs(WORK, exist_ok=True)
if not os.path.exists(REPO):
    subprocess.run(f'git clone -q {REPO_URL} {REPO}', shell=True, check=True)
subprocess.run(f'git -C {REPO} checkout -q {REPO_COMMIT}', shell=True, check=True)

def patch(source, changes):
    """Apply line changes {old: new} to the source; new=None removes the line."""
    lines = source.split('\n')
    for old, new in changes.items():
        hits = [i for i, line in enumerate(lines) if old in line]
        assert hits, f'not found: {old}'
        for i in hits:
            original = lines[i].strip()
            lines[i] = f'# [removed] {original}' if new is None else \
                f'{lines[i].replace(old, new)}  # [modified] original: {original}'
    return '\n'.join(lines)

def save(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(text)

# Feature modules, importable as O_gly.AAindex.AAindex_sl and O_gly.word2vec.w2v_fea
aaindex_src = patch(open(f'{REPO}/feature/AAindex/AAindex_sl.py', encoding='utf-8').read(),
                    {r"r'D:\python code\O-GlcNAcPRED-DL-master\feature\AAindex\AAindex_normalized.txt'":
                     repr(f'{REPO}/feature/AAindex/AAindex_normalized.txt')})
w2v_src = open(f'{REPO}/feature/word2vec/w2v_fea.py', encoding='utf-8').read()
for folder, name, text in [('AAindex', 'AAindex_sl', aaindex_src), ('word2vec', 'w2v_fea', w2v_src)]:
    save(f'{PKG}/O_gly/{folder}/{name}.py', text)
    save(f'{PKG}/O_gly/{folder}/__init__.py', '')
save(f'{PKG}/O_gly/__init__.py', '')
if PKG not in sys.path:
    sys.path.insert(0, PKG)

SCRIPT_CHANGES = {'from keras.layers import *': 'from tf_keras.layers import *',
                  'from keras.models import *': 'from tf_keras.models import *',
                  'from keras.callbacks import': 'from tf_keras.callbacks import',
                  'print(b)': None}
INPUT_LINE = {'human': "file = './test_data/independent test sets/Ind_H.fasta'",
              'mouse': "file = './test_data/independent test sets/Ind_M.fasta'"}
SCRIPTS = {species: patch(open(f'{REPO}/{script}', encoding='utf-8').read(),
                          {**SCRIPT_CHANGES, INPUT_LINE[species]: 'file = FASTA_FILE'})
           for species, script in [('human', 'Hwmean_voting.py'), ('mouse', 'Mwmean_voting.py')]}

def predict(species, fasta_file):
    """Ensemble score of every window in the FASTA file (one run, one scaler fit on the file)."""
    namespace = {'FASTA_FILE': os.path.abspath(fasta_file)}
    cwd = os.getcwd()
    os.chdir(REPO)
    try:
        exec(SCRIPTS[species], namespace)
    finally:
        os.chdir(cwd)
    return np.asarray(namespace['b']).ravel()

# 29-residue windows from their seq_cut/cut.py, one per serine or threonine
PROTEINS_FASTA, CUT_FASTA = f'{WORK}/subset.fasta', f'{WORK}/subset_cut.fasta'
cut_src = open(f'{REPO}/seq_cut/cut.py', encoding='utf-8').read()
functions = [ast.get_source_segment(cut_src, n) for n in ast.parse(cut_src).body
             if isinstance(n, ast.FunctionDef) and n.name in ('strcat', 'na_se')]
exec('from Bio import SeqIO\nfrom Bio.Seq import Seq\nfrom Bio.SeqRecord import SeqRecord\n'
     + patch('\n\n'.join(functions), {'"NUP62_cut.fasta"': 'CUT_FASTA'}))

subset = pd.read_parquet(f'{TIMING_DIR}/subset.parquet')
with open(PROTEINS_FASTA, 'w') as f:
    for r in subset.itertuples():
        f.write(f'>{r.seq_id}\n{r.sequence}\n')
na_se(PROTEINS_FASTA)
n_windows = sum(1 for _ in SeqIO.parse(CUT_FASTA, 'fasta'))
assert n_windows == int(subset['st_sites'].sum()), f'{n_windows} windows for {subset["st_sites"].sum()} sites'

summaries = []
for species in ('human', 'mouse'):
    start = time.perf_counter()
    scores = predict(species, CUT_FASTA)
    seconds = time.perf_counter() - start
    assert len(scores) == n_windows
    summaries.append({'tool': f'{TOOL} ({species} model)', 'gpu': environment['gpu'],
                      'proteins': len(subset), 'st_sites': n_windows, 'total_seconds': seconds,
                      'seconds_per_window': seconds / n_windows})
    json.dump(summaries[-1], open(f'{TIMING_DIR}/summary_{SLUG}_{species}.json', 'w'), indent=1)

print(pd.DataFrame(summaries).to_string(index=False, float_format='{:.4f}'.format))

# %%
# Fixed cost of a run (model loading, word2vec setup) from a second, much smaller input:
# the cost of a window is the slope between the two runs, the fixed cost the intercept.
SMALL = 200
small_fasta = f'{WORK}/subset_small.fasta'
SeqIO.write(list(SeqIO.parse(CUT_FASTA, 'fasta'))[:SMALL], small_fasta, 'fasta')

for species in ('human', 'mouse'):
    start = time.perf_counter()
    predict(species, small_fasta)
    small_seconds = time.perf_counter() - start
    summary = json.load(open(f'{TIMING_DIR}/summary_{SLUG}_{species}.json'))
    per_window = (summary['total_seconds'] - small_seconds) / (summary['st_sites'] - SMALL)
    summary.update({'small_run_windows': SMALL, 'small_run_seconds': small_seconds,
                    'seconds_per_window': per_window,
                    'load_seconds': small_seconds - SMALL * per_window,
                    'scoring_seconds': summary['st_sites'] * per_window})
    json.dump(summary, open(f'{TIMING_DIR}/summary_{SLUG}_{species}.json', 'w'), indent=1)
    print(f'{species}: load {summary["load_seconds"]:.1f} s, scoring {summary["scoring_seconds"]:.1f} s, '
          f'{summary["seconds_per_window"] * 1000:.2f} ms per window')

# %%
import json
import os
import shutil
import subprocess
import sys
from importlib.metadata import version

import pandas as pd
import torch

# ---------------------------------------------------------------------------
# LM-OGlcNAc-Site on the subset, with the published script of the article
# (scripts/lm_oglcnac_site_external.py) timed at its two stages: the three protein
# language models per window, and the three networks per chunk of windows. The
# script's own checks against the authors' example output still run.
# ---------------------------------------------------------------------------
TIMING_DIR = 'data_processed/timing'
LM_REPO_URL, LM_COMMIT = 'https://github.com/KCLabMTU/LM-OGlcNAc-Site', 'ff032df049c75812a9ad070580c60ea19cb8d941'
ARTICLE_URL = 'https://github.com/LBS-UFMG/oglcnacfinder-article'
LM_DIR, ARTICLE_DIR = '/content/LM-OGlcNAc-Site', '/content/oglcnacfinder-article'
INPUT_DIR, OUT_DIR = f'{TIMING_DIR}/lm_input', f'{TIMING_DIR}/lm_output'
SOURCE_INPUT = 'data_processed/other_tools/LM-OGlcNAc-Site/external_run/input'
SCRIPT = '/content/time_lm_oglcnac_site.py'

environment = json.load(open(f'{TIMING_DIR}/environment.json'))
assert torch.cuda.get_device_name(0) == environment['gpu'], 'another GPU than the one recorded'

TF_MINOR = version('tensorflow').rsplit('.', 1)[0]
# ankh 1.10.0 pins sentencepiece < 0.2.0, which has no wheel for this runtime's Python. The
# installed 0.2.3 offers the same tokenizer interface, so ankh is installed without its pins
# and its other dependencies are named here. The script's own checks verify the probabilities.
subprocess.run(f'pip install -q "transformers==4.57.6" "fair-esm==2.0.0" "tf-keras~={TF_MINOR}.0" '
               f'"datasets>=2.7.1,<3.0.0" "biopython>=1.80,<2.0" "sentencepiece>=0.2.1"',
               shell=True, check=True)
subprocess.run('pip install -q --no-deps "ankh==1.10.0"', shell=True, check=True)

for url, path, commit in [(LM_REPO_URL, LM_DIR, LM_COMMIT), (ARTICLE_URL, ARTICLE_DIR, None)]:
    if not os.path.exists(path):
        subprocess.run(f'git clone -q {url} {path}', shell=True, check=True)
    if commit:
        subprocess.run(f'git -C {path} checkout -q {commit}', shell=True, check=True)

os.makedirs(INPUT_DIR, exist_ok=True)
subset = pd.read_parquet(f'{TIMING_DIR}/subset.parquet')
subset[['seq_id', 'sequence']].to_parquet(f'{INPUT_DIR}/external_proteins.parquet', index=False)
assert os.path.exists(f'{SOURCE_INPUT}/check_sites.parquet'), 'check sites of the full run not found'
shutil.copy(f'{SOURCE_INPUT}/check_sites.parquet', INPUT_DIR)

# The script saves each chunk of windows when it is complete and skips it on a restart, so that an
# interrupted run can be resumed. A timing run has to embed every window, so the chunks of any
# earlier run are removed here. The window plan is kept, and the script checks the plan of this run
# against it, so a subset that is no longer the same is caught.
if os.path.exists(f'{OUT_DIR}/chunks'):
    shutil.rmtree(f'{OUT_DIR}/chunks')
    print(f'removed the chunks of an earlier run: {OUT_DIR}/chunks')

# The scripts holding code of LM-OGlcNAc-Site are not stored in the article repository, which has
# no licence to redistribute them: third_party/assemble.py rebuilds them from the templates and the
# authors' repository, and checks each against the SHA-256 of the script that was run.
subprocess.run([sys.executable, 'third_party/assemble.py'], cwd=ARTICLE_DIR, check=True)
source = open(f'{ARTICLE_DIR}/scripts/lm_oglcnac_site_external.py', encoding='utf-8').read()
EDITS = [
    ("site_in_window = sites['site_in_window'].to_numpy()",
     "site_in_window = sites['site_in_window'].to_numpy()\n"
     'window_times, network_times = [], []   # [added] timing'),
    ('        embeddings.append(st_embeddings(window, site_in_window[rows]))',
     '        torch.cuda.synchronize(); _t0 = time.perf_counter()   # [added] timing\n'
     '        embeddings.append(st_embeddings(window, site_in_window[rows]))\n'
     '        torch.cuda.synchronize()   # [added] timing\n'
     '        window_times.append((w.seq_id, w.window_length, len(rows), time.perf_counter() - _t0))   # [added] timing'),
    ("    chunk = pd.DataFrame({'site_row': np.concatenate(site_rows), **network_probabilities(stack(embeddings))})",
     '    _t0 = time.perf_counter()   # [added] timing\n'
     '    _probabilities = network_probabilities(stack(embeddings))   # [added] timing\n'
     '    network_times.append((c, len(embeddings), time.perf_counter() - _t0))   # [added] timing\n'
     "    chunk = pd.DataFrame({'site_row': np.concatenate(site_rows), **_probabilities})   # [modified] "
     "original: chunk = pd.DataFrame({'site_row': np.concatenate(site_rows), **network_probabilities(stack(embeddings))})"),
    ('bar.close()',
     'bar.close()\n'
     "pd.DataFrame(window_times, columns=['seq_id', 'window_length', 'sites', 'features_s']).to_parquet(   # [added] timing\n"
     "    f'{args.out_dir}/window_times.parquet', index=False)   # [added] timing\n"
     "pd.DataFrame(network_times, columns=['chunk', 'windows', 'inference_s']).to_parquet(   # [added] timing\n"
     "    f'{args.out_dir}/network_times.parquet', index=False)   # [added] timing"),
]
for old, new in EDITS:
    assert source.count(old) == 1, f'expected exactly one occurrence of: {old[:60]}'
    source = source.replace(old, new)
open(SCRIPT, 'w').write(source)
print(f'{len(EDITS)} timing edits applied to {SCRIPT}')

# %%
command = [sys.executable, '-u', SCRIPT, '--repo', LM_DIR, '--input-dir', INPUT_DIR, '--out-dir', OUT_DIR]
with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as process:
    for line in process.stdout:
        print(line, end='')
assert process.returncode == 0, f'exit status {process.returncode}'

# %%
import json

import pandas as pd

# ---------------------------------------------------------------------------
# LM-OGlcNAc-Site: per-window embedding times and per-chunk network times into the
# same summary as the other tools, and the rate against the full run on the other card.
# ---------------------------------------------------------------------------
TIMING_DIR = 'data_processed/timing'
LM_OUT = f'{TIMING_DIR}/lm_output'
FULL_WINDOWS, FULL_SECONDS = 162490, 139168.0        # Table S9, A100 80GB PCIe

environment = json.load(open(f'{TIMING_DIR}/environment.json'))
subset = pd.read_parquet(f'{TIMING_DIR}/subset.parquet').set_index('seq_id')
windows = pd.read_parquet(f'{LM_OUT}/window_times.parquet')
networks = pd.read_parquet(f'{LM_OUT}/network_times.parquet')
assert len(windows) and len(networks), 'the run measured no window: it reused the chunks of an earlier run'

features_s, inference_s = windows['features_s'].sum(), networks['inference_s'].sum()
sites = int(windows['sites'].sum())
per_site_inference = inference_s / sites

per_protein = windows.groupby('seq_id').agg(windows=('features_s', 'size'), st_sites=('sites', 'sum'),
                                            features_s=('features_s', 'sum'))
per_protein['inference_s'] = per_protein['st_sites'] * per_site_inference   # networks run per chunk
per_protein['length'] = subset['length']
per_protein['length_bin'] = subset['length_bin']
per_protein = per_protein.reset_index().assign(tool='LM-OGlcNAc-Site')
per_protein.to_parquet(f'{TIMING_DIR}/per_protein_lm.parquet', index=False)

summary = {'tool': 'LM-OGlcNAc-Site', 'gpu': environment['gpu'], 'proteins': len(per_protein),
           'st_sites': sites, 'windows': len(windows),
           'one_call_features_s': float(features_s), 'one_call_inference_s': float(inference_s),
           'scoring_seconds': float(features_s + inference_s),
           'windows_per_second': len(windows) / (features_s + inference_s),
           'full_run_windows_per_second': FULL_WINDOWS / FULL_SECONDS,
           'full_run_gpu': 'NVIDIA A100 80GB PCIe'}
summary['this_gpu_faster_by'] = summary['windows_per_second'] / summary['full_run_windows_per_second'] - 1
json.dump(summary, open(f'{TIMING_DIR}/summary_lm.json', 'w'), indent=1)
print(json.dumps(summary, indent=1))

print('\nPer length bin (mean seconds per protein):')
print(per_protein.groupby('length_bin', sort=False)[['windows', 'features_s', 'inference_s']]
      .mean().to_string(float_format='{:.3f}'.format))

# %%
import os
import subprocess
import sys

SCRIPT_STACK = '/content/time_stack_oglypred.py'
open(SCRIPT_STACK, 'w').write('''
"""Stack-OglyPred-PLM on the timing subset: Ankh-large and ProtT5 per protein, then the stacked model.

Setup and the two embedding functions come from the assembled benchmark script of the article
(analysis/10_benchmark_Stack-OglyPred-PLM.py, cells 0 to 3), executed unchanged. A protein whose
embeddings do not fit the GPU is recorded as not measured, as in the article, where proteins longer
than 5,115 residues were embedded on the CPU.
"""
import json, os, time
import numpy as np, pandas as pd, torch

os.chdir(os.environ['OGLCNACFINDER_DATA'])
TIMING_DIR = 'data_processed/timing'
ARTICLE_DIR = '/content/oglcnacfinder-article'

cells = open(f'{ARTICLE_DIR}/analysis/10_benchmark_Stack-OglyPred-PLM.py', encoding='utf-8').read().split('\\n# %%\\n')

# ankh 1.10.0 pins sentencepiece < 0.2.0, which has no wheel for this runtime's Python, so ankh is
# installed without its pins and its other dependencies are named, as in the LM-OGlcNAc-Site run
old_install = (\'subprocess.run(f\\\'pip install -q "transformers==4.57.6" "ankh==1.10.0" "tf-keras~={TF_MINOR}.0" gdown biopython\\\',\\n\'
               \'               shell=True, check=True)\')
new_install = (\'subprocess.run(f\\\'pip install -q "transformers==4.57.6" "tf-keras~={TF_MINOR}.0" \\\'\\n\'
               \'               f\\\'"datasets>=2.7.1,<3.0.0" "biopython>=1.80,<2.0" "sentencepiece>=0.2.1" gdown\\\',\\n\'
               \'               shell=True, check=True)\\n\'
               \'subprocess.run(\\\'pip install -q --no-deps "ankh==1.10.0"\\\', shell=True, check=True)\')
assert cells[0].count(old_install) == 1, \'the install statement of cell 0 was not found\'
cells[0] = cells[0].replace(old_install, new_install)

namespace = {'__name__': '__main__'}
for cell in cells[:4]:
    exec(compile(cell, 'stack_setup', 'exec'), namespace)
ankh_embedding, prott5_embedding = namespace['ankh_embedding'], namespace['prott5_embedding']
stacked_model = namespace['stacked_model']

environment = json.load(open(f'{TIMING_DIR}/environment.json'))
assert torch.cuda.get_device_name(0) == environment['gpu'], 'another GPU than the one recorded'
subset = pd.read_parquet(f'{TIMING_DIR}/subset.parquet')

def timed(sequence):
    rows = [i for i, aa in enumerate(sequence) if aa in 'ST']
    torch.cuda.synchronize(); t0 = time.perf_counter()
    ankh, t5 = ankh_embedding(sequence), prott5_embedding(sequence)
    torch.cuda.synchronize(); t1 = time.perf_counter()
    stacked_model.predict([np.asarray(ankh)[rows], np.asarray(t5)[rows]], batch_size=4096, verbose=0)
    torch.cuda.synchronize()
    return t1 - t0, time.perf_counter() - t1, len(rows)

timed(subset['sequence'].iloc[0])        # warm-up, discarded

records = []
for r in subset.itertuples():
    try:
        features, inference, sites = timed(r.sequence)
        records.append({'tool': 'Stack-OglyPred-PLM', 'seq_id': r.seq_id, 'length': r.length,
                        'st_sites': sites, 'length_bin': r.length_bin,
                        'features_s': features, 'inference_s': inference})
    except (torch.cuda.OutOfMemoryError, RuntimeError) as error:
        torch.cuda.empty_cache()
        records.append({'tool': 'Stack-OglyPred-PLM', 'seq_id': r.seq_id, 'length': r.length,
                        'st_sites': np.nan, 'length_bin': r.length_bin, 'features_s': np.nan,
                        'inference_s': np.nan, 'error': type(error).__name__})
        print(f'{r.seq_id} ({r.length} residues): {type(error).__name__}', flush=True)

per_protein = pd.DataFrame(records)
per_protein.to_parquet(f'{TIMING_DIR}/per_protein_stack.parquet', index=False)
done = per_protein.dropna(subset=['features_s'])
summary = {'tool': 'Stack-OglyPred-PLM', 'gpu': environment['gpu'], 'proteins': int(len(done)),
           'proteins_not_measured': int(len(per_protein) - len(done)),
           'st_sites': int(done['st_sites'].sum()),
           'one_call_features_s': float(done['features_s'].sum()),
           'one_call_inference_s': float(done['inference_s'].sum())}
summary['scoring_seconds'] = summary['one_call_features_s'] + summary['one_call_inference_s']
json.dump(summary, open(f'{TIMING_DIR}/summary_stack.json', 'w'), indent=1)
print(json.dumps(summary, indent=1))
print(done.groupby('length_bin', sort=False)[['features_s', 'inference_s']].mean().to_string())
''')

environment_variables = dict(os.environ, OGLCNACFINDER_DATA=os.getcwd())
with subprocess.Popen([sys.executable, '-u', SCRIPT_STACK], stdout=subprocess.PIPE,
                      stderr=subprocess.STDOUT, text=True, env=environment_variables) as process:
    for line in process.stdout:
        print(line, end='')
print('exit', process.returncode)

# %%
import json
import os
import subprocess
import sys

# ---------------------------------------------------------------------------
# Stack-OglyPred-PLM: the fixed cost of a run, measured on its own as for the other tools. The
# scoring run builds its models by executing cells of the benchmark script, which do more than
# load them, so loading is timed here in a fresh process and added to the same summary.
# ---------------------------------------------------------------------------
SCRIPT_LOAD = '/content/load_stack_oglypred.py'
open(SCRIPT_LOAD, 'w').write('''
"""Model loading of Stack-OglyPred-PLM, in a fresh process, for the loading column of the table.

The three models are loaded as in the assembled benchmark script of the article: the two protein
language models as in its cell 3, and the stacked model as in the installation check of its cell 2.
The weights are on disk from the scoring run, so what is measured is loading and not downloading.
"""
import json, os, time

os.chdir(os.environ['OGLCNACFINDER_DATA'])
os.environ['TF_USE_LEGACY_KERAS'] = '1'            # their .h5 model needs Keras 2, as in their cell 0
os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'

import torch                                        # PyTorch before TensorFlow, as in their cell 0
import tensorflow as tf
from transformers import TFT5EncoderModel, T5Tokenizer
import ankh

TIMING_DIR = 'data_processed/timing'
THEIRS = 'data_processed/other_tools/Stack-OglyPred-PLM/their_files'
STACKED = f'{THEIRS}/Model_Nucleus_and_Cytoplasm_Stacked_2687032Model.h5'

environment = json.load(open(f'{TIMING_DIR}/environment.json'))
assert torch.cuda.get_device_name(0) == environment['gpu'], 'another GPU than the one recorded'

def timed(load):
    t0 = time.perf_counter()
    value = load()
    torch.cuda.synchronize()
    return value, time.perf_counter() - t0

def load_prott5():
    return (T5Tokenizer.from_pretrained('Rostlab/prot_t5_xl_uniref50', do_lower_case=False),
            TFT5EncoderModel.from_pretrained('Rostlab/prot_t5_xl_uniref50', from_pt=True))

def load_ankh():
    model, tokenizer = ankh.load_large_model()
    model.eval()
    return model.to('cuda'), tokenizer

_, prott5_s = timed(load_prott5)
_, ankh_s = timed(load_ankh)
_, stacked_s = timed(lambda: tf.keras.models.load_model(STACKED))

path = f'{TIMING_DIR}/summary_stack.json'
summary = json.load(open(path))
summary['load_prott5_s'] = prott5_s
summary['load_ankh_s'] = ankh_s
summary['load_stacked_model_s'] = stacked_s
summary['load_seconds'] = prott5_s + ankh_s + stacked_s
json.dump(summary, open(path, 'w'), indent=1)
print(json.dumps(summary, indent=1))
''')

environment_variables = dict(os.environ, OGLCNACFINDER_DATA=os.getcwd())
with subprocess.Popen([sys.executable, '-u', SCRIPT_LOAD], stdout=subprocess.PIPE,
                      stderr=subprocess.STDOUT, text=True, env=environment_variables) as process:
    for line in process.stdout:
        print(line, end='')
print('exit', process.returncode)

# %%
import glob
import json

import pandas as pd

# ---------------------------------------------------------------------------
# Every tool's summary of this run, and the per-protein records available for the figure.
# ---------------------------------------------------------------------------
TIMING_DIR = 'data_processed/timing'

summaries = [json.load(open(path)) for path in sorted(glob.glob(f'{TIMING_DIR}/summary_*.json'))]
table = pd.DataFrame(summaries).set_index('tool')
print(table.to_string(float_format='{:.3f}'.format))

print('\nper-protein records:')
for path in sorted(glob.glob(f'{TIMING_DIR}/per_protein_*.parquet')):
    df = pd.read_parquet(path)
    print(f'  {path.rsplit("/", 1)[1]}: {len(df)} rows, columns {list(df.columns)}')

# %%
import json
import os
import subprocess
import sys

# ---------------------------------------------------------------------------
# LM-OGlcNAc-Site: the fixed cost of a run, measured on its own as for the other tools. The scoring
# run is a script of its own, so its loading is not separable from it and is timed here in a fresh
# process and added to the same summary.
# ---------------------------------------------------------------------------
SCRIPT_LOAD_LM = '/content/load_lm_oglcnac_site.py'
open(SCRIPT_LOAD_LM, 'w').write('''
"""Model loading of LM-OGlcNAc-Site, in a fresh process, for the loading column of the table.

The six models are loaded as in the published script of the article
(scripts/lm_oglcnac_site_external.py): its three protein language models on the GPU and its three
networks on the CPU, under the environment that script sets before importing. The weights are on
disk from the scoring run, so what is measured is loading and not downloading.
"""
import json, os, time

os.chdir(os.environ['OGLCNACFINDER_DATA'])
os.environ['USE_TF'] = '0'                 # transformers: do not import TensorFlow
os.environ['TF_USE_LEGACY_KERAS'] = '1'    # tf.keras = Keras 2 (tf-keras): their .h5 networks
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '1'

import torch
import torch._dynamo                       # loads triton before TensorFlow
import ankh, esm
from transformers import T5EncoderModel, T5Tokenizer
import tensorflow as tf
tf.config.set_visible_devices([], 'GPU')   # TensorFlow on the CPU; the GPU is left to PyTorch
from tensorflow.keras.models import load_model

TIMING_DIR = 'data_processed/timing'
REPO = '/content/LM-OGlcNAc-Site'
NETWORKS = {'ankh': 'models/ankh_model_ann.h5', 'esm2': 'models/esm3B_model_ann.h5',
            'prott5': 'models/protT5_model_ann.h5'}

environment = json.load(open(f'{TIMING_DIR}/environment.json'))
assert torch.cuda.get_device_name(0) == environment['gpu'], 'another GPU than the one recorded'
device = torch.device('cuda:0')

def timed(load):
    t0 = time.perf_counter()
    value = load()
    torch.cuda.synchronize()
    return value, time.perf_counter() - t0

def load_prott5():
    tokenizer = T5Tokenizer.from_pretrained('Rostlab/prot_t5_xl_uniref50', do_lower_case=False)
    model = T5EncoderModel.from_pretrained('Rostlab/prot_t5_xl_uniref50')
    return tokenizer, model.to(device).eval()

def load_ankh():
    model, tokenizer = ankh.load_large_model()
    model.eval()
    return model.to(device), tokenizer

def load_esm2():
    model, alphabet = esm.pretrained.esm2_t36_3B_UR50D()
    model.eval()
    return model.to(device), alphabet.get_batch_converter()

def load_networks():
    return {name: load_model(f'{REPO}/{path}', compile=False) for name, path in NETWORKS.items()}

_, prott5_s = timed(load_prott5)
_, ankh_s = timed(load_ankh)
_, esm2_s = timed(load_esm2)
_, networks_s = timed(load_networks)

path = f'{TIMING_DIR}/summary_lm.json'
summary = json.load(open(path))
summary['load_prott5_s'] = prott5_s
summary['load_ankh_s'] = ankh_s
summary['load_esm2_s'] = esm2_s
summary['load_networks_s'] = networks_s
summary['load_seconds'] = prott5_s + ankh_s + esm2_s + networks_s
json.dump(summary, open(path, 'w'), indent=1)
print(json.dumps(summary, indent=1))
''')

environment_variables = dict(os.environ, OGLCNACFINDER_DATA=os.getcwd())
with subprocess.Popen([sys.executable, '-u', SCRIPT_LOAD_LM], stdout=subprocess.PIPE,
                      stderr=subprocess.STDOUT, text=True, env=environment_variables) as process:
    for line in process.stdout:
        print(line, end='')
print('exit', process.returncode)

# %%
import glob
import io
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from PIL import Image

# ---------------------------------------------------------------------------
# The timing benchmark assembled: one table of every tool and one figure of the cost of a protein
# against its length. Scoring is the whole subset in one run, as a user would score a set of
# proteins. O-GlcNAcFinder and Arcanjo et al. were also measured one protein per call, and those
# figures are kept in the table file for the caption. Loading is measured on its own for each tool.
#   Frontiers figure rules: 180 mm wide, text >= 8 pt and lines >= 2 pt at final size, solid lines
#   only, no red or green; PDF and RGB TIFF at 300 dpi.
# ---------------------------------------------------------------------------
TIMING_DIR = 'data_processed/timing'
OUT_DIR, FIG_DIR = 'results/timing', 'results/figures/timing'
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)
OURS = 'O-GlcNAcFinder'
BLUE, ORANGE, PURPLE, GREY = '#2a78d6', '#d9730d', '#4a3aa7', '#8a8984'
BIN_ORDER = ['0-200', '200-400', '400-700', '700-1022', '1022-2000', '2000-']

rows = []
for path in sorted(glob.glob(f'{TIMING_DIR}/summary_*.json')):
    s = json.load(open(path))
    scoring = s.get('scoring_seconds')
    if scoring is None:                     # measured in both modes: the one-run mode, as the rest
        scoring = s['one_call_features_s'] + s['one_call_inference_s']
    per_call = (s['per_protein_features_s'] + s['per_protein_inference_s']
                if 'per_protein_features_s' in s else np.nan)
    rows.append({'tool': s['tool'], 'gpu': s['gpu'], 'proteins': s['proteins'], 'st_sites': s['st_sites'],
                 'loading_s': s['load_seconds'], 'scoring_s': scoring,
                 'total_s': s['load_seconds'] + scoring, 'scoring_one_protein_per_call_s': per_call})

table = pd.DataFrame(rows).sort_values('scoring_s').reset_index(drop=True)
assert table['gpu'].nunique() == 1 and set(table['proteins']) == {60}, 'one GPU and one subset'
table['scoring_vs_ours'] = table['scoring_s'] / float(table.loc[table['tool'] == OURS, 'scoring_s'].iloc[0])
table.to_csv(f'{OUT_DIR}/timing_benchmark.csv', index=False)
print(table.drop(columns=['gpu', 'proteins']).to_string(index=False, float_format='{:.3f}'.format))

# LaTeX (booktabs)
lines = [r'\begin{tabular}{lrrrr}', r'\toprule',
         r'Tool & Loading (s) & Scoring (s) & Total (s) & Scoring relative to O-GlcNAcFinder \\',
         r'\midrule']
for r in table.to_dict('records'):
    name = r['tool'] if r['tool'] != OURS else r'\textbf{' + OURS + '}'
    ratio = '1' if r['tool'] == OURS else f'{r["scoring_vs_ours"]:,.1f}$\\times$'
    lines.append(f'{name} & {r["loading_s"]:.1f} & {r["scoring_s"]:,.2f} & {r["total_s"]:,.2f} & {ratio} ' + r'\\')
lines += [r'\bottomrule', r'\end{tabular}']
with open(f'{OUT_DIR}/timing_benchmark.tex', 'w') as f:
    f.write('\n'.join(lines) + '\n')
print('\n' + '\n'.join(lines))

# ---------------------------------------------------------------------------
# Figure: the seconds a protein costs, feature extraction and inference together, against its
# length, for the four tools with per-protein records. The other three score one window per site,
# so their cost of a protein would have to be reconstructed from a constant and is not measured.
# ---------------------------------------------------------------------------
COLOURS = {OURS: BLUE, 'Arcanjo et al. (2025)': GREY,
           'Stack-OglyPred-PLM': PURPLE, 'LM-OGlcNAc-Site': ORANGE}
per_protein = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(f'{TIMING_DIR}/per_protein_*.parquet'))],
                        ignore_index=True)
per_protein['seconds'] = per_protein['features_s'] + per_protein['inference_s']
per_protein = per_protein.dropna(subset=['seconds'])
assert set(per_protein['tool']) == set(COLOURS), f'tools on the figure: {sorted(set(per_protein["tool"]))}'
per_protein.to_parquet(f'{OUT_DIR}/timing_per_protein.parquet', index=False)

def save_figure(fig, name, width_mm):
    """PDF (vector, for the LaTeX manuscript) and RGB TIFF at 300 dpi (production format)."""
    assert abs(fig.get_size_inches()[0] * 25.4 - width_mm) < 1e-6
    fig.savefig(f'{FIG_DIR}/{name}.pdf')
    buffer = io.BytesIO()
    fig.savefig(buffer, format='png', dpi=300)
    Image.open(buffer).convert('RGB').save(f'{FIG_DIR}/{name}.tif', dpi=(300, 300))

plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8, 'xtick.labelsize': 8,
                     'ytick.labelsize': 8, 'legend.fontsize': 8, 'lines.linewidth': 2,
                     'axes.linewidth': 2, 'xtick.major.width': 2, 'ytick.major.width': 2,
                     'axes.spines.top': False, 'axes.spines.right': False})

fig, ax = plt.subplots(figsize=(180 / 25.4, 85 / 25.4), layout='constrained')
for tool, colour in COLOURS.items():
    d = per_protein[per_protein['tool'] == tool]
    ax.scatter(d['length'], d['seconds'], s=14, color=colour, alpha=0.55, linewidths=0)
    median = (d.groupby('length_bin', observed=True)[['length', 'seconds']].median()
              .reindex(BIN_ORDER).dropna())
    ax.plot(median['length'], median['seconds'], color=colour, zorder=3)
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlabel('Protein length (residues)')
ax.set_ylabel('Seconds per protein')
ax.legend([Line2D([], [], color=c) for c in COLOURS.values()], list(COLOURS),
          frameon=False, loc='upper left')
save_figure(fig, 'figure_timing_by_length', 180)
plt.show()

print('\nMedian seconds per protein, by length bin:')
print(per_protein.pivot_table(index='length_bin', columns='tool', values='seconds', aggfunc='median',
                              observed=True).reindex(BIN_ORDER).to_string(float_format='{:.3f}'.format))

# %%
import io
import os

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from PIL import Image

# ---------------------------------------------------------------------------
# The same measurements on linear axes. LM-OGlcNAc-Site costs two to three orders of magnitude more
# than the others on a long protein, so (A) shows every tool, where only LM-OGlcNAc-Site is legible,
# and (B) repeats the three remaining tools on their own scale.
# ---------------------------------------------------------------------------
OUT_DIR, FIG_DIR = 'results/timing', 'results/figures/timing'
OURS = 'O-GlcNAcFinder'
BLUE, ORANGE, PURPLE, GREY = '#2a78d6', '#d9730d', '#4a3aa7', '#8a8984'
BIN_ORDER = ['0-200', '200-400', '400-700', '700-1022', '1022-2000', '2000-']
COLOURS = {OURS: BLUE, 'Arcanjo et al. (2025)': GREY,
           'Stack-OglyPred-PLM': PURPLE, 'LM-OGlcNAc-Site': ORANGE}

per_protein = pd.read_parquet(f'{OUT_DIR}/timing_per_protein.parquet')

def save_figure(fig, name, width_mm):
    """PDF (vector, for the LaTeX manuscript) and RGB TIFF at 300 dpi (production format)."""
    assert abs(fig.get_size_inches()[0] * 25.4 - width_mm) < 1e-6
    fig.savefig(f'{FIG_DIR}/{name}.pdf')
    buffer = io.BytesIO()
    fig.savefig(buffer, format='png', dpi=300)
    Image.open(buffer).convert('RGB').save(f'{FIG_DIR}/{name}.tif', dpi=(300, 300))

plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8, 'xtick.labelsize': 8,
                     'ytick.labelsize': 8, 'legend.fontsize': 8, 'lines.linewidth': 2,
                     'axes.linewidth': 2, 'xtick.major.width': 2, 'ytick.major.width': 2,
                     'axes.spines.top': False, 'axes.spines.right': False})

fig, axes = plt.subplots(1, 2, figsize=(180 / 25.4, 80 / 25.4), layout='constrained')
for ax, tools in [(axes[0], list(COLOURS)), (axes[1], [t for t in COLOURS if t != 'LM-OGlcNAc-Site'])]:
    for tool in tools:
        d = per_protein[per_protein['tool'] == tool]
        ax.scatter(d['length'], d['seconds'], s=14, color=COLOURS[tool], alpha=0.55, linewidths=0)
        median = (d.groupby('length_bin', observed=True)[['length', 'seconds']].median()
                  .reindex(BIN_ORDER).dropna())
        ax.plot(median['length'], median['seconds'], color=COLOURS[tool], zorder=3)
    ax.set_xlabel('Protein length (residues)')
    ax.set_ylabel('Seconds per protein')
    ax.set_xlim(0, None)
    ax.set_ylim(0, None)

for ax, label in zip(axes, 'AB'):
    ax.set_title(f'({label})', loc='left')

fig.legend([Line2D([], [], color=c) for c in COLOURS.values()], list(COLOURS),
           frameon=False, loc='outside lower center', ncols=4)
save_figure(fig, 'figure_timing_by_length_linear', 180)
plt.show()

# %%
import glob
import io
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from PIL import Image

# ---------------------------------------------------------------------------
# The timing benchmark assembled: one table of every tool and one figure of the cost of a protein
# against its length. Scoring is the whole subset in one run, as a user would score a set of
# proteins. O-GlcNAcFinder and Arcanjo et al. were also measured one protein per call, and those
# figures are kept in the table file for the caption. Loading is measured on its own for each tool.
#   Frontiers figure rules: 180 mm wide, text >= 8 pt and lines >= 2 pt at final size, solid lines
#   only, no red or green; PDF and RGB TIFF at 300 dpi.
# ---------------------------------------------------------------------------
TIMING_DIR = 'data_processed/timing'
OUT_DIR, FIG_DIR = 'results/timing', 'results/figures/timing'
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)
OURS = 'O-GlcNAcFinder'
BIN_ORDER = ['0-200', '200-400', '400-700', '700-1022', '1022-2000', '2000-']

# Four tools embed a protein or windows of a protein, so a protein's cost was recorded for each of
# them. The other four score one fixed-length window per serine or threonine in a single call that
# cannot be split per protein, so their cost of a protein is its number of sites times the measured
# cost of one window. The two are drawn differently and the caption says which is which.
MEASURED = {OURS: '#2a78d6', 'Arcanjo et al. (2025)': '#8a8984',
            'Stack-OglyPred-PLM': '#4a3aa7', 'LM-OGlcNAc-Site': '#d9730d'}
DERIVED = {'RNN-225': '#7a4a1e', 'RNN-[600,75]': '#b5179e',
           'O-GlcNAcPRED-DL (human model)': '#00707f', 'O-GlcNAcPRED-DL (mouse model)': '#0b0b0b'}
COLOURS = {**MEASURED, **DERIVED}

summaries = [json.load(open(path)) for path in sorted(glob.glob(f'{TIMING_DIR}/summary_*.json'))]
rows = []
for s in summaries:
    scoring = s.get('scoring_seconds')
    if scoring is None:                     # measured in both modes: the one-run mode, as the rest
        scoring = s['one_call_features_s'] + s['one_call_inference_s']
    per_call = (s['per_protein_features_s'] + s['per_protein_inference_s']
                if 'per_protein_features_s' in s else np.nan)
    rows.append({'tool': s['tool'], 'gpu': s['gpu'], 'proteins': s['proteins'], 'st_sites': s['st_sites'],
                 'loading_s': s['load_seconds'], 'scoring_s': scoring,
                 'total_s': s['load_seconds'] + scoring, 'scoring_one_protein_per_call_s': per_call,
                 'seconds_per_window': s.get('seconds_per_window', np.nan)})

table = pd.DataFrame(rows).sort_values('scoring_s').reset_index(drop=True)
assert table['gpu'].nunique() == 1 and set(table['proteins']) == {60}, 'one GPU and one subset'
assert set(table['tool']) == set(COLOURS), f'tools in the summaries: {sorted(set(table["tool"]))}'
table['scoring_vs_ours'] = table['scoring_s'] / float(table.loc[table['tool'] == OURS, 'scoring_s'].iloc[0])
table.to_csv(f'{OUT_DIR}/timing_benchmark.csv', index=False)
print(table.drop(columns=['gpu', 'proteins']).to_string(index=False, float_format='{:.3f}'.format))

# LaTeX (booktabs)
lines = [r'\begin{tabular}{lrrrr}', r'\toprule',
         r'Tool & Loading (s) & Scoring (s) & Total (s) & Scoring relative to O-GlcNAcFinder \\',
         r'\midrule']
for r in table.to_dict('records'):
    name = r['tool'] if r['tool'] != OURS else r'\textbf{' + OURS + '}'
    ratio = '1' if r['tool'] == OURS else f'{r["scoring_vs_ours"]:,.1f}$\\times$'
    lines.append(f'{name} & {r["loading_s"]:.1f} & {r["scoring_s"]:,.2f} & {r["total_s"]:,.2f} & {ratio} ' + r'\\')
lines += [r'\bottomrule', r'\end{tabular}']
with open(f'{OUT_DIR}/timing_benchmark.tex', 'w') as f:
    f.write('\n'.join(lines) + '\n')
print('\n' + '\n'.join(lines))

# ---------------------------------------------------------------------------
# Seconds a protein costs, feature extraction and inference together, for every tool
# ---------------------------------------------------------------------------
measured = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(f'{TIMING_DIR}/per_protein_*.parquet'))],
                     ignore_index=True)
measured['seconds'] = measured['features_s'] + measured['inference_s']
measured = measured.dropna(subset=['seconds']).assign(measured=True)
assert set(measured['tool']) == set(MEASURED), f'per-protein records: {sorted(set(measured["tool"]))}'

subset = pd.read_parquet(f'{TIMING_DIR}/subset.parquet')
derived = pd.concat(
    [subset[['seq_id', 'length', 'st_sites', 'length_bin']].assign(
        tool=tool, measured=False,
        seconds=subset['st_sites'] * float(table.loc[table['tool'] == tool, 'seconds_per_window'].iloc[0]))
     for tool in DERIVED], ignore_index=True)
assert derived['seconds'].notna().all(), 'a derived tool has no measured cost per window'

per_protein = pd.concat([measured[['tool', 'seq_id', 'length', 'st_sites', 'length_bin', 'seconds', 'measured']],
                         derived], ignore_index=True)
per_protein.to_parquet(f'{OUT_DIR}/timing_per_protein.parquet', index=False)

def save_figure(fig, name, width_mm):
    """PDF (vector, for the LaTeX manuscript) and RGB TIFF at 300 dpi (production format)."""
    assert abs(fig.get_size_inches()[0] * 25.4 - width_mm) < 1e-6
    fig.savefig(f'{FIG_DIR}/{name}.pdf')
    buffer = io.BytesIO()
    fig.savefig(buffer, format='png', dpi=300)
    Image.open(buffer).convert('RGB').save(f'{FIG_DIR}/{name}.tif', dpi=(300, 300))

def draw(ax, tools):
    """One line per tool through the median of each length bin, with the points behind it where a
    cost per protein was measured."""
    for tool in tools:
        d = per_protein[per_protein['tool'] == tool]
        if d['measured'].iloc[0]:
            ax.scatter(d['length'], d['seconds'], s=14, color=COLOURS[tool], alpha=0.55, linewidths=0)
        median = (d.groupby('length_bin', observed=True)[['length', 'seconds']].median()
                  .reindex(BIN_ORDER).dropna())
        # RNN-225 and RNN-[600,75] cost almost the same, so the first is drawn wider to stay visible
        ax.plot(median['length'], median['seconds'], color=COLOURS[tool],
                linewidth=3.5 if tool == 'RNN-225' else 2, zorder=3)
    ax.set_xlabel('Protein length (residues)')
    ax.set_ylabel('Seconds per protein')

plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8, 'xtick.labelsize': 8,
                     'ytick.labelsize': 8, 'legend.fontsize': 8, 'lines.linewidth': 2,
                     'axes.linewidth': 2, 'xtick.major.width': 2, 'ytick.major.width': 2,
                     'axes.spines.top': False, 'axes.spines.right': False})

fig, ax = plt.subplots(figsize=(180 / 25.4, 95 / 25.4), layout='constrained')
draw(ax, COLOURS)
ax.set_xscale('log')
ax.set_yscale('log')
fig.legend([Line2D([], [], color=c) for c in COLOURS.values()], list(COLOURS),
           frameon=False, loc='outside lower center', ncols=4)
save_figure(fig, 'figure_timing_by_length', 180)
plt.show()

print('\nMedian seconds per protein, by length bin:')
print(per_protein.pivot_table(index='length_bin', columns='tool', values='seconds', aggfunc='median',
                              observed=True).reindex(BIN_ORDER).to_string(float_format='{:.3f}'.format))

# %%
import glob, json

import pandas as pd

print(pd.DataFrame([json.load(open(f)) for f in sorted(glob.glob('data_processed/timing/summary_*.json'))])
      .to_string(index=False, float_format='{:.3f}'.format))
