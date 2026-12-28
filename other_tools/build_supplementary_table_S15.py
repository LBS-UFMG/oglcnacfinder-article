"""Supplementary Table S15: every model on the same serines and threonines.
Input: bootstrap_all_models_same_sites.csv (NB21 cell 5).
"""
import pandas as pd

SOURCE = r'../data_processed/benchmark_summary/bootstrap_all_models_same_sites.csv'
TARGET = r'../manuscript/supplementary/table_S15_common_sites.tex'
COLUMNS = 7
METRICS = ['AUROC', 'AUPRC', 'MCC', 'SN', 'SP', 'PPV', 'ACC']
BLOCK = {'SN': 'Sensitivity (SN)', 'SP': 'Specificity (SP)', 'PPV': 'Precision (PPV)',
         'ACC': 'Accuracy (ACC)'}
# One entry per row of a metric block: the keys that select it, then the cells that name it.
ROWS = [({'set': 'Test set', 'tool': 'LM-OGlcNAc-Site'}, ['Test set', 'LM-OGlcNAc-Site']), ({'set': 'Test set', 'tool': 'O-GlcNAcPRED-DL'}, ['Test set', 'O-GlcNAcPRED-DL']), ({'set': 'Test set', 'tool': 'RNN-[600,75] (Seber)'}, ['Test set', 'RNN-[600,75]']), ({'set': 'Test set', 'tool': 'RNN-225 (Seber and Braatz)'}, ['Test set', 'RNN-225']), ({'set': 'Test set', 'tool': 'Stack-OglyPred-PLM'}, ['Test set', 'Stack-OglyPred-PLM']), ({'set': 'Test set', 'tool': 'BSB 2025 (Arcanjo et al.)'}, ['Test set', 'Arcanjo et al. (2025)']), ({'set': 'All studies pooled', 'tool': 'LM-OGlcNAc-Site'}, ['External studies pooled', 'LM-OGlcNAc-Site']), ({'set': 'All studies pooled', 'tool': 'O-GlcNAcPRED-DL'}, ['External studies pooled', 'O-GlcNAcPRED-DL']), ({'set': 'All studies pooled', 'tool': 'RNN-[600,75] (Seber)'}, ['External studies pooled', 'RNN-[600,75]']), ({'set': 'All studies pooled', 'tool': 'RNN-225 (Seber and Braatz)'}, ['External studies pooled', 'RNN-225']), ({'set': 'All studies pooled', 'tool': 'Stack-OglyPred-PLM'}, ['External studies pooled', 'Stack-OglyPred-PLM']), ({'set': 'All studies pooled', 'tool': 'BSB 2025 (Arcanjo et al.)'}, ['External studies pooled', 'Arcanjo et al. (2025)'])]
PREAMBLE = "\\clearpage\n\\begingroup\n\\small\n\\setlength{\\tabcolsep}{4pt}\n\\renewcommand{\\arraystretch}{1.1}\n\\begin{longtable}{llrrrcr}\n\\caption{Every model on the same serines and threonines, the sites of Figure~3. Test set: the 77 proteins kept by the homology filter of every predictor, 5,844 serines and threonines of which 139 are positive. External studies pooled: the 1,107 proteins that no model had seen, 159,319 serines and threonines of which 1,725 are positive. Every model scores the same residues, so the value of O-GlcNAcFinder is the same in each row of a set. Difference is O-GlcNAcFinder minus the other tool. The interval is the 95\\% percentile interval of 2,000 bootstrap resamplings of the proteins, and the p-value is two-sided from the same resamplings, corrected by the method of Holm within the six comparisons of each metric and set. SN, SP, PPV, ACC and MCC use each tool's own cut-off and the validation cut-off of O-GlcNAcFinder. The higher value of each pair is in bold, and a dagger marks a difference with $p < 0.05$ after correction.}\\label{stab:common_sites} \\\\\n\\hline\nSet & Tool & Other tool & O-GlcNAcFinder & Difference & 95\\% interval & $p$ \\\\\n\\hline\n\\endfirsthead\n\\multicolumn{7}{l}{\\textit{Table S15, continued}} \\\\\n\\hline\nSet & Tool & Other tool & O-GlcNAcFinder & Difference & 95\\% interval & $p$ \\\\\n\\hline\n\\endhead\n\\hline\n\\endfoot"


def pair(tool_value, ours, significant):
    """Three decimals, the higher value in bold, a dagger on it when p < 0.05. Ties stay plain."""
    dagger = r'$^\dagger$' if significant else ''
    if round(ours, 3) == round(tool_value, 3):
        return '%.3f' % tool_value, '%.3f' % ours
    if ours > tool_value:
        return '%.3f' % tool_value, r'\textbf{%.3f}%s' % (ours, dagger)
    return r'\textbf{%.3f}%s' % (tool_value, dagger), '%.3f' % ours


frame = pd.read_csv(SOURCE)
lines = []
for metric in METRICS:
    lines.append(r'\multicolumn{%d}{l}{\textit{%s}} \\' % (COLUMNS, BLOCK.get(metric, metric)))
    for keys, cells in ROWS:
        part = frame[frame['metric'] == metric]
        for column, value in keys.items():
            part = part[part[column] == value]
        assert len(part) == 1, (metric, keys, len(part))
        row = part.iloc[0]
        other, ours = pair(row['tool value'], row['ours'], row['p adjusted'] < 0.05)
        lines.append(' & '.join(list(cells) + [other, ours, '%.3f' % row['difference'],
                                               '%.3f to %.3f' % (row['ci low'], row['ci high']),
                                               '%.3f' % row['p adjusted']]) + r' \\')

with open(TARGET, 'w', encoding='utf-8') as handle:
    handle.write(PREAMBLE + '\n' + '\n'.join(lines) + '\n'
                 + '\\end{longtable}\n\\endgroup\n')
print(TARGET, 'written,', len(lines), 'lines')
