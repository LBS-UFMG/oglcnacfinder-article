"""Supplementary Table S14: every metric of the single-organism comparison of Table 3.
Input: bootstrap_test_by_organism.csv (NB21 cell 3).
"""
import pandas as pd

SOURCE = r'../data_processed/benchmark_summary/bootstrap_test_by_organism.csv'
TARGET = r'../manuscript/supplementary/table_S14_organism_metrics_all.tex'
COLUMNS = 7
METRICS = ['AUROC', 'AUPRC', 'MCC', 'SN', 'SP', 'PPV', 'ACC']
BLOCK = {'SN': 'Sensitivity (SN)', 'SP': 'Specificity (SP)', 'PPV': 'Precision (PPV)',
         'ACC': 'Accuracy (ACC)'}
# One entry per row of a metric block: the keys that select it, then the cells that name it.
ROWS = [({'tool': 'O-GlcNAcPRED-DL, human'}, ['O-GlcNAcPRED-DL, human', 'Human']), ({'tool': 'O-GlcNAcPRED-DL, mouse'}, ['O-GlcNAcPRED-DL, mouse', 'Mouse']), ({'tool': 'RNN-[600,75] (Seber)'}, ['RNN-[600,75]', 'Mammals']), ({'tool': 'RNN-225 (Seber and Braatz)'}, ['RNN-225', 'Mammals']), ({'tool': 'Stack-OglyPred-PLM'}, ['Stack-OglyPred-PLM', 'Human'])]
PREAMBLE = "\\begingroup\n\\small\n\\renewcommand{\\arraystretch}{1.1}\n\\begin{longtable}{llrrrcr}\n\\caption{Every metric of the single-organism comparison of Table~3, with its interval and its p-value. Each tool is compared with O-GlcNAcFinder on the test proteins of its organism or group that are left after removing proteins with 30\\% or more identity to the training proteins of that tool or of O-GlcNAcFinder. Difference is O-GlcNAcFinder minus the other tool. The interval is the 95\\% percentile interval of 2,000 bootstrap resamplings of the proteins, each resampling scoring both models on the same proteins. The p-value is two-sided, from the same resamplings, and is corrected by the method of Holm within the five comparisons of each metric. SN, SP, PPV, ACC and MCC use each tool's own cut-off and the validation cut-off of O-GlcNAcFinder. The higher value of each pair is in bold, and a dagger marks a difference with $p < 0.05$ after correction.}\\label{stab:organism_metrics_all} \\\\\n\\hline\nTool & Organism & Other tool & O-GlcNAcFinder & Difference & 95\\% interval & $p$ \\\\\n\\hline\n\\endfirsthead\n\\multicolumn{7}{l}{\\textit{Table S14, continued}} \\\\\n\\hline\nTool & Organism & Other tool & O-GlcNAcFinder & Difference & 95\\% interval & $p$ \\\\\n\\hline\n\\endhead\n\\hline\n\\endfoot"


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
