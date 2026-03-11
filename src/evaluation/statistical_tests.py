from scipy.stats import ttest_rel

def paired_ttest(scores1, scores2):
    stat, p = ttest_rel(scores1, scores2)
    return p