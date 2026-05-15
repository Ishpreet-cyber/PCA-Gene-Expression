import pandas as pd

expr = pd.read_csv('filtered.tsv.gz', sep='\t', compression='gzip')
print('shape', expr.shape)
print('cols sample', list(expr.columns[:20]))
print('first col type', type(expr.columns[0]))
print('contains 4404?', 4404 in expr.columns, 'contains 4359?', 4359 in expr.columns)
print('head rows')
print(expr.head())
classes = pd.read_csv('class.tsv', sep='\t', header=None).iloc[:,0]
print('classes len', len(classes))
print('classes idx', list(classes.index[:5]))
print('expr idx', list(expr.index[:5]))
