import gzip
from itertools import islice
path = 'columns.tsv.gz'
print('--- first 20 lines ---')
with gzip.open(path, 'rt', encoding='utf-8', errors='replace') as f:
    for i, line in enumerate(islice(f, 20), 1):
        print(i, repr(line.rstrip('\n')))
print('--- line 19 only ---')
with gzip.open(path, 'rt', encoding='utf-8', errors='replace') as f:
    for i, line in enumerate(f, 1):
        if i == 19:
            print(i, repr(line.rstrip('\n')))
            break
