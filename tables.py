import csv
from pathlib import Path
rows=list(csv.DictReader((Path(__file__).parent/'stress.csv').open()))
assert len(rows)==80 and len(set(r['seed'] for r in rows))==20
for r in rows:
    if r['method']=='joint84': print(r['law'],r['state'],r['correct'])
fields='n correct wrong ambiguous empty excluded healthy joint_only control_only'.split()
print('method',*fields)
for method in ['joint84','fixed84','old84','NS84']:
    a=[r for r in rows if r['method']==method]
    totals=[sum(int(r[k]) for r in a) for k in fields]
    assert totals[0]==sum(totals[1:5])==40960
    print(method,*totals)
