"""Blind human test: 60 random test prompts (6 comparisons x 10), left/right balanced 5/5, images resized to 768 px.
Usage: python scripts/partC_human_eval_build.py OUT_DIR (OUT_DIR/img must exist)."""
import sys, json, numpy as np, pandas as pd
from pathlib import Path
from PIL import Image
T, L = Path('/data/runs/higs/test'), Path('/data/runs/higs/look_test')
out = Path(sys.argv[1])  # output folder: img/, pairs.json, human_eval_key.csv
meta = pd.read_csv(T/'higs/metadata.csv')
COMP = [  # (id, method a, method b)
 ('retouch25', T/'higs', L/'cfg2.5__fixed_of__higs'),
 ('plain25',   T/'higs', T/'cfg2.5'),
 ('cfg75',     T/'higs', T/'cfg7.5'),
 ('retouch75', T/'cfg7.5+higs', L/'cfg7.5__fixed_of__cfg7.5+higs'),
 ('m1',        T/'higs2.75+m1', T/'higs2.75'),
 ('fdg',       T/'fdg10-5+higs', T/'cfg10+higs')]
rng = np.random.default_rng(1)
pool = [i for i in meta.idx if i not in (117, 222, 276, 368)]
pick = rng.permutation(pool)[:60]
pairs, key = [], []
for k, (cid, a, b) in enumerate(COMP):
    swaps = rng.permutation([0]*5 + [1]*5)
    for idx, sw in zip(pick[k*10:(k+1)*10], swaps):
        swap = bool(sw)
        left, right = (b, a) if swap else (a, b)
        pid = f'p{len(pairs):02d}'
        for side, d in (('l', left), ('r', right)):
            Image.open(d/f'{idx:05d}.png').convert('RGB').resize((768, 768), Image.LANCZOS).save(out/'img'/f'{pid}{side}.jpg', quality=88)
        pairs.append({'id': pid, 'prompt': meta.set_index('idx').loc[idx, 'prompt']})
        key.append({'id': pid, 'comp': cid, 'idx': int(idx), 'left': left.name, 'right': right.name, 'a_is_left': not swap})
order = rng.permutation(len(pairs))
pairs = [pairs[i] for i in order]
json.dump(pairs, open(out/'pairs.json', 'w'), ensure_ascii=False)
pd.DataFrame(key).to_csv(out/'human_eval_key.csv', index=False)
print(len(pairs), 'pairs'); print(pd.DataFrame(key).groupby('comp').a_is_left.sum())
