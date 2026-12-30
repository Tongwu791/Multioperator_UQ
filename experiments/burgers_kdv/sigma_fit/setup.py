from pathlib import Path
import json,hashlib
for p in (0,1,3,5):
    dest=Path(f'n{p}')
    (dest/'runs').mkdir(parents=True,exist_ok=True)
    source=Path('../abs_noise')/f'n{p}' if p else Path('..')
    for name in ['combos.npy','test.npy','train.npy','snapshot']:
        path=dest/name
        if not path.exists():path.symlink_to((source/name).resolve())
    if p:
        d=json.loads((source/'settings.json').read_text())
        assert d['sha']==hashlib.sha256((dest/'train.npy').read_bytes()).hexdigest()
        (dest/'settings.json').write_text(json.dumps(d))
    else:(dest/'settings.json').write_text('{"real_std":0}')
for p in (3,5):
    dest=Path(f'f{p}')
    (dest/'runs').mkdir(parents=True,exist_ok=True)
    for name in ['combos.npy','test.npy','train.npy','snapshot','settings.json']:
        path=dest/name
        if not path.exists():path.symlink_to((Path(f'n{p}')/name).resolve())
