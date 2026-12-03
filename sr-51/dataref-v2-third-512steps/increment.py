"""Paired TRAIN-only marginal third-choice test at 512 updates."""
import runpy,shutil,sys
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parents[1];sys.path[:0]=[str(base/'dataref-v2-window-512steps'),str(base/'dataref-three-windows')];import horizon as H,third as T
S=H.S;D=H.D;ref=Path('/tmp/sr51-v2-window-512steps-v1');assert T.S is S and S.sha(Path(T.__file__))=='5f1aec4f10be4dcf2dc5ac21b9fe1f0f87854a27a1608ad29b8181337979d085'
models={10:'7e709f4bd57a1fc64f1b582c6a62cb98f6a237ae31127378e8e2287a38830811',11:'ec375f18515e733fe54990a0843de68c917b606658850c53d829c09be9594e15'};scores={10:'8b85b6ae41589670b7a6a87f8b69df9ed2c902c74f9877349aaf7abda660e456',11:'8ba6a8d3af0cb85d48ae3b4edddb641b9948149aa179419111381bf26aa95c80'}
if __name__=='__main__':
    cmd=sys.argv[1];out=Path(sys.argv[2]).resolve();D.V.verify();src=D.V.arms['selector'];dst=out/'src'
    if cmd=='prepare':
        runpy.run_path(str(H.parent),run_name='__main__');assert S.load(out/'panel.json')==S.load(ref/'panel.json');dst.mkdir()
        for n in S.load(D.V.ctrl/'source-hashes.json'):shutil.copyfile(src/n,dst/n)
        p=dst/'train.py';text=p.read_text();assert text.count(T.old)==1;p.write_text(text.replace(T.old,T.new));T.validate(p.read_text());S.save(out/'trainer.json',S.sha(p))
        for s in S.seeds:
            d=ref/f'{s}-selector';assert S.sha(d/'model.pt')==models[s] and S.sha(ref/f'pair{s}.json')==scores[s];(out/f'{s}-control').symlink_to(d,target_is_directory=True)
    elif cmd=='work':
        s=int(sys.argv[3]);assert s in S.seeds and S.sha(dst/'train.py')==S.load(out/'trainer.json');S.data=H.R.ref/'data';S.sources.update(control=src,selector=dst);fit=D.C.variant(S.fit,[('--layers 6 ',''),('--loop_end 3 ',''),('--max_steps 128','--max_steps 512'),("m['steps']==128 and m['total_tokens']==65536","m['steps']==512 and m['total_tokens']==262144")]);fit(out,s,'selector');m=S.load(out/f'{s}-selector'/'config.json')['model'];assert (m['layers'],m['loop_end'],m['loop_num_passes'],m['hidden'],m['full_attn_every'],m['full_attn_offset'])==(12,12,1,64,6,3)
        S.pair(out,s);a=np.array(S.load(out/f'pair{s}.json'));b=np.array(S.load(ref/f'pair{s}.json'));assert np.array_equal(a[:,:3],b[:,:3]) and np.allclose(a[:,3],b[:,4],atol=1e-7,rtol=1e-7);(out/f'checked{s}').touch(exist_ok=False)
    elif cmd=='report':
        assert all((out/f'checked{s}').is_file() for s in S.seeds);S.report(out)
    else:raise ValueError(cmd)
