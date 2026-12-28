"""Rebuild the R10–12 choices from the archive without a remote account or GPU."""
import sys, json, gzip, tempfile, subprocess
from pathlib import Path
from iterate import inspect, R, BASE
def replay():
    history=json.loads((BASE/'loop/history.json').read_text())
    parents={}
    with tempfile.TemporaryDirectory() as td:
        tmp=Path(td)
        for batch in history:
            take=R/('take-'+str(batch['batch']))
            expected={v['name']:v for v in batch['observations']}
            for v in json.loads((take/'trials.json').read_text()):
                name=v['name']
                movie=tmp/(name+'.mp4')
                movie.symlink_to((take/movie.name).resolve())
                (tmp/(name+'.json')).write_bytes(gzip.decompress((take/(name+'.json.gz')).read_bytes()))
                subprocess.run([sys.executable,'-B',str(R/'measure.py'),str(movie)],check=True,stdout=subprocess.DEVNULL)
                item=inspect(tmp,['local','-',name,v['stage'],v['az'],v['tracking'],v['scale'],v['elevation']])
                n=str(item['stage'])
                if abs(item['score']-expected[name]['score'])>.01:raise ValueError((name,'score drift'))
                if item['usable'] and (n not in parents or parents[n]['score']<item['score']):parents[n]=item
            chosen={n:x['name'] for n,x in parents.items()}
            if chosen!=batch['retained']:raise ValueError(chosen)
            print(batch['batch'],chosen,flush=True)
if __name__=='__main__':replay()
