import json, tempfile, subprocess, sys, hashlib
from pathlib import Path
base = Path(__file__).parent
with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    def build(scene, template, name):
        return subprocess.run([sys.executable,str(base/'prepare.py'),directory,scene,'--template',template,'--name',name],capture_output=True)
    hashes = {}
    for scene, setting in json.loads((base/'scenes.json').read_text()).items():
        for template in ('front','endpoints','wide'):
            key = scene+'-'+template
            assert build(scene,template,key).returncode == 0
            data = (root/'prompts'/(key+'.txt')).read_text()
            assert setting in data and '{{setting}}' not in data
            hashes[key] = hashlib.sha256(data.encode()).hexdigest()
    assert len(set(hashes.values())) == 12
    assert build('city','front','city-front').returncode == 0
    assert b'already exists' in build('night','front','city-front').stderr
    assert build('night','front','../bad').returncode != 0
    print(json.dumps(hashes,indent=2,sort_keys=True))
