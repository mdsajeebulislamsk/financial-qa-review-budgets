from pathlib import Path
import hashlib,json,subprocess,sys
root=Path(__file__).resolve().parent
for file,digest in json.loads((root/'checksums.json').read_bytes()).items():
    if hashlib.sha256((root/file).read_bytes()).hexdigest()!=digest:
        raise ValueError('Input changed '+file)
for script in ['validation_src/stats.py','historical/analyze_review.py']:
    subprocess.run([sys.executable,str(root/script)],cwd=root,check=True)
