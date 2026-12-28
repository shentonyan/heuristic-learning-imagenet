import tarfile, hashlib, re, os, time, collections,json, csv, io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image
archive=Path("imagenetv2-matched-frequency.tar.gz")
root=Path("imagenetv2-matched-frequency-format-val")
expected_size=1264079360
expected="f0c37fdf925916b19ea1323cd9a2208cdb6959ba2c32eef2a7fc393835c9ca7c"
for i in range(500):
    with archive.open('rb') as f:
        got=f.seek(0,2)
    if got==expected_size:break
    if i%10==0:print("loaded",got, flush=True)
    time.sleep(1)
assert got==expected_size
with archive.open("rb") as f:
    checksum=hashlib.file_digest(f,"sha256").hexdigest()
assert checksum==expected
print("OK CHECKSUM",checksum,flush=True)
def process(dest,data):
    dest.parent.mkdir(exist_ok=True,parents=True)
    dest.write_bytes(data)
    with Image.open(io.BytesIO(data)) as im:
        im.load()
        return [int(dest.parent.name),dest.name,len(data),hashlib.sha256(data).hexdigest(),im.width,im.height,im.mode,im.format]
seen=set()
futures=[]
with ThreadPoolExecutor(max_workers=4) as pool:
    with tarfile.open(archive,'r:*') as tar:
        for member in tar:
            if member.isdir():continue
            assert member.isfile() and re.fullmatch(r"imagenetv2-matched-frequency-format-val/[0-9]{1,3}/[0-9a-f]{40}\.jpeg",member.name),member.name
            dest=Path(member.name)
            assert dest not in seen
            seen.add(dest)
            futures.append(pool.submit(process,dest,tar.extractfile(member).read()))
            if len(futures)%2000==0:print("extracted",len(futures),flush=True)
print("validated",len(futures),flush=True)
rows=sorted([f.result() for f in futures])
assert collections.Counter(r[0] for r in rows)=={i:10 for i in range(1000)}
with open("manifest.csv","w",newline="") as f:
    w=csv.writer(f)
    w.writerow(["label","filename","bytes","sha256","width","height","mode","format"])
    w.writerows(rows)
summary=dict(archive=archive.name,sha256=checksum,n=len(rows),nclass=1000,per_class=10,unique_files=len(set(r[1] for r in rows)),unique_hashes=len(set(r[3] for r in rows)),image_modes=collections.Counter(r[6] for r in rows),image_formats=collections.Counter(r[7] for r in rows))
print(summary)
Path("summary.json").write_text(json.dumps(summary,indent=2))
