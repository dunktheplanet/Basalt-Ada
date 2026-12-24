#!/usr/bin/env python3
"""Drives the chunk2-lab engine over chosen wikitext chunks: lab.py OUT.tsv JOBS
JOBS: lines 'tag chunk mode seed lo hi' (mode 0 fp16, 1 int8, 2 int8 codes summed in fp64; kernel launches outside [lo,hi) are fp16 seed 0).
One output line per job: tag chunk mode seed lo hi launches meanKLD meanNLL top1 ; rows kept in OUT.rows (json lines)."""
import json,mmap,os,struct,subprocess,sys,time,argparse
ap=argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('jobs'); ap.add_argument('--engine',required=True); ap.add_argument('--model',required=True); ap.add_argument('--base',required=True); ap.add_argument('--t',type=int,default=3); ap.add_argument('--extra',default='')
a=ap.parse_args()
L,P,B=a.engine,a.model,a.base
f=open(B,'rb'); f.read(8); nc,nv,n=struct.unpack('<Iii',f.read(12)); T=struct.unpack(f'<{nc*n}i',f.read(4*nc*n))
ctl=a.out+'.ctl'; open(ctl,'wb').write(b'\0'*4096); fd=os.open(ctl,os.O_RDWR); m=mmap.mmap(fd,4096)
rows=a.out+'.engine.tsv'
if os.path.exists(rows): os.remove(rows)
env=dict(os.environ,LAB_CTL=os.path.abspath(ctl),CUDA_DEVICE_ORDER='PCI_BUS_ID')
m[:24]=struct.pack('6i',0,0,0,1<<30,0,0)
e=subprocess.Popen([L,'--serve','--model',P,'--spec','5','--max-context','4096','--prompt-cache','0','--gpu','0','--kv','int8','--ppl-base',B,'--ppl-out',rows,*a.extra.split()],
    stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=open(a.out+'.log','w'),text=True,bufsize=1,env=env)
for l in e.stdout:
    if l.startswith('READY'): break
else: sys.exit('engine exited before READY: '+a.out+'.log')
out=open(a.out,'w'); keep=open(a.out+'.rows','w'); pos=0; t0=time.time()
for j in open(a.jobs):
    if not j.strip(): continue
    tag,k,mode,seed,lo,hi=j.split(); k,mode,seed,lo,hi=map(int,(k,mode,seed,lo,hi))
    m[:24]=struct.pack('6i',mode,seed,lo,hi,0,0)
    ids=','.join(map(str,T[k*nc:k*nc+nc//2+1]))
    e.stdin.write(f'GEN {nc-1-nc//2} ppl={k} ppl_t={a.t} {ids}\n'); e.stdin.flush()
    for l in e.stdout:
        if l.startswith('ERR'): sys.exit(l)
        if l.startswith('DONE'): break
    else: sys.exit('engine exited')
    with open(rows) as r: r.seek(pos); txt=r.read(); pos=r.tell()
    R=[x.split('\t') for x in txt.splitlines()]; assert len(R)==255,len(R)
    c=struct.unpack('6i',m[:24])[4]
    kl=[float(x[5]) for x in R]; nl=[float(x[3]) for x in R]; top=[int(x[6]) for x in R]
    out.write('\t'.join(map(str,(tag,k,mode,seed,lo,hi,c,f'{sum(kl)/255:.6f}',f'{sum(nl)/255:.6f}',f'{sum(top)/255:.5f}')))+'\n'); out.flush()
    keep.write(json.dumps(dict(tag=tag,chunk=k,mode=mode,seed=seed,lo=lo,hi=hi,kld=kl,nll=nl))+'\n'); keep.flush()
e.stdin.write('QUIT\n'); e.stdin.flush(); e.wait(60); print(f'{a.out}: done in {time.time()-t0:.0f}s')
