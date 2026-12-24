"""Prints the figures in README.md from the .tsv files here. Run it in this directory."""
import csv,random,statistics as s
P='../rounding-test/per_chunk_kld.tsv'
R=[l.rstrip('\n').split('\t') for l in open(P)][1:]
C={'fp16 shipped':[float(r[1]) for r in R],'int8 PR':[float(r[2]) for r in R],'fp16 reversed':[float(r[3]) for r in R],'fp16 stride':[float(r[4]) for r in R]}
E=[None]*100
for l in open('exact.tsv'): f=l.split('\t'); E[int(f[1])]=float(f[7])
C['exact fp64']=E
def pd(a,b):
    d=[x-y for x,y in zip(a,b)]; rng=random.Random(0)
    bs=[s.mean(rng.choices(d,k=len(d))) for _ in range(2000)]; return s.mean(d),s.stdev(bs)
print('== one run each, over 100 chunks')
if True:
    for n,v in C.items():
        print(f'{n:14s} mean {s.mean(v):.5f}  minus exact: %+.5f +- %.5f'%pd(v,E),' minus shipped fp16: %+.5f +- %.5f'%pd(v,C['fp16 shipped']),' mean |chunk - exact| %.5f'%s.mean(abs(x-y) for x,y in zip(v,E)),' chunk2 %.4f'%v[2])
print('\n== chunk 2, 64 orders per kernel')
E2=[l.split('\t') for l in open('ens2.tsv')]
for m,n in ((0,'fp16'),(1,'int8')):
    v=sorted(float(r[7]) for r in E2 if r[2]==str(m))
    print(n,'n',len(v),'mean %.4f sd %.4f min %.4f median %.4f max %.4f'%(s.mean(v),s.stdev(v),v[0],s.median(v),v[-1]),' at or above the published int8 value: %d'%sum(x>=C['int8 PR'][2] for x in v),' at or below the published fp16 value: %d'%sum(x<=C['fp16 shipped'][2] for x in v))
print('\n== 100 chunks, 5 orders per kernel')
import statistics as s,random
G={}
for l in open('gate.tsv'):
    f=l.split('\t'); G.setdefault((int(f[2]),int(f[3])),{})[int(f[1])]=(float(f[7]),float(f[8]),float(f[9]))
D={k:v for k,v in G.items() if len(v)==100}
for k in sorted(D,key=lambda t:(t[1],t[0])): print(('fp16','int8')[k[0]],k[1],'KLD %.5f NLL %.5f top1 %.3f%%'%tuple(s.mean(x[i] for x in D[k].values())*(100 if i==2 else 1) for i in range(3)))
S=[k[1] for k in D if k[0]==0 and (1,k[1]) in D]; print('complete pairs',len(S))
def boot(d):
    r=random.Random(0); return s.stdev(s.mean(r.choices(d,k=100)) for _ in range(4000))
for i,n in ((0,'KLD'),(1,'NLL'),(2,'top1')):
    A=[[D[0,x][c][i] for x in S] for c in range(100)]; B=[[D[1,x][c][i] for x in S] for c in range(100)]
    d=[s.mean(b)-s.mean(a) for a,b in zip(A,B)]
    ra=[s.mean(D[0,x][c][i] for c in range(100)) for x in S]; rb=[s.mean(D[1,x][c][i] for c in range(100)) for x in S]
    print(n,'random orders only: fp16 %.5f (run sd %.5f)  int8 %.5f (run sd %.5f)'%(s.mean(ra),s.stdev(ra),s.mean(rb),s.stdev(rb)),' int8-fp16 %+.6f'%s.mean(d),'chunk bootstrap +-%.6f'%boot(d),'run-to-run se %.6f'%((s.variance(ra)+s.variance(rb))/len(S))**.5,'chunks worse',sum(x>0 for x in d))
# every KLD run incl. published ones
a=[[C['fp16 shipped'][c],C['fp16 reversed'][c],C['fp16 stride'][c]]+[D[0,x][c][0] for x in S] for c in range(100)]
b=[[C['int8 PR'][c]]+[D[1,x][c][0] for x in S] for c in range(100)]
d=[s.mean(y)-s.mean(x) for x,y in zip(a,b)]
print('all runs: fp16 n=%d %.5f, int8 n=%d %.5f, diff %+.6f +- %.6f'%(len(a[0]),s.mean(map(s.mean,a)),len(b[0]),s.mean(map(s.mean,b)),s.mean(d),boot(d)),' fp16 run means',[round(s.mean(r[i] for r in a),5) for i in range(len(a[0]))])
# how big do single-chunk swings get between random orders of the SAME kernel
import itertools
for m,n in ((0,'fp16'),(1,'int8')):
    w=[]
    for x,y in itertools.permutations(S,2): w.append(max((D[m,x][c][0]-D[m,y][c][0],c) for c in range(100)))
    print(n,'vs itself reordered: worst chunk per pair, median %.4f max %.4f (chunk %d); pairs with a chunk >= +0.0236: %d of %d'%(s.median(v for v,_ in w),*max(w),sum(v>=.0236 for v,_ in w),len(w)))
sd=sorted(((s.stdev([D[0,x][c][0] for x in S]+[C['fp16 shipped'][c],C['fp16 reversed'][c],C['fp16 stride'][c]]),c) for c in range(100)),reverse=True); print('most rounding-sensitive chunks under fp16 (sd):',[(c,round(v,4)) for v,c in sd[:6]])
