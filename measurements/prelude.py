import sys,time,pickle,random,statistics as S
sys.path.insert(0,sys.argv[1])
import A2_Sarthak_Agent.sudokuai as A
st=[g for f in sys.argv[2:] for g in pickle.load(open(f,'rb'))]
rows=[]
for gs in st:
    N=9; eng=A.Engine(gs); tm={}
    for k,v in eng.taboo: tm[k]=tm.get(k,0)|1<<v
    t0=time.perf_counter(); sol=A.solve_sudoku(eng.board,9,eng.h,eng.w,tm,budget=200000); t1=time.perf_counter()
    if isinstance(sol,list):
        eng.sol=sol; legal={(m.square[0]*9+m.square[1],m.value) for m in A.get_legal_moves(gs)}
        A.SudokuAI.find_pass_moves(eng,legal,tm)
    t2=time.perf_counter(); rows.append((sum(x>0 for x in eng.board),t1-t0,t2-t1,sol==A.UNKNOWN))
for name,i in (('first solve',1),('pass proofs',2)):
    x=sorted(r[i] for r in rows); print(name,'n',len(x),'median ms %.2f'%(1e3*S.median(x)),'p99 %.1f'%(1e3*x[int(.99*len(x))]),'max %.0f'%(1e3*x[-1]))
for lim in (.05,.1,.5,1): print('turns with prep >',lim,'s:',sum(r[1]+r[2]>lim for r in rows),' of which first solve alone:',sum(r[1]>lim for r in rows))
print('unknown',sum(r[3] for r in rows)); print([ (r[0],round(r[1],3),round(r[2],3)) for r in rows if r[1]+r[2]>.3][:20])
