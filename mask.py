from numpy import *
def blur(x,n):
 for i in 0,1:
  y=pad(x.swapaxes(i,0),((n+1,n),)+(x.ndim-1)*((0,0),),'edge').cumsum(0)
  x=((y[2*n+1:]-y[:-2*n-1])/(2*n+1)).swapaxes(i,0)
 return x
def track(frames,a,edge=True):
 m=a*1.
 for i,x in enumerate(frames):
  g=x.mean(2)
  e=blur(sum(abs(array(gradient(g))),0),1) if edge else g*0
  k=(x//16).astype(int)@[1,16,256]+4096*clip(e//10,0,7).astype(int)
  if not i:
   h=lambda b:bincount(k.ravel(),b.ravel(),32768)
   p=(h(m)+.06)/(h(m)+h(1-m)*.18+.21)
  v=blur(m,6)
  m=blur(p[k]*(1-exp(-9*v)),1)
  m=clip(3*m-.68,0,1)
  if i:yield m>.5
