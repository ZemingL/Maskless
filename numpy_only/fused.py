from numpy import *
def b(x,n=2):
 for i in -1,-2:
  y=x.swapaxes(0,i)
  y=pad(y,[(n+1,n)]+[(0,0)]*(x.ndim-1),'edge').cumsum(0)
  x=((y[2*n+1:]-y[:-2*n-1])/(2*n+1)).swapaxes(0,i)
 return x
def track(frames,a):
 h,w=a.shape
 p=R=(a[1:h//3*3:3,1:w//3*3:3]==arange(a.max()+1)[:,None,None]).astype('f')
 S=lambda x:x.sum((1,2),keepdims=True)
 N=lambda x:x/(x.sum(0)+1e-12)
 T=S(p)
 B=lambda k:(array([bincount(k.ravel(),v.ravel(),4096) for v in p],'f')+.02)/(S(p)[:,0]+16)**.8
 P=lambda x,k:N(x)[:,k]+.01
 for t,x in enumerate(frames):
  x=x[:h//3*3,:w//3*3].reshape(h//3,3,-1,3,3).mean((1,3),dtype='f').transpose(2,0,1)
  y=x[1]
  r=[y]
  for i in range(3):r+=[b(r[-1],1)[::2,::2]]
  k,Z=[(x//c).astype(int) for c in (16,32)]
  k=k[0]+16*k[1]+256*k[2]
  j=Z[0]+8*Z[1]+64*Z[2]+512*clip(b(abs(y-b(y,1)),1)//4,0,7).astype(int)
  if t:
   u=0
   d=indices((3,3)).reshape(2,9,1,1)-1
   for g,z in zip(r[::-1],l[::-1]):
    H,W=g.shape
    m=indices(g.shape)
    if not isscalar(u):u=u.repeat(2,1).repeat(2,2)[:,:H,:W]*2
    i,J=(m+rint(u).astype(int))[:,None]+d
    e=b(abs(z[i%H,J%W]-g),3)
    u=b(u+d[:,:,0,0][:,(e+abs(d).sum(0)*.6).argmin(0)])
   v=m+u
   i,J=floor(v).astype(int)
   y,x=v-[i,J]
   L=lambda i:(1-x)*p[:,i%H,J%W]+x*p[:,i%H,(J+1)%W]
   q=.82*((1-y)*L(i)+y*L(i+1))+.18*p
   L=maximum(b(q,9),.25*b(R,9))
   e=P(.6*A+.4*X,k)**.67*P(D,j)**.33+.01
   u=maximum(b((.66*L+.22*q+.12*b(q,1)+.001)*e**1.6*clip(1000*L,0,1),1),0)**1.6
   u=N(u*clip((.85*S(p)+.15*T)/(S(N(u))+.1),.2,6)**.85)
   p=(.8*N(u*(.3+b(u,1))**.65)+.2*q).astype('f')
   R=maximum(p,.82*R)
   X=.9*X+.1*B(k)
   yield pad(p.argmax(0).repeat(3,0).repeat(3,1),((0,h-H*3),(0,w-W*3))).astype('B')
  else:A=X=B(k);D=B(j)
  l=r
