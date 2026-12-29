from numpy import *
def b(x,n=2):
 for i in -1,-2:
  y=x.swapaxes(0,i)
  y=pad(y,[(n+1,n)]+[(0,0)]*(x.ndim-1),'edge').cumsum(0)
  x=((y[2*n+1:]-y[:-2*n-1])/(2*n+1)).swapaxes(0,i)
 return x
def track(frames,a):
 h,w=a.shape
 p=(a[2:h//4*4:4,2:w//4*4:4]==arange(1,a.max()+1)[:,None,None]).astype('f')
 for t,x in enumerate(frames):
  y=x[:h//4*4,:w//4*4,1].reshape(h//4,4,-1,4).mean((1,3),dtype='f')
  r=[y]
  for i in range(3):r+=[b(r[-1],1)[::2,::2]]
  k=((x[2:h//4*4:4,2:w//4*4:4] if t else x)//16).astype(int)@[1,16,256]
  if not t:
   A=array([bincount(k.ravel(),(a==i).ravel(),4096) for i in range(1,len(p)+1)])
   B=bincount(k.ravel(),minlength=4096)-A
   C=(A+.25)/(A+B*.20+.75)
  if t:
   u=0
   d=indices((3,3)).reshape(2,9,1,1)-1
   for g,z in zip(r[::-1],l[::-1]):
    H,W=g.shape
    m=indices(g.shape)
    if not isscalar(u):u=u.repeat(2,1).repeat(2,2)[:,:H,:W]*2
    v=m+rint(u).astype(int)
    i,j=v[:,None]+d
    e=b(abs(z[i%H,j%W]-g),3)
    u=b(u+d[:,:,0,0][:,(e+array([1,.6,1,.6,0,.6,1,.6,1])[:,None,None]).argmin(0)],2)
   v=m+u
   i,j=floor(v).astype(int)
   y,x=v-[i,j]
   p=sum2(p,i,j,y,x,H,W)
   p=clip(.4*p+.4*b(p,1)+1.5*(b(C[:,k],1)-.43)+.08,0,1)*(b(p,8)>.012)
   q=(p.argmax(0)+1)*(p.max(0)>.5)
   yield pad(q.repeat(4,0).repeat(4,1),((0,h-H*4),(0,w-W*4))).astype('B')
  l=r
def sum2(p,i,j,y,x,h,w):
 return (1-y)*((1-x)*p[:,i%h,j%w]+x*p[:,i%h,(j+1)%w])+y*((1-x)*p[:,(i+1)%h,j%w]+x*p[:,(i+1)%h,(j+1)%w])
