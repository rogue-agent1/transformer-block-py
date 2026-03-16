#!/usr/bin/env python3
"""Transformer block: attention + FFN + layer norm + residual."""
import sys,math,random

def matmul(A,B):
    return[[sum(A[i][k]*B[k][j] for k in range(len(A[0])))for j in range(len(B[0]))]for i in range(len(A))]
def transpose(M):return[[M[j][i]for j in range(len(M))]for i in range(len(M[0]))]
def softmax(row):mx=max(row);e=[math.exp(x-mx)for x in row];s=sum(e);return[x/s for x in e]

def layer_norm(x,eps=1e-5):
    mu=sum(x)/len(x);var=sum((xi-mu)**2 for xi in x)/len(x)
    return[(xi-mu)/math.sqrt(var+eps)for xi in x]

def attention(Q,K,V):
    dk=len(K[0]);scores=[[s/math.sqrt(dk)for s in row]for row in matmul(Q,transpose(K))]
    return matmul([softmax(r)for r in scores],V)

def ffn(x,W1,b1,W2,b2):
    h=[max(0,sum(x[j]*W1[j][i]for j in range(len(x)))+b1[i])for i in range(len(b1))]
    return[sum(h[j]*W2[j][i]for j in range(len(h)))+b2[i]for i in range(len(b2))]

class TransformerBlock:
    def __init__(self,d_model,d_ff,seed=42):
        r=random.Random(seed);s=0.1
        self.Wq=[[r.gauss(0,s)for _ in range(d_model)]for _ in range(d_model)]
        self.Wk=[[r.gauss(0,s)for _ in range(d_model)]for _ in range(d_model)]
        self.Wv=[[r.gauss(0,s)for _ in range(d_model)]for _ in range(d_model)]
        self.W1=[[r.gauss(0,s)for _ in range(d_ff)]for _ in range(d_model)]
        self.b1=[0]*d_ff
        self.W2=[[r.gauss(0,s)for _ in range(d_model)]for _ in range(d_ff)]
        self.b2=[0]*d_model
        self.d=d_model
    def forward(self,X):
        Q=matmul(X,self.Wq);K=matmul(X,self.Wk);V=matmul(X,self.Wv)
        attn=attention(Q,K,V)
        X1=[layer_norm([X[i][j]+attn[i][j]for j in range(self.d)])for i in range(len(X))]
        X2=[layer_norm([X1[i][j]+ffn(X1[i],self.W1,self.b1,self.W2,self.b2)[j]for j in range(self.d)])for i in range(len(X1))]
        return X2

def main():
    if len(sys.argv)>1 and sys.argv[1]=="--test":
        tb=TransformerBlock(4,8)
        X=[[1,0,0,0],[0,1,0,0],[0,0,1,0]]
        out=tb.forward(X)
        assert len(out)==3 and len(out[0])==4
        # Layer norm check
        ln=layer_norm([1,2,3,4])
        assert abs(sum(ln))<1e-6  # mean≈0
        assert abs(sum(x**2 for x in ln)/len(ln)-1)<0.01  # var≈1
        # Deterministic
        out2=tb.forward(X)
        assert all(abs(out[i][j]-out2[i][j])<1e-10 for i in range(3) for j in range(4))
        print("All tests passed!")
    else:
        tb=TransformerBlock(4,8);X=[[1,0,0,0],[0,1,0,0]]
        out=tb.forward(X);print("Transformer block output:")
        for row in out:print(f"  [{', '.join(f'{x:.4f}' for x in row)}]")
if __name__=="__main__":main()
