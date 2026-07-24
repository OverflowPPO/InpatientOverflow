import os
os.environ.setdefault('PARAM_LOAD_V_SINGLE', '0')
os.environ.setdefault('PARAM_2POOL_LOAD_V_SINGLE', '0')

import shutil
import numpy as np
import pandas as pd
from experiment_config import *
import matplotlib.pyplot as plt
import scipy.stats as stats

from multiprocessing import Pool


N_all=sum(N)
Qmax_all=sum(Qmax)
dim_singlepool=Qmax_all+N_all+1

#probs with upper restriction as Qmax
arrival_num_probs = np.zeros([num_epoch,Qmax_all+1])
for epoch in range(num_epoch):
    arrival_num_prob = np.array([stats.poisson.pmf(k=j,mu=arrival_rate_epoch[:,epoch].sum()) for j in range(Qmax_all+1)])
    arrival_num_prob[-1] = 1-np.sum(arrival_num_prob[:-1])
    arrival_num_probs[epoch,:] = arrival_num_prob

data=[]
for X in range(dim_singlepool):
    for epoch in range(num_epoch):
        data.append([X,epoch])
V_single_store=pd.DataFrame(data)
V_single_store.columns=['X_single','epoch']


#Compute V_single, transition kernel of single_pool+midnight
def arrival_singlepool(X,endepoch):
    probs=np.array([stats.poisson.pmf(k=j,mu=arrival_rate_epoch[:,:endepoch].sum()) for j in range(min(Qmax_all+1,dim_singlepool-X))])
    probs[-1]=1-probs[:-1].sum()
    return probs
    
def departure_singlepool(X,endepoch):
    #binomial of binomial->marginal of multinomial->binomial
    probs=np.array([stats.binom.pmf(j, p=mu[0]*(departure_prob_epoch[:,:endepoch]).mean(0).sum(), n=min(X,N_all)) for j in range(min(X,N_all)+1)])
    return probs

def obtain_P_singlepool(start,end,num_cpu,endepoch):
    P=np.zeros([dim_singlepool,dim_singlepool])
    pre=0
    all_=end-start
    for x in range(start,end):
        if (x-start)/all_>pre+0.5 and num_cpu==10: 
            print(num_cpu,(x-start)/all_)
            pre+=0.5
        arrival_prob=arrival_singlepool(x,endepoch)
        departure_prob=departure_singlepool(x,endepoch)
        if x<N_all+1:
            for k in range(Qmax_all+1):
                P[x,x+k] = np.dot(arrival_prob[k:min(Qmax_all,x+k)+1],departure_prob[:min(Qmax_all-k,x)+1])         
            for k in range(1,x+1):
                P[x,x-k] = np.dot(arrival_prob[:min(Qmax_all,x-k)+1],departure_prob[k:min(Qmax_all+k,x)+1])
        elif x <dim_singlepool:
            
            for k in range(dim_singlepool-x):
                P[x,x+k] = np.dot(arrival_prob[k:min(N_all+k+1,dim_singlepool-x)],departure_prob[:min(N_all+1,dim_singlepool-x-k)])
            for k in range(1,N_all+1):
                P[x,x-k] = np.dot(arrival_prob[:min(N_all-k+1,dim_singlepool-x)],departure_prob[k:min(dim_singlepool-x+k,N_all+1)])
    return P


#arrival probablity from epoch to midnight
def arrival_singlepool_epoch(X,epoch):
    probs=np.array([stats.poisson.pmf(k=j,mu=arrival_rate_hour[:,int(epoch*24/num_epoch):].sum()) for j in range(min(N_all+1,dim_singlepool-X))])

    probs[-1]=1-probs[:-1].sum()
   
    return probs
def one_cpu(start,end,num,V_single):
    values=np.zeros(dim_singlepool*num_epoch)
    pre=0
    for idx in range(start,end):
        if (idx-start)/(end-start) > pre+0.2 and num==10:
            print('cpu',num,pre)
            pre+=0.2
        x,epoch=V_single_store.iloc[idx][['X_single','epoch']]
        
        arr_prob=arrival_singlepool_epoch(x,epoch)
        Xs_next=list(x+np.arange(len(arr_prob)))
        values[idx]=arr_prob.dot(V_single[Xs_next])
    return values


if __name__=='__main__':
    import argparse

    parser = argparse.ArgumentParser(
        description="Compute and save the single-pool value baseline V_single."
    )
    parser.add_argument(
        "--num_cpu",
        default=20,
        type=int,
        help="number of parallel worker processes",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="recompute even if the output file already exists",
    )
    args = parser.parse_args()
    num_cpu = args.num_cpu
    force = args.force

    #probability from epoch 0 to epoch j(1,2,...,m-1,0)
    output_dir='basis/Vsingle'
    os.makedirs(output_dir, exist_ok=True)
    output_file=os.path.join(output_dir,'V_single_all_'+str(num_pool)+'pool_'+str(phi)+'_'+mark_model_para+'.npy')
    if os.path.exists(output_file) and not force:
        print('V_single already exists at '+output_file+'. Skipping Compute_Vs.py.')
        raise SystemExit(0)
    legacy_file=os.path.join('Vsingle','V_single_all_'+str(num_pool)+'pool_'+str(phi)+'_'+mark_model_para+'.npy')
    if os.path.exists(legacy_file) and not force:
        shutil.copy2(legacy_file, output_file)
        print('Copied existing V_single from '+legacy_file+' to '+output_file+'. Skipping recomputation.')
        raise SystemExit(0)

    P_all=[]
    for endepoch in range(1,num_epoch+1):
        p = Pool(num_cpu)
        print(endepoch)
        res=[]
        for i in range(num_cpu):
            start=i*((dim_singlepool)//num_cpu)
            end=(i+1)*((dim_singlepool)//num_cpu)
            if i==num_cpu-1:
                end=dim_singlepool
            res.append(p.apply_async(obtain_P_singlepool, args=(start,end,i,endepoch)))
        p.close()
        p.join()

        P_toendepoch=np.zeros([dim_singlepool,dim_singlepool])
        for P in res:
            P_toendepoch=P_toendepoch+P.get()
        P_all.append(P_toendepoch)

    f_oneepoch=np.maximum(np.arange(dim_singlepool)-N_all,0)*h[0]
    f=f_oneepoch.copy()
    for P in P_all[:-1]:
        f=f+P.dot(f_oneepoch)
        
    P_tomidnight=P_all[-1]
    M=np.identity(dim_singlepool)-P_tomidnight
    M[:,0]=1
    V_single=np.dot(np.matrix(M).I,f)
    res=V_single[0,0]
    V_single[0,0]=0
    V_single=np.array(V_single).ravel()
    #np.save('V_single_5pool_'+str(phi),V_single)


    
    p = Pool(num_cpu)
    res=[]
    for i in range(num_cpu):
        start=i*(len(V_single_store)//num_cpu)
        end=(i+1)*(len(V_single_store)//num_cpu)
        if i==num_cpu-1:
            end=len(V_single_store)
        res.append(p.apply_async(one_cpu, args=(start,end,i,V_single)))
    p.close()
    p.join()
    
    V_single_all=np.zeros(dim_singlepool*num_epoch)
    for r in res:
        V_temp=r.get()
        V_single_all=V_single_all+V_temp

    V_single_store['V_single']=V_single_all
    V_single_store.loc[V_single_store['epoch']==0,'V_single']=V_single
    np.save(output_file,V_single_store['V_single'].values)
    print('Saved V_single to '+output_file)





