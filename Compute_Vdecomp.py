import scipy.stats as stats
import os
import shutil
import numpy as np
import pandas as pd
import itertools
import scipy.sparse as sp
from experiment_config import *
import multiprocessing as mp


def _vd_pool(processes):
    """Create Vd workers without re-importing the top-level training script.

    macOS uses ``spawn`` by default.  During an in-training Vd update that
    causes each worker to import and execute ``main.py`` again because the
    legacy training script is top-level code.  POSIX ``fork`` preserves the
    already-imported helper functions and avoids recursively launching the
    experiment.  Windows has no ``fork`` support and retains ``spawn``.
    """
    default_method = 'fork' if os.name == 'posix' else 'spawn'
    method = os.environ.get('VD_MP_START_METHOD', default_method)
    return mp.get_context(method).Pool(processes)

xys=[]
for pool in range(num_pool):
    xy_pool=np.zeros([dims[pool],2])
    ind=0
    for x in range(N[pool]+Qmax[pool]+1):
        for y in range(Y_range[pool][x]):
            xy_pool[ind,:]=[x,y]
            ind+=1
    xys.append(xy_pool)
### input environment informatio

##compute true transition without action for each pool and epoch
##probs with upper restriction as Qmax
##this prob is used to replace MC estimation when the count is small
def compute_arrival_num_probs():
    arr_num_probs = np.zeros([num_pool,num_epoch,Qmax[0]+1])
    for pool in range(num_pool):
        for epoch in range(num_epoch):
            arrival_num_prob = np.array([stats.poisson.pmf(k=j,mu=arrival_rate_epoch[pool,epoch]) for j in range(Qmax[pool]+1)])
            arrival_num_prob[-1] = 1-np.sum(arrival_num_prob[:-1])
            arr_num_probs[pool,epoch,:] = arrival_num_prob
    return arr_num_probs
        
def arrival(X,pool,epoch):
    probs = arrival_num_probs[pool,epoch,:].copy()
    
    if X>N[pool]:
        probs = probs[:Qmax[pool]-max(0,X-N[pool])+1]
        probs[-1] = 1-np.sum(probs[:-1])
        #probs[Qmax[pool]-max(0,X-N[pool])+1:]=0
    assert((probs.sum()-1)**2<10e-8)
    return probs

def departure(Y,pool,epoch):
    if departure_prob_epoch[pool,epoch:].sum() == 0:
        return np.array([1 if i == 0 else 0 for i in range(Y+1)])
    return np.asarray(stats.binom.pmf(np.arange(Y+1), p=departure_prob_epoch[pool,epoch]/departure_prob_epoch[pool,epoch:].sum(), n=Y))

def to_be_discharged(X,pool,epoch):
    assert epoch==0
    #probs = np.array([stats.binom.pmf(j, p=mu[pool], n=min(X,N[pool])) for j in range(Y_range[epoch][X])])
    probs = np.asarray(stats.binom.pmf(np.arange(Y_range[pool][X]), p=mu[pool], n=min(X,N[pool])))
    probs[-1] = 1-sum(probs[:-1])
    assert((probs.sum()-1)**2<10e-8)
    return probs

def rolling_window(a, window):
    shape = a.shape[:-1] + (a.shape[-1] - window + 1, window)
    strides = a.strides + (a.strides[-1],)
    return np.lib.stride_tricks.as_strided(a, shape=shape, strides=strides)


def obtain_P_single_pool():
    global arrival_num_probs
    arrival_num_probs=compute_arrival_num_probs()
    
    P_single_pool = []
    for pool in range(num_pool):
        P_single_pool.append(np.zeros([num_epoch, sum(Y_range[pool]),sum(Y_range[pool])]))
        for epoch in range(num_epoch):
            print(epoch)
            #method 1
            for x in range(N[pool]+Qmax[pool]+1):
                Amax = Qmax[pool]-max(0,x-N[pool])
                pad_size = Y_range[pool][x]
                arrival_num_prob_x = np.hstack((np.zeros(pad_size),arrival(x,pool,epoch),np.zeros(pad_size)))
                P_arrival_x = rolling_window(arrival_num_prob_x,pad_size+1)[:,::-1]
                for y in range(Y_range[pool][x]):
                    Dmax = y
                    departure_num_prob_y = departure(y,pool,epoch)
                    P_ad_xy = P_arrival_x[:Amax+y+1,:y+1]*(departure_num_prob_y[::-1].reshape([1,-1]))
                    idx = X_initial_idx[pool][x]+y
                    for k in range(y+Amax+1):
                        new_x_idx = X_initial_idx[pool][x-y+k]
                        P_single_pool[pool][epoch,idx,new_x_idx+max(0,k-Amax):new_x_idx+min(k,y)+1] = P_ad_xy[k,max(0,k-Amax):min(k,y)+1]
    
    #num of to-be-discharged will be updated each epoch 0(epoch 0: 0, epoch 1:)
    P_to_be_discharged = []
    for pool in range(num_pool):
        P_to_be_discharged.append(np.eye(sum(Y_range[pool])))
        for x in range(N[pool]+Qmax[pool]+1):
            idx = X_initial_idx[pool][x]
            next_idx = X_initial_idx[pool][x]+Y_range[pool][x]
            P_to_be_discharged[pool][idx,idx:next_idx]=to_be_discharged(x,pool,0)
        P_single_pool[pool][0,:,:] =P_to_be_discharged[pool].dot( P_single_pool[pool][0,:,:])
    return P_single_pool


def obtain_P_single_pool_sparse():
    """Construct the same transition kernels as obtain_P_single_pool in CSR form."""
    global arrival_num_probs
    arrival_num_probs = compute_arrival_num_probs()
    kernels = []
    for pool in range(num_pool):
        dim = dims[pool]
        pool_kernels = []
        for epoch in range(num_epoch):
            print('sparse transition', pool, epoch)
            rows, cols, values = [], [], []
            for x in range(N[pool] + Qmax[pool] + 1):
                Amax = Qmax[pool] - max(0, x - N[pool])
                pad_size = Y_range[pool][x]
                arrival_num_prob_x = np.hstack((np.zeros(pad_size), arrival(x, pool, epoch), np.zeros(pad_size)))
                P_arrival_x = rolling_window(arrival_num_prob_x, pad_size + 1)[:, ::-1]
                for y in range(Y_range[pool][x]):
                    departure_num_prob_y = departure(y, pool, epoch)
                    P_ad_xy = P_arrival_x[:Amax + y + 1, :y + 1] * departure_num_prob_y[::-1].reshape([1, -1])
                    row = X_initial_idx[pool][x] + y
                    for k in range(y + Amax + 1):
                        lo, hi = max(0, k - Amax), min(k, y) + 1
                        target = X_initial_idx[pool][x - y + k]
                        vals = P_ad_xy[k, lo:hi]
                        nz = np.flatnonzero(vals)
                        rows.extend([row] * len(nz))
                        cols.extend((target + lo + nz).tolist())
                        values.extend(vals[nz].tolist())
            pool_kernels.append(sp.csr_matrix((values, (rows, cols)), shape=(dim, dim)))

        rows, cols, values = [], [], []
        for x in range(N[pool] + Qmax[pool] + 1):
            row = X_initial_idx[pool][x]
            probs = to_be_discharged(x, pool, 0)
            nz = np.flatnonzero(probs)
            rows.extend([row] * len(nz))
            cols.extend((row + nz).tolist())
            values.extend(probs[nz].tolist())
            for y in range(1, Y_range[pool][x]):
                rows.append(row + y)
                cols.append(row + y)
                values.append(1.0)
        discharge = sp.csr_matrix((values, (rows, cols)), shape=(dim, dim))
        pool_kernels[0] = discharge.dot(pool_kernels[0]).tocsr()
        kernels.append(pool_kernels)
    return kernels
########change the position of p_to_be_discharged and p_a_d of epoch0



##compute V_decomp using simulation data input
def add_count(S,decomp_tran_post_MC_pre, decomp_action_MC_pre, decomp_avail_MC_pre):
    decomp_tran_post_MC=decomp_tran_post_MC_pre.copy()
    decomp_action_MC=decomp_action_MC_pre.copy()
    decomp_avail_MC=decomp_avail_MC_pre.copy()
    decomp_count=[]
    for pool in range(num_pool):
        dim_pool=dims[pool]
        for actor in range(len(S.decomp_tran)):
            decomp_tran_post_MC[pool]+=S.decomp_tran[actor][pool]
            decomp_action_MC[pool]+=S.decomp_prob[actor][pool]
            decomp_avail_MC[pool]+=S.decomp_avail[actor][pool]
        decomp_count.append(decomp_tran_post_MC[pool].sum(1))
        decomp_tran_post_MC[pool]=decomp_tran_post_MC[pool]/(decomp_count[pool].reshape([-1,1])+1e-8)
        decomp_action_MC[pool]=decomp_action_MC[pool]/(decomp_count[pool].reshape([-1,1])+1e-8)
        decomp_avail_MC[pool]=decomp_avail_MC[pool]/(decomp_count[pool].reshape([-1,1])+1e-8)
        #decomp_tran_post_MC[pool][decomp_count[pool]==0,decomp_count[pool]==0]=1
    return decomp_tran_post_MC,decomp_count,decomp_action_MC,decomp_avail_MC
        

def obtain_marginal_transition_action_MC(S,P_a_ds):
    decomp_tran_post_MC=[]
    decomp_count=[]
    decomp_action_MC=[]
    decomp_avail_MC=[]
    for pool in range(num_pool):
        dim_pool=dims[pool]
        decomp_tran_post_MC.append(np.zeros([dim_pool*num_epoch,dim_pool]))
        decomp_action_MC.append(np.zeros([dim_pool*num_epoch,num_pool]))
        decomp_avail_MC.append(np.zeros([dim_pool*num_epoch,num_pool]))
        for actor in range(len(S.decomp_tran)):
            decomp_tran_post_MC[pool]+=S.decomp_tran[actor][pool]
            decomp_action_MC[pool]+=S.decomp_prob[actor][pool]
            decomp_avail_MC[pool]+=S.decomp_avail[actor][pool]
        decomp_count.append(decomp_tran_post_MC[pool].sum(1))
        decomp_tran_post_MC[pool]=decomp_tran_post_MC[pool]/(decomp_count[pool].reshape([-1,1])+1e-8)
        print(pool,(decomp_count[pool]>100).sum())
        for e in range(num_epoch):
            decomp_count_epoch=decomp_count[pool][e*dims[pool]:(e+1)*dims[pool]]
            print(e,(decomp_count_epoch>100).sum())
            print(xys[pool][decomp_count_epoch>100])
        #idx_comp=(decomp_count[pool]<=100)
        #decomp_tran_post_MC[pool][idx_comp,:]=P_a_ds[pool][idx_comp,:]
        decomp_action_MC[pool]=decomp_action_MC[pool]/(decomp_count[pool].reshape([-1,1])+1e-8)
        decomp_avail_MC[pool]=decomp_avail_MC[pool]/(decomp_count[pool].reshape([-1,1])+1e-8)
        #decomp_tran_post_MC[pool][decomp_count[pool]==0,decomp_count[pool]==0]=1
    return decomp_tran_post_MC,decomp_count,decomp_action_MC,decomp_avail_MC

def obtain_P_action_poisson_appro(actions,avails,pool):
    #probability of number of outflow/inflows
    i=pool
    P_numof=np.zeros((dims[i]*num_epoch,num_pool,Qmax[i]+1))
    print(N[i])
    ind=0
    for epoch in range(num_epoch):
        for x in range(N[i]+Qmax[i]+1):
            for y in range(Y_range[i][x]):
                start=0
                for in_pool in range(num_pool):
                    if in_pool==pool:
                        continue
                    else:
                        trun=max(1,round(avails[ind,in_pool]))
                        # P_numof has states 0,...,Qmax.  If the empirical
                        # availability exceeds the decomposition cutoff, fold
                        # the entire Poisson tail into state Qmax instead of
                        # trying to write past the allocated array (or dropping
                        # probability mass).
                        capped_trun=min(trun,Qmax[i])
                        overflow_out_prob=np.asarray(stats.poisson.pmf(
                            np.arange(start,start+capped_trun+1),
                            mu=arrival_rate_epoch[pool][epoch]*actions[x,in_pool]))
                        overflow_out_prob[-1]=1-sum(overflow_out_prob[:-1])

                        P_numof[ind,in_pool,:len(overflow_out_prob)]=overflow_out_prob
                ind+=1
    return P_numof

def get_f_independent_post_MC(P_numof,pool):
    # only holding cost and outflow costs
    print('f')
    xy = []
    for x in range(N[pool]+Qmax[pool]+1):
        for y in range(Y_range[pool][x]):
            xy.append([x,y])
    Xs = np.array(xy)[:,0]
    Xs=np.tile(Xs,num_epoch)
    Qs = np.maximum(Xs.transpose()-N[pool],0)
    holding_costs=h[pool]*Qs
    
    overflow_costs=np.zeros(len(Xs))
    for in_pool in range(num_pool):
        if in_pool==pool:
            continue
        # Sum the expected cost over every possible destination.  The previous
        # assignment overwrote the contribution on each pass, so only the last
        # matching destination survived.  Use the configured cost matrix
        # directly so preferred, secondary, and cross-group routes all receive
        # their actual scenario-specific costs.
        expected_overflow_count = P_numof[:,in_pool,:].dot(
            np.arange(Qmax[pool]+1)
        )
        overflow_costs += (
            overflow_cost[pool, in_pool] * expected_overflow_count
        )
    f=holding_costs+overflow_costs
    return f


def get_V_independent_post_MC(P_real,P_numof,pool):
    f=get_f_independent_post_MC(P_numof,pool)
    P_real_allepoch=np.zeros([dims[pool]*num_epoch,dims[pool]*num_epoch])
    for epoch in range(num_epoch):
        next_epoch=(epoch+1)%num_epoch
        P_real_allepoch[epoch*dims[pool]:(epoch+1)*dims[pool],next_epoch*dims[pool]:(next_epoch+1)*dims[pool]]=P_real[epoch*dims[pool]:(epoch+1)*dims[pool],:]
    M=np.identity(dims[pool]*num_epoch)-P_real_allepoch
    M[:,0]=1
    V=np.dot(np.matrix(M).I,f)
    print(V[0,0])
    V-=V[0,0]
    return V

def get_V_independent_post_MC_VI_epoch(P_real,f,pool,V_ini,error=1e-2):
    if sp.issparse(P_real):
        P_epochs = [P_real[e*dims[pool]:(e+1)*dims[pool], :] for e in range(num_epoch)]
    else:
        P_epochs = P_real.reshape([num_epoch,dims[pool],dims[pool]])
    V=V_ini.copy()
    gap=999
    ind=0
    res=np.zeros(num_epoch)
    while gap>error:
        V_pre=V.copy()
        for epoch in range(num_epoch):
            epoch_next=(epoch+1)%num_epoch
            V[epoch*dims[pool]:(epoch+1)*dims[pool]]=f[epoch]+P_epochs[epoch_next].dot(V[epoch_next*dims[pool]:(epoch_next+1)*dims[pool]])
            res[epoch]=V[epoch*dims[pool]]
            V[epoch*dims[pool]:(epoch+1)*dims[pool]]-=res[epoch]

        gap=np.max(np.abs(V-V_pre))
        if ind%1000==0:
            print(np.mean(res),gap)
        ind+=1
    print(pool,np.mean(res))
    return V



def compute_V_decomp(decomp_tran_post_MC, decomp_count, decomp_action_MC, decomp_avail_MC, V_ini,PI=True):
    P_a_ds=[]
    for pool in range(num_pool):
        if isinstance(P_single_pool[pool], list):
            P_a_ds.append(sp.vstack(P_single_pool[pool], format='csr'))
        else:
            P_a_ds.append(P_single_pool[pool].reshape([num_epoch*dims[pool],dims[pool]]))
    #decomp_tran_post_MC,decomp_count,decomp_action_MC,decomp_avail_MC=add_count(S,decomp_tran_post_MC_pre, decomp_action_MC_pre, decomp_avail_MC_pre)
    for pool in range(num_pool):
        idx_comp=(decomp_count[pool]<=100)
        if sp.issparse(decomp_tran_post_MC[pool]) or sp.issparse(P_a_ds[pool]):
            observed = decomp_tran_post_MC[pool]
            if not sp.issparse(observed):
                observed = sp.csr_matrix(observed)
            keep = sp.diags((~idx_comp).astype(float), format='csr')
            fallback = sp.diags(idx_comp.astype(float), format='csr')
            decomp_tran_post_MC[pool] = (keep.dot(observed) + fallback.dot(P_a_ds[pool])).tocsr()
        else:
            decomp_tran_post_MC[pool][idx_comp,:]=P_a_ds[pool][idx_comp,:]
        print(idx_comp.sum())
    print('qqq_decomp',decomp_tran_post_MC[0].shape,decomp_tran_post_MC[0].sum(1).sum())
    
    P_numof_MC=[]
    if PI:
        V_post_MC=[]
        for pool in range(num_pool):
            P_numof_MC.append(obtain_P_action_poisson_appro(decomp_action_MC[pool],decomp_avail_MC[pool],pool))
            V_post_MC.append(get_V_independent_post_MC(decomp_tran_post_MC[pool],P_numof_MC[pool],pool))
    
            
            
    if not PI:
        print('VI')
        
        worker_count = max(1, min(num_pool, int(os.environ.get('VD_WORKERS', '5'))))
        if worker_count == 1:
            P_numof_MC = [obtain_P_action_poisson_appro(decomp_action_MC[pool], decomp_avail_MC[pool], pool)
                          for pool in range(num_pool)]
            f_all = [get_f_independent_post_MC(P_numof_MC[pool], pool).reshape([num_epoch, -1])
                     for pool in range(num_pool)]
        else:
            p = _vd_pool(worker_count)
            res_Pnumof=[]
            for pool in range(num_pool):
                res_Pnumof.append(p.apply_async(obtain_P_action_poisson_appro, args=(decomp_action_MC[pool],decomp_avail_MC[pool],pool)))
            p.close()
            p.join()
            P_numof_MC=[r.get() for r in res_Pnumof]

            p = _vd_pool(worker_count)
            res_f=[]
            for pool in range(num_pool):
                res_f.append(p.apply_async(get_f_independent_post_MC, args=(P_numof_MC[pool],pool)))
            p.close()
            p.join()
            f_all=[r.get().reshape([num_epoch,-1]) for r in res_f]
        
        V_post_MC=[]
        for pool in range(num_pool):
            #P_numof_MC.append(obtain_P_action_poisson_appro(decomp_action_MC[pool],decomp_avail_MC[pool],pool))
            #f_all.append(get_f_independent_post_MC(P_numof_MC[pool],pool).reshape([num_epoch,-1]))
            V_post_MC.append(get_V_independent_post_MC_VI_epoch(decomp_tran_post_MC[pool],f_all[pool],pool,V_ini[pool]))
 #       
                
    V_post_MC=[np.array(V_post_MC[i]).ravel() for i in range(num_pool)]
   
    return V_post_MC#,decomp_tran_post_MC,decomp_action_MC,decomp_avail_MC


def load_or_compute_P_single_pool():
    output_dir = 'basis/Psingle'
    os.makedirs(output_dir, exist_ok=True)
    if os.environ.get('SPARSE_VD', '0') == '1':
        capacity_tag = '-'.join(str(int(value)) for value in N)
        sparse_dir = os.path.join(
            output_dir,
            'P_single_pool_'+str(num_pool)+'pool_q'+str(Qmax[0])+'_N'+capacity_tag+'_sparse',
        )

        def sparse_paths(directory):
            return [[os.path.join(directory, 'pool_'+str(i)+'_epoch_'+str(e)+'.npz')
                     for e in range(num_epoch)] for i in range(num_pool)]

        def load_compatible(directory):
            candidate_paths = sparse_paths(directory)
            if not all(os.path.exists(path) for pool_paths in candidate_paths for path in pool_paths):
                return None
            kernels = [[sp.load_npz(path) for path in pool_paths]
                       for pool_paths in candidate_paths]
            if any(kernel.shape != (dims[i], dims[i])
                   for i, pool_kernels in enumerate(kernels)
                   for kernel in pool_kernels):
                return None
            return kernels

        kernels = load_compatible(sparse_dir)
        if kernels is not None:
            print('Sparse P_single_pool already exists at '+sparse_dir+'. Skipping recomputation.')
            return kernels

        # Older caches omitted capacities from their names. Reuse one only
        # after checking every matrix dimension against the active scenario.
        legacy_sparse_dir = os.path.join(
            output_dir, 'P_single_pool_'+str(num_pool)+'pool_q'+str(Qmax[0])+'_sparse'
        )
        kernels = load_compatible(legacy_sparse_dir)
        if kernels is not None:
            print('Using dimension-compatible legacy sparse P_single_pool at '
                  +legacy_sparse_dir+'.')
            return kernels

        paths = sparse_paths(sparse_dir)
        kernels = obtain_P_single_pool_sparse()
        os.makedirs(sparse_dir, exist_ok=True)
        for i in range(num_pool):
            for e in range(num_epoch):
                sp.save_npz(paths[i][e], kernels[i][e])
        print('Saved sparse P_single_pool to '+sparse_dir)
        return kernels
    path = os.path.join(output_dir, 'P_single_pool_'+str(num_pool)+'pool.npz')
    try:
        data=np.load(path,allow_pickle=True)
        print('P_single_pool already exists at '+path+'. Skipping recomputation.')
        return [data['arr_'+str(i)] for i in range(num_pool)]
    except:
        legacy_path = 'P_single_pool_'+str(num_pool)+'pool.npz'
        if os.path.exists(legacy_path):
            shutil.copy2(legacy_path, path)
            data=np.load(path,allow_pickle=True)
            print('Copied existing P_single_pool from '+legacy_path+' to '+path+'. Skipping recomputation.')
            return [data['arr_'+str(i)] for i in range(num_pool)]
        P_single_pool = obtain_P_single_pool()
        np.savez(path,*P_single_pool)
        print('Saved P_single_pool to '+path)
        return P_single_pool


###global variables for all iteration
P_single_pool = load_or_compute_P_single_pool()
#P_single_pool [[num_epoch,dim[pool],dim[pool]] for pool in range(num_pool)]


if __name__ == '__main__':
    print('Prepared basis/Psingle/P_single_pool_'+str(num_pool)+'pool.npz')
