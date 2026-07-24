"""Least-Squares Temporal Difference (LSTD) value approximation and advantages for policy iteration / PPO."""
# Heavy decomp helpers live in Compute_Vdecomp; imported lazily in ensure_v_decomp_helpers() to avoid cycles.
import pandas as pd
from experiment_config import *
from multiprocessing import Pool
import gc
import copy
import scipy.sparse as sp

compute_V_decomp = None
P_single_pool = None


def ensure_v_decomp_helpers():
    """Lazy-import decomposition helpers to avoid import cycles with Compute_Vdecomp."""
    global compute_V_decomp, P_single_pool

    if compute_V_decomp is None or P_single_pool is None:
        from Compute_Vdecomp import compute_V_decomp as _compute_V_decomp
        from Compute_Vdecomp import P_single_pool as _P_single_pool

        compute_V_decomp = _compute_V_decomp
        P_single_pool = _P_single_pool


class Queue():
    """Fixed-memory FIFO with running sums (per-epoch LSTD stats or decomp aggregates)."""

    def __init__(self,MaxLen):
        self.MaxLen=MaxLen
        self.q=[]
    
    def add(self,element):
        if self.MaxLen==1:
            self.sum=copy.deepcopy(element)
            self.mean=copy.deepcopy(element)
            self.q=[element]
        else:
            if len(self.q)==0:
                self.sum=copy.deepcopy(element)
                self.mean=copy.deepcopy(element)
            else:
                for i in range(len(self.sum)):
                    ###for info of V_decomp, each element store decomp info of each pool
                    ###for info of LSTD, each element store A,b of each epoch
                    self.sum[i]+=element[i]  
                
            self.q.append(element.copy())
            if len(self.q)>self.MaxLen:
                del_ele=self.q[0].copy()
                for i in range(len(self.sum)):
                    ###for info of V_decomp, each element store decomp info of each pool
                    ###for info of LSTD, each element store A,b of each epoch
                    self.sum[i]-=del_ele[i]
                del self.q[0]
            
            for i in range(len(self.sum)):
                self.mean[i]=self.sum[i]/len(self.q)
                ###for info of V_decomp, we need mean
                
    


def obtain_Qpool(states_post,pool,num_sample):
    """Monte Carlo estimate of next ``X`` and queue length ``Q`` for one pool from post states."""
    for epoch in range(num_epoch):
        states_post_epoch_pool = states_post[states_post['epoch']==epoch][['X'+str(pool+1),'Y'+str(pool+1),'epoch']]
        Xs=states_post_epoch_pool['X'+str(pool+1)].values.reshape([-1,1])
        Ys=states_post_epoch_pool['Y'+str(pool+1)].values.reshape([-1,1]).astype(int)
        if epoch ==0:
            Xs_next=np.minimum(Xs+np.random.poisson(arrival_rate_epoch[pool][epoch], num_sample),N[pool]+Qmax[pool])
        elif epoch ==1:
            Xs_next=np.minimum(Xs+np.random.poisson(arrival_rate_epoch[pool][epoch], num_sample),N[pool]+Qmax[pool])-Ys
            
        states_post.loc[states_post['epoch']==epoch,'X'+str(pool+1)+'_next']=Xs_next.mean(1)
        Qs_next=np.maximum(0,Xs_next-N[pool]).mean(1)

        states_post.loc[states_post['epoch']==epoch,'Q'+str(pool+1)]=Qs_next

    return states_post['X'+str(pool+1)+'_next'].values,states_post['Q'+str(pool+1)].values

class LSTD():
    """Fit linear value models per epoch; optional ``V_decomp`` features need simulation decomp traces."""

    def __init__(self,basis_function_LSTD=None,memory_window=1):
        self.memory_window=memory_window
        if basis_function_LSTD==None: 
            self.basis_function_LSTD=[]
            for epoch in range(num_epoch):
                if epoch in [0]:
                    basis_function_LSTD=['X'+str(pool) for pool in range(1,num_pool+1)]
                    # richer defaults used in experiments:
                    # ['Q'+str(pool) for pool in range(1,num_pool+1)]+['Z'+str(pool) for pool in range(1,num_pool+1)]
                    #   +['X'+str(pool)+'X'+str(pool) for pool in range(1,num_pool+1)]+['V_single']
                else:
                    basis_function_LSTD=['X'+str(pool) for pool in range(1,num_pool+1)]+['Y'+str(pool) for pool in range(1,num_pool+1)]
                    # +['Q','Z','Y','X^2','Y^2','XY','V_single'] style expansions possible (see basis_function_LSTD in main)
                self.basis_function_LSTD.append(basis_function_LSTD)
        else:
            self.basis_function_LSTD=basis_function_LSTD
            
        self.LSTD_As=Queue(self.memory_window)
        self.LSTD_bs=Queue(self.memory_window)
        if 'V_decomp' in self.basis_function_LSTD[0]:
            ensure_v_decomp_helpers()
            self.V_decomp_ind=[np.zeros(num_epoch*dims[pool]) for pool in range(num_pool)]
            self.decomp_tran_post_MC_Q=Queue(self.memory_window)
            self.decomp_count_Q=Queue(self.memory_window)
            self.decomp_action_MC_Q=Queue(self.memory_window)
            self.decomp_avail_MC_Q=Queue(self.memory_window)
   
    def get_LSTD_inputs(self,data=None):
        """Construct design matrix ``SS`` with basis columns from simulation ``states`` or raw ``data`` rows."""
        if data==None:
            SS = pd.DataFrame(self.S.states)
        else:
            SS = pd.DataFrame(data)
        SS.columns = ['X'+str(i) for i in range(1,num_pool+1)]+['Y'+str(i) for i in range(1,num_pool+1)]+['epoch']
        for i in range(1,num_pool+1):
            SS['Q'+str(i)]=np.maximum(SS['X'+str(i)]-N[i-1],0)
            SS['Z'+str(i)]=np.minimum(SS['X'+str(i)],N[i-1])
            
            SS['X'+str(i)+'X'+str(i)] = SS['X'+str(i)]*SS['X'+str(i)]
            SS['Y'+str(i)+'Y'+str(i)] = SS['Y'+str(i)]*SS['Y'+str(i)]
            
            SS['X'+str(i)+'Y'+str(i)] = SS['X'+str(i)]*SS['Y'+str(i)]
        SS['X_single']=SS[['X'+str(pool) for pool in range(1,num_pool+1)]].values.sum(1)-SS[['Y'+str(pool) for pool in range(1,num_pool+1)]].values.sum(1)
        S=pd.merge(SS,V_single_store,how='left',on=['X_single','epoch'])
        SS['V_single']=S['V_single']
        SS=SS.fillna(0)
        if 'V_decomp' in self.basis_function_LSTD[0]:
            ensure_v_decomp_helpers()
            SS['V_decomp']=0.0
            decomp_tran_post_MC,decomp_count,decomp_action_MC,decomp_avail_MC=self.add_decomp_count()
            self.decomp_tran_post_MC_Q.add(decomp_tran_post_MC)
            self.decomp_count_Q.add(decomp_count)
            self.decomp_action_MC_Q.add(decomp_action_MC)
            self.decomp_avail_MC_Q.add(decomp_avail_MC)
           
            
            self.V_decomp_ind=compute_V_decomp(self.decomp_tran_post_MC_Q.mean, self.decomp_count_Q.mean, self.decomp_action_MC_Q.mean, self.decomp_avail_MC_Q.mean, self.V_decomp_ind,PI=False)
            for i in range(num_pool):
                for epoch in range(num_epoch):
                    state_pool_epoch=SS[SS['epoch']==epoch][['X'+str(i+1),'Y'+str(i+1)]]
                    projected_x = np.minimum(
                        state_pool_epoch['X'+str(i+1)].astype(int).values,
                        N[i] + Qmax[i],
                    )
                    state_ind_pool_epoch=epoch*dims[i]+np.array(X_initial_idx[i])[projected_x]+state_pool_epoch['Y'+str(i+1)].values
                    V_pool_epoch = self.V_decomp_ind[i][state_ind_pool_epoch.astype(int)]
                    SS.loc[SS['epoch']==epoch,'V_decomp']+=V_pool_epoch
                
        self.SS=SS
        
        
    def add_decomp_count(self):
        """Aggregate decomp transition/outflow tensors across Ray actors and normalize by visit counts."""
        if len(self.S.decomp_tran)==0:
            raise ValueError('V_decomp requires simulation decomp records. Set record_decomp=True in Simulation_merged.')
        decomp_tran_post_MC=[]
        decomp_action_MC=[]
        decomp_avail_MC=[]
        decomp_count=[]
        for pool in range(num_pool):
            dim_pool=dims[pool]
            sparse_actor_data = isinstance(self.S.decomp_tran[0][pool], dict)
            if sparse_actor_data:
                rows=[]
                cols=[]
                values=[]
                for actor in range(len(self.S.decomp_tran)):
                    for (row, col), value in self.S.decomp_tran[actor][pool].items():
                        rows.append(row)
                        cols.append(col)
                        values.append(value)
                transition_counts = sp.coo_matrix(
                    (values, (rows, cols)),
                    shape=(dim_pool*num_epoch, dim_pool),
                    dtype=float,
                ).tocsr()
            else:
                transition_counts = np.zeros([dim_pool*num_epoch,dim_pool])
            decomp_action_MC.append(np.zeros([dim_pool*num_epoch,num_pool]))
            decomp_avail_MC.append(np.zeros([dim_pool*num_epoch,num_pool]))
            for actor in range(len(self.S.decomp_tran)):
                if not sparse_actor_data:
                    transition_counts+=self.S.decomp_tran[actor][pool]
                decomp_action_MC[pool]+=self.S.decomp_prob[actor][pool]
                decomp_avail_MC[pool]+=self.S.decomp_avail[actor][pool]
            counts = np.asarray(transition_counts.sum(1)).ravel()
            decomp_count.append(counts)
            if sparse_actor_data:
                normalized = sp.diags(1.0/(counts+1e-8)).dot(transition_counts).tocsr()
            else:
                normalized = transition_counts/(counts.reshape([-1,1])+1e-8)
            decomp_tran_post_MC.append(normalized)
            decomp_action_MC[pool]=decomp_action_MC[pool]/(decomp_count[pool].reshape([-1,1])+1e-8)
            decomp_avail_MC[pool]=decomp_avail_MC[pool]/(decomp_count[pool].reshape([-1,1])+1e-8)
        return decomp_tran_post_MC,decomp_count,decomp_action_MC,decomp_avail_MC

        
    
    def normalization_param(self, simulation,NN_choice, NN_input_cols=['Q'+str(i) for i in range(1,num_pool+1)]+['Z'+str(i) for i in range(1,num_pool+1)]+['Y'+str(i) for i in range(1,num_pool+1)]):
        """Mean and variance of NN input columns from simulation (global or per-epoch for NN_choice 3)."""
        self.S = simulation
        self.states = simulation.states
        self.post_states = simulation.post_states
        self.costs = simulation.costs
        self.SS = self.get_LSTD_inputs()
        if NN_choice in ['1','2']:
            mean=self.SS[NN_input_cols].mean().values
            var=self.SS[NN_input_cols].var().values
            return mean,var
        else:
            means=[]
            vars_all=[]
            for epoch in range(num_epoch):
                mean=self.SS[self.SS['epoch']==epoch][NN_input_cols].mean().values
                var=self.SS[self.SS['epoch']==epoch][NN_input_cols].var().values
                means.append(mean)
                vars_all.append(var)
            return np.array(means),np.array(vars_all)
        


    def __LSTD_fit(self):
        """Solve per-epoch least-squares; coefficients stored as list parallel to ``num_epoch``."""
        
        costs_epoch_all=self.__rolling_window(np.array(self.costs), num_epoch).sum(1)
        models=[]
        As=[]
        bbs=[]
        for epoch in range(num_epoch):
            costs_epoch=np.array(costs_epoch_all)[np.arange(epoch,len(costs_epoch_all),num_epoch)]
            data = self.SS[self.SS['epoch']==epoch][self.basis_function_LSTD[epoch]]
            theta = data.values
            if epoch!=0:
                theta=theta[:-1,:]


            A = np.dot(theta[:-1].T,(theta[:-1]-theta[1:]))
            bb = np.dot(theta[:-1].T,(np.array(costs_epoch[:-1])-np.mean(costs_epoch)))
            As.append(A)
            bbs.append(bb)
        self.LSTD_As.add(As)
        self.LSTD_bs.add(bbs)
        for epoch in range(num_epoch):
            A_epoch=self.LSTD_As.sum[epoch]
            b_epoch=self.LSTD_bs.sum[epoch]
            
            try:
                beta = np.matrix(A_epoch).I.dot(b_epoch)
            except:
                self.SS[:8000].to_csv('SS.csv',index=False)
                np.save('theta',theta)
                assert False
            models.append(np.array(beta).flatten())
        return models
    
    
    def __rolling_window(self,a, window):
        """Rolling window view along last axis (for summing costs over epochs)."""
        shape = a.shape[:-1] + (a.shape[-1] - window + 1, window)
        strides = a.strides + (a.strides[-1],)
        return np.lib.stride_tricks.as_strided(a, shape=shape, strides=strides)
    
    
    def LSTD_fit(self,simulation):
        """Fit per-epoch linear coefficients from ``simulation`` trajectories into ``self.LSTD_model``."""
        self.S=simulation
        self.states = simulation.states
        self.post_states = simulation.post_states
        self.costs = simulation.costs
        self.get_LSTD_inputs()
        self.LSTD_model = self.__LSTD_fit()

    def release_iteration_data(self):
        """Drop rollout references while retaining fitted models and rolling statistics."""
        for name in ('S', 'states', 'post_states', 'costs', 'SS'):
            if hasattr(self, name):
                delattr(self, name)
        # With a one-iteration window, Queue.add() replaces these aggregates
        # completely on the next fit. Keeping them between iterations only
        # retains the just-consumed Vd/LSTD inputs.
        if self.memory_window == 1:
            for queue_name in (
                'LSTD_As', 'LSTD_bs', 'decomp_tran_post_MC_Q',
                'decomp_count_Q', 'decomp_action_MC_Q',
                'decomp_avail_MC_Q',
            ):
                queue = getattr(self, queue_name, None)
                if queue is None:
                    continue
                queue.q = []
                for value_name in ('sum', 'mean'):
                    if hasattr(queue, value_name):
                        delattr(queue, value_name)
        gc.collect()

    def predict_hatV(self,test_data,epoch):
        """Linear value prediction for basis rows ``test_data`` at given ``epoch`` index."""
        return (np.array(self.LSTD_model[epoch]).dot(test_data.T)).flatten()
    
    def predict_hatV_state(self,state):
        """Value at a single aggregated ``state`` tuple (last entry = epoch)."""
        epoch=state[0][-1]
        All_basis=self.get_LSTD_inputs(state)
        basis=All_basis[self.basis_function_LSTD[epoch]]
        return (np.array(self.LSTD_model[epoch]).dot(basis.T)).flatten()
    
    def predict_hatA(self,num_sample=100):
        """Advantages ``hatA`` and intermediate Q/V estimates from post-decision states."""
        
        states_post = pd.DataFrame(self.post_states)
        states_post.columns=['X'+str(i) for i in range(1,num_pool+1)]+['Y'+str(i) for i in range(1,num_pool+1)]+['epoch']
       
       
        if 'Q1' in self.basis_function_LSTD[0]:
            p = Pool(num_pool)
            res=[]
            for i in range(num_pool):
                res.append(p.apply_async(obtain_Qpool, args=(states_post,i,num_sample)))
            p.close()
            p.join()
            pool=0
            for r in res:
                X_next,Q=r.get(1)
                states_post['Q'+str(pool+1)]=Q
                states_post['X'+str(pool+1)+'_next']=X_next
                pool+=1

            
        states_post['X_single']=states_post[['X'+str(pool) for pool in range(1,num_pool+1)]].values.sum(1)-states_post[['Y'+str(pool) for pool in range(1,num_pool+1)]].values.sum(1)
        
        S=pd.merge(states_post,V_single_store,how='left',on=['X_single','epoch'])
        states_post['V_single']=S['V_single']
        states_post=states_post.fillna(0)
        
        states_next=states_post.astype(float)
        for epoch in range(num_epoch):
            for i in range(1,num_pool+1):
                X_post=states_post[states_post['epoch']==epoch]['X'+str(i)]
                Y_post=states_post[states_post['epoch']==epoch]['Y'+str(i)]
                if sum(departure_prob_epoch[i-1][epoch:])>0:
                    mu_epoch=departure_prob_epoch[i-1][epoch]/sum(departure_prob_epoch[i-1][epoch:])
                else:
                    mu_epoch=0
                if epoch!=0:
                    states_next.loc[states_next['epoch']==epoch,'X'+str(i)] = X_post+arrival_rate_epoch[i-1][epoch]-mu_epoch*Y_post
                    # alternative using sampled next from micro Q model:
                    # states_next.loc[states_next['epoch']==epoch,'X'+str(i)] = states_next.loc[states_next['epoch']==epoch,'X'+str(i)+'_next']
                    states_next.loc[states_next['epoch']==epoch,'Y'+str(i)] = Y_post-mu_epoch*Y_post
                elif epoch==0:
                    Z_post=np.minimum(N[i-1],X_post)
                    states_next.loc[states_next['epoch']==epoch,'Y'+str(i)] = mu[i-1]*Z_post*(1-mu_epoch)
                    states_next.loc[states_next['epoch']==epoch,'X'+str(i)] = X_post+arrival_rate_epoch[i-1][epoch]-mu_epoch*mu[i-1]*Z_post       
                    
            for i in range(1,num_pool+1):
                states_next.loc[states_next['epoch']==epoch,'X'+str(i)+'X'+str(i)]\
                =states_next.loc[states_next['epoch']==epoch,'X'+str(i)]*states_next.loc[states_next['epoch']==epoch,'X'+str(i)]
                states_next.loc[states_next['epoch']==epoch,'Y'+str(i)+'Y'+str(i)]\
                =states_next.loc[states_next['epoch']==epoch,'Y'+str(i)]*states_next.loc[states_next['epoch']==epoch,'Y'+str(i)]
                states_next.loc[states_next['epoch']==epoch,'X'+str(i)+'Y'+str(i)]\
                =states_next.loc[states_next['epoch']==epoch,'X'+str(i)]*states_next.loc[states_next['epoch']==epoch,'Y'+str(i)]
                if sum(departure_prob_epoch[i-1][epoch:])>0:
                    mu_epoch=departure_prob_epoch[i-1][epoch]/sum(departure_prob_epoch[i-1][epoch:])
                else:
                    mu_epoch=0
                X_post=states_post[states_post['epoch']==epoch]['X'+str(i)]
                Y_post=states_post[states_post['epoch']==epoch]['Y'+str(i)]
                
                if epoch!=0:
                    states_next.loc[states_next['epoch']==epoch,'X'+str(i)+'X'+str(i)]\
                    =states_next.loc[states_next['epoch']==epoch,'X'+str(i)+'X'+str(i)]+arrival_rate_epoch[i-1][epoch]+Y_post*mu_epoch*(1-mu_epoch)
                
                    states_next.loc[states_next['epoch']==epoch,'X'+str(i)+'Y'+str(i)]\
                    =states_next.loc[states_next['epoch']==epoch,'X'+str(i)+'Y'+str(i)]+Y_post*mu_epoch*(1-mu_epoch)
                    
                    states_next.loc[states_next['epoch']==epoch,'Y'+str(i)+'Y'+str(i)]\
                    =states_next.loc[states_next['epoch']==epoch,'Y'+str(i)+'Y'+str(i)]+Y_post*mu_epoch*(1-mu_epoch)
                else:
                    Z_post=np.minimum(N[i-1],X_post)
                    states_next.loc[states_next['epoch']==epoch,'Y'+str(i)+'Y'+str(i)]\
                    =states_next.loc[states_next['epoch']==epoch,'Y'+str(i)+'Y'+str(i)]+(Z_post*mu[i-1]*(1-mu[i-1]))*(1-mu_epoch)+(Z_post*mu[i-1])*mu_epoch*(1-mu_epoch)
                    
                    
                    states_next.loc[states_next['epoch']==epoch,'X'+str(i)+'X'+str(i)]\
                    =states_next.loc[states_next['epoch']==epoch,'X'+str(i)+'X'+str(i)]+arrival_rate_epoch[i-1][epoch]+(Z_post*mu[i-1]*(1-mu[i-1]))*(mu_epoch)+(Z_post*mu[i-1])*mu_epoch*(1-mu_epoch)
                
                    states_next.loc[states_next['epoch']==epoch,'X'+str(i)+'Y'+str(i)]\
                    =states_next.loc[states_next['epoch']==epoch,'X'+str(i)+'Y'+str(i)]+(Z_post*mu[i-1]*(1-mu[i-1]))*(mu_epoch)+(Z_post*mu[i-1])*mu_epoch*(1-mu_epoch)
        

        if 'Q1' in self.basis_function_LSTD[0]:
            for pool in range(1,num_pool+1):
                states_next['Z'+str(pool)]=states_next['X'+str(pool)]-states_next['Q'+str(pool)]
            
        
        ###compute V_decomp next:
        if 'V_decomp' in self.basis_function_LSTD[0]:
            ensure_v_decomp_helpers()
            states_next['V_decomp']=0.0
            for i in range(num_pool):
                for epoch in range(num_epoch):
                    state_pool_epoch=states_post[states_post['epoch']==epoch][['X'+str(i+1),'Y'+str(i+1)]]
                    projected_x = np.minimum(
                        state_pool_epoch['X'+str(i+1)].astype(int).values,
                        N[i] + Qmax[i],
                    )
                    state_ind_pool_epoch=np.array(X_initial_idx[i])[projected_x]+state_pool_epoch['Y'+str(i+1)].astype(int).values
                    V_decomp_ind_next = P_single_pool[i][epoch].dot(self.V_decomp_ind[i][epoch*dims[i]:(epoch+1)*dims[i]])
                    V_pool_epoch_next=V_decomp_ind_next[state_ind_pool_epoch]
                    states_next.loc[states_next['epoch']==epoch,'V_decomp']+=V_pool_epoch_next
                    

        
        
        self.states_post=states_post
        self.states_next=states_next   
        
        hatAs=[]
        hatVs=[]
        hatQs=[]
        for epoch in range(num_epoch):
            next_epoch=epoch+1
            if epoch==num_epoch-1:
                next_epoch=0
            input_X = self.SS[self.SS['epoch']==epoch][self.basis_function_LSTD[epoch]].values
            hatV = np.array(self.LSTD_model[epoch]).dot(input_X.T).flatten()
            input_X_next=states_next[states_next['epoch']==epoch][self.basis_function_LSTD[next_epoch]]

            EhatQ_next = np.array(self.costs).reshape([-1,num_epoch])[:,epoch]+self.LSTD_model[next_epoch].dot(input_X_next.T).flatten()
            hatA=EhatQ_next-hatV
            hatQs.append(EhatQ_next)
            hatAs.append(np.array(hatA).flatten())
            hatVs.append(hatV)
        return hatVs, hatQs, hatAs
        
        

    

if __name__ == '__main__':
    from simulation import Simulation
    bf_LSTD = ['X'+str(i) for i in range(1,num_pool+1)]
    P = LSTD(bf_LSTD)
    S = Simulation(50)
    S.simulator('full share')
    P.LSTD_fit(S)
