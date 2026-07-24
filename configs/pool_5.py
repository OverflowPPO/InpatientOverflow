import os

import numpy as np

from configs.common import attach_v_single, build_state_space


####################parameter################################
num_epoch=8    # num of epoch
num_pool=5
#cls='General'
cls='Normal'
#N=np.array([60,64,67,62,62])
five_pool_scenario = os.environ.get('PARAM_5POOL_SCENARIO', 'legacy')
mark_model_para = 'lowload' if five_pool_scenario == 'legacy' else five_pool_scenario


if cls=='VIP':
    N=np.array([39,43,46,41,41])
elif cls=='General':
    N=np.array([81,85,88,83,83])
elif cls=='Normal':
    N=np.array([60,64,67,62,62])
if five_pool_scenario == 'table3_balanced':
    N=np.array([63,63,63,63,63])
if mark_model_para == 'newcap':
    N=np.array([58,64,67,63,63])
#if cls=='VIP':
#    N=np.array([37,41,44,39,39])
#elif cls=='General':
#    N=np.array([83,87,90,85,85])


arrival_rate_hour = np.zeros([5,24])

if cls=='VIP':
    Qmax = [40]*num_pool
    arrival_rate_hour[0,:12] = 0.5833
    arrival_rate_hour[0,12:] = 0.25
    arrival_rate_hour[1,:12]=0.25
    arrival_rate_hour[1,12:]=0.5833
    arrival_rate_hour[[2,3,4],:]=0.4166
elif cls=='General':
    Qmax = [60]*num_pool
    arrival_rate_hour[0,:12] = 0.9166
    arrival_rate_hour[0,12:] = 0.5833
    arrival_rate_hour[1,:12]=0.5833
    arrival_rate_hour[1,12:]=0.9166
    arrival_rate_hour[[2,3,4],:]=0.75

elif cls=='Normal':
    Qmax = [50]*num_pool
    arrival_rate_hour[0,:12] = 0.75
    arrival_rate_hour[0,12:] = 0.4166
    arrival_rate_hour[1,:12] = 0.4166
    arrival_rate_hour[1,12:] = 0.75
    arrival_rate_hour[2:,:]=0.5833
    #arrival_rate_hour[2,:]=arrival_rate_hour[0,:]
    #arrival_rate_hour[3,:]=arrival_rate_hour[1,:]
else:
    assert False

# ``PARAM_QMAX`` controls the state grid used by Vd. The actual simulation
# queue cap can remain larger via ``simulation_qmax`` in the training config.
Qmax = [int(os.environ.get('PARAM_QMAX', str(Qmax[0])))] * num_pool

#arrival rate
if 'lowload' in mark_model_para:
    arrival_rate_hour = arrival_rate_hour*0.95
elif 'highload' in mark_model_para:
    arrival_rate_hour = arrival_rate_hour*1.03
lambda_ = arrival_rate_hour
mu = [0.25]*num_pool      #departure

departure_prob_hour = np.zeros([num_pool,24])
departure_prob_hour[0,12:18] = 1
departure_prob_hour[1:,6:18] = 1

if 'dep' in mark_model_para:
    departure_prob_hour[0,12:18] = 1
    departure_prob_hour[1:,14:18] = 1
#departure_prob_hour[0,:] = departure_prob_hour[1,:]

departure_prob_hour = departure_prob_hour/departure_prob_hour.sum(axis=1, keepdims=True)
departure_prob=departure_prob_hour

if cls=='VIP':
    h = [7]*num_pool                        #holding cost
else:
    h = [6]*num_pool

phi = [50, 55]                                  #overflow cost
if five_pool_scenario in {'table3_balanced', 'table3_unbalanced'}:
    phi_raw = os.environ.get('PARAM_5POOL_PHI', '30,35')
    try:
        phi = [int(value.strip()) for value in phi_raw.split(',')]
    except ValueError as exc:
        raise ValueError('PARAM_5POOL_PHI must contain two comma-separated integers.') from exc
    if len(phi) != 2 or tuple(phi) not in {(15, 25), (30, 35), (40, 45)}:
        raise ValueError('Table 3 overflow costs must be 15,25; 30,35; or 40,45.')

preferred = [[4],[2],[1],[1],[0]]                         #preffered overflow assignemts
                        #preffered overflow assignemts
secondary = [[1,2],[3,4],[0,4],[0,2],[1,2]]     #secondary overflow assignemts
if 'route' in mark_model_para:
    preferred = [[4],[2],[0],[0],[0]]
    secondary = [[1,2],[3,4],[1,4],[1,2],[0,2]]     #secondary overflow assignemts


overflow_route = np.zeros([num_pool,num_pool])  #valid overflow assignment routes
overflow_cost = overflow_route.copy()           #cost for one unit of valid overflow
prefer_route = overflow_route.copy()
second_route = overflow_route.copy()
for i in range(num_pool):
    overflow_route[i][preferred[i]] = 1
    prefer_route[i][preferred[i]] = 1
    overflow_route[i][secondary[i]] = 1
    second_route[i][secondary[i]] = 1

    overflow_cost[i][preferred[i]] = phi[0]
    overflow_cost[i][secondary[i]] = phi[1]
interval = int(24/num_epoch)

arrival_rate_epoch = arrival_rate_hour.reshape([-1,interval]).sum(axis = 1).reshape([num_pool,-1])
departure_prob_epoch = departure_prob_hour.reshape([-1,interval]).sum(axis = 1).reshape([num_pool,-1])

build_state_space(globals())
attach_v_single(globals(), [
    'basis/Vsingle/V_single_all_'+str(num_pool)+'pool_'+str(phi)+'_'+mark_model_para+'.npy',
    'Vsingle/V_single_all_'+str(num_pool)+'pool_'+str(phi)+'_'+mark_model_para+'.npy',
    'V_single_all_5pool_'+str(phi)+'_'+mark_model_para+'.npy',
])
