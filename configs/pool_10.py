import os
import numpy as np

from configs.common import attach_v_single, build_state_space


num_epoch=8    # num of epoch
num_pool=10
t_homo=False
ten_pool_scenario = os.environ.get("PARAM_10POOL_SCENARIO", "10pool_paper")
if ten_pool_scenario not in {"10pool_paper", "lowloadnewdep"}:
    raise ValueError(
        "PARAM_10POOL_SCENARIO must be '10pool_paper' or 'lowloadnewdep'."
    )
mark_model_para = ten_pool_scenario
arrival_rate_hour = np.zeros([num_pool,24])
#arrival_rate_hour[[0,5],:12] = 0.75
#arrival_rate_hour[[0,5],12:] = 0.4166
#arrival_rate_hour[[1,6],:12] = 0.4166
#arrival_rate_hour[[1,6],12:] = 0.75
#arrival_rate_hour[[2,3,4,7,8,9],:]=0.5833

if t_homo:
    arrival_rate_hour[[0,1,2,3,4],:]=0.4166
    arrival_rate_hour[[5,6,7,8,9],:]=0.75
    departure_prob_hour = np.ones([num_pool,24])
else:
    arrival_rate_hour[[0,6],:12] = 0.5833
    arrival_rate_hour[0,12:] = 0.25
    arrival_rate_hour[6,12:] = 0.9166

    arrival_rate_hour[1,:12]=0.25
    arrival_rate_hour[5,:12]=0.9166
    arrival_rate_hour[[1,5],12:]=0.5833

    arrival_rate_hour[[2,3,4],:]=0.4166
    arrival_rate_hour[[7,8,9],:]=0.75
    departure_prob_hour = np.zeros([num_pool,24])
    if 'dep' in mark_model_para:
        departure_prob_hour[[0,1,5,6],12:18] = 1
        departure_prob_hour[[2,3,4,7,8,9],9:18] = 1
    else:
        departure_prob_hour[0,12:18] = 1
        departure_prob_hour[1:,6:18] = 1


if 'lowload' in mark_model_para:
    arrival_rate_hour = arrival_rate_hour*0.98


#arrival rate
lambda_ = arrival_rate_hour
mu = [0.25]*int(num_pool)
if 'mu' in mark_model_para:
    mu = [0.1]*int(num_pool/2)+[0.25]*int(num_pool/2)      #departure


departure_prob_hour = departure_prob_hour/departure_prob_hour.sum(axis=1, keepdims=True)
departure_prob=departure_prob_hour

#N=np.array([35,39,42,37,37,85,89,92,87,87])
#N=np.array([37,41,44,39,39,83,87,90,85,85])
N=np.array([39,43,46,41,41,81,85,88,83,83])
#N=np.array([43,45,46,43,43,79,83,86,81,81])
#N=np.array([55,59,62,57,57,65,69,72,67,67])
#N=np.array([60,64,67,62,62,60,64,67,62,62])
if ten_pool_scenario == "lowloadnewdep":
    h = [8]*int(num_pool/2)+[6]*int(num_pool/2)
    phi_raw = os.environ.get("PARAM_10POOL_PHI", "15,20")
    try:
        phi = [int(value.strip()) for value in phi_raw.split(",")]
    except ValueError as exc:
        raise ValueError(
            "PARAM_10POOL_PHI must contain two comma-separated integers."
        ) from exc
    if len(phi) != 2:
        raise ValueError(
            "PARAM_10POOL_PHI must contain two comma-separated integers."
        )
    phi_cross = [phi[0] + 10, phi[1] + 10]
else:
    h = [7]*int(num_pool/2)+[6]*int(num_pool/2)
    phi = [25,30] #within-department overflow cost
    phi_cross = [35, 40] #cross-department overflow cost

preferred = [[4],[2],[1],[1],[0],[9],[7],[6],[6],[5]]                         #preffered overflow assignemts
secondary = [[1,2],[3,4],[0,4],[0,2],[1,2],[6,7],[8,9],[5,9],[5,7],[6,7]]     #secondary overflow assignemts

preferred_cross=[[5,9],[6,7],[6,7],[6,8],[5,9],[],[],[],[],[]]
secondary_cross = [[6,7],[8,9],[5,9],[5,7],[6,7],[],[],[],[],[]]

#preferred = [[4],[2],[1],[1],[0],[9],[7],[6],[6],[5]]
#secondary = [[1,2],[3,4],[0,4],[0,2],[1,2],[6,7],[8,9],[5,9],[5,7],[6,7]]


overflow_route = np.zeros([num_pool,num_pool])  #valid overflow assignment routes
overflow_cost = overflow_route.copy()           #cost for one unit of valid overflow
for i in range(num_pool):
    overflow_route[i][preferred[i]] = 1
    overflow_route[i][secondary[i]] = 1

    overflow_cost[i][preferred[i]] = phi[0]
    overflow_cost[i][secondary[i]] = phi[1]
for i in range(num_pool//2):
    overflow_route[i][preferred_cross[i]] = 1
    overflow_route[i][secondary_cross[i]] = 1


    overflow_cost[i][preferred_cross[i]] = phi_cross[0]
    overflow_cost[i][secondary_cross[i]] = phi_cross[1]
interval = int(24/num_epoch)
arrival_rate_epoch = arrival_rate_hour.reshape([-1,interval]).sum(axis = 1).reshape([num_pool,-1])
departure_prob_epoch = departure_prob_hour.reshape([-1,interval]).sum(axis = 1).reshape([num_pool,-1])

Qmax=[int(os.environ.get("PARAM_QMAX", "60"))]*num_pool

build_state_space(globals())
if t_homo:
    attach_v_single(globals(), ['basis/Vsingle/V_single_all_time_homo.npy', 'Vsingle/V_single_all_time_homo.npy'])
else:
    attach_v_single(globals(), [
        'basis/Vsingle/V_single_all_'+str(num_pool)+'pool_'+str(phi)+'_'+mark_model_para+'.npy',
        'Vsingle/V_single_all_'+str(num_pool)+'pool_'+str(phi)+'_'+mark_model_para+'.npy',
    ])
