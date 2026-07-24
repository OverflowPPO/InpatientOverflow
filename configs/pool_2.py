import os

import numpy as np

from configs.common import attach_v_single, build_state_space


####################parameter################################
num_epoch=8   # num of epoch
num_pool=2
scale=1
mark_model_para = '2pool'
arrival_rate_hour = np.zeros([2,24])
arrival_rate_hour[0,:12] = 0.3333
arrival_rate_hour[0,12:] = 0.1875
arrival_rate_hour[1,:12] = 0.1875
arrival_rate_hour[1,12:] = 0.3333#arrival rate
arrival_rate_hour=arrival_rate_hour/scale
#arrival rate
#lambda_ = arrival_rate_hour
lambda_ = arrival_rate_hour
mu = [0.25]*num_pool      #departure

departure_prob_hour = np.zeros([num_pool,24])
departure_prob_hour[0,12:18] = 1
departure_prob_hour[1:,6:18] = 1
departure_prob_hour = departure_prob_hour/departure_prob_hour.sum(axis=1, keepdims=True)
departure_prob=departure_prob_hour

N=(np.array([28,32])/scale).astype(int)

h = [3]*num_pool               #holding cost
phi = [30,999] #overflow cost

preferred = [[1],[0]]
secondary = [[],[]]

overflow_route = np.zeros([num_pool,num_pool])  #valid overflow assignment routes
overflow_cost = overflow_route.copy()           #cost for one unit of valid overflow
for i in range(num_pool):
    overflow_route[i][preferred[i]] = 1
    overflow_route[i][secondary[i]] = 1

    overflow_cost[i][preferred[i]] = phi[0]
    overflow_cost[i][secondary[i]] = phi[1]

interval = int(24/num_epoch)
arrival_rate_epoch = arrival_rate_hour.reshape([-1,interval]).sum(axis = 1).reshape([num_pool,-1])
departure_prob_epoch = departure_prob_hour.reshape([-1,interval]).sum(axis = 1).reshape([num_pool,-1])

default_qmax = int(20 / scale)
Qmax = np.array(
    [int(os.environ.get('PARAM_QMAX', str(default_qmax)))] * num_pool,
    dtype=int,
)

build_state_space(globals())
attach_v_single(globals(), [
    'basis/Vsingle/V_single_all_'+str(num_pool)+'pool_'+str(phi)+'_'+mark_model_para+'.npy',
    'Vsingle/V_single_all_'+str(num_pool)+'pool_'+str(phi)+'_'+mark_model_para+'.npy',
    'V_single_all_'+str(num_pool)+'pool_'+str(phi)+'.npy',
])
