import os

import numpy as np

from configs.common import attach_v_single, build_state_space


####################parameter################################
num_epoch=8    # num of epoch
num_pool=20
qmax_value = int(os.environ.get('PARAM_QMAX', '50'))
mark_model_para = 'Qmax{}'.format(qmax_value)
arrival_rate_hour = np.zeros([num_pool,24])
'''arrival_rate_hour[[0,5],:12] = 0.75
arrival_rate_hour[[0,5],12:] = 0.4166
arrival_rate_hour[[1,6],:12] = 0.4166
arrival_rate_hour[[1,6],12:] = 0.75
arrival_rate_hour[[2,3,4,7,8,9],:]=0.5833'''

arrival_rate_hour[[0,6,10,16],:12] = 0.5833
arrival_rate_hour[[0,10],12:] = 0.25
arrival_rate_hour[[6,16],12:] = 0.9166

arrival_rate_hour[[1,11],:12]=0.25
arrival_rate_hour[[5,15],:12]=0.9166
arrival_rate_hour[[1,5,11,15],12:]=0.5833

arrival_rate_hour[[2,3,4,12,13,14],:]=0.4166
arrival_rate_hour[[7,8,9,17,18,19],:]=0.75
#arrival rate
lambda_ = arrival_rate_hour
mu = [0.25]*num_pool      #departure

departure_prob_hour = np.zeros([num_pool,24])

departure_prob_hour[:,6:18] = 1
departure_prob_hour[[0,10],6:12] = 0

departure_prob_hour = departure_prob_hour/departure_prob_hour.sum(axis=1, keepdims=True)
departure_prob=departure_prob_hour

#N=np.array([35,39,42,37,37,85,89,92,87,87])
#N=np.array([37,41,44,39,39,83,87,90,85,85])
#N=np.array([39,43,46,41,41,81,85,88,83,83]+[39,43,46,41,41,81,85,88,83,83])
N=np.array([32,36,39,34,34,74,78,81,76,76]+[46,50,53,48,48,88,92,95,90,90])
#N=np.array([55,59,62,57,57,65,69,72,67,67])
#N=np.array([60,64,67,62,62,60,64,67,62,62])
h = [7]*int(num_pool/4)+[6]*int(num_pool/4)+[7]*int(num_pool/4)+[6]*int(num_pool/4)                     #holding cost
phi = [25,30] #overflow cost
phi_cross_class = [35,40]
phi_cross_hospital=[45,50]
phi_cross_hospital_class=[55,60]


'''preferred = [[4,5,9],[2,6,7],[1,6,7],[1,6,8],[0,5,9],[9],[7],[6],[6],[5],[14,15,19],[12,16,17],[11,16,17],[11,16,18],[10,15,19],[19],[17],[16],[16],[15]]
secondary = [[1,2,6,7],[3,4,8,9],[0,4,5,9],[0,2,5,7],[1,2,6,7],[6,7],[8,9],[5,9],[5,7],[6,7],[11,12,16,17],[13,14,18,19],[10,14,15,19],[10,12,15,17],[11,12,16,17],[16,17],[18,19],[15,19],[15,17],[16,17]]
'''

preferred_cross_class=[[5,9],[6,7],[6,7],[6,8],[5,9],[],[],[],[],[],[15,19],[16,17],[16,17],[16,18],[15,19],[],[],[],[],[]]
secondary_cross_class = [[6,7],[8,9],[5,9],[5,7],[6,7],[],[],[],[],[],[16,17],[18,19],[15,19],[15,17],[16,17],[],[],[],[],[]]


preferred = [[4,5,9],[2,6,7],[1,6,7],[1,6,8],[0,5,9],[9],[7],[6],[6],[5],[14,15,19],[12,16,17],[11,16,17],[11,16,18],[10,15,19],[19],[17],[16],[16],[15]]
secondary = [[1,2,6,7],[3,4,8,9],[0,4,5,9],[0,2,5,7],[1,2,6,7],[6,7],[8,9],[5,9],[5,7],[6,7],[11,12,16,17],[13,14,18,19],[10,14,15,19],[10,12,15,17],[11,12,16,17],[16,17],[18,19],[15,19],[15,17],[16,17]]

preferred_cross_hospital=[[14],[12],[11],[11],[10],[19],[17],[16],[16],[15],[4],[2],[1],[1],[0],[9],[7],[6],[6],[5]]
secondary_cross_hospital = [[11,12],[13,14],[10,14],[10,12],[11,12],[16,17],[18,19],[15,19],[15,17],[16,17],[1,2],[3,4],[0,4],[0,2],[1,2],[6,7],[8,9],[5,9],[5,7],[6,7]]

preferred_cross_hospital_class=[[15,19],[16,17],[16,17],[16,18],[15,19],[],[],[],[],[],[5,9],[6,7],[6,7],[6,8],[5,9],[],[],[],[],[]]
secondary_cross_hospital_class = [[16,17],[18,19],[15,19],[15,17],[16,17],[],[],[],[],[],[6,7],[8,9],[5,9],[5,7],[6,7],[],[],[],[],[]]


for i in range(num_pool):

    secondary[i]=secondary[i]+preferred_cross_hospital[i]+secondary_cross_hospital[i]+preferred_cross_hospital_class[i]+secondary_cross_hospital_class[i]


overflow_route = np.zeros([num_pool,num_pool])  #valid overflow assignment routes
overflow_cost = overflow_route.copy()           #cost for one unit of valid overflow
for i in range(num_pool):
    overflow_route[i][preferred[i]] = 1
    overflow_route[i][secondary[i]] = 1
    overflow_route[i][preferred_cross_class[i]] = 1
    overflow_route[i][secondary_cross_class[i]] = 1
    overflow_route[i][preferred_cross_hospital[i]] = 1
    overflow_route[i][secondary_cross_hospital[i]] = 1
    overflow_route[i][preferred_cross_hospital_class[i]] = 1
    overflow_route[i][secondary_cross_hospital_class[i]] = 1

    overflow_cost[i][preferred[i]] = phi[0]
    overflow_cost[i][secondary[i]] = phi[1]

    overflow_cost[i][preferred_cross_class[i]] = phi_cross_class[0]
    overflow_cost[i][secondary_cross_class[i]] = phi_cross_class[1]

    overflow_cost[i][preferred_cross_hospital[i]] = phi_cross_hospital[0]
    overflow_cost[i][secondary_cross_hospital[i]] = phi_cross_hospital[1]

    overflow_cost[i][preferred_cross_hospital_class[i]] = phi_cross_hospital_class[0]
    overflow_cost[i][secondary_cross_hospital_class[i]] = phi_cross_hospital_class[1]


interval = int(24/num_epoch)

arrival_rate_epoch = arrival_rate_hour.reshape([-1,interval]).sum(axis = 1).reshape([num_pool,-1])
departure_prob_epoch = departure_prob_hour.reshape([-1,interval]).sum(axis = 1).reshape([num_pool,-1])

Qmax = [qmax_value] * num_pool
build_state_space(globals())
attach_v_single(globals(), [
    'basis/Vsingle/V_single_all_'+str(num_pool)+'pool_'+str(phi)+'_'+mark_model_para+'.npy',
    'Vsingle/V_single_all_'+str(num_pool)+'pool_'+str(phi)+'_'+mark_model_para+'.npy',
    'V_single_all_Qmax50_20pool8epoch.npy',
])
