from experiment_config import *
import ray
from simulation import Simulation_merged
import numpy as np
from PPO import PPO
from LSTD import LSTD
import time
import argparse
import tensorflow.compat.v1 as tf 
import collections
import itertools
from stopping_criteria import paper_stopping_criterion



parser = argparse.ArgumentParser(description='Argparser for main_continue (resume training)')

parser.add_argument('--start_epoch', default=0, type=int, help='continue from which epoch')
parser.add_argument(
    '--max_iter',
    default=None,
    type=int,
    help="explicit fixed number of additional iterations; omit to use the paper stopping rule",
)
parser.add_argument('--gap_tolerance', default=0.1, type=float)

parser.add_argument('--max_epoch', type=int, default=1000)
parser.add_argument('--num_cpu', type=int, default=10)
parser.add_argument('--NN_choice', type=str, default='2')
parser.add_argument('--max_epoch_NN', type=int, default=20)
parser.add_argument('--num_hidden', type=int, default=1)
parser.add_argument('--lr', type=float, default=0.0001)
parser.add_argument('--clip', type=float, default=0.3)
parser.add_argument('--wider', type=int, default=2)
parser.add_argument('--basis_function', type=str, default='Vs', choices=['Vs', 'Vd'])
parser.add_argument('--memory_window', type=int, default=1)
parser.add_argument('--initial_policy', type=str, default='empirical')
parser.add_argument('--path_input', default='', type=str, help='policy / checkpoint path hint')
parser.add_argument('--simplified', dest='simplified', action='store_true')
parser.add_argument('--no-simplified', dest='simplified', action='store_false')
parser.set_defaults(simplified=True)
args = parser.parse_args()
if args.max_iter is not None and args.max_iter < 1:
    parser.error('--max_iter must be at least 1')
if args.gap_tolerance <= 0:
    parser.error('--gap_tolerance must be positive')
max_iter = args.max_iter
gap_tolerance = args.gap_tolerance
num_cpu=args.num_cpu
max_epoch = args.max_epoch
NN_choice= args.NN_choice
max_epoch_NN = args.max_epoch_NN
num_hidden=args.num_hidden
wider=args.wider
bf=args.basis_function
window=args.memory_window
start_epoch=args.start_epoch
initial_policy = args.initial_policy
simplified = args.simplified

clip_loc = 'out'
clipping_range = args.clip
batch_size = 1000
learning_rate = args.lr
max_epoch_test=1000//num_cpu

Xs=['X'+str(i) for i in range(1,num_pool+1)]
Ys=['Y'+str(i) for i in range(1,num_pool+1)]
Qs=['Q'+str(i) for i in range(1,num_pool+1)]
Zs=['Z'+str(i) for i in range(1,num_pool+1)]
XXs=['X'+str(i)+'X'+str(i) for i in range(1,num_pool+1)]
YYs=['Y'+str(i)+'Y'+str(i) for i in range(1,num_pool+1)]
XYs=['X'+str(i)+'Y'+str(i) for i in range(1,num_pool+1)]
Vs=['V_single']
Vd=['V_decomp']


basis_function_LSTD_X=[]
basis_function_LSTD_XS=[]
basis_function_LSTD_XSVs=[]
basis_function_LSTD_XSVd=[]
basis_function_LSTD_QZS=[]
basis_function_LSTD_QZSVs=[]
basis_function_LSTD_QZSVd=[]
noY_epoch=[0,6,7]
for epoch in range(num_epoch):
    if epoch in noY_epoch:
        basis_function_LSTD_X.append(Xs)
        basis_function_LSTD_XS.append(Xs+XXs)
        basis_function_LSTD_XSVs.append(Xs+XXs+Vs)
        basis_function_LSTD_XSVd.append(Xs+XXs+Vd)
        basis_function_LSTD_QZS.append(Qs+Zs+XXs)
        basis_function_LSTD_QZSVs.append(Qs+Zs+XXs+Vs)
        basis_function_LSTD_QZSVd.append(Qs+Zs+XXs+Vd)

    else:
        basis_function_LSTD_X.append(Xs+Ys)
        basis_function_LSTD_XS.append(Xs+Ys+XXs+YYs+XYs)
        basis_function_LSTD_XSVs.append(Xs+Ys+XXs+YYs+XYs+Vs)
        basis_function_LSTD_XSVd.append(Xs+Ys+XXs+YYs+XYs+Vd)
        basis_function_LSTD_QZS.append(Qs+Zs+Ys+XXs+YYs+XYs)
        basis_function_LSTD_QZSVs.append(Qs+Zs+Ys+XXs+YYs+XYs+Vs)
        basis_function_LSTD_QZSVd.append(Qs+Zs+Ys+XXs+YYs+XYs+Vd)

if bf=='Vd':
    basis_function_LSTD=basis_function_LSTD_XSVd
elif bf=='Vs':
    basis_function_LSTD=basis_function_LSTD_XSVs
mark_basis='XS'+bf

mark_simp='simp' if simplified else 'orig'
mark_norm=''
mark_hard=''

mark_model=str(num_pool)+'pool_of{}'.format(phi[0])+'_'+initial_policy+'_8epoch_'+NN_choice+'_NNepoch_'+str(max_epoch_NN)+'_'+str(num_hidden)+'layer_'+str(wider)+'wider_'+mark_basis+'_'+str(max_epoch*num_cpu/1000)+'kdays'+mark_norm+mark_hard+'_storewindow_'+str(window)+'_'+mark_model_para
mark_data=str(num_pool)+'pool_of'+str(phi)+'_'+initial_policy+'_8epoch'+NN_choice+'_NNepoch_'+str(max_epoch_NN)+'_'+str(num_hidden)+'layer_'+str(wider)+'wider_'+mark_basis+'_'+str(max_epoch*num_cpu/1000)+'kdays_clip'+str(clipping_range)+mark_norm+mark_hard+clip_loc+mark_simp+'_storewindow_'+str(window)+'_'+mark_model_para

# Checkpoint filenames historically used "simplified" when simplified is True (not "simp").
mark_ckpt = 'simplified' if simplified else 'orig'



initial_para_NN = True
onehot=True
gradient_clip=True
num_neural_hidden_base=int(np.floor(np.sqrt(3*num_pool*num_pool)))

if NN_choice[0]=='1':
    NN_input_col = ['Q'+str(i) for i in range(1,num_pool+1)]+['Z'+str(i) for i in range(1,num_pool+1)]+['Y'+str(i) for i in range(1,num_pool+1)]+['epoch']
    hidden_layers =  [wider*num_neural_hidden_base]*num_hidden
    ppo = PPO(NN_input_col,hidden_layers,batch_size,learning_rate,clipping_range,max_epoch_NN,initial_para_NN,simplified = simplified,clip_loc = clip_loc,mark=mark_model, NN_choice=NN_choice,gradient_clip=gradient_clip,onehot=onehot)
    ppo.path='Model/'+mark_model+'model_'+mark_ckpt+'_clipout_'+str(clipping_range)+'_iter_'+str(start_epoch)+'_fs.ckpt'
    ppos=[ppo]
elif NN_choice=='2':
    NN_input_col = ['Q'+str(i) for i in range(1,num_pool+1)]+['Z'+str(i) for i in range(1,num_pool+1)]+['Y'+str(i) for i in range(1,num_pool+1)]
    hidden_layers =  [wider*num_neural_hidden_base]*num_hidden
    ppo = PPO(NN_input_col,hidden_layers,batch_size,learning_rate,clipping_range,max_epoch_NN,initial_para_NN,simplified = simplified,clip_loc = clip_loc,mark=mark_model,NN_choice=NN_choice,gradient_clip=gradient_clip,onehot=onehot)
    ppo.path='Model/'+mark_model+'model_'+mark_ckpt+'_clipout_'+str(clipping_range)+'_iter_'+str(start_epoch)+'_fs.ckpt'
    ppos=[ppo]
elif NN_choice=='3':
    NN_input_col = ['Q'+str(i) for i in range(1,num_pool+1)]+['Z'+str(i) for i in range(1,num_pool+1)]+['Y'+str(i) for i in range(1,num_pool+1)]
    NN_input_col0 = ['Q'+str(i) for i in range(1,num_pool+1)]+['Z'+str(i) for i in range(1,num_pool+1)]
    hidden_layers0 =  [wider*num_neural_hidden_base]*num_hidden
    hidden_layers =  [wider*num_neural_hidden_base]*num_hidden
    
    ppo0 = PPO(NN_input_col0,hidden_layers0,batch_size,learning_rate,clipping_range,max_epoch_NN,initial_para_NN,simplified = simplified,clip_loc = clip_loc,mark=mark_model, NN_choice=NN_choice,gradient_clip=gradient_clip)
    ppos=[ppo0]
    ppos=ppos+[PPO(NN_input_col,hidden_layers,batch_size,learning_rate,clipping_range,max_epoch_NN,initial_para_NN,simplified = simplified,clip_loc = clip_loc,mark=mark_model, NN_choice=NN_choice,gradient_clip=gradient_clip) for e in range(1,num_epoch)]
    for e in range(num_epoch):
        ppos[e].path='Model/'+mark_model+'epoch'+str(e)+'model_'+mark_ckpt+'_clipout_'+str(clipping_range)+'_iter_'+str(start_epoch)+'_fs.ckpt'

var_dict_all=[]
var_all=[]
config=tf.ConfigProto()
config.gpu_options.allow_growth=True
# Optional override: ppos[0].path = 'Model/' + args.path_input (without .meta/.ckpt suffix inconsistency)
for e in range(len(ppos)):
    with tf.Session(config=config) as sess: 
        var_dict=collections.OrderedDict()
        var=[]
        saver = tf.train.import_meta_graph(ppos[e].path + ".meta")  
        saver.restore(sess, ppos[e].path)  # path must match checkpoint prefix (directory + stem, no .meta)
        graph = tf.get_default_graph()
    
        for i in range(1,num_hidden+2):
            var.append(sess.run(graph.get_operation_by_name('predict/weight'+str(i)).outputs[0]))
            var.append(sess.run(graph.get_operation_by_name('predict/bias'+str(i)).outputs[0]))
            var_dict['predict/weight'+str(i)]=sess.run(graph.get_operation_by_name('predict/weight'+str(i)).outputs[0])
            var_dict['predict/bias'+str(i)]=sess.run(graph.get_operation_by_name('predict/bias'+str(i)).outputs[0])
    var_dict_all.append(var_dict)
    ppos[e].par_pre=var
    var_all.append(var)
    tf.reset_default_graph()
    
    
    
policy_network_infos=[ppo.get_policy_network_info() for ppo in ppos]
record_decomp = bf == 'Vd'
S = Simulation_merged(num_cpu,max_epoch,simplified = simplified, truncated=Qmax[0], ppos=policy_network_infos, record_decomp=record_decomp)

num_sample=100
P=LSTD(basis_function_LSTD,window)



data=np.load('Data/'+mark_data+'.npz',allow_pickle=True)
costs=list(data['costs'])
LSTD_models=list(data['models'])
losses=[]


weights=var_dict_all
S.simulator('PPO',weights=weights)
ni=S.next_initials
print('average cost',np.mean(S.costs)*num_epoch)
costs.append(S.costs)

np.savez('Data/{}pool_of{}{}_states_ppo_'.format(num_pool,phi[0],phi[1])+mark_model_para,costs = S.costs, states_hour = S.states_hour, post_states_hour = S.post_states_hour, overflow_in_system=S.overflow_in_system, patient = S.patients)



Need_test=False
if max_epoch<max_epoch_test:
    Need_test=True
    costs_test_it=S.costs.copy()
    if max_epoch_test//max_epoch<=5:
        for it_test in range(max_epoch_test//max_epoch-1):
            S.simulator(initial_policy,initial_states=ni)
            ni=S.next_initials
            costs_test_it=costs_test_it+S.costs
        costs_test=[costs_test_it]
    else:
        S_test=Simulation_merged(num_cpu,max_epoch_test,simplified = simplified,truncated=Qmax[0],ppos=policy_network_infos)
        S_test.simulator(initial_policy,initial_states=ni)  
        costs_test=[S_test.costs]
    print('average cost',np.mean(S.costs)*num_epoch)
    
start_epoch+=1
iteration_numbers = (
    range(start_epoch, start_epoch + max_iter)
    if max_iter is not None
    else itertools.count(start_epoch)
)
for it in iteration_numbers:
    start=time.time()
    stop_after_iteration = False
    
    #simulation
    if it>0:
        S.simulator('PPO',weights=weights,initial_states=ni)
        ni=S.next_initials
        if not Need_test:
            print('average cost of iteration',it,np.mean(S.costs)*num_epoch)
        else:
            costs_test_it=S.costs.copy()
            if max_epoch_test//max_epoch<=5:
                for it_test in range(max_epoch_test//max_epoch-1):
                    S.simulator('PPO',weights=weights,initial_states=ni)
                    ni=S.next_initials
                    costs_test_it=costs_test_it+S.costs
                costs_test.append(costs_test_it)
            else:
                S_test.simulator(initial_policy,initial_states=ni)
                costs_test.append(S_test.costs)

        costs.append(S.costs)
        if max_iter is None:
            stop_after_iteration, stopping_gap = paper_stopping_criterion(
                costs, num_epoch, gap_tolerance
            )
            print(
                'adjacent average-cost gap',
                stopping_gap,
                '(stopping tolerance delta =',
                gap_tolerance,
                ')',
            )

        #verification of simulation policy parameter correctness
        for idx in range(num_cpu):
            ww=S.weights[idx]
            for e in range(len(ww)):
                ind=0
                for c in ww[e].keys():
                    if abs(ppos[e].par_pre[ind]-ww[e][c]).sum()>10e-6:
                        print('Warning: parameters in simulation and traning not match')
                    ind+=1
        
        
    #evaluation
    P.LSTD_fit(S)
    _,_,hatA=P.predict_hatA()
    hatA_tuned=hatA.copy()
    for epoch in range(num_epoch):
        hatA_tuned[epoch]=hatA_tuned[epoch]-np.mean(hatA_tuned[epoch])
    hatA_all=np.vstack(hatA_tuned).transpose().flatten()
    hatA_all = hatA_all/np.std(hatA_all)

    
    #updation
    if NN_choice[0]!='3':
        weights=[nn.NN_train(it,S,hatA_all) for nn in ppos]
    else:
        weights=[ppos[e].NN_train(it,S,hatA_all,e) for e in range(num_epoch)]
    #[ppo.sess.close() for ppo in ppos]
    
    
    for idx in range(num_cpu):
        ray.RAY_memory_monitor_refresh_ms=0
        ww=S.weights[idx]
    

    #save data
    LSTD_models.append(P.LSTD_model)
    if NN_choice[0]=='3':
        l=[]
        for ppo in ppos:
            l.append(ppo.losses)
        losses.append(l)
    else:
        losses.append(ppos[0].losses)
    if not Need_test:
        # Optional: add initial_states_hour, initial_queue, final_states_hour, final_queue for post-hoc analysis
        np.savez('Data/'+mark_data,costs=np.array(costs) ,models=np.array(LSTD_models,dtype=object))
    else:
        np.savez('Data/'+mark_data,costs=costs,cost_test=costs_test,models=LSTD_models,losses=losses)
    
    if it>2 and (np.mean(S.costs)<=np.mean(costs[-2]) and np.mean(S.costs)<=np.mean(costs[-2])):
        np.savez('Data/{}pool_of{}{}_states_ppo_'.format(num_pool,phi[0],phi[1])+mark_model_para,costs = S.costs, states_hour = S.states_hour, post_states_hour = S.post_states_hour, overflow_in_system=S.overflow_in_system, patient = S.patients)

    
    print('time:',(time.time()-start)/60)
    if stop_after_iteration:
        print(
            'paper stopping criterion met after iteration',
            it,
            ': adjacent average-cost gap',
            stopping_gap,
            '< delta',
            gap_tolerance,
        )
        break
