import os


from experiment_config import *

import ray
ray.RAY_memory_monitor_refresh_ms=0
from simulation import Simulation_merged
import numpy as np
from PPO import PPO
from LSTD import LSTD
import time
import json
import itertools
from types import SimpleNamespace
from stopping_criteria import paper_stopping_criterion

# Fall back when main.py is run without run_pipeline; keep in sync with run_pipeline.build_parser() defaults.
DEFAULT_TRAINING_CONFIG = {
    "max_epoch": 1000,
    "num_cpu": 10,
    "NN_choice": "2",
    "max_epoch_NN": 20,
    "num_hidden": 1,
    "lr": 0.0001,
    "clip": 0.3,
    "wider": 2,
    "basis_function": "Vs",
    "memory_window": 1,
    "initial_policy": "empirical",
    "simplified": True,
    "max_iter": None,
    "gap_tolerance": 0.1,
    "resume": False,
    "resume_from": None,
    "resume_allow_optimizer_change": False,
    "run_tag": "",
    "final_simulation_only": False,
    "patient_flow_timing": "hourly",
    "full_share_routing": "two_tier",
    "sparse_decomp": False,
    "simulation_qmax": None,
    "decomp_qmax": None,
}


def get_training_config():
    """Load training config from run_pipeline (MAIN_TRAINING_CONFIG) or defaults above."""
    cfg = DEFAULT_TRAINING_CONFIG.copy()
    raw = os.environ.get("MAIN_TRAINING_CONFIG")
    if raw:
        cfg.update(json.loads(raw))
    return SimpleNamespace(**cfg)


args = get_training_config()
max_iter=args.max_iter
gap_tolerance=args.gap_tolerance
resume=args.resume
resume_from=args.resume_from
final_simulation_only=args.final_simulation_only
os.makedirs('Data', exist_ok=True)
os.makedirs('Model', exist_ok=True)
num_cpu=args.num_cpu
max_epoch = args.max_epoch
NN_choice= args.NN_choice
max_epoch_NN = args.max_epoch_NN
num_hidden=args.num_hidden
wider=args.wider
bf=args.basis_function
window=args.memory_window
initial_policy = args.initial_policy
simplified = args.simplified
patient_flow_timing = args.patient_flow_timing
full_share_routing = args.full_share_routing
sparse_decomp = args.sparse_decomp
simulation_qmax = Qmax[0] if args.simulation_qmax is None else int(args.simulation_qmax)
decomp_qmax = Qmax[0] if args.decomp_qmax is None else int(args.decomp_qmax)
if decomp_qmax != Qmax[0]:
    raise ValueError('PARAM_QMAX must equal decomp_qmax.')

clip_loc = 'out'
clipping_range = args.clip
batch_size = 1000
learning_rate = args.lr
max_epoch_test=100//num_cpu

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

qmax_semantics = ''
if args.simulation_qmax is not None:
    qmax_semantics = '_simq'+str(simulation_qmax)+'_vdq'+str(decomp_qmax)
timing_semantics = (
    "" if patient_flow_timing == "hourly" else "_" + patient_flow_timing
)
routing_semantics = (
    "" if full_share_routing == "two_tier" else "_" + full_share_routing
)
run_semantics = timing_semantics + routing_semantics + qmax_semantics
artifact_model_para = mark_model_para+qmax_semantics
mark_model=str(num_pool)+'pool_of{}{}'.format(phi[0],phi[1])+'_'+initial_policy+'_8epoch_'+NN_choice+'_NNepoch_'+str(max_epoch_NN)+'_'+str(num_hidden)+'layer_'+str(wider)+'wider_'+mark_basis+'_'+str(max_epoch*num_cpu/1000)+'kdays'+mark_norm+mark_hard+'_storewindow_'+str(window)+run_semantics+'_'+mark_model_para
mark_data=str(num_pool)+'pool_of'+str(phi)+'_'+initial_policy+'_8epoch'+NN_choice+'_NNepoch_'+str(max_epoch_NN)+'_'+str(num_hidden)+'layer_'+str(wider)+'wider_'+mark_basis+'_'+str(max_epoch*num_cpu/1000)+'kdays_clip'+str(clipping_range)+mark_norm+mark_hard+clip_loc+mark_simp+'_storewindow_'+str(window)+run_semantics+'_'+mark_model_para
if args.run_tag:
    safe_run_tag = ''.join(c for c in args.run_tag if c.isalnum() or c in ('-', '_'))
    if safe_run_tag != args.run_tag:
        raise ValueError('run_tag may contain only letters, digits, hyphens, and underscores.')
    mark_model += '_' + safe_run_tag
    mark_data += '_' + safe_run_tag



initial_para_NN = True
onehot=True
gradient_clip=True
num_neural_hidden_base=int(np.floor(np.sqrt(3*num_pool*num_pool)))

if NN_choice[0]=='1':
    NN_input_col = ['Q'+str(i) for i in range(1,num_pool+1)]+['Z'+str(i) for i in range(1,num_pool+1)]+['Y'+str(i) for i in range(1,num_pool+1)]+['epoch']
    hidden_layers =  [wider*num_neural_hidden_base]*num_hidden

    ppo = PPO(NN_input_col,hidden_layers,batch_size,learning_rate,clipping_range,max_epoch_NN,initial_para_NN,simplified = simplified,clip_loc = clip_loc,mark=mark_model, NN_choice=NN_choice,gradient_clip=gradient_clip,onehot=onehot)
    ppos=[ppo]
elif NN_choice[0]=='2':
    NN_input_col = ['Q'+str(i) for i in range(1,num_pool+1)]+['Z'+str(i) for i in range(1,num_pool+1)]+['Y'+str(i) for i in range(1,num_pool+1)]
    hidden_layers =  [wider*num_neural_hidden_base]*num_hidden
    ppo = PPO(NN_input_col,hidden_layers,batch_size,learning_rate,clipping_range,max_epoch_NN,initial_para_NN,simplified = simplified,clip_loc = clip_loc,mark=mark_model,NN_choice=NN_choice,gradient_clip=gradient_clip,onehot=onehot)
    ppos=[ppo]
elif NN_choice[0]=='3':
    NN_input_col = ['Q'+str(i) for i in range(1,num_pool+1)]+['Z'+str(i) for i in range(1,num_pool+1)]+['Y'+str(i) for i in range(1,num_pool+1)]
    NN_input_col0 = ['Q'+str(i) for i in range(1,num_pool+1)]+['Z'+str(i) for i in range(1,num_pool+1)]
    hidden_layers0 =  [wider*num_neural_hidden_base]*num_hidden
    hidden_layers =  [wider*num_neural_hidden_base]*num_hidden
    
    ppo0 = PPO(NN_input_col0,hidden_layers0,batch_size,learning_rate,clipping_range,max_epoch_NN,initial_para_NN,simplified = simplified,clip_loc = clip_loc,mark=mark_model, NN_choice=NN_choice,gradient_clip=gradient_clip)
    ppos=[ppo0]
    ppos=ppos+[PPO(NN_input_col,hidden_layers,batch_size,learning_rate,clipping_range,max_epoch_NN,initial_para_NN,simplified = simplified,clip_loc = clip_loc,mark=mark_model, NN_choice=NN_choice,gradient_clip=gradient_clip) for e in range(1,num_epoch)]

    


policy_network_infos=[ppo.get_policy_network_info() for ppo in ppos]
record_decomp = bf == 'Vd'
S = Simulation_merged(num_cpu,max_epoch,simplified = simplified, truncated=simulation_qmax, ppos=policy_network_infos, record_decomp=record_decomp, patient_flow_timing=patient_flow_timing, full_share_routing=full_share_routing, sparse_decomp=sparse_decomp)

num_sample=100
P=LSTD(basis_function_LSTD,window)

costs=[]
truncation_rejections=[]
LSTD_models=[]
losses=[]


def _save_resume_state(path, completed_iteration, weights, next_initials):
    """Atomically save everything needed to start the next PPO iteration."""
    payload = {
        'completed_iteration': np.array(completed_iteration, dtype=np.int64),
        'weights': np.array(weights, dtype=object),
        'par_pre': np.array([p.par_pre for p in ppos], dtype=object),
        'next_initials': np.array(next_initials, dtype=object),
        'costs': np.array(costs, dtype=object),
        'truncation_rejections': np.array(truncation_rejections, dtype=np.int64),
        'LSTD_models': np.array(LSTD_models, dtype=object),
        'losses': np.array(losses, dtype=object),
        'run_signature': np.array(resume_signature),
    }
    temporary = path + '.tmp'
    with open(temporary, 'wb') as handle:
        np.savez(handle, **payload)
    os.replace(temporary, path)


resume_path = os.path.join('Data', mark_data + '.resume.npz')
signature_config = vars(args).copy()
signature_config.pop('max_iter', None)  # extending this target is the purpose of resume
signature_config.pop('gap_tolerance', None)  # execution control, not a model setting
signature_config.pop('resume', None)
signature_config.pop('resume_from', None)
signature_config.pop('resume_allow_optimizer_change', None)
signature_config.pop('run_tag', None)
signature_config.pop('final_simulation_only', None)  # execution control, not a model setting
if args.simulation_qmax is None:  # preserve compatibility with legacy --qmax runs
    signature_config.pop('simulation_qmax', None)
    signature_config.pop('decomp_qmax', None)
resume_signature = json.dumps({
    'mark_data': mark_data,
    'pool': num_pool,
    'qmax': [int(value) for value in Qmax],
    'training': signature_config,
}, sort_keys=True)
start_iteration = 0

if resume or resume_from:
    source_resume_path = resume_from or resume_path
    if not os.path.exists(source_resume_path):
        raise FileNotFoundError('No resume state: ' + source_resume_path)
    saved = np.load(source_resume_path, allow_pickle=True)
    saved_signature_text = str(saved['run_signature'].item())
    if resume_from:
        saved_signature = json.loads(saved_signature_text)
        current_signature = json.loads(resume_signature)
        saved_training = saved_signature['training'].copy()
        current_training = current_signature['training'].copy()
        for key in ('max_epoch', 'num_cpu'):
            saved_training.pop(key, None)
            current_training.pop(key, None)
        if args.resume_allow_optimizer_change:
            changed_optimizer = {
                key: (saved_training.get(key), current_training.get(key))
                for key in ('clip', 'max_epoch_NN')
                if saved_training.get(key) != current_training.get(key)
            }
            for key in ('clip', 'max_epoch_NN'):
                saved_training.pop(key, None)
                current_training.pop(key, None)
            if not changed_optimizer:
                raise ValueError(
                    'resume_allow_optimizer_change requested, but clip and max_epoch_NN are unchanged.'
                )
            print('optimizer branch changes:', changed_optimizer)
        if (saved_signature['pool'] != current_signature['pool'] or
                saved_signature['qmax'] != current_signature['qmax'] or
                saved_training != current_training):
            raise ValueError('resume_from scientific settings do not match this run.')
        print('loading compatible checkpoint with a new actor/day split:', source_resume_path)
    elif saved_signature_text != resume_signature:
        raise ValueError('Resume state does not match this run configuration.')
    completed_iteration = int(saved['completed_iteration'])
    weights = list(saved['weights'])
    ni = list(saved['next_initials'])
    costs = list(saved['costs'])
    truncation_rejections = list(saved['truncation_rejections'].astype(int))
    LSTD_models = list(saved['LSTD_models'])
    losses = list(saved['losses'])
    saved_par_pre = list(saved['par_pre'])
    if len(saved_par_pre) != len(ppos):
        raise ValueError('Resume policy count does not match the current configuration.')
    for policy, parameters in zip(ppos, saved_par_pre):
        policy.par_pre = list(parameters)
    start_iteration = completed_iteration + 1
    print('resuming after iteration', completed_iteration, 'at iteration', start_iteration)



if not (resume or resume_from):
    # simulation_iter0
    initial_simulation_start = time.time()
    S.simulator(initial_policy)
    print('timing initial simulation minutes', (time.time() - initial_simulation_start) / 60)
    ni=S.next_initials
    print('average cost',np.mean(S.costs)*num_epoch)
    print('truncation rejections', S.truncation_rejections)
    costs=[S.costs]
    truncation_rejections=[S.truncation_rejections]

    np.savez('Data/{}pool_of{}{}_states_infs_'.format(num_pool,phi[0],phi[1])+initial_policy+'_'+artifact_model_para,costs = S.costs, states_hour = S.states_hour, post_states_hour = S.post_states_hour, overflow_in_system=S.overflow_in_system, patient = S.patients)
    initial_costs = S.costs.copy()
    initial_states_hour = S.states_hour.copy()
    initial_queue = S.patients.copy()


Need_test=False
if max_epoch<max_epoch_test:
    if resume or resume_from:
        raise ValueError('Resume is not supported with the auxiliary test-rollout branch.')
    Need_test=True
    costs_test_it=S.costs.copy()
    if max_epoch_test//max_epoch<=5:
        for it_test in range(max_epoch_test//max_epoch-1):
            S.simulator(initial_policy,initial_states=ni)
            ni=S.next_initials
            costs_test_it=costs_test_it+S.costs
        costs_test=[costs_test_it]
    else:
        S_test=Simulation_merged(num_cpu,max_epoch_test,simplified = simplified,truncated=simulation_qmax,ppos=policy_network_infos, patient_flow_timing=patient_flow_timing, full_share_routing=full_share_routing, sparse_decomp=sparse_decomp)
        S_test.simulator(initial_policy,initial_states=ni)  
        costs_test=[S_test.costs]
    print('average cost',np.mean(S.costs)*num_epoch)
    

iteration_numbers = (
    range(start_iteration, max_iter)
    if max_iter is not None
    else itertools.count(start_iteration)
)
for it in iteration_numbers:
    start=time.time()
    stop_after_iteration = False
    
    #simulation
    if it>0:
        ppo_simulation_start = time.time()
        S.simulator('PPO',weights=weights,initial_states=ni)
        print('timing PPO simulation minutes', (time.time() - ppo_simulation_start) / 60)
        ni=S.next_initials
        truncation_rejections.append(S.truncation_rejections)
        print('truncation rejections', S.truncation_rejections)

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
        for idx in range(num_cpu):
            ww=S.weights[idx]
            for e in range(len(ww)):
                ind=0
                for c in ww[e].keys():
                    if abs(ppos[e].par_pre[ind]-ww[e][c]).sum()>10e-6:
                        print('Warning: parameters in simulation and traning not match')
                    ind+=1

        if final_simulation_only and it == max_iter - 1:
            evaluation_path = os.path.join(
                'Data', mark_data + '_evaluation_iter_' + str(it) + '.npz'
            )
            np.savez(
                evaluation_path,
                costs=S.costs,
                truncation_rejections=np.array(S.truncation_rejections),
                evaluated_iteration=np.array(it),
                policy_checkpoint_iteration=np.array(it - 1),
            )
            np.savez(
                os.path.join('Data', mark_data),
                costs=np.array(costs),
                models=np.array(LSTD_models, dtype=object),
                truncation_rejections=np.array(truncation_rejections),
            )
            print('final simulation-only evaluation saved', evaluation_path)
            break
        
        
    #evaluation
    evaluation_start = time.time()
    P.LSTD_fit(S)
    _,_,hatA=P.predict_hatA()
    hatA_tuned=hatA.copy()
    for epoch in range(num_epoch):
        hatA_tuned[epoch]=hatA_tuned[epoch]-np.mean(hatA_tuned[epoch])
    hatA_all=np.vstack(hatA_tuned).transpose().flatten()
    hatA_all = hatA_all/np.std(hatA_all)
    print('timing LSTD/value estimation minutes', (time.time() - evaluation_start) / 60)

    
    #updation
    training_start = time.time()
    if NN_choice[0]!='3':
        weights=[nn.NN_train(it,S,hatA_all) for nn in ppos]
    else:
        weights=[ppos[e].NN_train(it,S,hatA_all,e) for e in range(num_epoch)]
    print('timing PPO NN training minutes', (time.time() - training_start) / 60)
    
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
        # Optional extra keys for debugging: initial_states_hour, initial_queue, final_states_hour, final_queue
        np.savez('Data/'+mark_data,costs=np.array(costs), models=np.array(LSTD_models,dtype=object), truncation_rejections=np.array(truncation_rejections))
    else:
        np.savez('Data/'+mark_data,costs=costs,cost_test=costs_test,models=LSTD_models,losses=losses,truncation_rejections=np.array(truncation_rejections))
    
    if it>=2 and (np.mean(S.costs)<=np.mean(costs[-3]) and np.mean(S.costs)<=np.mean(costs[-2])):
        np.savez('Data/{}pool_of{}{}_states_infs_ppo_'.format(num_pool,phi[0],phi[1])+artifact_model_para,costs = S.costs, states_hour = S.states_hour, post_states_hour = S.post_states_hour, overflow_in_system=S.overflow_in_system, patient = S.patients)

    
    print('time:',(time.time()-start)/60)
    _save_resume_state(resume_path, it, weights, ni)
    # Policy parameters, fitted LSTD coefficients, costs, and next initial
    # states are safely checkpointed above. Release only the large rollout
    # inputs before starting the next actor generation.
    for policy in ppos:
        policy.release_training_trajectories()
    P.release_iteration_data()
    S.release_training_trajectories()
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
