"""Inpatient overflow discrete-event simulation with optional Ray parallelism and TF1 PPO policies."""
from experiment_config import *
import tensorflow.compat.v1 as tf 
from scipy import stats
import ray
ray.RAY_memory_monitor_refresh_ms=0
from functools import reduce
import operator
import os
import gc
import time
from ray.rllib.utils.tf_utils import TensorFlowVariables
ray.TUNE_MAX_PENDING_TRIALS_PG=10

class Patient:
    """Single patient in queue or ward with overflow metadata."""

    def __init__(self, cls, t):
        """cls: pool index; t: arrival time (hours since simulation start)."""
        # param cls: class of patient
        # param t: arrival epoch of patient (useful if waiting cost varies with waiting time)
        self.source_cls = cls
        self.cls = cls
        self.arrival_time = t
        self.service_time = 0
        self.prefer_of = 0
        self.second_of = 0
        self.departure_time = 999999
        self.cross = 0

    
@ray.remote
class Simulation:
    """One Ray actor holding ward dynamics, optional policy nets, and decomposition stats."""

    def __init__(self,simplified = True,truncated=-1,ppos=[],initials=[None]*num_epoch, record_decomp=False,
                 patient_flow_timing="hourly", full_share_routing="two_tier", sparse_decomp=False,
                 retain_training_trajectories=True, retain_hourly_trajectories=False,
                 seed_offset=0, cost_only=False):
        # param max_step / horizons are passed to simulator(max_period, ...) per run, not stored here
        # param ppos: policy network metadata list (from PPO.get_policy_network_info()); empty if no PPO in sim
        self.simplified = simplified
        self.truncated = truncated
        self.record_decomp = record_decomp
        self.sparse_decomp = sparse_decomp
        self.retain_training_trajectories = retain_training_trajectories
        self.retain_hourly_trajectories = retain_hourly_trajectories
        self.cost_only = cost_only
        self.vectorized_ppo_inputs = os.environ.get("VECTORIZED_PPO_INPUTS", "1") != "0"
        # Default to the corrected paper-consistent behavior.  The opt-out is
        # retained only for controlled A/B evaluation of historical results.
        self.batch_feasibility_resampling = (
            os.environ.get("BATCH_FEASIBILITY_RESAMPLING", "1") != "0"
        )
        self.report_gap = int(os.environ.get("SIMULATION_REPORT_GAP", "0"))
        if self.report_gap < 0:
            raise ValueError("SIMULATION_REPORT_GAP must be nonnegative")
        random_seed = os.environ.get("SIMULATION_RANDOM_SEED")
        if random_seed is not None:
            # Ray actors inherit the same environment.  Offset a user-supplied
            # base seed so parallel replications are reproducible but are not
            # duplicate trajectories.
            np.random.seed(int(random_seed) + int(seed_offset))
        self._overflow_route_with_stay = overflow_route + np.eye(num_pool)
        self.truncation_rejections = 0
        if patient_flow_timing not in {"hourly", "epoch_end"}:
            raise ValueError("patient_flow_timing must be 'hourly' or 'epoch_end'.")
        self.patient_flow_timing = patient_flow_timing
        if full_share_routing not in {"random", "two_tier"}:
            raise ValueError(
                "full_share_routing must be 'random' or 'two_tier'."
            )
        self.full_share_routing = full_share_routing
        if len(ppos)>0:
            self.NN_choice=ppos[0]['NN_choice']
            
            self.NN_input_cols=[ppo['input_col'] for ppo in ppos]
            
            self.layer_nums = [ppo['layer_nums'] for ppo in ppos]
            self.initial_para_NN = [ppo['initial_para_NN'] for ppo in ppos]
            self.use_batch_norm = [ppo['use_batch_norm'] for ppo in ppos]
            self.entity_embedding=ppos[0]['entity_embedding']
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, ray.get_gpu_ids()))
        config = tf.ConfigProto()
        config.gpu_options.allow_growth = True
        config.allow_soft_placement=True
        if len(ppos)==1:
            with tf.device('/GPU'):
                self.g = tf.Graph()
                with self.g.as_default():
                    self.input_x,self.input_process_matrix,self.new_action=self.__define_NN(initials[0],0)
                    self.sess = tf.Session(graph=self.g,config=config)
                    self.variables = TensorFlowVariables(self.new_action, self.sess)
                    self.init = tf.global_variables_initializer()
                    self.sess.run(self.init)

        elif len(ppos)>1:
            with tf.device('/GPU'):
                self.gs = [tf.Graph() for i in range(num_epoch)]
                self.sessions=[]
                self.input_xs=[]
                self.input_process_matrixs=[]
                self.new_actions=[]
                self.variables_all=[]
                for i in range(num_epoch):
                    with self.gs[i].as_default():
                        input_x,input_process_matrix,new_action=self.__define_NN(initials[i],i)
                        self.input_xs.append(input_x)
                        self.input_process_matrixs.append(input_process_matrix)
                        self.new_actions.append(new_action)
                        self.sessions.append(tf.Session(graph=self.gs[i],config=config))
                        self.variables_all.append(TensorFlowVariables(self.new_actions[i], self.sessions[i]))
                        init = tf.global_variables_initializer()
                        self.sessions[i].run(init)
                   
    
    def simulator(self,max_period,policy,ql=0,LSTD = None, action=None,initial_state=None,num_samples=1000):
        """Simulate ``max_period`` days; attach LSTD models for policy-iteration policies if needed."""
        # param max_period: number of days to simulate
        # param policy: e.g. 'no share', 'full share', 'empirical', 'deterministic policy iteration', 'PPO', ...
        # param LSTD: fitted LSTD object; required for deterministic / randomized policy iteration
        # param action: fixed action table when policy == 'deterministic action'
        # param initial_state: dict from previous next_initial for warm start (optional)
        # param num_samples: rollouts for deterministic policy iteration helper (see deterministic())
        self.max_period = max_period
        self.policy = policy
        self.ql=ql
        self.truncation_rejections = 0
        if LSTD!=None:
            self.LSTD_model = LSTD.LSTD_model
            self.basis_function_LSTD = LSTD.basis_function_LSTD
        
        # X: patients in system [num_pool]; Q: in queue; Z: in ward; patients_in_queue: arrival order
        if initial_state==None:
            initial_X=np.zeros(num_pool,dtype=int)
            initial_Y=np.zeros(num_pool)
            initial_hour=0
            initial_queue=np.array([])
            initial_to_go=np.array([])
            initial_wards=np.array([])
        else:
            initial_X=initial_state['initial_X']
            initial_Y=initial_state['initial_Y']
            initial_queue=initial_state['initial_queue']
            for q in initial_queue:
                q.arrival_time = 0
                q.service_time = 0
            initial_wards=initial_state['initial_wards']
            for q in initial_wards:
                q.arrival_time = q.arrival_time-q.service_time
                q.service_time = 0
            
            initial_hour=initial_state['initial_hour']
            initial_to_go=initial_state['initial_to_go']
        self.X = initial_X.copy()
        
        self.Q = np.maximum(self.X-N,0)
        self.Z = np.minimum(self.X,N)
        self.Y = initial_Y
        self.epoch = 0
        self.hour_=initial_hour
        self.patients_in_queue = initial_queue   #According to our choice of initial state, there is no patients in queue
        self.patients_to_be_discharged = initial_to_go
        self.patients_in_wards = initial_wards
        num_patients = np.maximum(self.X-np.array(N),0).sum()
        assert num_patients == len(self.patients_in_queue), 'initial, queue not match: q={}, len_patients_list = {}'.format(self.time, self.hour_,num_patients, len(self.patients_in_queue))
        
        # Under each policy: __TD fills costs, states, post_states, micro_* lists, probs; record_decomp optional
        if self.policy == 'deterministic policy iteration':
            self.D = deterministic(self.basis_function_LSTD,num_samples)
        elif self.policy == 'randomized policy iteration':
            self.R = randomized(self.basis_function_LSTD)
        elif self.policy=='deterministic action':
            self.action=action
        self.__TD()
            
        return self.next_initial
  
  

    def __define_NN(self,initial,idx=0):
        """Build TF graph slice for simulator policy network (matches ``PPO`` architecture)."""
        # idx: which PPO head when len(ppos)>1 (per-day network, NN_choice '3')
        input_x = tf.placeholder(tf.float32, shape=[None, self.layer_nums[idx][0]], name='input_x')
        if self.NN_choice in ['1','3']:
            input_process_matrix = tf.placeholder(tf.float32, shape=[None, num_pool**2], name='input_process_matrix')
        elif self.NN_choice =='2':
            input_process_matrix = tf.placeholder(tf.float32, shape=[None, num_pool**2*num_epoch], name='input_process_matrix')
        is_training = tf.placeholder(tf.bool, name="is_training")
        with tf.variable_scope("predict"):
            output = input_x
            if self.entity_embedding!=None:######################
                if initial==None:
                    embedding_weights= tf.Variable(tf.random_normal([num_epoch, self.entity_embedding], stddev=0.1)*tf.sqrt(tf.divide(2,num_epoch)), name='weight_embedding')
                else:
                    embedding_weights = tf.Variable(initial[0],name='weight_embedding',dtype='float32')
                epoch_output=tf.matmul(tf.cast(output[:,-num_epoch:],tf.float32),embedding_weights)
                output=tf.concat([output[:,:-num_epoch],epoch_output],axis=1)
                layer_num=self.layer_nums[idx][1:]
                ind=1 
            else:
                layer_num=self.layer_nums[idx]
                ind=0
            
            
            for i in range(1,len(layer_num)):
                pre_layer=layer_num[i-1]
                hidden = layer_num[i]
                if initial==None:
                    output_weights = tf.Variable(tf.random_normal([pre_layer, hidden], stddev=0.1)*tf.cast(tf.sqrt(tf.divide(2,pre_layer)),tf.float32),dtype='float32',name='weight{}'.format(i),use_resource=False)
                    output_bias = tf.Variable(tf.random_normal([hidden], stddev=0.1),name='bias{}'.format(i),dtype='float32',use_resource=False)
                else:
                    output_weights = tf.Variable(initial[ind],name='weight{}'.format(i),dtype='float32',use_resource=False)
                    output_bias = tf.Variable(initial[ind+1],name='bias{}'.format(i),dtype='float32',use_resource=False)
                    ind=ind+2 
                                              
                if not self.use_batch_norm[idx]:
                    output = tf.nn.bias_add(tf.matmul(tf.cast(output,tf.float32), output_weights), output_bias)
                else:
                    linear_output =tf.matmul(tf.cast(output,tf.float32), output_weights)
                    output = tf.layers.batch_normalization(linear_output, training=is_training)
                if i<len(layer_num)-1:
                    output = tf.nn.relu(output)

            
            output = tf.exp(-output)
            output = tf.multiply(tf.cast(output,tf.float32), tf.cast(input_process_matrix, tf.float32))
            output = tf.reshape(output,[-1,num_pool])
            new_action = tf.cast(tf.divide(output,tf.reshape(tf.reduce_sum(output,1),[-1,1]), name="new_action"),tf.float32)
            #action shape: [num state*num_pool, num_pool]
            return input_x,input_process_matrix,new_action
        

            

    def __arrival_hourly(self,t):
        #param t: current epoch
        rate = sum(arrival_rate_hour[:,t])   #arrival rate for all kings of patients
        probs = arrival_rate_hour[:,t]/rate  # probability for the class of the arriving patient
        time=stats.expon.rvs(scale=1/rate)
        while time<=1:
            time+=stats.expon.rvs(scale=1/rate)
            patient_cls = np.random.choice(np.arange(num_pool).astype(int),p=probs)
            if self.truncated==-1:
                patient = Patient(patient_cls,self.time*24+t)
                self.patients_in_queue = np.append(self.patients_in_queue,patient)
                self.Q[patient.cls]+=1
                self.X[patient.cls]+=1
            elif self.truncated >0 and self.X[patient_cls]<N[patient_cls]+self.truncated:
                patient = Patient(patient_cls,self.time*24+t)
                self.patients_in_queue = np.append(self.patients_in_queue,patient)
                self.Q[patient.cls]+=1
                self.X[patient.cls]+=1
            elif self.truncated >0 and self.X[patient_cls]>=N[patient_cls]+self.truncated:
                self.truncation_rejections += 1
                continue
            else:
                assert False,'No such circumstances'
        

    def __departure_daily(self):
        num_departure = np.random.binomial(self.Z,mu)
        self.Y = (self.Y + num_departure)

        ind = 0
        while ind<self.patients_in_wards.size and num_departure.sum()>0:
            patient = self.patients_in_wards[ind]
            if num_departure[patient.cls]>0:
                self.patients_in_wards = np.delete(self.patients_in_wards,ind)

                patient.departure_time = 24*self.time+np.random.choice(np.arange(24),p=departure_prob_hour[patient.cls])
                
                self.patients_to_be_discharged = np.append(self.patients_to_be_discharged,patient)
                num_departure[patient.cls]-=1
            else:
                ind+=1


    def __departure_hourly(self,t):
        departure_time = np.array([patient.departure_time%24 for patient in self.patients_to_be_discharged])
        
        departure_ind = np.where(departure_time<=t)[0]
        patients_to_depart = self.patients_to_be_discharged[departure_ind]
        p_cls = np.array([p.cls for p in patients_to_depart])
        for p in patients_to_depart:
            ### record each patient infos
            
            if not self.cost_only:
                self.patients.append([p.source_cls, p.cls, p.arrival_time, p.service_time, p.departure_time, p.prefer_of, p.second_of, p.cross])
        for pool in range(num_pool):
            self.Y[pool] = self.Y[pool]-len(p_cls[p_cls==pool])
            self.Z[pool] = self.Z[pool]-len(p_cls[p_cls==pool])
            self.X[pool] = self.X[pool]-len(p_cls[p_cls==pool])
        self.patients_to_be_discharged = np.delete(self.patients_to_be_discharged,departure_ind)

    def __primary_assignment(self):
        #assign as many as possible patients to their primary wards
        ind=0
        while ind<self.patients_in_queue.size and((self.Z<N).any()):
            patient = self.patients_in_queue[ind]
            patient_cls = patient.cls
            if self.Z[patient_cls]<N[patient_cls]:
                self.Q[patient_cls]-=1
                self.Z[patient_cls]+=1
                patient.service_time = 24*self.time+self.hour_
                self.patients_in_wards = np.append(self.patients_in_wards,patient)
                self.patients_in_queue = np.delete(self.patients_in_queue,ind)
            else:
                ind+=1
            
    def __no_share(self):
        num_patients = int(np.sum(self.Q))

        if self.simplified:
            micro_state = tuple(self.X)
        else:
            micro_state = tuple(self.X) + tuple(self.Y) + (
                int(self.hour_ / (24 / num_epoch)),
            )
        micro_states = [micro_state] * num_patients
        micro_patients_cls = [patient.cls for patient in self.patients_in_queue]
        micro_actions = micro_patients_cls.copy()
        
        prob = [1]*num_patients
        cost = np.sum(np.array(h)*self.Q)
        return cost,micro_states,micro_actions,micro_patients_cls,prob,np.eye(num_pool).ravel()

    def __atomic_overflow(self, patient_ind, target_cls):
        
        patient = self.patients_in_queue[patient_ind]
        assert self.Z[target_cls]<N[target_cls],'overflow from {} to pool {} full'.format(patient.cls, target_cls)
        source_cls = patient.cls
        if target_cls in preferred[source_cls]:
            patient.prefer_of = 1
        elif target_cls in secondary[source_cls]:
            patient.second_of = 1
        elif num_pool>=10 and target_cls in preferred_cross[source_cls]:
            patient.prefer_of = 1
            patient.cross=1
        elif num_pool>=10 and target_cls in secondary_cross[source_cls]:
            patient.second_of = 1
            patient.cross=1
        else:
            AssertionError('Not an overflow')
        self.Q[source_cls]-=1
        self.Z[target_cls]+=1
        self.X = self.Q+self.Z
        patient.cls=target_cls
        patient.service_time = self.time*24+self.hour_
        self.patients_in_wards=np.append(self.patients_in_wards,patient)
        self.patients_in_queue = np.delete(self.patients_in_queue,patient_ind)


    def __full_share(self):
        #baseline policy: situayion1:if preferred ward available, transferred to preferred ward
        #                 situation2:elif secondary wards available, choose randomly among them secondary wards
        #                 situation3:else wait in queue
        #return cost: current cost = holding cost + overflow cost 
        micro_actions = []      
        micro_states = []
        micro_patients_cls = []

        ind = 0
        prob = []
        overflow = np.zeros([num_pool,num_pool])
        available = np.eye(num_pool)
        for i in range(num_pool):
             for j in range(num_pool):
                if self.X[i]>N[i] and self.X[j]<N[j]:
                    available[i,j]=1
        process_matrix = available*(overflow_route+np.eye(num_pool))
        action_prob=process_matrix/(process_matrix.sum(1)).reshape([-1,1])
        
        while ind<self.patients_in_queue.size and ((self.Z<N).any()):
            patient = self.patients_in_queue[ind]
            micro_patients_cls.append(patient.cls)
            pref = preferred[patient.cls]
            sec = secondary[patient.cls]
            if num_pool >= 10:
                # Some legacy configurations (notably 20-pool) already fold
                # cross-group benchmark routes into preferred/secondary.
                pref_cross = globals().get('preferred_cross', [[]] * num_pool)[patient.cls]
                sec_cross = globals().get('secondary_cross', [[]] * num_pool)[patient.cls]
            if self.simplified:
                micro_states.append(tuple(self.X))
            else:
                micro_states.append(
                    tuple(self.X) + tuple(self.Y)
                    + (int(self.hour_ / (24 / num_epoch)),)
                )
            if self.full_share_routing == "two_tier":
                # The paper describes only two routing tiers: first try any
                # preferred overflow ward, then randomly choose among all
                # remaining (secondary) feasible wards.  The 20-pool config
                # stores preferred routes in four relationship-specific lists.
                preferred_choices = list(pref)
                for route_name in (
                    'preferred_cross_class',
                    'preferred_cross_hospital',
                    'preferred_cross_hospital_class',
                ):
                    preferred_choices += list(
                        globals().get(route_name, [[]] * num_pool)[patient.cls]
                    )
                preferred_choices = np.unique(np.asarray(preferred_choices, dtype=int))
                all_routes = np.flatnonzero(overflow_route[patient.cls])
                secondary_choices = np.setdiff1d(
                    all_routes, preferred_choices, assume_unique=False
                )
                available_preferred = preferred_choices[
                    self.Z[preferred_choices] < N[preferred_choices]
                ]
                available_secondary = secondary_choices[
                    self.Z[secondary_choices] < N[secondary_choices]
                ]
                if len(available_preferred) > 0 and self.Q[patient.cls] > self.ql:
                    choice = np.random.choice(available_preferred)
                elif len(available_secondary) > 0 and self.Q[patient.cls] > self.ql:
                    choice = np.random.choice(available_secondary)
                else:
                    choice = patient.cls
            else:  # random
                all_choices = list(pref) + list(sec)
                if num_pool >= 10:
                    all_choices += list(pref_cross) + list(sec_cross)
                all_choices = np.asarray(all_choices, dtype=int)
                available_choices = all_choices[self.Z[all_choices] < N[all_choices]]
                if len(available_choices) > 0 and self.Q[patient.cls] > self.ql:
                    choice = np.random.choice(available_choices)
                else:
                    choice = patient.cls
            if choice != patient.cls:
                overflow[patient.cls,choice] += 1
                self.__atomic_overflow(ind, choice)
                prob.append(1)
            else:
                #situation 3
                ind+=1
                prob.append(1)
            micro_actions.append(choice)
        cost = np.sum(np.array(h)*self.Q)+np.sum(overflow*overflow_cost)
        h_cost=np.sum(np.array(h)*self.Q)
        of_cost=np.sum(overflow*overflow_cost)
        return cost,micro_states,micro_actions,micro_patients_cls,prob,action_prob.ravel()
    
    def __deterministic_policy_iteration(self):
        #the prob of this cannot be used in simlified micro ppo
        current_state=tuple(self.X)+tuple(self.Y)+(int(self.hour_/(24/num_epoch)),)
        of =  self.D.min_action(current_state,self.LSTD_model)
        
        decrease=of.sum(1)
        cost = (overflow_cost*of).sum()
        micro_actions = []      
        micro_states = []
        micro_patients_cls = []

        ind = 0
        prob = 1
        while ind<self.patients_in_queue.size and decrease.sum()>0:
            micro_states.append(tuple(self.X)+tuple(self.Y)+(int(self.hour_/(24/num_epoch)),))
            patient = self.patients_in_queue[ind]
            micro_patients_cls.append(patient.cls)
            if decrease[patient.cls]>0:
                decrease[patient.cls]-=1
                avail_of = of[patient.cls,:]
                avail_of = np.argwhere(avail_of>0).flatten()
                choice = np.random.choice(avail_of)
                prob*=1/len(avail_of)
                of[patient.cls,choice]-=1
                self.__atomic_overflow(ind, choice)
                prob.append(1)
            else:
                choice = patient.cls
                ind+=1
                prob.append(1)
            micro_actions.append(choice)
        cost=cost+np.sum(self.Q*h)
        return cost,micro_states,micro_actions,micro_patients_cls,prob


    def __deterministic_policy(self,action):
        #the prob of this cannot be used in simlified micro ppo
    
        of=action
        decrease=of.sum(1)
        
        cost = (overflow_cost*of).sum()
        micro_actions = []      
        micro_states = []
        micro_patients_cls = []

        ind = 0
        probs = []
        while ind<self.patients_in_queue.size and decrease.sum()>0:
            micro_states.append(tuple(self.X)+tuple(self.Y)+(int(self.hour_/(24/num_epoch)),))
            patient = self.patients_in_queue[ind]
            micro_patients_cls.append(patient.cls)
            prob=1
            if decrease[patient.cls]>0:
                decrease[patient.cls]-=1
                avail_of = of[patient.cls,:]
                avail_of = np.argwhere(avail_of>0).flatten()
                choice = np.random.choice(avail_of)
                prob*=1/len(avail_of)
                of[patient.cls,choice]-=1
                self.__atomic_overflow(ind, choice)
                probs.append(prob)
            else:
                choice = patient.cls
                ind+=1
                probs.append(1)
            micro_actions.append(choice)
        cost=cost+np.sum(self.Q*h)
        action_prob=of/(of.sum(1)+1e-8)
        return cost,micro_states,micro_actions,micro_patients_cls,probs,action_prob.ravel()

    
    def __myopic_policy(self):
        #the prob of this cannot be used in simlified micro ppo
        def obtain_state_action_function(X,overflow):
            Q=np.maximum(0,X-N)
            Z = np.minimum(N,X)
            cost = np.sum(Q*h)+(overflow_cost*overflow).sum()
            return cost
           
        def obtain_myopic_action(X_origin):
            #go through all possible combination of overflows and obtain the one minimize the state-action function
            min_value = 99999999E+20
            min_of = np.zeros([5,5])
            def greedy_policy(X_origin,pool,overflow,min_value,min_of):
                #recursion to go through all possibilities
                if pool == num_pool:
                    value = obtain_state_action_function(X_origin,overflow)
                    if value<min_value:
                        return value,overflow.copy()
                    else:
                        return min_value,min_of
                queue_pool = np.maximum(0,X_origin-N)[pool]
                Z = np.minimum(N,X_origin)
                avail_Z = np.maximum(0,N-Z)
                avail_overflow = overflow_route[pool,:]*avail_Z
                avail_route = np.where(overflow_route[pool,:]>0)[0]

                #each class only have 3 valid overflow routes.
                for num1 in range(int(min(queue_pool,avail_overflow[avail_route[0]]))+1):
                    for num2 in range(int(min(queue_pool-num1,avail_overflow[avail_route[1]]))+1):
                        for num3 in range(int(min(queue_pool-num1-num2,avail_overflow[avail_route[2]]))+1):
                            overflow[pool,avail_route[0]]=num1
                            overflow[pool,avail_route[1]]=num2
                            overflow[pool,avail_route[2]]=num3
                            X=X_origin.copy()
                            X[pool]=X[pool]-(num1+num2+num3)
                            X[avail_route[0]] = X[avail_route[0]]+num1
                            X[avail_route[1]] = X[avail_route[1]]+num2
                            X[avail_route[2]] = X[avail_route[2]]+num3
                            min_value,min_of = greedy_policy(X,pool+1,overflow,min_value,min_of)
                return min_value,min_of
            
            min_value,min_of=greedy_policy(X_origin,0,np.zeros([5,5]),min_value,min_of)
            return min_of
        
        of = obtain_myopic_action(self.X)
        decrease=of.sum(1)
        cost = (overflow_cost*of).sum()
        micro_actions = []      
        micro_states = []
        micro_patients_cls = []

        ind = 0
        prob = 1
        while ind<self.patients_in_queue.size and decrease.sum()>0:
            micro_states.append(tuple(self.X)+tuple(self.Y)+(int(self.hour_/(24/num_epoch)),))
            patient = self.patients_in_queue[ind]
            micro_patients_cls.append(patient.cls)
            if decrease[patient.cls]>0:
                decrease[patient.cls]-=1
                avail_of = of[patient.cls,:]
                avail_of = np.argwhere(avail_of>0).flatten()
                choice = np.random.choice(avail_of)
                prob*=1/len(avail_of)
                of[patient.cls,choice]-=1
                self.__atomic_overflow(ind, choice)
                prob.append(1)
            else:
                choice = patient.cls
                ind+=1
                prob.append(1)
            micro_actions.append(choice)
        cost=cost+np.sum(self.Q*h)

        return cost,micro_states,micro_actions,micro_patients_cls,prob
    


    def __action_probabilities(self):
        if self.policy == 'no overflow':
            return np.eye(num_pool)
        if self.policy == 'nearly no overflow':
            # full share for pool1 because it's overloaded
            available = np.eye(num_pool)
            for j in range(num_pool):
                if self.X[0]>N[0] and self.X[j]<N[j]:
                    available[0,j]=1
            process_matrix = available*(overflow_route+np.eye(num_pool))
            return process_matrix/(process_matrix.sum(1)).reshape([-1,1])
        
        
        elif self.policy == 'uniform randomized':
            available = np.eye(num_pool)
            for i in range(num_pool):
                for j in range(num_pool):
                    if self.X[i]>N[i] and self.X[j]<N[j]:
                        available[i,j]=1
            process_matrix = available*(overflow_route+np.eye(num_pool))
            prob=np.array([[0.5,0.5],
                           [0.5,0.5]])
            prob=prob*process_matrix
            
            return prob/(prob.sum(1)).reshape([-1,1])
        
        elif self.policy == 'randomized policy iteration':
            s=tuple(self.X)+tuple(self.Y)+(int(self.hour_/(24/num_epoch)),)
            
            return self.R.predict_optimation(s,self.LSTD_model)
        
        elif self.policy == 'PPO':
            if self.vectorized_ppo_inputs:
                available = np.eye(num_pool)
                available[(self.X > N)[:, None] & (self.X < N)[None, :]] = 1
                process_matrix = (
                    available * self._overflow_route_with_stay
                ).reshape([1, -1])
            else:
                available = np.eye(num_pool)
                for i in range(num_pool):
                    for j in range(num_pool):
                        if self.X[i]>N[i] and self.X[j]<N[j]:
                            available[i,j]=1
                process_matrix = (
                    available * (overflow_route + np.eye(num_pool))
                ).reshape([1, -1])
            
            input_Xs=[]
            for self.NN_input_col in self.NN_input_cols:
                if self.NN_input_col==['X'+str(i) for i in range(1,num_pool+1)]+['Y'+str(i) for i in range(1,num_pool+1)]+['epoch'+str(i) for i in range(1,num_epoch+1)]:
                    epoch_info=[0]*num_epoch
                    epoch_info[int(self.hour_/(24/num_epoch))]=1
                    input_X=list(self.X)+list(self.Y)+epoch_info

                elif self.NN_input_col==['X'+str(i) for i in range(1,num_pool+1)]+['Y'+str(i) for i in range(1,num_pool+1)]:
                    input_X=list(self.X)+list(self.Y)
                    process_matrix=np.tile(process_matrix,[1,num_epoch])
                elif self.NN_input_col==['Q'+str(i) for i in range(1,num_pool+1)]+['Z'+str(i) for i in range(1,num_pool+1)]+['Y'+str(i) for i in range(1,num_pool+1)]:
                    if self.vectorized_ppo_inputs:
                        input_X = np.concatenate((self.Q, self.Z, self.Y))
                    else:
                        input_X = np.append(np.append(self.Q,self.Z),self.Y)
                    
                elif self.NN_input_col==['Q'+str(i) for i in range(1,num_pool+1)]+['Z'+str(i) for i in range(1,num_pool+1)]+['Y'+str(i) for i in range(1,num_pool+1)]+['epoch'+str(i) for i in range(1,num_epoch+1)]:
                    epoch_info=[0]*num_epoch
                    epoch_info[int(self.hour_/(24/num_epoch))]=1
                    input_X = list(self.Q)+list(self.Z)+list(self.Y)+epoch_info
                elif self.NN_input_col==['Q'+str(i) for i in range(1,num_pool+1)]+['Z'+str(i) for i in range(1,num_pool+1)]:
                    input_X = list(self.Q)+list(self.Z)
                input_X=np.array(input_X).reshape(1,-1)
                input_Xs.append(input_X)
            
            epoch=int(self.hour_/(24/num_epoch))
            if self.NN_choice=='2':
                process_matrix=np.tile(process_matrix,[1,num_epoch])
                feed_dict = {
                    self.input_x:input_Xs[0] ,
                    self.input_process_matrix: process_matrix
                }
                actions = self.sess.run(self.new_action,feed_dict)
            elif self.NN_choice=='1':
                feed_dict = {
                    self.input_x:input_Xs[0],
                    self.input_process_matrix: process_matrix
                }
                actions = self.sess.run(self.new_action,feed_dict)
            elif self.NN_choice=='3':
                    with self.sessions[epoch].as_default():
                        with self.sessions[epoch].graph.as_default(): 
                            feed_dict = {
                                self.input_xs[epoch]:input_Xs[epoch] ,
                                self.input_process_matrixs[epoch]: process_matrix
                            }
                            actions = self.sessions[epoch].run(self.new_actions[epoch],feed_dict)
            if len(actions)==num_pool:
                return actions
            else:
                return actions[(epoch)*num_pool:(epoch+1)*num_pool,:]


    def __micro_process(self):
        probs_all = self.__action_probabilities()

        num_patients = int(sum(self.Q))
        assert num_patients == int(np.maximum(self.X-N, 0).sum(0)), 'day{}hour{}, queue not match X:'.format(self.time, self.hour_)+str(self.Q)+str(self.X)
        
        assert num_patients == len(self.patients_in_queue), 'day{}hour{}, queue not match: q={}, len_patients_list = {}'.format(self.time, self.hour_,num_patients, len(self.patients_in_queue))
        
        of = np.zeros([num_pool,num_pool])
        micro_actions = []      
        micro_states = []
        micro_patients_cls = []
        
        ind = 0
        prob = []
        for i in range(num_patients):
            patient = self.patients_in_queue[ind]
            micro_patients_cls.append(patient.cls)
            if self.simplified == False:
                probs_all = self.__action_probabilities()

            probs = np.asarray(probs_all[patient.cls, :], dtype=float).copy()
            if self.batch_feasibility_resampling:
                # In simplified/batched simulation the NN is evaluated once
                # per overflow epoch, but each atomic assignment changes
                # destination availability. Masking and renormalizing here is
                # exactly the distribution produced by rejection-resampling
                # from the fixed PPO probabilities until a feasible action is
                # drawn.
                feasible = (
                    (overflow_route[patient.cls] > 0)
                    & (self.Z < np.asarray(N))
                )
                feasible[patient.cls] = True  # waiting is always feasible
                probs[~feasible] = 0.0
                prob_sum = probs.sum()
                if not np.isfinite(prob_sum) or prob_sum <= 0:
                    # The diagonal action should normally retain positive mass.
                    probs.fill(0.0)
                    probs[patient.cls] = 1.0
                else:
                    probs /= prob_sum
            else:
                # Historical batch behavior used only for A/B comparison:
                # an overflow destination that fills during the batch retains
                # its original probability and a draw to it becomes "stay".
                prob_sum = probs.sum()
                if not np.isfinite(prob_sum) or prob_sum <= 0:
                    probs.fill(0.0)
                    probs[patient.cls] = 1.0
                else:
                    probs /= prob_sum
            action = np.random.choice(
                np.arange(num_pool).astype(int),
                p=probs,
            )
            
            # Simplified PPO never retains or consumes per-patient micro states.
            # Preserve the legacy construction behind the A/B switch only.
            if not self.simplified or not self.vectorized_ppo_inputs:
                micro_states.append(
                    tuple(self.X) + tuple(self.Y)
                    + (int(self.hour_ / (24 / num_epoch)),)
                )
            prob.append(probs[action])
            if action != patient.cls and self.Z[action] < N[action]:
                assert overflow_route[patient.cls][action]>0,'overflow not allowed'
                of[patient.cls,action]+=1
                self.__atomic_overflow(ind, action)
                
            else:
                if self.simplified == False:
                    assert(self.Z[action]>=N[action]),'Ward not available'
                ind+=1
            micro_actions.append(action)
        cost = np.sum(self.Q*h)+(overflow_cost*of).sum()
        return cost,micro_states,micro_actions,micro_patients_cls,prob,probs_all.ravel()
    
    def __micro_policy(self):
        if self.policy == 'full share':
            return self.__full_share()
        elif self.policy == 'no share':
            return self.__no_share()
        elif self.policy == 'empirical':
            if self.hour_//(24/num_epoch) in [0,1,2,7]:
                return self.__full_share()
            else:
                return self.__no_share()
        elif self.policy == 'deterministic policy iteration':
            state=tuple(self.X)+tuple(self.Y)+(int(self.hour_/(24/num_epoch)),)
            return self.__deterministic_policy(self.D.min_action(state,self.LSTD_model))
        elif self.policy == 'midnight':
            if self.hour_//(24/num_epoch)==0:
                return self.__full_share()
            else:
                return self.__no_share()
        elif self.policy == 'myopic':
            return self.__myopic_policy()
        elif self.policy =='noon':
            if self.hour_//(24/num_epoch)==1:
                return self.__full_share()
            else:
                return self.__no_share()
        elif self.policy == 'deterministic action':
            X1,X2=self.X
            if (X1>N[0] and X2<N[1]) or (X1<N[0] and X2>N[1]):
                Y1,Y2=self.Y
                arg=int((X_initial_idx[0][X1]+Y1)*sum(Y_range[1])+X_initial_idx[1][X2]+Y2)
                action=self.action[int(self.hour_%(24/num_epoch)),arg,:]
                action_input=np.zeros([num_pool,num_pool])
                action_input[0,:]=[max(X1-N[0],0)-action[0],action[0]]
                action_input[1,:]=[action[1],max(X2-N[1],0)-action[1]]
                return self.__deterministic_policy(action_input)
            else:
                return self.__full_share()
        else:
            return self.__micro_process()
    
    def __initialize_decomp_elements(self):
        if self.sparse_decomp:
            self.decomp_tran=[{} for _ in range(num_pool)]
        else:
            self.decomp_tran=np.array([np.zeros([int(dims[pool]*num_epoch),dims[pool]]) for pool in range(num_pool)],dtype=object) #transition prob
        # Keep one numeric array per pool. An object ndarray expands into an
        # extra axis when balanced pools happen to have identical dimensions,
        # turning the numeric cells themselves into Python objects.
        self.decomp_prob = [
            np.zeros([int(dims[pool] * num_epoch), num_pool], dtype=float)
            for pool in range(num_pool)
        ]  # outflow rate
        self.decomp_avail = [
            np.zeros([int(dims[pool] * num_epoch), num_pool], dtype=int)
            for pool in range(num_pool)
        ]  # outflow limit

        

    def __record_decomp_elements(self,epoch_current, X_before, Y_before, X_pre, action_prob):
        epoch_before=(epoch_current==0)*num_epoch+epoch_current-1
                    
        # The actual simulation may use a larger queue cap than the Vd state
        # space.  Only the decomposition index is projected to its boundary.
        X_decomp = np.minimum(self.X, np.asarray(N) + np.asarray(Qmax)).astype(int)
        X_before_decomp = np.minimum(X_before, np.asarray(N) + np.asarray(Qmax)).astype(int)
        idx_decomp=[int(sum(Y_range[pool])*epoch_current+X_initial_idx[pool][X_decomp[pool]]+self.Y[pool]) for pool in range(num_pool)]
        idx_decomp_before=[int(sum(Y_range[pool])*epoch_before+X_initial_idx[pool][X_before_decomp[pool]]+Y_before[pool]) for pool in range(num_pool)]
        
        for pool in range(num_pool):
            idx_pool_before=idx_decomp_before[pool]
            idx_pool=idx_decomp[pool]
            transition_key = (idx_pool_before, idx_pool % dims[pool])
            if self.sparse_decomp:
                self.decomp_tran[pool][transition_key] = self.decomp_tran[pool].get(transition_key, 0) + 1
            else:
                self.decomp_tran[pool][transition_key]+=1
            X_pool=X_before[pool]
            if X_pool>N[pool]:
                #flow out
                pp=overflow_route[pool,:]*action_prob.reshape([num_pool,num_pool])[pool,:]
                pp=pp/(sum(pp)+1e-8)
                
                self.decomp_prob[pool][idx_pool,:]+=pp
                
                
                X_toavail=max(0,X_pre[pool]-N[pool])
                avail=overflow_route[pool,:]*np.minimum(X_toavail,np.maximum(0,N-X_pre))
                self.decomp_avail[pool][idx_pool,:]+=avail.astype(int)
    
    def __TD(self):
        """Main daily/hourly time loop: collect costs, states, micro-process data, optional decomposition."""
        self.costs = []
        self.states = []
        self.states_hour = []
        self.post_states_hour=[]
        self.overflow_in_system = []
        self.patients = []
        self.post_states = []
        self.probs = []

        self.micro_states_all = []
        self.micro_actions_all = []
        self.micro_patients_cls_all = []

        
        if self.record_decomp:
            self.__initialize_decomp_elements()

        X_before=self.X.copy()
        Y_before=self.Y.copy()
        X_pre=self.X.copy()
        epoch_current=0
        for self.time in range(self.max_period):
            for self.hour_ in range(24):
                if self.retain_hourly_trajectories:
                    self.states_hour.append(
                        tuple(self.X) + tuple(self.Y) + (epoch_current,)
                    )
                
                if self.hour_%(24/num_epoch)==0:
                    epoch_current=int(self.hour_/(24/num_epoch))
                    if not self.cost_only:
                        self.states.append(tuple(self.X)+tuple(self.Y)+(epoch_current,))
                    
                    X_pre=self.X.copy()
                    
                    cost,micro_states,micro_actions,micro_patients_cls,prob,action_prob= self.__micro_policy()
                    if not self.cost_only:
                        self.post_states.append(tuple(self.X)+tuple(self.Y)+(int(self.hour_/(24/num_epoch)),))
                    self.costs.append(cost) 
                    
                
                    if self.record_decomp:
                        self.__record_decomp_elements(epoch_current, X_before, Y_before, X_pre, action_prob)
                    X_before=self.X.copy()
                    Y_before=self.Y.copy()


                    # Simplified PPO uses the epoch-level state plus the atomic
                    # action/class/probability sequences. It does not consume
                    # per-patient micro states, so do not retain that trajectory.
                    if self.retain_training_trajectories:
                        if not self.simplified:
                            self.micro_states_all.append(micro_states)
                        self.micro_actions_all.append(micro_actions)
                        self.micro_patients_cls_all.append(micro_patients_cls)
                        self.probs.append(prob)
                    if self.hour_==0:
                        self.__departure_daily() 
                                            
                if self.retain_hourly_trajectories:
                    self.post_states_hour.append(
                        tuple(self.X) + tuple(self.Y) + (epoch_current,)
                    )
                if not self.cost_only:
                    count_overflow_in_system = 0
                    for patient in self.patients_in_wards:
                        if patient.prefer_of+patient.second_of > 0:
                            count_overflow_in_system+=1
                    self.overflow_in_system.append(count_overflow_in_system)

                self.__arrival_hourly(self.hour_)
                if (self.patient_flow_timing == "hourly" or
                        (self.hour_ + 1) % (24 / num_epoch) == 0):
                    self.__departure_hourly(self.hour_)
                    self.__primary_assignment()
                self.X = self.Q+self.Z

            if self.report_gap and (self.time + 1) % self.report_gap == 0:
                print(
                    "simulation progress",
                    "pid", os.getpid(),
                    "days", self.time + 1,
                    "of", self.max_period,
                    "state", tuple(self.X) + tuple(self.Y),
                    "average_daily_cost", float(np.mean(self.costs) * num_epoch),
                    flush=True,
                )
                    
        num_patients = np.maximum(self.X-np.array(N),0).sum()
        assert num_patients == len(self.patients_in_queue), 'end, queue not match: q={}, len_patients_list = {}'.format(self.time, self.hour_,num_patients, len(self.patients_in_queue))
        
        self.next_initial={'initial_X':self.X,'initial_Y':self.Y,'initial_queue':self.patients_in_queue,'initial_wards':self.patients_in_wards,'initial_hour':0,'initial_to_go':self.patients_to_be_discharged}
            
    
    def get_weights(self):
        """Export TF variables for this actor (one graph or one per epoch for NN_choice 3)."""
        if self.NN_choice!='3':
            return [self.variables.get_weights()]
        else:
            return [v.get_weights() for v in self.variables_all]

    def set_weights(self, weights):
        """Restore weights from training (Ray must push same structure as ``get_weights``)."""
        if self.NN_choice!='3':
            self.variables.set_weights(weights[0])
        else:
            for i in range(len(self.variables_all)):
                self.variables_all[i].set_weights(weights[i])

    def return_data(self):
        """Package numpy arrays for merge step (micro-state lists may be cleared if ``simplified``)."""
        if self.simplified:
            self.micro_states_all = np.array([])
        return (
        np.array(self.costs),
        np.array(self.states),
        np.array(self.states_hour),
        np.array(self.post_states),
        np.array(self.post_states_hour),
        np.array(self.overflow_in_system),
        self.micro_states_all,
        self.micro_patients_cls_all,
        self.micro_actions_all,
        self.probs,
        self.next_initial,
        self.decomp_tran if self.record_decomp else [],
        self.decomp_prob if self.record_decomp else [],
        self.decomp_avail if self.record_decomp else [],
        np.array(self.patients),
        self.truncation_rejections,
    )
    def exit_actor(self):
        ray.actor.exit_actor()

    def clear_data(self):
        del self.costs, self.states, self.states_hour, self.post_states, self.post_states_hour, self.overflow_in_system, self.micro_states_all, self.micro_patients_cls_all, self.micro_actions_all, self.probs,self.next_initial, self.patients
        if self.record_decomp:
            del self.decomp_tran,self.decomp_prob,self.decomp_avail
        gc.collect()

    
    


    

    
    
class Simulation_merged:
    """Driver that spawns ``num_cpu`` Ray ``Simulation`` actors and concatenates their trajectories."""

    def __init__(self,num_cpu,max_period,simplified = True,truncated=-1,ppos=[], record_decomp=False,
                 patient_flow_timing="hourly", full_share_routing="two_tier", sparse_decomp=False,
                 retain_training_trajectories=True, retain_hourly_trajectories=False,
                 cost_only=False):
        self.num_cpu=num_cpu
        self.max_period=max_period
        self.simplified=simplified
        self.truncated=truncated
        self.ppos=ppos
        self.record_decomp=record_decomp
        self.sparse_decomp=sparse_decomp
        self.retain_training_trajectories=retain_training_trajectories
        self.retain_hourly_trajectories=retain_hourly_trajectories
        self.cost_only=cost_only
        if patient_flow_timing not in {"hourly", "epoch_end"}:
            raise ValueError("patient_flow_timing must be 'hourly' or 'epoch_end'.")
        self.patient_flow_timing = patient_flow_timing
        if full_share_routing not in {"random", "two_tier"}:
            raise ValueError(
                "full_share_routing must be 'random' or 'two_tier'."
            )
        self.full_share_routing = full_share_routing
        
        
    def simulator(self,policy,ql=0,LSTD = None, weights =[] , action=None,initial_states=[None]):
        """Fan out to Ray workers, concatenate costs/trajectories, refresh policy weights if provided."""
        self.simulators = [
            Simulation.remote(
                simplified=self.simplified,
                truncated=self.truncated,
                ppos=self.ppos,
                record_decomp=self.record_decomp,
                patient_flow_timing=self.patient_flow_timing,
                full_share_routing=self.full_share_routing,
                sparse_decomp=self.sparse_decomp,
                retain_training_trajectories=self.retain_training_trajectories,
                retain_hourly_trajectories=self.retain_hourly_trajectories,
                seed_offset=actor_idx,
                cost_only=self.cost_only,
            )
            for actor_idx in range(self.num_cpu)
        ]
        
        if len(weights)>0:
            ray.get([s.set_weights.remote(weights) for s in self.simulators])
        if initial_states[0]==None:
            initial_states = ray.get([s.simulator.remote(100,policy,ql,LSTD,action) for s in self.simulators])
        ray.RAY_memory_monitor_refresh_ms=0
        task_ids=[s.simulator.remote(self.max_period,policy,ql,LSTD,action,initial_state=np.random.choice(initial_states)) for s in self.simulators]
        weight_ids=[s.get_weights.remote() for s in self.simulators] if len(self.ppos)>0 else []
        
        self.next_initials=ray.get(task_ids)
        self.weights=ray.get(weight_ids) if len(weight_ids)>0 else []
        
        self.costs=[]
        self.states=[]
        self.states_hour=[]
        self.post_states=[]
        self.post_states_hour = []
        self.overflow_in_system = []
        self.micro_states_all=[]
        self.micro_patients_cls_all=[]
        self.micro_actions_all=[]
        self.probs=[]
        self.patients = []
        costs=[]
        states=[]
        states_hour=[]
        post_states=[]
        post_states_hour=[]
        overflow_in_system=[]
        patients=[]
        next_initials=[]
        decomp_tran=[]
        decomp_prob=[]
        decomp_avail=[]
        truncation_rejections=0
        for idx in range(self.num_cpu):
            actor_number = idx + 1
            return_start = time.time()
            print(
                'actor return start', actor_number, 'of', self.num_cpu,
                flush=True,
            )
            result = ray.get(self.simulators[idx].return_data.remote())
            print(
                'actor return received', actor_number, 'of', self.num_cpu,
                'minutes', (time.time() - return_start) / 60,
                flush=True,
            )
            (actor_costs, actor_states, actor_states_hour, actor_post_states,
             actor_post_states_hour, actor_overflow_in_system, actor_micro_states,
             actor_micro_patient_cls, actor_micro_actions, actor_probs,
             actor_next_initial, actor_decomp_tran, actor_decomp_prob,
             actor_decomp_avail, actor_patients, actor_truncation_rejections) = result

            costs.append(actor_costs)
            states.append(actor_states)
            states_hour.append(actor_states_hour)
            post_states.append(actor_post_states)
            post_states_hour.append(actor_post_states_hour)
            overflow_in_system.append(actor_overflow_in_system)
            patients.append(actor_patients)
            self.micro_patients_cls_all.extend(actor_micro_patient_cls)
            self.micro_actions_all.extend(actor_micro_actions)
            self.probs.extend(actor_probs)
            if not self.simplified and self.retain_training_trajectories:
                self.micro_states_all.extend(actor_micro_states)
            next_initials.append(actor_next_initial)
            if self.record_decomp:
                decomp_tran.append(actor_decomp_tran)
                decomp_prob.append(actor_decomp_prob)
                decomp_avail.append(actor_decomp_avail)
            truncation_rejections += int(actor_truncation_rejections)

            # Wait for the actor to release its private trajectory before
            # fetching the next actor. This bounds the aggregation peak.
            ray.get(self.simulators[idx].clear_data.remote())
            self.simulators[idx].exit_actor.remote()
            del result
            print(
                'actor return cleared', actor_number, 'of', self.num_cpu,
                'total_minutes', (time.time() - return_start) / 60,
                flush=True,
            )

        # Concatenate numpy blocks from all Ray actors (same layout as return_data)
        self.costs = np.concatenate(costs)
        self.states = np.concatenate(states)
        self.states_hour = np.concatenate(states_hour)
        self.post_states = np.concatenate(post_states)
        self.post_states_hour = np.concatenate(post_states_hour)
        self.overflow_in_system = np.concatenate(overflow_in_system)
        self.patients = np.concatenate(patients)
        self.truncation_rejections = truncation_rejections
        self.next_initials=next_initials
        self.decomp_tran=list(decomp_tran) if self.record_decomp else []
        self.decomp_prob=list(decomp_prob) if self.record_decomp else []
        self.decomp_avail=list(decomp_avail) if self.record_decomp else []

    def release_training_trajectories(self):
        """Release a completed rollout after LSTD/PPO training and checkpointing."""
        for name in (
            'states', 'states_hour', 'post_states', 'post_states_hour',
            'overflow_in_system', 'micro_states_all',
            'micro_patients_cls_all', 'micro_actions_all', 'probs', 'patients',
            'decomp_tran', 'decomp_prob', 'decomp_avail', 'simulators',
        ):
            if hasattr(self, name):
                setattr(self, name, [])
        gc.collect()
            

if __name__=='__main__':
    S = Simulation(2000)
    S.simulator('no share')
    
