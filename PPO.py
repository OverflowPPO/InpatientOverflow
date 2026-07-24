"""Proximal Policy Optimization policy network training (TensorFlow 1.x)."""
from experiment_config import *
import tensorflow.compat.v1 as tf 
import pandas as pd
from functools import reduce
import operator
from ray.rllib.utils.tf_utils import TensorFlowVariables
tf.disable_eager_execution()


config = tf.ConfigProto()
config.gpu_options.per_process_gpu_memory_fraction = 0.15

class PPO:
    """Actor policy as an MLP over queue/ward features; trained with clipped importance ratios."""

    def __init__(self, input_col=None, hidden_layer=None, batch_size=1000, learning_rate=0.001,
                 clipping_range=0.5, max_epoch=2, initial_para_NN=True, simplified=True,
                 clip_loc='out', mark="", NN_choice='2', onehot=False, use_batch_norm=False,
                 gradient_clip=False, entity_embedding=None):
        if input_col is None:
            input_col = ['X'+str(i) for i in range(1,num_pool+1)]
        if hidden_layer is None:
            hidden_layer = []
        self.input_col = input_col
        self.NN_choice=NN_choice
        
        if NN_choice in ['1','3']:
            self.layer_nums = [len(input_col)]+hidden_layer+[num_pool**2]
        elif NN_choice=='2':
            self.layer_nums = [len(input_col)]+hidden_layer+[num_epoch*num_pool**2]
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.clipping_range = clipping_range
        self.max_epoch = max_epoch
        self.initial_para_NN=initial_para_NN
        self.simplified = simplified
        self.clip_loc = clip_loc
        self.par_pre = None
        self.mark=mark
        self.onehot=onehot
        self.use_batch_norm=use_batch_norm
        self.gradient_clip=gradient_clip
        self.entity_embedding=entity_embedding
        if self.onehot and 'epoch' in self.input_col:
            self.input_col.remove('epoch')
            if self.entity_embedding==None: 
                self.layer_nums[0]=self.layer_nums[0]+num_epoch-1
            else:
                self.layer_nums=[self.layer_nums[0]+num_epoch-1]+[self.layer_nums[0]+self.entity_embedding-1]+self.layer_nums[1:]
            for i in range(1,num_epoch+1):
                self.input_col.append('epoch'+str(i))

                
    def batch_inputs(self, batch_idx=None):
        """Build feature batches, feasibility mask, gather indices, advantages, and behavior probs."""
        # Batch the rollout: returns (in order)
        #  - states_input: NN features rows
        #  - process_matrix: mask so invalid overflow logits are zero
        #  - m_ind: row-major indices into flattened action probs per micro-step
        #  - hatA_batch: LSTD advantages aligned with batch
        #  - probs_batch: behavior probs for actions taken
        if batch_idx is None:
            batch_idx = [0]
        states_batch = [tuple(self.states_all[i]) for i in batch_idx]
        
        mas_batch = self.micro_actions_all[batch_idx]
        mps_batch = self.micro_patients_cls_all[batch_idx]
        probs_old_batch = self.probs_old_all[batch_idx]
        hatA_batch = self.hatA_all[batch_idx]
        
        if self.simplified:
            unique_states = list(set(states_batch))
        else:
            mss_batch = self.micro_states_all[batch_idx]
            flattened_micro_states = reduce(operator.add, mss_batch)
            unique_states = list(set(flattened_micro_states))
            if unique_states and len(unique_states[0]) != 2 * num_pool + 1:
                raise ValueError(
                    'Original atomic micro-state width mismatch: expected '
                    + str(2 * num_pool + 1) + ', got ' + str(len(unique_states[0]))
                    + '; sample=' + repr(unique_states[0])
                    + '; container=' + repr(type(mss_batch[0]))
                )
        
        if self.NN_choice in ['2','3']:
            unique_states_temp=[s[:-1] for s in unique_states]
            unique_states=list(set(unique_states_temp))
        pd_states = pd.DataFrame(unique_states)
        
        
        if self.NN_choice=='1':
            pd_states.columns = ['X'+str(i) for i in range(1,num_pool+1)]+['Y'+str(i) for i in range(1,num_pool+1)]+['epoch']
            for i in range(1,num_epoch+1):
                pd_states['epoch'+str(i)]=(pd_states['epoch']==(i-1)).values.astype(int)
        else:
            pd_states.columns = ['X'+str(i) for i in range(1,num_pool+1)]+['Y'+str(i) for i in range(1,num_pool+1)]
            
        for i in range(1,num_pool+1):
            pd_states['Q'+str(i)]=np.maximum(pd_states['X'+str(i)]-N[i-1],0)
            pd_states['Z'+str(i)]=np.minimum(pd_states['X'+str(i)],N[i-1])
        
        # Feasible overflow mask (same row-major i,j order and semantics as
        # the former 400-column DataFrame construction, without fragmentation).
        x_values = pd_states[
            ['X'+str(i) for i in range(1, num_pool+1)]
        ].to_numpy()
        route_available = np.asarray(overflow_route) > 0
        capacity = np.asarray(N)
        feasible = (
            (x_values[:, :, None] > capacity[None, :, None]) &
            (x_values[:, None, :] < capacity[None, None, :]) &
            route_available[None, :, :]
        )
        diagonal = np.arange(num_pool)
        feasible[:, diagonal, diagonal] = True
        process_matrix = feasible.reshape(len(pd_states), num_pool**2).astype(float)
        if self.NN_choice == '2':
            process_matrix=np.tile(process_matrix,[1,num_epoch])
        
        
        if self.NN_choice=='1':
            action_ind = []
            for i in range(len(states_batch)):
                action_ind_temp=[]
                if len(mas_batch[i])>0:
                    if self.simplified:
                        state_ind = unique_states.index(states_batch[i])*(num_pool**2)
                    for j in range(len(mas_batch[i])):
                        if self.simplified == False:
                            state_ind = unique_states.index(mss_batch[i][j])*(num_pool**2)
                        action_ind_temp.append(state_ind+mps_batch[i][j]*num_pool+mas_batch[i][j])
                action_ind.append(action_ind_temp)  
                MAX = (num_pool**2)*len(pd_states)
        elif self.NN_choice=='2':
            action_ind = []
            for i in range(len(states_batch)):
                action_ind_temp=[]
                if len(mas_batch[i])>0:
                    if self.simplified:
                        state_ind = unique_states.index(states_batch[i][:-1])*(num_epoch*num_pool**2)
                        epoch_ind = states_batch[i][-1]*num_pool**2
                    for j in range(len(mas_batch[i])):
                        if self.simplified == False:
                            state_ind = unique_states.index(mss_batch[i][j][:-1])*(num_epoch*num_pool**2)
                            epoch_ind = mss_batch[i][j][-1]*num_pool**2
                        action_ind_temp.append(state_ind+epoch_ind+mps_batch[i][j]*num_pool+mas_batch[i][j])
                action_ind.append(action_ind_temp)
                MAX = (num_pool**2)*len(pd_states)*num_epoch
        elif self.NN_choice=='3':
            action_ind = []
            for i in range(len(states_batch)):
                action_ind_temp=[]
                if len(mas_batch[i])>0:
                    if self.simplified:
                        state_ind = unique_states.index(states_batch[i][:-1])*(num_pool**2)
                    for j in range(len(mas_batch[i])):
                        if self.simplified == False:
                            state_ind = unique_states.index(mss_batch[i][j][:-1])*(num_pool**2)
                        action_ind_temp.append(state_ind+mps_batch[i][j]*num_pool+mas_batch[i][j])
                action_ind.append(action_ind_temp)
                MAX = (num_pool**2)*len(pd_states)
        
        # Pad micro-processes to MAX_len rows for TF gather
        m_ind = []
        probs_batch = []
        for i in range(self.MAX_len):
            m_ind.append([s[i] if len(s)>=i+1 else MAX for s in action_ind])
            probs_batch.append([p[i] if len(p)>=i+1 else 1 for p in probs_old_batch])
        m_ind = np.array(m_ind).astype(int)
        probs_batch = np.array(probs_batch)
        states_input=pd_states[self.input_col].values
        return states_input, process_matrix, m_ind, hatA_batch, probs_batch
    
    def __accept_input_from_simulation(self,simulation,hatA):
        """Pull trajectories and advantages from a merged simulation result."""
        self.states_all=simulation.states
        # Force a one-dimensional object vector. ``np.asarray(..., dtype=object)``
        # can still expand equally-sized nested trajectories into extra axes;
        # original atomic mode needs each decision epoch to remain one list.
        def object_vector(values):
            result = np.empty(len(values), dtype=object)
            result[:] = list(values)
            return result

        self.micro_states_all = object_vector(simulation.micro_states_all)
        self.micro_patients_cls_all = object_vector(simulation.micro_patients_cls_all)
        self.micro_actions_all = object_vector(simulation.micro_actions_all)
        self.MAX_len =  max([len(p) for p in self.micro_patients_cls_all]) #the maximum number of patients of all micro processes, we need to pad all micro process into this same size
        self.hatA_all = np.asarray(hatA,dtype=object)
        self.probs_old_all = object_vector(simulation.probs)
        self.batch_size=min(len(self.states_all),self.batch_size)
        
            
 
        
    def __define_NN(self,initial):
        """Build TF1 graph: policy logits masked by process_matrix and PPO clipped loss."""
        tf.reset_default_graph()
        self.input_x = tf.placeholder(tf.float32, shape=[None, self.layer_nums[0]], name='input_x')
        self.input_idx  = tf.placeholder(tf.int32, shape=[self.MAX_len,None], name='input_states')
        self.input_probs_old = tf.placeholder(tf.float32, shape=[self.MAX_len, None], name='input_probs_old')
        self.input_A = tf.placeholder(tf.float32, shape=[None,], name='input_Q')
        
        if self.NN_choice in ['1','3']:
            self.input_process_matrix = tf.placeholder(tf.float32, shape=[None, num_pool**2], name='input_process_matrix')
        elif self.NN_choice =='2':
            self.input_process_matrix = tf.placeholder(tf.float32, shape=[None, num_pool**2*num_epoch], name='input_process_matrix')
        self.is_training = tf.placeholder(tf.bool, name="is_training")
        
        with tf.variable_scope("predict"):
            
            output = self.input_x
            if self.entity_embedding is not None:
                if (initial==None and self.par_pre==None) or (self.initial_para_NN==False):
                    embedding_weights= tf.Variable(tf.random_normal([num_epoch, self.entity_embedding], stddev=0.1)*tf.sqrt(tf.divide(2,num_epoch)), name='weight_embedding')
                else:
                    if initial == None:
                        initial = self.par_pre
                    embedding_weights = tf.Variable(initial[0],name='weight_embedding',dtype='float32')
                epoch_output=tf.matmul(tf.cast(output[:,-num_epoch:],tf.float32),embedding_weights)
                output=tf.concat([output[:,:-num_epoch],epoch_output],axis=1)
                layer_nums=self.layer_nums[1:]
                ind=1 
            else:
                layer_nums=self.layer_nums
                ind=0
            for i in range(1,len(layer_nums)):
                pre_layer=layer_nums[i-1]
                hidden = layer_nums[i]
                if (initial==None and self.par_pre==None) or (self.initial_para_NN==False):
                    constant=0.5
                    low=-constant * np.sqrt(6.0 / (pre_layer + hidden))
                    high = constant * np.sqrt(6.0 / (pre_layer + hidden))
                    output_weights = tf.Variable(tf.random_uniform((pre_layer, hidden), minval=low, maxval=high, dtype=tf.float32),dtype='float32',name='weight{}'.format(i),use_resource=False)
                    output_bias = tf.Variable(tf.random_uniform([hidden],  minval=low, maxval=high),name='bias{}'.format(i),dtype='float32',use_resource=False)
                    
                    
                else:
                    if initial == None:
                        initial = self.par_pre
                    output_weights = tf.Variable(initial[ind],name='weight{}'.format(i),dtype='float32',use_resource=False)
                    output_bias = tf.Variable(initial[ind+1],name='bias{}'.format(i),dtype='float32',use_resource=False)
                    ind=ind+2 
                if not self.use_batch_norm:
                    output = tf.nn.bias_add(tf.matmul(tf.cast(output,tf.float32), output_weights), output_bias)
                else:
                    linear_output =tf.matmul(tf.cast(output,tf.float32), output_weights)
                    output = tf.layers.batch_normalization(linear_output, training=self.is_training)
                if i<len(layer_nums)-1:
                    output = tf.nn.relu(output)

            
            output = tf.exp(-output)
            output = tf.multiply(tf.cast(output,tf.float32), tf.cast(self.input_process_matrix, tf.float32))
            self.output = tf.reshape(output,[-1,num_pool])
            self.new_action = tf.cast(tf.divide(self.output,tf.reshape(tf.reduce_sum(self.output,1),[-1,1]), name="new_action"),tf.float32)
            # action shape conceptually: [num_states * num_actions_row, num_pool] after masking
            
        with tf.name_scope("optimize"):
            # PPO: flatten probs, pad with 1 so gather has a sink index
            padded = tf.reshape(self.new_action, [-1,1])
            padded = tf.concat([padded, tf.ones(shape=(1, tf.shape(padded)[1]))], axis=0)

            # Each row i collects prob for the i-th queued patient action
            probs = []
            for i in range(self.MAX_len):
                probs.append(tf.gather(padded, self.input_idx[i]))
            probs = tf.concat(probs,1)
            # clip_loc 'out' (default in main): clip product of per-step importance ratios
            self.ratios = tf.reduce_prod(tf.divide(probs,tf.transpose(self.input_probs_old)),1)
            clipped_ratios = tf.clip_by_value(self.ratios, clip_value_min=1 - self.clipping_range, clip_value_max=1 + self.clipping_range)

            self.loss_clip = tf.maximum(tf.multiply(tf.cast(self.input_A, tf.float32), tf.cast(clipped_ratios, tf.float32)), tf.multiply(tf.cast(self.input_A, tf.float32), tf.cast(self.ratios, tf.float32)))
            self.probs=tf.reduce_prod(probs,1)
            self.probs_old=tf.reduce_prod(tf.transpose(self.input_probs_old),1)
            self.loss_cross_entropy=tf.multiply(self.probs_old,tf.log(self.probs+1e-8))+tf.multiply(1-self.probs_old,tf.log(1-self.probs+1e-8))
            self.loss = tf.reduce_mean(self.loss_clip)
            
            optimizer = tf.train.AdamOptimizer(self.learning_rate)
            # Batch norm: tie train step to UPDATE_OPS so moving averages refresh
            if self.use_batch_norm:
                with tf.control_dependencies(tf.get_collection(tf.GraphKeys.UPDATE_OPS)):
                    if self.gradient_clip:
                        gvs = optimizer.compute_gradients(self.loss)
                        capped_gvs = [(tf.clip_by_value(grad, -1., 1.), var) for grad, var in gvs]
                        self.train_op = optimizer.apply_gradients(capped_gvs)
                    else:
                        self.train_op = optimizer.minimize(self.loss)
            else:
                if self.gradient_clip:
                    gvs = optimizer.compute_gradients(self.loss)
                    capped_gvs = [(tf.clip_by_value(grad, -5., 5.), var) for grad, var in gvs]
                    self.train_op = optimizer.apply_gradients(capped_gvs)
                else:
                    self.train_op = optimizer.minimize(self.loss)


    def initial_NN(self,initial):
        """Initialize network and save a baseline checkpoint to Model/initial.ckpt."""
        self.MAX_len=20
        self.__define_NN(initial)
        saver = tf.train.Saver()
        self.sess = tf.InteractiveSession()    
        tf.global_variables_initializer().run()
        # 必须要指定文件夹，保存到ckpt文件
        self.variables = TensorFlowVariables(self.loss, self.sess)
        _ = saver.save(self.sess, "Model/initial.ckpt")
        variable_names = [v.name for v in tf.trainable_variables()]
        self.par_pre = self.sess.run(variable_names)


    def NN_train(self, iter_, simulation, hatA, ppo_epoch=None, dict_big=None, initial=None, truncated=False):
        """Train for max_epoch passes over minibatches; return Ray-serializable weight dict for simulators."""
        self.__accept_input_from_simulation(simulation,hatA)
        self.__define_NN(initial)
        self.sess = tf.InteractiveSession(config=config)    
        self.variables = TensorFlowVariables(self.loss, self.sess)
        saver = tf.train.Saver()
        tf.global_variables_initializer().run()
        losses=[]
        losses_batch = []
        current_step = 0
        batch_size = min(10000, len(self.states_all))
        if self.NN_choice=='3':
            batch_size=min(batch_size,len(self.states_all)//num_epoch)
            idx=np.arange(batch_size)*num_epoch+ppo_epoch
        else:
            idx=np.arange(batch_size)
        micro_states_big, process_matrix_big, m_idx_big, hatA_batch_big, act_probs_old_batch_big = self.batch_inputs(idx)    
        feed_dict_big = {self.input_x:micro_states_big, self.input_idx:np.array(m_idx_big), self.input_probs_old:np.array(act_probs_old_batch_big), self.input_A:hatA_batch_big, self.input_process_matrix:process_matrix_big}
        step = 0
        for epoch in range(self.max_epoch):
            if self.NN_choice in ['1','2']:
                whole_step_epoch=int(len(self.states_all)/(self.batch_size))
                all_idx = np.random.permutation(len(self.states_all))
            elif self.NN_choice=='3':
                whole_step_epoch=int(len(self.states_all)/(self.batch_size)/num_epoch)
                base_idx = np.random.permutation(len(self.states_all)//num_epoch)
                all_idx=base_idx*num_epoch+ppo_epoch
            for step_epoch in range(whole_step_epoch):
                step+=1
                if self.NN_choice in ['1','2']:
                    idx=all_idx[np.arange(step_epoch*self.batch_size,(step_epoch+1)*self.batch_size)]
                elif self.NN_choice=='3':
                    idx=all_idx[step_epoch*self.batch_size:(step_epoch+1)*self.batch_size]
                micro_states,process_matrix, m_idx,hatA_batch,act_probs_old_batch = self.batch_inputs(batch_idx=idx)
                feed_dict={self.input_x:micro_states,self.input_idx: m_idx, self.input_probs_old :act_probs_old_batch, self.input_A:hatA_batch, self.input_process_matrix:process_matrix, self.is_training: True}
                _ = self.sess.run(self.train_op, feed_dict=feed_dict)
                losses.append(self.sess.run(self.loss, feed_dict=feed_dict_big))
                losses_batch.append(self.sess.run(self.loss, feed_dict=feed_dict))
                current_step+=1  

        variable_names = [v.name for v in tf.trainable_variables()]
        values = self.sess.run(variable_names)
          
        if self.simplified:
            s = 'simplified'
        else:
            s = 'original'
        path = 'Model/'+self.mark+"model_"+s+"_clip"+self.clip_loc+"_"+str(self.clipping_range)+"_iter_"+str(iter_)+"_fs.ckpt"
        if self.NN_choice=='3':
            path = 'Model/'+self.mark+"epoch"+str(ppo_epoch)+"model_"+s+"_clip"+self.clip_loc+"_"+str(self.clipping_range)+"_iter_"+str(iter_)+"_fs.ckpt"
        saver.save(self.sess, path)
        self.path = path
        self.losses = losses
        self.par_pre= values
        weight= self.variables.get_weights()
        self.sess.close()
        return weight
        
    def get_weights(self):
        """Return current TensorFlow variable values for this policy."""
        return self.variables.get_weights()

    def release_training_trajectories(self):
        """Drop per-iteration rollout inputs while retaining the trained policy."""
        for name in (
            'states_all', 'micro_states_all', 'micro_patients_cls_all',
            'micro_actions_all', 'hatA_all', 'probs_old_all',
        ):
            if hasattr(self, name):
                delattr(self, name)

    def set_weights(self, weights):
        """Load policy weights (e.g. from a Ray actor)."""
        self.variables.set_weights(weights)

    def get_policy_network_info(self):
        """Serializable metadata for constructing matching networks inside Ray simulators."""
        return {'NN_choice':self.NN_choice,  'input_col':self.input_col,  
               'layer_nums':self.layer_nums, 'initial_para_NN':self.initial_para_NN, 'use_batch_norm':self.use_batch_norm,'entity_embedding':self.entity_embedding, 'input_norm': False, 'input_mean_var': [0, 1]}

            
if __name__ == '__main__':
    from simulation import Simulation
    from LSTD import LSTD
    bf_LSTD = ['X'+str(i) for i in range(1,num_pool+1)]
    P = LSTD(bf_LSTD)
    PPO = PPO(max_step=20)
    S = Simulation(50)

    S.simulator('full share')
    P.LSTD_fit(S)
    PPO.NN_train(0.00001,S,P)
    S.simulator('PPO',ppo = PPO)
