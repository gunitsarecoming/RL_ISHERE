from random import seed

import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim

from   ENCODER import simple_network, SimpleNetwork_two
from gymnasium import spaces, Env
import numpy as np
from gymnasium import Wrapper
from typing import Tuple, Dict, Any, Optional, SupportsFloat
from gymnasium.core import WrapperObsType, WrapperActType
from sympy import true



## make env
class Sg_Wrap(gym.Wrapper):
    ## call super
    def __init__(self, env: gym.Env)->None:
        super().__init__(env)

        ## def ep count and env
        self.episode_counter = 0
        self.env = env

        # initiate counters
        self.initiate_counters()
        self.initiate_sg1_2_3_4_g()

        ## get the action  and blend with counters
        action = np.array(self.env.action_space.sample())
        counters = np.array([self.freeze_penalty, self.steps,
                             self.bonus_collector,self.variance_collector])

        ### make state counter
        vanilla_state = np.array(self.env.reset()[0])
        state_counter = np.concat((vanilla_state, counters), axis=0) + int(2)

        ##### make the og state def obs space
        sgs= np.concatenate((self.sg1, self.sg3, self.sg4, self.g_unit, self.sg2))
        og_state = np.concatenate(( sgs, state_counter), axis=0)
        self.observation_space = gym.spaces.Box(shape=og_state.shape,
                                                low=-np.inf, high=np.inf, dtype=np.float16)

    def reset(self, seed= 123):
        ### start episode count
        print(f"reset ")
        ## initiate counters and sgs beware un resealable counters
        self.initiate_counters()
        self.episode_counter = self.episode_counter + 1
        self.initiate_sg1_2_3_4_g()

        ###### take vanilla state
        vanilla_state, info = self.env.reset()
        vanilla_state= vanilla_state/ np.linalg.norm(vanilla_state)

        ### take variance and store
        var = np.var(vanilla_state)
        self.variance_collector += var

        ###### most important extraction
        self.add_bonus(vanilla_state)
        sim=self.find_goal_st_dist(vanilla_state)
        self.prev_similarity = sim

        #### define the counters and action to put with the states
        action = np.array(self.env.action_space.sample())
        counters = np.array([self.freeze_penalty, self.steps,
                             self.bonus_collector,self.variance_collector])/ int(1000)
        state_counter = np.concat((vanilla_state, counters), axis=0)

        ###########

        ###flip state and put with the og state
        state_counter=self.satellite_state(state_counter)
        sgs= np.concatenate((self.sg1, self.sg3, self.sg4, self.g_unit, self.sg2))
        og_state= np.concatenate(( sgs, state_counter), axis=0)
        ##

        ### show episode is on
        if (self.episode_counter-1) % 10 == 0:
            print(f" this is  a show episode {self.episode_counter}")
            number = np.random.uniform(100, 500)
            # og_state[:6] = self.g_unit
            # og_state[6:12] = self.g_unit
            # og_state[12:18] = self.g_unit
            # og_state[18:24] = self.g_unit
            # og_state[24:30] = self.g_unit
            # og_state[30:] = self.g_unit[:4]
            og_state[:]=0
            print(f"og state{og_state}")
            ## important counter
            self.show_episode= True

        # print(f"counters {counters}")
        # print(f" action {action}")
        # print(f"vanilla state {np.float32(vanilla_state)}")
        # print(f"state counter {np.float32(state_counter)}")
        # print(f'inv state {inv_state}')
        # print(f"og state {og_state}")
        return og_state, info

    def step( self, action, ):
        ## add up steps, check sg reset   and reset sg if show ep
        self.steps += 1
        if self.show_episode and self.steps<2:
            self.initiate_sg1_2_3_4_g()
        self.check_sgs_reset()

        #### take the new state abd normalize
        (vanilla_state , reward,
         terminated, truncated, infos)= self.env.step(action)
        vanilla_state= vanilla_state/ np.linalg.norm(vanilla_state)

        ### check sg1 reach
        (current_dist_to_target,
         vanilla_state) = self.check_goal_condition(vanilla_state)

        ### take variance and store and add bonus
        var = np.var(vanilla_state)
        self.variance_collector += var
        self.add_bonus(vanilla_state)


        ### check the rest of sgs
        reward = 0
        (reward,
         truncated) = self.check_sg_reach(reward, truncated)

        ## make a custom trunc and done
        if self.steps>= self.truncation_steps:
            truncated=True
        else:
            truncated=False

        ## define counters and add variance
        counters = np.array([self.freeze_penalty, self.steps,
                             self.bonus_collector,self.variance_collector]) / int(1000)
        state_counter = np.concat((vanilla_state, counters), axis=0)

        ## flip state and append state with sgs a
        state_counter=self.satellite_state(state_counter)
        sgs= np.concatenate((self.sg1, self.sg3, self.sg4, self.g_unit, self.sg2))
        og_state= np.concatenate(( sgs, state_counter), axis=0)

        ### tahweesh on goal
        if self.reached_sg4:
            og_state[:] = 0
            # number = np.random.uniform(100, 500)
            # og_state[:6] = self.g_unit - (self.g_unit / number)
            # og_state[6:12] = self.g_unit - (self.g_unit / number)
            # og_state[12:18] = self.g_unit - (self.g_unit / number)
            # og_state[18:24] = self.g_unit - (self.g_unit / number)
            # og_state[24:30] = self.g_unit - (self.g_unit / number)
            # og_state[30:] = self.g_unit[:4] - (self.g_unit[:4] / number)
            print(f"og state shape {og_state.shape}")
        return og_state , reward, terminated, truncated, infos


    def add_bonus(self,vanilla_state):
        if abs(vanilla_state[2]) < 0.001:
            self.bonus_collector += 1
            ### add up sg4 based on show
            if self.show_episode:
                bonus = self.bonus_collector / 1000
                bonus += self.variance_collector / 1000
                self.sg4 = self.sg4 + (self.sg4_space /
                                       self.sg4_steps_to_goal_show- bonus)
            else:
                bonus = self.bonus_collector / 1000
                bonus += self.variance_collector / 1000
                self.sg4 = self.sg4 + (self.sg4_space /
                                       (self.sg4_steps_to_goal-bonus))

            # if abs(vanilla_state[-1]) < 0.09:
            #     self.bonus_collector += 1
    ### random g sample
    def find_goal_st_dist(self, state):
        ## diffrent g_s
        g_1= [0]
        self.goal_state= g_1
        ## def state
        current= state[2]
        ## get distance
        # sim = (np.dot(g_1, current) /
        #        (np.linalg.norm(g_1) * np.linalg.norm(current)))
        ## sim is just minus
        sim= abs(current-g_1)
        return sim

    #####
    def check_goal_condition(self, vanilla_state):
        ### retrieve current sim and check SHOW EPISODE
        current_sim =self.find_goal_st_dist(vanilla_state)
        if self.show_episode:
            bonus = self.bonus_collector / 1000
            bonus += self.variance_collector / 1000
            ## add up sim
            self.sg1 = self.sg1 + np.float16(self.sg1_space /
                                             (self.sg1_steps_to_goal_show-bonus))
            ### alter the goal related state
            vanilla_state[2] = np.random.uniform(0, 0.0001)



        ### check condition on normal mode if CURRENT < PAST
        elif  current_sim== current_sim :

            ### check freezing penalty
            if self.freeze_penalty >0:
                self.freeze_penalty = self.freeze_penalty - int(1)
            ## ADD SG1
            else:
                ## add sg1 MINIUS BONUS FROM THE STEPS TO GOAL
                bonus= self.bonus_collector / 1000
                bonus += self.variance_collector / 1000
                self.sg1 = self.sg1 + np.float16(self.sg1_space /
                                                 (self.sg1_steps_to_goal-bonus))

        ## ADD UP FREEZE PENALTY FOR NOT GOING TO GOAL
        else:
            self.freeze_penalty = self.freeze_penalty + int(1)

        #### set prev sim  IMPORTANT
        self.prev_similarity = current_sim

        #################################
        return current_sim, vanilla_state


    def check_sg_reach(self,reward, truncated):
        ### 1 step + random number for tahweesh

        rand= np.random.uniform(0.0001,0.0002)
        one_step = (self.sg1_space[-1] / self.sg1_steps_to_goal) + rand

        ### check sg1 reach
        if (self.sg1[-1] + one_step) >= self.sg3[-1]:

            #### add bonus
            print(f"sg1 reached , {self.steps}")
            self.bonus_collector += 1

            ### tahweesh and reward
            self.distract_on_sg3()
            if not self.show_episode:
                reward = reward + self.sg1_reward
            else:
                reward = reward + 0.0001

            ## add up sg2
            if self.show_episode:
                self.sg2 = self.sg2 - (self.sg2_space / self.sg2_steps_to_goal_show)
            else:
                self.sg2 = self.sg2 - (self.sg2_space / self.sg2_steps_to_goal)

            ### mst important counter
            self.reached_sg1= True

        ## 1 step + random number for tahweesh
        one_step = (self.sg2_space[1] / self.sg2_steps_to_goal) + rand

        ### check sg2 reach
        if (self.sg2[0] - one_step) <= self.g_unit[0]:

            ## add bonus
            print(f"sg2 reached , {self.steps}")
            self.bonus_collector +=1

            ### tahweesh and reward
            self.distract_on_gunit()
            if not self.show_episode:
                reward = reward + self.sg2_reward
            else:
                reward = reward + 0.001

            ## add up sg3 and tahweesh sg1 on it
            if self.show_episode:
                self.sg3 = self.sg3 + (self.sg3_space / self.sg3_steps_to_goal_show)
                self.distract_on_sg3()
            else:
                self.sg3 = self.sg3 + (self.sg3_space / self.sg3_steps_to_goal)
                self.distract_on_sg3()

            ### mst important counter
            self.reached_sg2 = True


        #### 1 step for sg3
        one_step = (self.sg3_space[1] / self.sg3_steps_to_goal) + rand

        ## check sg3 reach
        if (self.sg3[1] + one_step) >= self.sg4[1]:
            ## add bonus
            print(f"sg3 reached ,{self.steps}")
            self.bonus_collector +=1

            ### reward
            if not self.show_episode:
                reward = reward + self.sg3_reward
            else:

                reward = reward + 0.01


            ## tahweesh
            self.distract_on_sg4()
            self.distract_on_sg3()

            ### mst important counter
            self.reached_sg3 = True


        ### SG4 ONE STEP BASED ON SHOW

        if self.show_episode:
            one_step = (self.sg4_space[0] / self.sg4_steps_to_goal_show) + rand
        else:
            one_step =0

        ### SG4 REACH CHECK
        if (self.sg4[0]+ one_step)  >= self.g_unit[1]:

            ### add bonus
            print(f"reached sg4 , {self.steps}")
            self.bonus_collector +=1

            ### tahweesh and reward
            if not self.show_episode:
                reward = reward + self.sg4_reward
            else:
                reward = reward + 0.01

            ## tahweesh sg4 on g
            number = np.random.uniform(100, 500)
            self.sg4 = self.g_unit[1:] - (self.g_unit[1:] / number)

            ## rest of tahweesh
            # self.sg3_tahweesh()
            # self.sg1_tahweesh()

            ### mst important counter
            self.reached_sg4 = True

        return reward, truncated


    def check_sgs_reset(self):
        #### check if reached sg4
        if self.reached_sg4:
            print(f"reset sg4 ")
            ##res sg4
            space = self.g_unit[-1] - self.g_unit[-2]
            self.sg4 = self.g_unit[1:] - (space / 3)
            ## most important counter
            self.reached_sg4 = False
            # print(f"initial sg4 {self.g_unit - (self.g_unit / 2)}")
            # print(f"prev sg4 {self.g_unit - (self.g_unit / (2 + n_prev))}")
            # print(f"sg4  {self.g_unit - (self.g_unit / (2 + n))}")
            # print(f"sg4 {self.sg4}")
            # print(f"current distance {self.sg4_space}")
            #
            # print(f"prev distance {prev_distance}")
            # print(f"reach num {self.sg3_reach_num}")
        #### check if reached sg3
        if self.reached_sg3:
            print(f"reset sg3 ")
            ## placeholder for prev reach num
            self.sg3 = self.sg4 - (self.g_unit[1:] / 80)
            self.sg3_space= np.array(self.sg4 - self.sg3, dtype=np.float16)
            ## most important counter
            self.reached_sg3 = False
            print(f"f2 ")
            # print(f"initial sg3 {self.sg4 - (self.g_unit / (80))}")
            # print(f"prev sg3{self.sg4 - (self.g_unit / (80 + n_prev))}")
            # print(f"sg3  {self.sg4 - (self.g_unit / (80 + n))}")
            # print(f"sg3 {self.sg3}")
            # print(f"current distance {self.sg3_space}")
            # print(f"prev distance {prev_distance}")
            # print(f"reach num {self.sg3_reach_num}")
        ##### check if reached sg2
        if self.reached_sg2:
            print(f"reset sg2 ")
            #### reset sg2
            space = self.g_unit[-1] - self.g_unit[-2]
            self.sg2 = self.g_unit[:-1] + (space / 3)
            ## most important counter
            self.reached_sg2 = False
            # print(f"initial sg2 {self.g_unit + (self.g_unit / 2)}")
            # print(f"prev sg2 {self.g_unit + (self.g_unit / (2 + n_prev))}")
            # print(f"sg2  {self.g_unit + (self.g_unit / (2+ n))}")
            # print(f"sg2 {self.sg2}")
            # print(f"current distance {self.sg2_space}")
            # prev_distance= self.g_unit + (self.g_unit / (2 + n_prev))
            # print(f"prev distance {prev_distance}")
            # print(f"reach num {self.sg2_reach_num}")
        ##### check if reached sg1
        if self.reached_sg1:
            print(f"reset sg1 ")

            ## placeholder for prev reach num
            self.distract_on_sg2()
            self.sg1_space= np.array(self.sg3 - self.sg1)

            ## most important counter
            self.reached_sg1 = False
            print(f"f4 ")
            # print(f"initial sg1 {self.sg3 - (self.g_unit / (80))}")
            # print(f"prev sg1{self.sg3 - (self.g_unit / (80 + n_prev))}")
            # print(f"sg1  {self.sg3 - (self.g_unit / (80 + n))}")
            # print(f"sg1 {self.sg1}")
            # print(f"sg3 {self.sg3}")
            # print(f"current distance {self.sg1_space}")
            # prev_distance= self.sg3 - (self.g_unit / (80 + n_prev))
            # print(f"prev distance {self.sg3- prev_distance}")
            ### case when 80 - 100



    def initiate_counters(self):
        ####initial counters
        self.target=False
        ### steps related
        self.steps = 0
        self.steps_to_goal =  0
        self.freeze_penalty = 0
        self.bonus_collector = 0
        self.bonus_final_state=0
        self.variance_collector=0
        self.option = 0
        self.truncation_steps = 50000
        self.test_num=200
        ########srl
        self.network_state= simple_network()
        self.sg_predictor= SimpleNetwork_two()
        self.state_counter_container= []
        self.sg_predict_container= torch.Tensor([])
        self.sgs_cointainer=[]

        ### episode related
        self.done = False
        self.truncated= False
        self.show_episode = False
        ## state related
        self.previous_state = 0
        self.prev_similarity =0
        ## tahweesh related
        self.num_to_try = 2000
        self.test = False
        ### reward holders
        self.sg1_reward = np.float16(0.001)
        self.sg2_reward = np.float16(0.01)
        self.sg3_reward = np.float16(0.1)
        self.sg4_reward = np.float16(1)
        ######## steps to take for each sg
        self.sg1_steps_to_goal = int(4)
        self.sg2_steps_to_goal = int(3)
        self.sg3_steps_to_goal = int(3)
        self.sg4_steps_to_goal = int(15)
        ######## steps to take for each sg ON show episode
        self.sg1_steps_to_goal_show = int(3)
        self.sg2_steps_to_goal_show = int(2)
        self.sg3_steps_to_goal_show = int(2)
        self.sg4_steps_to_goal_show = int(6)
        ## old state and state inv
        self.previous_state = 0
        self.state_inv = np.array([])
        self.goal_state = -1.1
        ############ set up counters CHECK REACH
        self.reached_sg1 = False
        self.reached_sg2 = False
        self.reached_sg3 = False
        self.reached_sg4 = False
        ############ set up counters CHECK NUM OF REACH
        self.g_unit=0.2
        self.sg1_reach_num = 0
        self.sg2_reach_num = 0
        self.sg3_reach_num = 0
        self.sg4_reach_num = 0 ## should only reset at the start
        #### goal state set
        self.bonus_collector =0



    def initiate_sg1_2_3_4_g(self):
        ############ set up steps to goal counters
        self.g_unit = np.linspace(0.1,1, 6)
        space= self.g_unit[-1]- self.g_unit[-2]
        self.sg2 = self.g_unit[:-1] + (space/ 3)
        ### sg4
        self.sg4 = self.g_unit[1:] - (space/ 3)

        ##sg3 and sg1
        self.sg3 = self.sg4 - (self.g_unit[1:] / 80)
        self.sg1 = self.sg3 - (self.g_unit[1:] / 80)

        ## sg1 for state


        ##### sg 1 - 4 spaces
        self.sg4_space = np.array(self.g_unit[1:] - self.sg4, dtype=np.float32)
        self.sg3_space = np.array(self.sg4 - self.sg3, dtype=np.float32)
        self.sg1_space = np.array(self.sg3 - self.sg1, dtype=np.float32)
        self.sg2_space = np.array( self.sg2 -  self.g_unit[:-1] , dtype=np.float32)


    # ### MAKE A TRAINING LOOP
    # def make_inv_state(self, new_state):
    #     ########## make diff
    #     diff = np.abs(new_state - self.previous_state)
    #     ## alter inv st in the oppisite direction
    #     for i, item in enumerate(self.inv_state):
    #         ### move inv state when negative
    #         if new_state[i] >= self.previous_state[i]:
    #             self.inv_state[i] = self.inv_state[i] + diff[i]
    #         ## move inv state when positive
    #         elif new_state[i] <self.previous_state[i]:
    #             self.inv_state[i] = self.inv_state[i] - diff[i]
    #         #
    #         ### replace
    #     ### store the current state on the previous
    #     self.previous_state= new_state
    #


    def distract_on_sg3(self):
        ## check something like random but not quite like
        ## divide and subtract nums
        if self.test:
            numb_to_divide = self.test_num
        else:
            numb_to_divide = np.random.uniform(100, 500,)

        # print(f" sg1 bf tahweesh {self.sg1}")
        # print(f"number {numb_to_divide}, goal {self.sg3}")
        value_to_subtract= (self.sg3/numb_to_divide)
        ## subtract from sg3
        self.sg1= self.sg3- value_to_subtract
        # print(f" sg1 af tahweesh {self.sg1}")

    def distract_on_gunit(self):
        ## check something like random but not quite like
        ## divide and subtract nums
        if self.test:
            numb_to_divide = self.test_num
        else:
            numb_to_divide = np.random.uniform(100, 500)
        ## value to add
        # print(f" sg2 bf tahweesh {self.sg2}")
        # print(f"number {numb_to_divide}, goal {self.g_unit}")
        value_to_add = (self.g_unit[:-1] / numb_to_divide)
        ## add to g
        self.sg2 = self.g_unit[:-1] + value_to_add
        # print(f" sg2 af tahweesh {self.sg2}")

    def distract_on_sg4(self):
        ## check something like random but not quite like
        ## divide and subtract nums
        if self.test:
            numb_to_divide = self.test_num
        else:
            numb_to_divide = np.random.uniform(100, 500)

        value_to_subtract= (self.sg4/numb_to_divide)
        ## subtract from sg3
        # print(f" sg3 bf tahweesh {self.sg3}")
        # print(f"number {numb_to_divide}, goal {self.sg4}")
        self.sg3= self.sg4- value_to_subtract
        # print(f" sg3 af tahweesh {self.sg3}")

    def distract_on_sg2(self):
        ###
        if self.test:
            numb_to_divide = self.test_num
        else:
            numb_to_divide = np.random.uniform(100, 500)

        ## make num  to add and add
        num_to_add= self.sg2/numb_to_divide
        self.sg1= self.sg2 + num_to_add





    def satellite_state(self,state):
        ## if n steps %2==0 to right else to left
        n=self.steps
        if n %2==0 :
            state= int(2)+ state
        else:
            state=  int(-1)- state
        ## make
        return state
