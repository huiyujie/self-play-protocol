- 3p_v6.1: mcts, fix localzero or lost can only do DONOTHING_ZERO at 1st round, id encoded 
- 3p_v6.5: monte-carlo simulation method, fix 1st round can only do nothing (2 do nothing states)
- 3p_v6.6: mcts method, fix 1st round can only do nothing (2 do nothing states)
- 3p_v6.7: mcts, fix 1st round can only do nothing (2 donothing states), and if only localzero + lost: DONOTHING_ZERO  
- 3p_v6.8: mcts, fix loaclzero or lost can only commit ZERO at 1st round
- 3p_v7.0: mcts, stick with the same crash setting for one run of mcts (no history encoded)
- 3p_v7.1: same as 7.0 but history encoded

- 3p_v8.0: same setting as 6.6, add new implementation
- 3p_v8.1: same setting as 6.6, tune reward function like more localone and commit one, gets higher positive reward
- 3p_v9.4: mcts and fix correct answer in second round. Fix 1st round can only do nothing, use policy network to verify, store positive rewards training samples only (pass all)
- 3p_v9.5: mcts and fix correct answer in both rounds. Fix 1st round can only do nothing, use policy network to verify 

- 3p_v12.0: mcts, load 3p_v11.0, fix close actions, policy network (pass all)
- 3p_v12.1: mcts, load 3p_v11.0, fix close actions, value network (pass all)

- dl_5p_v0.0: standard mcts, value network
- dl_5p_v0.2: standard mcts, tune reward, value network
- dl_5p_v1.0: mcts and fix correct answer, policy network
- dl_5p_v2.0: mcts and fix correct answer, lower learning rate to 0.0001, use huber loss, value network (pass all)