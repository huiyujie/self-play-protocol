# ISSUES
### Questions about py_environment and tf_environment
- During data collection: I use *PyTFEagerPolicy* + *py_env*, which is fine. But if I try to use *agent.policy* + *tf_env*,
I get issue when fetch data.
- During evaluation: I have to use *agent.policy* + *tf_env*