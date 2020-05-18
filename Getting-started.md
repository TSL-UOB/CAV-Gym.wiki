```python
import gym

from agents import RandomDynamicActorAgent, RandomTrafficLightAgent

env = gym.make('PelicanCrossing-v0')
# env.actors = [Car(...), Car(...), PelicanCrossing(...), Pedestrian(...), Pedestrian(...)]
agents = [RandomDynamicActorAgent(), RandomDynamicActorAgent(), RandomTrafficLightAgent(), RandomDynamicActorAgent(), RandomDynamicActorAgent()]

episodes = 1
max_timesteps = 1000

for episode in range(episodes):
    joint_observation = env.reset()
    done = False

    for agent in agents:
        agent.reset()

    for timestep in range(max_timesteps):
        env.render()

        if done:
            print(f"episode {episode+1} terminated after {timestep} timestep(s)")
            break

        previous_joint_observation = joint_observation
        joint_action = [agent.choose_action(previous_observation, action_space) for agent, previous_observation, action_space in zip(agents, previous_joint_observation, env.action_space)]
        joint_observation, joint_reward, done, info = env.step(joint_action)

        print(f"{timestep}: {previous_joint_observation} {joint_action} -> {joint_observation} {joint_reward} {done} {info}")

env.close()
```