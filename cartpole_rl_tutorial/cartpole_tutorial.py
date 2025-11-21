# cartpole_tutorial.py
import gymnasium as gym
from stable_baselines3 import PPO
import time
import os

print("🚀 Starting CartPole Reinforcement Learning Project!")
print("=" * 60)

# =============================================================================
# PART 1: TEST THE ENVIRONMENT WITH RANDOM ACTIONS
# =============================================================================

def test_environment_random():
    """
    This function tests the CartPole environment with random actions.
    It helps us understand what the environment looks like before training.
    """
    print("\n🎯 PART 1: Testing Environment with Random Actions")
    print("This shows how the cart behaves when we take random actions (left/right)")
    print("The pole will fall quickly because we're not using intelligence yet.")
    print("Close the animation window when you're ready to continue...")
    
    # Create the environment
    # 'render_mode="human"' means we can see the animation
    env = gym.make("CartPole-v1", render_mode="human")
    
    # Reset the environment to start
    # 'observation' contains the current state: [cart position, cart velocity, pole angle, pole angular velocity]
    # 'info' contains additional information
    observation, info = env.reset()
    
    print(f"📊 Initial observation: {observation}")
    print("🔍 Observation meaning: [cart position, cart velocity, pole angle, pole angular velocity]")
    print("🎮 Actions: 0 = LEFT, 1 = RIGHT")
    print("💰 Reward: +1 for every step the pole stays upright")
    
    step_count = 0
    # Run for 500 steps with random actions (so it doesn't run too long)
    for step in range(500):
        # Choose a random action (0 = left, 1 = right)
        action = env.action_space.sample()
        
        # Take the action in the environment
        observation, reward, terminated, truncated, info = env.step(action)
        step_count += 1
        
        # Print progress every 50 steps
        if step % 50 == 0:
            print(f"📈 Step {step}: Action={action}, Reward={reward}, Total Steps={step_count}")
        
        # If the episode ended (pole fell or time limit), reset
        if terminated or truncated:
            print(f"💥 Episode ended at step {step_count}. Pole fell over! Resetting...")
            observation, info = env.reset()
            step_count = 0
    
    # Close the environment
    env.close()
    print("✅ Random action testing completed!")
    print("This demonstrates why we need AI - random actions don't work well!")

# =============================================================================
# PART 2: TRAIN A SMART AGENT USING PPO ALGORITHM
# =============================================================================

def train_agent():
    """
    This function trains an intelligent agent using PPO (Proximal Policy Optimization).
    PPO is a popular reinforcement learning algorithm that learns through trial and error.
    """
    print("\n🤖 PART 2: Training Smart Agent with PPO")
    print("The agent will learn through 10,000 steps of trial and error...")
    print("This is like teaching a baby to walk - lots of falling at first, then improvement!")
    
    # Create environment for training (no rendering for faster training)
    env = gym.make("CartPole-v1")
    
    # Create the PPO model
    # - "MlpPolicy": Use a simple neural network
    # - env: The environment to learn from
    # - verbose=1: Show training progress
    model = PPO("MlpPolicy", env, verbose=1)
    
    print("⏳ Starting training... This may take 1-2 minutes.")
    print("Watch the progress below - you'll see the episode length increase as the agent learns!")
    start_time = time.time()
    
    # Train the model for 10,000 time steps
    model.learn(total_timesteps=10_000)
    
    training_time = time.time() - start_time
    print(f"✅ Training completed in {training_time:.2f} seconds!")
    
    # Save the trained model so we can use it later
    model.save("cartpole_ppo_model")
    print("💾 Model saved as 'cartpole_ppo_model.zip'")
    
    env.close()
    return model

# =============================================================================
# PART 3: TEST THE TRAINED AGENT
# =============================================================================

def test_trained_agent(model):
    """
    This function tests our trained agent to see how well it learned.
    """
    print("\n🎪 PART 3: Testing Trained Agent")
    print("Let's see how smart our agent became!")
    print("Watch the animation - the pole should stay upright much longer now!")
    print("Close the animation window when you're ready to continue...")
    
    # Create environment with rendering to watch the performance
    env = gym.make("CartPole-v1", render_mode="human")
    
    # Reset environment
    obs, info = env.reset()
    
    total_reward = 0
    steps = 0
    episodes = 0
    
    print("🚀 Starting demonstration...")
    
    # Run for 1000 steps
    for step in range(1000):
        # Use the trained model to predict the best action
        action, _ = model.predict(obs)
        
        # Take the action
        obs, reward, terminated, truncated, info = env.step(action)
        
        total_reward += reward
        steps += 1
        
        # Show progress
        if step % 100 == 0:
            print(f"📊 Step {step}: Total reward so far: {total_reward}")
        
        # If episode ended, reset
        if terminated or truncated:
            episodes += 1
            episode_steps = steps % 200 if steps % 200 != 0 else 200
            print(f"🎯 Episode {episodes} completed with {episode_steps} steps!")
            obs, info = env.reset()
            if episodes >= 3:  # Show 3 episodes then stop
                break
    
    env.close()
    print("✅ Trained agent testing completed!")
    print(f"📈 Final Results: {episodes} episodes, {steps} total steps, {total_reward} total reward")
    print("🎉 The agent learned to balance the pole!")

# =============================================================================
# PART 4: COMPARE RANDOM VS TRAINED PERFORMANCE
# =============================================================================

def performance_comparison():
    """
    This function compares random actions vs trained agent without rendering
    """
    print("\n📊 PART 4: Performance Comparison")
    print("Comparing random actions vs trained agent (no animation)...")
    
    # Test random agent
    print("\n🎲 Testing random agent (5 episodes)...")
    env = gym.make("CartPole-v1")
    random_rewards = []
    
    for episode in range(5):
        obs, info = env.reset()
        episode_reward = 0
        for step in range(200):  # Max 200 steps per episode
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            if terminated or truncated:
                break
        random_rewards.append(episode_reward)
        print(f"  Episode {episode + 1}: {episode_reward} steps")
    
    env.close()
    
    # Test trained agent
    print("\n🤖 Testing trained agent (5 episodes)...")
    try:
        model = PPO.load("cartpole_ppo_model")
        env = gym.make("CartPole-v1")
        trained_rewards = []
        
        for episode in range(5):
            obs, info = env.reset()
            episode_reward = 0
            for step in range(200):
                action, _ = model.predict(obs)
                obs, reward, terminated, truncated, info = env.step(action)
                episode_reward += reward
                if terminated or truncated:
                    break
            trained_rewards.append(episode_reward)
            print(f"  Episode {episode + 1}: {episode_reward} steps")
        
        env.close()
        
        # Show comparison
        print("\n" + "="*50)
        print("📈 PERFORMANCE COMPARISON RESULTS")
        print("="*50)
        random_avg = sum(random_rewards)/len(random_rewards)
        trained_avg = sum(trained_rewards)/len(trained_rewards)
        improvement = trained_avg / random_avg
        
        print(f"🎲 Random Agent Average: {random_avg:.1f} steps")
        print(f"🤖 Trained Agent Average: {trained_avg:.1f} steps")
        print(f"🚀 Improvement: {improvement:.1f}x better!")
        
        if improvement > 5:
            print("🎉 Excellent results! The AI learned very well!")
        elif improvement > 2:
            print("👍 Good results! The AI learned effectively!")
        else:
            print("🤔 The AI is learning, but might need more training.")
            
    except FileNotFoundError:
        print("❌ Trained model not found. Please run training first (Option 2 or 3).")

# =============================================================================
# MAIN EXECUTION - USER INTERFACE
# =============================================================================

def main():
    print("🤖 CartPole Reinforcement Learning Tutorial")
    print("This program will teach an AI to balance a pole on a cart!")
    print("\n📖 What you'll learn:")
    print("  • How reinforcement learning works")
    print("  • How AI learns through trial and error") 
    print("  • The difference between random and intelligent behavior")
    print("=" * 60)
    
    while True:
        print("\n🎮 CHOOSE AN OPTION:")
        print("1. 🎲 Watch random actions (pole falls quickly)")
        print("2. 🤖 Train the AI agent (see learning process)")
        print("3. 🎪 Watch trained AI (pole stays balanced)")
        print("4. 📊 Compare performance (see improvement)")
        print("5. 🚀 Run complete tutorial (1 → 2 → 3 → 4)")
        print("6. ❌ Exit")
        
        choice = input("\nEnter your choice (1-6): ").strip()
        
        if choice == "1":
            test_environment_random()
        elif choice == "2":
            if os.path.exists("cartpole_ppo_model.zip"):
                overwrite = input("Model already exists. Overwrite? (y/n): ").strip().lower()
                if overwrite != 'y':
                    continue
            model = train_agent()
        elif choice == "3":
            if os.path.exists("cartpole_ppo_model.zip"):
                model = PPO.load("cartpole_ppo_model")
                test_trained_agent(model)
            else:
                print("❌ No trained model found. Please train first (option 2).")
        elif choice == "4":
            performance_comparison()
        elif choice == "5":
            print("\n🚀 RUNNING COMPLETE TUTORIAL...")
            print("=" * 40)
            input("Press Enter to see RANDOM behavior...")
            test_environment_random()
            
            input("\nPress Enter to TRAIN the AI agent...")
            model = train_agent()
            
            input("\nPress Enter to see TRAINED AI performance...")
            test_trained_agent(model)
            
            input("\nPress Enter to see PERFORMANCE COMPARISON...")
            performance_comparison()
            
            print("\n🎉 TUTORIAL COMPLETED! You've seen the full RL process!")
            break
        elif choice == "6":
            print("👋 Thanks for learning about Reinforcement Learning!")
            break
        else:
            print("❌ Invalid choice. Please enter 1-6.")

if __name__ == "__main__":
    main()