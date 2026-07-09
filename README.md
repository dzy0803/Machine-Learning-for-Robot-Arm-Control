# Machine Learning for Robot Arm Control

This project studies machine-learning-based control for a simulated 7-degree-of-freedom Franka Panda robot arm. It combines classical robot control, trajectory generation, inverse/differential kinematics, and supervised learning models to improve joint trajectory prediction and end-effector motion quality.

The work is organized around three main stages:

- correcting an erroneous motor behavior model with neural networks;
- learning joint trajectories for new Cartesian goal positions;
- integrating trained models into a Panda robot simulation and comparing control smoothness, position error, and torque behavior.

<p align="center">
  <img src="assests/robotarm.png" alt="Robot arm" width="760">
  <br>
  <img src="assests/robotarm2.png" alt="Robot arm simulation" width="760">
</p>

## Project Context

The robot arm must move from an initial pose to target end-effector locations while keeping the trajectory accurate, smooth, and physically feasible. The project explores whether machine learning can reduce modeling errors and replace expensive real-time optimization with fast learned joint-position prediction.

The project uses:

- a simulated Franka Panda manipulator with 7 actuated joints;
- PyBullet-based simulation through the custom `simulation_and_control` package;
- Pinocchio wrappers for kinematics and dynamics;
- PyTorch MLPs for neural-network regression;
- scikit-learn Random Forest regressors for comparison;
- cubic spline references for smooth Cartesian motion;
- feedback linearization torque control for simulation execution.

## Technical Pipeline

### Task 1: Correcting an Erroneous Motor Model

The first task focuses on a simplified motor model with unmodeled damping. A PD controller generates torque:

```text
tau(t) = Kp(theta_target(t) - theta(t)) + Kd(theta_dot_target(t) - theta_dot(t))
```

The ideal acceleration is modeled as `tau / m`, while the actual acceleration includes damping:

```text
theta_ddot_actual(t) = (tau(t) - b * theta_dot(t)) / m
```

The neural network learns the correction term between the ideal and damped model. The correction is then injected back into the acceleration update so that the corrected system tracks the desired sinusoidal trajectory more closely.

Implemented models:

- `ShallowCorrectorMLP`: one hidden layer;
- `DeepCorrectorMLP`: two hidden layers;
- ReLU activations;
- MSE loss;
- Adam optimizer;
- synthetic sinusoidal target trajectory with 1000 samples;
- experiments over hidden-unit count, learning rate, batch size, and training time.

The report shows that MLP correction substantially reduces the position error compared with pure PD control, and deeper/wider networks generally improve correction quality when tuned carefully.

### Task 2: Learning Joint Trajectories for Goal Positions

The second task trains supervised models to predict desired joint positions from compact trajectory descriptors.

The training input is:

```text
X(t) = [t, x_goal, y_goal, z_goal]
```

The output is one predicted joint angle. Seven separate regressors are trained, one for each Panda joint:

```text
q_j(t) = f_j(t, x_goal, y_goal, z_goal), j = 1..7
```

Data is generated in `data_generator.py` by:

- sampling random goal positions within the workspace bounds:
  - `x_goal` in `[0.6, 0.8]`;
  - `y_goal` in `[-0.1, 0.1]`;
  - `z_goal = 0.12`;
- creating a 5-second cubic spline Cartesian trajectory;
- using Cartesian differential kinematics to compute desired joint positions and velocities;
- applying velocity limits for safety;
- executing the trajectory in simulation with feedback linearization;
- saving time stamps, goal positions, and measured joint positions to `data.pkl`.

Two model families are trained and compared:

- MLP regressors in `task_21.py`;
- Random Forest regressors in `task_22.py`.

Evaluation uses:

- train/test split of 80% / 20%;
- Mean Squared Error (MSE);
- R2 score;
- final end-effector Cartesian position error;
- generalization to 10 unseen random goal positions.

### Task 3: Integrating Models into Robot Control

The third task loads trained models and uses them to control the simulated Panda robot.

For each new goal position:

1. The selected ML model predicts a full 7-joint trajectory over time.
2. Desired joint velocities are computed with numerical differentiation.
3. Velocities are clipped to robot joint velocity limits.
4. A feedback linearization controller computes torque commands.
5. The simulator logs measured joint positions, velocities, tracking error, and control torque.

The controller structure follows:

```text
e_q = q_des - q_mes
e_qdot = qdot_des - qdot_mes
u = Kp * e_q + Kd * e_qdot
tau_cmd = M(q) * u + C(q, qdot) * qdot + G(q)
```

In the provided simulation script, the model family can be selected with:

```python
neural_network_or_random_forest = "random_forest"
# or
neural_network_or_random_forest = "neural_network"
```

The report compares MLP and Random Forest trajectories in terms of:

- desired vs measured joint positions;
- joint velocity tracking;
- position tracking error;
- torque spikes and torque norm;
- motion smoothness in the Panda simulation.

## Model Comparison and Findings

The main conclusion is that MLP models produce smoother and more accurate joint trajectories than Random Forest models for this robot-control setting.

Key observations from the report:

- MLPs can learn continuous nonlinear relationships between time, goal position, and joint angles.
- MLP trajectory outputs are smoother and need less post-processing.
- Random Forest models can achieve useful regression accuracy, but their piecewise-constant structure can introduce discontinuities in joint trajectories.
- These discontinuities can cause sudden velocity changes, torque spikes, and less stable robot motion.
- Increasing Random Forest depth improves smoothness compared with very shallow trees, but does not fully remove discontinuities.
- EMA and Gaussian smoothing filters reduce Random Forest trajectory discontinuities, but add delay and extra complexity.
- For real-time manipulator control, the report favors neural networks because they better balance accuracy, smoothness, and responsiveness.

## Important Implementation Details

### Cubic Spline Reference

Cartesian end-effector trajectories are generated with a cubic polynomial for each axis:

```text
p(t) = p0 + 3(pf - p0)t^2 / T^2 - 2(pf - p0)t^3 / T^3
```

This enforces:

- correct start and goal positions;
- zero initial velocity;
- zero final velocity;
- smoother motion than direct step commands.

### Differential Kinematics

The system maps Cartesian velocity commands into joint velocities using the geometric Jacobian and its Moore-Penrose pseudoinverse:

```text
qdot_des = J(q)^+ * xdot_cmd
```

This provides a practical bridge between end-effector-space trajectory planning and joint-space control.

### Feedback Linearization

The feedback linearization controller compensates for robot dynamics using inertia, Coriolis/centrifugal, and gravity terms. This allows the learned desired trajectory to be executed as torque commands instead of only as kinematic references.

### Smoothing Filters

For Random Forest outputs, the report investigates:

- Exponential Moving Average (EMA);
- Gaussian filtering.

The filters reduce discontinuities in predicted joint positions and velocities. However, the report notes that filtering can introduce latency, so it is a mitigation strategy rather than a complete replacement for smoother model outputs.

## How to Run

Install the project package from the simulation folder:

```bash
cd code/simulation_and_control
pip install -e .
```

Run the synthetic motor-correction experiment:

```bash
cd code
python task1_alt.py
```

Generate trajectory data:

```bash
cd code
python data_generator.py
```

Train MLP joint predictors:

```bash
cd code
python task_21.py
```

Train Random Forest joint predictors:

```bash
cd code
python task_22.py
```

Run the simulation control comparison:

```bash
cd code
python task3.py
```

## Dependencies

The report records the main experimental environment as:

- Python 3.11.10;
- NumPy 1.26.4;
- PyTorch 2.5.1;
- Matplotlib 3.9.1;
- Seaborn 0.13.2;
- Pandas 2.2.2;
- scikit-learn 1.5.1;
- Joblib 1.4.2;
- Graphviz 0.20.3;
- PyBullet and the local `simulation_and_control` package.

## Results Summary

The experiments show that machine learning can improve robot arm control in two complementary ways:

- Task 1 demonstrates that MLPs can learn correction terms for unmodeled motor dynamics and reduce trajectory tracking error.
- Task 2 demonstrates that learned regressors can predict 7-joint trajectories from compact goal descriptors.
- Task 3 demonstrates that learned trajectories can be integrated into torque-level Panda simulation control.

Overall, the MLP approach is more suitable for this project because it produces smoother trajectories and avoids the severe torque discontinuities observed in Random Forest outputs. Random Forest smoothing with EMA or Gaussian filters improves stability, but the added delay and post-processing make it less attractive for real-time robot control.

Future work suggested by the report includes:

- trying alternative models such as XGBoost;
- exploring recurrent neural networks for temporal trajectory modeling;
- using systematic hyperparameter search such as grid search or Bayesian optimization;
- validating the learned controllers on real robot hardware rather than only in simulation.

## Project Documents

- [Full report PDF](assests/report.pdf)

<p align="center">
  <a href="assests/report.pdf">
    <button>Click to View Full Report PDF / &#28857;&#20987;&#26597;&#30475;&#25253;&#21578;</button>
  </a>
</p>

## Report Preview

![Report page 01](report/Group_25_ML_for_Robotics_01.png)
![Report page 02](report/Group_25_ML_for_Robotics_02.png)
![Report page 03](report/Group_25_ML_for_Robotics_03.png)
![Report page 04](report/Group_25_ML_for_Robotics_04.png)
![Report page 05](report/Group_25_ML_for_Robotics_05.png)
![Report page 06](report/Group_25_ML_for_Robotics_06.png)
![Report page 07](report/Group_25_ML_for_Robotics_07.png)
![Report page 08](report/Group_25_ML_for_Robotics_08.png)
![Report page 09](report/Group_25_ML_for_Robotics_09.png)
![Report page 10](report/Group_25_ML_for_Robotics_10.png)
![Report page 11](report/Group_25_ML_for_Robotics_11.png)
![Report page 12](report/Group_25_ML_for_Robotics_12.png)
![Report page 13](report/Group_25_ML_for_Robotics_13.png)
![Report page 14](report/Group_25_ML_for_Robotics_14.png)
![Report page 15](report/Group_25_ML_for_Robotics_15.png)
![Report page 16](report/Group_25_ML_for_Robotics_16.png)
![Report page 17](report/Group_25_ML_for_Robotics_17.png)
![Report page 18](report/Group_25_ML_for_Robotics_18.png)
![Report page 19](report/Group_25_ML_for_Robotics_19.png)
![Report page 20](report/Group_25_ML_for_Robotics_20.png)
![Report page 21](report/Group_25_ML_for_Robotics_21.png)
![Report page 22](report/Group_25_ML_for_Robotics_22.png)
![Report page 23](report/Group_25_ML_for_Robotics_23.png)
![Report page 24](report/Group_25_ML_for_Robotics_24.png)
![Report page 25](report/Group_25_ML_for_Robotics_25.png)
![Report page 26](report/Group_25_ML_for_Robotics_26.png)
![Report page 27](report/Group_25_ML_for_Robotics_27.png)
![Report page 28](report/Group_25_ML_for_Robotics_28.png)
![Report page 29](report/Group_25_ML_for_Robotics_29.png)
![Report page 30](report/Group_25_ML_for_Robotics_30.png)
![Report page 31](report/Group_25_ML_for_Robotics_31.png)
![Report page 32](report/Group_25_ML_for_Robotics_32.png)
![Report page 33](report/Group_25_ML_for_Robotics_33.png)
![Report page 34](report/Group_25_ML_for_Robotics_34.png)
![Report page 35](report/Group_25_ML_for_Robotics_35.png)
![Report page 36](report/Group_25_ML_for_Robotics_36.png)
![Report page 37](report/Group_25_ML_for_Robotics_37.png)
![Report page 38](report/Group_25_ML_for_Robotics_38.png)
![Report page 39](report/Group_25_ML_for_Robotics_39.png)
![Report page 40](report/Group_25_ML_for_Robotics_40.png)
![Report page 41](report/Group_25_ML_for_Robotics_41.png)
