# How cheaply can we fine-tune?

2027 is the year of sovereign AI, it is the year of physical AI, it is also half a pair of twin primes! We celebrate the first two by conducting a small experiment. How cheaply can you modify SmolVLA to demonstrate novel capabilities in a simulator? For simple behaviors the answer is very!

We choose SmolVLA, in particular a LIBERO checkpoint for its standardized benchmarking and testing regime. We focus on a key impediment in industrial automation today, autonomous recovery of a failed action. To demonstrate, we simulate a simple bowl grabbing task and measure the response of the base checkpoint when the bowl is suddenly reset, simulating a slipped grasp. We focus on two methods of improving capability, fine-tuning on an LLM authored policy and concomitant simulations, and weight space editing by a frontier model.

---

The headline result: most of the recovery success-rate could be achieved in as few as 10 demonstrations in fine-tune, weight space editing still isn’t ready for prime-time.

[![Three runs from one start, side by side](media/three-runs.png)](media/three-runs.mp4)

Video: [media/three-runs.mp4](media/three-runs.mp4)

One start, three runs, in step. Left: the stock policy loses the bowl and carries nothing to the plate. Middle: the same policy with a rescue program running. Right: the fine-tuned policy recovers with no program running.

## 1. The result

![Each point is one model. Up is more recoveries from the lost grasp; right is more of the ten standard tasks kept. The hollow point changes no weights. Simulation, LIBERO-Spatial; each suite score is one run of 100 episodes.](media/scatter.svg)

*Each point is one model. Up is more recoveries from the lost grasp; right is more of the ten standard tasks kept. The hollow point changes no weights. Simulation, LIBERO-Spatial; each suite score is one run of 100 episodes.*



## 2. The setup
We're using the `lerobot/smolvla_libero` checkpoint. We task the model with picking up a bowl and placing it on a plate nearby, however after the initial grasp we reset the bowl to emulate a slip and confound the policy. On the base checkpoint, the policy fails to recognize it lost the bowl.

## 3. Fine-tuning on model-written rescues

- A rescue: a program takes over the arm after the bowl is put back, goes back for it and finishes the task. The episode, with the empty-handed steps cut out, becomes one demonstration.
- Tuned rescue program: written by Claude inside the project, with the grasp offsets, heights and thresholds adjusted over many tries against the simulator. 40 of 40 on the evaluation starts.
- One-shot rescue program: a fresh Claude Opus 5.5 with none of the project's context, one prompt file, told to write one program file and use no other tool. The prompt held the task, the interface and every control step of three failed episodes of the stock policy; no grasp offset, height, speed or threshold chosen by a person. One call of 128,136 tokens. Its program completed 39 of 40.
- Fine-tuning: from the public checkpoint, 1,000 steps, batch 64, learning rate 5e-5. Only the action expert trains (99.9M parameters); the vision-language model is frozen (350M).
- Cost: about 17 minutes on one L40S, about $0.80 to $0.90 a run.
- Fine-tuned on 100 rescues from the tuned program: 38 of 40 (95% interval 84% to 99%), 20 of 20 undisturbed.
- Fine-tuned on 100 rescues from the one-shot program: 35 of 40 (74% to 95%), 19 of 20 undisturbed.
- Two controls trained without rescues (more of the same task; more frames of it): 0 of 40 each.

![Recoveries of 40 held-out disturbed starts against the number of rescue demonstrations, with 95% Wilson intervals. The curve is flat from ten. On the standard suite the 10-demonstration model does 33 of 100 and the 100-demonstration model 45; stock does 84.](media/dose.svg)

*Recoveries of 40 held-out disturbed starts against the number of rescue demonstrations, with 95% Wilson intervals. The curve is flat from ten. On the standard suite the 10-demonstration model does 33 of 100 and the 100-demonstration model 45; stock does 84.*

- Dose, rescues from the tuned program: 10, 25, 50, 100 rescues give 37, 37, 36, 38 of 40. No trend. Rescues were repeated in the smaller sets so that rescue frames were the same share of training.
- Undisturbed, same sets: 17, 19, 18, 20 of 20.
- Not a memorised path: with the bowl returned 4 cm from where every rescue had it, the 100-rescue model recovers in 32 of 40; stock in 0.
- The cost: on the standard suite stock does 84; the 100-rescue model 45; the one-shot program's 100-rescue model 38; the 10-rescue model 33. The trained task stays at 10 of 10 in every one.
- The fix: add episodes from SmolVLA's own training set, spread evenly over its 40 tasks. With 120 added (3 a task, 7% of the set, 55% of the fine-tuning frames): 35 of 40 and suite 80. With 440 added (11 a task, 81% of frames): 29 of 40 and suite 83.
- On a second suite, LIBERO-Object, the 120-episode model does 87 of 100 against stock's 77.

## 4. What the fine-tune changed

- We subtracted the stock weights from the 100-rescue model's and added parts of the difference back to stock. Nothing was retrained.
- The difference touches only the action expert; the vision-language model is byte-identical.
- The difference is spread evenly over the action expert's 16 layers.

![Recoveries of 40 when only part of the 100-demonstration fine-tune's weight change is added back to the stock model. Nothing is retrained.](media/dissect.svg)

*Recoveries of 40 when only part of the 100-demonstration fine-tune's weight change is added back to the stock model. Nothing is retrained.*

![Episodes done of 10 on each LIBERO-Spatial task (columns 0 to 9; task 2 is the one the rescues were recorded on). Darker is more. One run of 100 per row.](media/heat.svg)

*Episodes done of 10 on each LIBERO-Spatial task (columns 0 to 9; task 2 is the one the rescues were recorded on). Darker is more. One run of 100 per row.*

- Attention weights only: 38 of 40, 20 of 20 undisturbed, suite 74.
- MLP weights only: 6 of 40.
- Layers 0 to 5 only: 17. Layers 6 to 10: 7. Layers 11 to 15: 1.
- 25%, 50%, 75% of the whole difference: 6, 25, 39 of 40.
- Reading: the recovery is carried by the attention change; most of the damage to the other tasks comes with the MLP change (suite 45 with both, 74 with attention alone).
- This is a fine-tune of both with half thrown away afterwards. Training attention alone from the start has not been run.

## 5. Editing the weights directly

- The idea: skip training. Compute, in closed form, new weights for a few units so the model retreats and reopens its hand when the hand is shut on nothing.
- Where: 14 units of the last MLP of the action expert (the layer has 2,048), chosen as the ones contributing least.
- What makes it possible: at that layer the finger gap, the hand's position and the action being drafted can each be read off with a linear map (finger gap R² 0.97; position within 1.4 to 3.2 cm).
- Designed and built by Claude in one night on CPU; no gradient step at any point.

![Recoveries of 40 for each version of the closed-form edit to 14 neurons of the action expert's last MLP, with two controls. No training at any step.](media/edits.svg)

*Recoveries of 40 for each version of the closed-form edit to 14 neurons of the action expert's last MLP, with two controls. No training at any step.*

- First version, fitted on states the stock model visits: 1 of 40, the same as stock.
- Refitted on states recorded from the edited model itself: 14 of 40. With the position read-out refitted too: 16 of 40, 19 of 20 undisturbed.
- Controls: the same edit with its sign reversed, 0 of 40; with a random direction for the trigger, 0 of 40.
- A further refit of the trigger made it worse: 7 of 40.
- How it fails: the arm retreats but the hand does not reopen at home, so the bowl is never picked up again.
- Standard suite: 42 of 100, as bad as fine-tuning without original data.
- No published work we found compares an edit with a fine-tune on a robot policy.

## 6. The baseline that changes no weights

- The reflex: code beside the stock policy. If the finger gap stays under 3 mm for 8 control steps (holding the bowl it is 3.9 to 11 mm), open the hand, return the arm to its start pose, discard the queued actions, hand back to the policy.
- 38 of 40 disturbed. 20 of 20 undisturbed, never fired.
- Standard suite: 87 of 100; it fired in 11 of the 100 episodes.
- A version with no memory of earlier steps: 31 of 40.
- What it needs: a person to name the failure, a sensor that shows it, and a stock policy that succeeds on a second try.
- Bowl returned 4 cm away: 30 of 40 (the 100-rescue fine-tune does 32).

## 7. Toward on-premises industrial intelligence

- Each fine-tune: 10 to 100 demonstrations completely simulated, 17 minutes of one GPU, under a dollar.
- Every demonstration came from a program a language model wrote. Written in one attempt from three failed episodes: 35 of 40 at 100 rescues. The 10-to-100 series used the program tuned against the simulator.
- The change is confined to the action expert (99.9M of 450M parameters), and its attention part alone carries the recovery.
- Evaluation and the weight edit ran on a 16-core CPU with no GPU.
- Next: 10 rescues with original data mixed in; training attention alone; the same on a real arm.

## 8. Limits

- One task, one kind of failure, one model.
- Each model was trained once and each suite score is one run of 100 episodes. Two trainings on the same 100 rescues gave 38 and 34 of 40.
- The kept-suite result used 100 rescues, not 10.
