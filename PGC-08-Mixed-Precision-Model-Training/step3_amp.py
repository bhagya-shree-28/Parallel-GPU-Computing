from lab_common import run_experiment, save_result

# Run AMP training with batch size 128
result = run_experiment(use_amp=True, batch_size=128)

# Display and save the results
print(result)
save_result(result)