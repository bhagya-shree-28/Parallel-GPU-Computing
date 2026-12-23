from lab_common import run_experiment, save_result

# Run normal FP32 training with batch size 128
result = run_experiment(use_amp=False, batch_size=128)

# Display and save the results
print(result)
save_result(result)