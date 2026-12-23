from lab_common import run_experiment, save_result

batch_sizes = [32, 64, 128, 256]

for batch_size in batch_sizes:
    print(f"\n{'='*50}")
    print(f"Testing FP32 with batch size {batch_size}")
    print(f"{'='*50}")

    result = run_experiment(
        use_amp=False,
        batch_size=batch_size
    )
    print(result)
    save_result(result)

    print(f"\n{'='*50}")
    print(f"Testing AMP with batch size {batch_size}")
    print(f"{'='*50}")

    result = run_experiment(
        use_amp=True,
        batch_size=batch_size
    )
    print(result)
    save_result(result)