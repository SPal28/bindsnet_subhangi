import argparse
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision import transforms
from tqdm import tqdm

from bindsnet.datasets import MNIST
from bindsnet.encoding import PoissonEncoder
from bindsnet.network import Network
from bindsnet.network.topology_features import Weight
from bindsnet.learning.MCC_learning import PostPre
from bindsnet.network.monitors import Monitor
from bindsnet.network.nodes import Input, LIFNodes
from bindsnet.network.topology import MulticompartmentConnection


# --------------------------------------------------
# 1. Command-line arguments
# --------------------------------------------------

parser = argparse.ArgumentParser(
    description="Create MNIST splits and measure the untrained SNN baseline on HPC."
)

parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--n_neurons", type=int, default=100)
parser.add_argument("--n_workers", type=int, default=0)
parser.add_argument("--time", type=int, default=250)
parser.add_argument("--dt", type=float, default=1.0)
parser.add_argument("--intensity", type=float, default=64.0)
parser.add_argument("--baseline_examples", type=int, default=10000)
parser.add_argument("--validation_size", type=int, default=5000)
parser.add_argument(
    "--output_dir",
    type=str,
    default="/cluster/home/spal02/bindsnet_graphs/baseline",
)
parser.add_argument(
    "--data_root",
    type=str,
    default=os.path.join("..", "..", "data", "MNIST"),
)
parser.add_argument("--no_progress", action="store_true")

parser.add_argument("--gpu", dest="gpu", action="store_true")
parser.set_defaults(gpu=False)

args = parser.parse_args()

seed = args.seed
n_neurons = args.n_neurons
n_workers = args.n_workers
time = args.time
dt = args.dt
intensity = args.intensity
baseline_examples = args.baseline_examples
validation_size = args.validation_size
output_dir = args.output_dir
mnist_root = args.data_root
gpu = args.gpu

n_steps = int(round(time / dt))
if n_steps <= 0:
    raise ValueError("time / dt must be greater than 0.")

job_id = os.environ.get("SLURM_JOB_ID", "local")
disable_tqdm = args.no_progress or (not sys.stdout.isatty())


# --------------------------------------------------
# 2. Set random seeds, CPU threads, and device
# --------------------------------------------------

np.random.seed(seed)
torch.manual_seed(seed)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

device = torch.device("cuda" if (torch.cuda.is_available() and gpu) else "cpu")
use_cuda = device.type == "cuda"

if gpu and not use_cuda:
    print("Warning: --gpu was set, but CUDA is not available. Falling back to CPU.")

slurm_cpus = os.environ.get("SLURM_CPUS_PER_TASK")
if slurm_cpus is not None:
    num_threads = max(1, int(slurm_cpus))
else:
    num_threads = max(1, (os.cpu_count() or 2) - 1)

torch.set_num_threads(num_threads)

print(f"Slurm Job ID: {job_id}")
print(f"Running on device: {device} (PyTorch CPU threads: {num_threads})")


# --------------------------------------------------
# 3. Create output and data directories
# --------------------------------------------------

os.makedirs(output_dir, exist_ok=True)
os.makedirs(mnist_root, exist_ok=True)

print("Saving baseline results to:", output_dir)
print("Using MNIST data root:", mnist_root)


# --------------------------------------------------
# 4. Load MNIST datasets and create train/val split
# --------------------------------------------------

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Lambda(lambda x: x * intensity),
])

encoder = PoissonEncoder(time=time, dt=dt)

# Official MNIST training set: 60,000 images.
full_train_dataset = MNIST(
    encoder,
    None,
    root=mnist_root,
    download=True,
    train=True,
    transform=transform,
)

# Official MNIST testing set: 10,000 images.
test_dataset = MNIST(
    encoder,
    None,
    root=mnist_root,
    download=True,
    train=False,
    transform=transform,
)

# Reserve part of the official training set for validation.
if validation_size <= 0 or validation_size >= len(full_train_dataset):
    raise ValueError("validation_size must be between 1 and 59,999.")

train_size = len(full_train_dataset) - validation_size

split_generator = torch.Generator().manual_seed(seed)

train_dataset, validation_dataset = torch.utils.data.random_split(
    full_train_dataset,
    [train_size, validation_size],
    generator=split_generator,
)

print("\nDataset split:")
print("Training images:", len(train_dataset))
print("Validation images:", len(validation_dataset))
print("Testing images:", len(test_dataset))

# Save the exact split indices so the same split can be reused later.
split_path = os.path.join(output_dir, f"mnist_split_seed_{seed}.pt")

torch.save(
    {
        "seed": seed,
        "train_indices": list(train_dataset.indices),
        "validation_indices": list(validation_dataset.indices),
    },
    split_path,
)

print("Saved dataset split:", split_path)


def seed_worker(worker_id):
    worker_seed = seed + worker_id
    np.random.seed(worker_seed)
    torch.manual_seed(worker_seed)


# The testing DataLoader is not shuffled so evaluation order is consistent.
test_dataloader = torch.utils.data.DataLoader(
    test_dataset,
    batch_size=1,
    shuffle=False,
    num_workers=n_workers,
    pin_memory=use_cuda,
    worker_init_fn=seed_worker if n_workers > 0 else None,
)


# --------------------------------------------------
# 5. Build the SNN architecture
# --------------------------------------------------

network = Network(dt=dt)

# Input layer: 784 neurons.
inpt = Input(
    784,
    shape=(1, 28, 28),
    traces=True,
)
network.add_layer(inpt, name="I")

# Reservoir layer with per-neuron thresholds.
reservoir_thresh = -70.0 + torch.randn(n_neurons, dtype=torch.float32)
reservoir = LIFNodes(
    n_neurons,
    traces=True,
    thresh=reservoir_thresh,
)
network.add_layer(reservoir, name="R")

# Output layer: 10 neurons representing digits 0-9.
output = LIFNodes(
    10,
    traces=True,
    thresh=-51.0,
)
network.add_layer(output, name="O")


# --------------------------------------------------
# 6. Build connections
# --------------------------------------------------

# Input -> Reservoir.
C1_w = 0.5 * torch.randn(inpt.n, reservoir.n)
IR_weight_feature = Weight(name="IRweight", value=C1_w)
C1 = MulticompartmentConnection(
    source=inpt,
    target=reservoir,
    device=device,
    pipeline=[IR_weight_feature],
)

# Reservoir -> Reservoir (recurrent).
C2_w = 0.5 * torch.randn(reservoir.n, reservoir.n)
RR_weight_feature = Weight(name="RRweight", value=C2_w)
C2 = MulticompartmentConnection(
    source=reservoir,
    target=reservoir,
    device=device,
    pipeline=[RR_weight_feature],
)

# Reservoir -> Output (STDP connection, disabled during baseline).
C3_w = 0.5 * torch.rand(reservoir.n, output.n)
RO_weight_feature = Weight(
    name="ROweight",
    value=C3_w,
    learning_rule=PostPre,
    nu=(1e-2, 1e-2),
    enforce_polarity=True,
)
C3 = MulticompartmentConnection(
    source=reservoir,
    target=output,
    device=device,
    pipeline=[RO_weight_feature],
)

# Output -> Output (recurrent inhibition).
inh = -5.0 * (torch.ones(output.n, output.n) - torch.eye(output.n))
output_inhibition_weight_feature = Weight(name="O_inh", value=inh)
C4 = MulticompartmentConnection(
    source=output,
    target=output,
    device=device,
    pipeline=[output_inhibition_weight_feature],
)

network.add_connection(C1, source="I", target="R")
network.add_connection(C2, source="R", target="R")
network.add_connection(C3, source="R", target="O")
network.add_connection(C4, source="O", target="O")


# --------------------------------------------------
# 7. Set up spike monitors and move network to device
# --------------------------------------------------

reservoir_monitor = Monitor(
    reservoir,
    ["s"],
    time=time,
    device=device,
)

output_monitor = Monitor(
    output,
    ["s"],
    time=time,
    device=device,
)

network.add_monitor(reservoir_monitor, name="R_spikes")
network.add_monitor(output_monitor, name="O_spikes")

network.to(device)


# --------------------------------------------------
# 8. Save initial weights
# --------------------------------------------------

initial_weights_path = os.path.join(output_dir, f"initial_weights_seed_{seed}.pt")

torch.save(
    {
        "IR": IR_weight_feature.value.detach().cpu(),
        "RR": RR_weight_feature.value.detach().cpu(),
        "RO": RO_weight_feature.value.detach().cpu(),
        "O_inh": output_inhibition_weight_feature.value.detach().cpu(),
    },
    initial_weights_path,
)

print("Saved initial weights:", initial_weights_path)

initial_RO_weights = RO_weight_feature.value.detach().cpu().clone()


# --------------------------------------------------
# 9. Evaluate the untrained network
# --------------------------------------------------

def evaluate_baseline(dataloader, max_examples):
    """
    Evaluate the network without clamping or learning.
    Predictions use output neuron spike counts across the simulation window.
    """
    predictions = []
    true_labels = []
    output_spike_counts = []
    no_spike_images = 0

    progress = tqdm(
        enumerate(dataloader),
        total=min(max_examples, len(dataloader)),
        desc="Baseline testing",
        disable=disable_tqdm,
    )

    with torch.no_grad():
        for i, data_point in progress:
            if i >= max_examples:
                break

            datum = data_point["encoded_image"].view(
                n_steps, 1, 1, 28, 28
            ).to(device, non_blocking=use_cuda)

            true_label = int(data_point["label"].item())

            network.run(inputs={"I": datum}, time=time)

            output_spikes = output_monitor.get("s")
            spike_counts = output_spikes.sum(dim=0).squeeze(0)
            predicted_label = int(torch.argmax(spike_counts).item())

            if spike_counts.sum().item() == 0:
                no_spike_images += 1

            predictions.append(predicted_label)
            true_labels.append(true_label)
            output_spike_counts.append(spike_counts.detach().cpu().numpy())

            output_monitor.reset_state_variables()
            reservoir_monitor.reset_state_variables()
            network.reset_state_variables()

            if not disable_tqdm and (i + 1) % 100 == 0:
                current_accuracy = (
                    np.mean(np.array(predictions) == np.array(true_labels)) * 100.0
                )
                progress.set_postfix(accuracy=f"{current_accuracy:.2f}%")

    predictions_arr = np.array(predictions)
    true_labels_arr = np.array(true_labels)
    output_spike_counts_arr = np.array(output_spike_counts)

    if len(predictions_arr) == 0:
        raise RuntimeError("No test images were evaluated. Check baseline_examples.")

    accuracy = float(np.mean(predictions_arr == true_labels_arr) * 100.0)
    no_spike_percentage = float((no_spike_images / len(predictions_arr)) * 100.0)

    return (
        accuracy,
        predictions_arr,
        true_labels_arr,
        output_spike_counts_arr,
        no_spike_percentage,
    )


original_learning_rule = RO_weight_feature.learning_rule

try:
    RO_weight_feature.learning_rule = None

    (
        baseline_accuracy,
        predictions,
        true_labels,
        output_spike_counts,
        no_spike_percentage,
    ) = evaluate_baseline(test_dataloader, baseline_examples)

finally:
    RO_weight_feature.learning_rule = original_learning_rule


final_RO_weights = RO_weight_feature.value.detach().cpu()
weights_unchanged = bool(torch.equal(initial_RO_weights, final_RO_weights))

print("Output weights unchanged during baseline:", weights_unchanged)

if not weights_unchanged:
    raise RuntimeError(
        "The reservoir-to-output weights changed during baseline testing."
    )


# --------------------------------------------------
# 10. Save baseline results
# --------------------------------------------------

results_path = os.path.join(output_dir, f"baseline_results_seed_{seed}.csv")

with open(results_path, "w", newline="") as csv_file:
    writer = csv.writer(csv_file)
    writer.writerow(["image_index", "true_label", "predicted_label", "correct"])

    for i, (true_label, predicted_label) in enumerate(zip(true_labels, predictions)):
        writer.writerow([
            i,
            int(true_label),
            int(predicted_label),
            int(true_label == predicted_label),
        ])

summary_path = os.path.join(output_dir, f"baseline_summary_seed_{seed}.txt")

with open(summary_path, "w") as summary_file:
    summary_file.write("MNIST SNN BASELINE RESULTS\n")
    summary_file.write("--------------------------\n")
    summary_file.write(f"Slurm Job ID: {job_id}\n")
    summary_file.write(f"Device: {device}\n")
    summary_file.write(f"Seed: {seed}\n")
    summary_file.write(f"Reservoir neurons: {n_neurons}\n")
    summary_file.write(f"Simulation time (ms): {time} (dt={dt})\n")
    summary_file.write(f"Poisson intensity: {intensity}\n")
    summary_file.write(f"Training images: {len(train_dataset)}\n")
    summary_file.write(f"Validation images: {len(validation_dataset)}\n")
    summary_file.write(f"Testing images evaluated: {len(predictions)}\n")
    summary_file.write(f"Baseline accuracy: {baseline_accuracy:.2f}%\n")
    summary_file.write(f"Images with zero output spikes: {no_spike_percentage:.2f}%\n")
    summary_file.write(f"Output weights unchanged: {weights_unchanged}\n")


# --------------------------------------------------
# 11. Plot baseline accuracy summary
# --------------------------------------------------

plt.figure(figsize=(6, 4))
plt.bar(["Untrained baseline"], [baseline_accuracy])
plt.ylabel("Accuracy (%)")
plt.ylim(0, 100)
plt.title(f"MNIST SNN Baseline Accuracy (Seed {seed})")
plt.savefig(
    os.path.join(output_dir, f"baseline_accuracy_seed_{seed}.png"),
    dpi=300,
    bbox_inches="tight",
)
plt.close()


# --------------------------------------------------
# 12. Finish
# --------------------------------------------------

print("\nBaseline evaluation completed!")
print(f"Baseline accuracy: {baseline_accuracy:.2f}%")
print(f"Images with zero output spikes: {no_spike_percentage:.2f}%")
print(f"Output weights unchanged: {weights_unchanged}")
print(f"Predictions saved to: {results_path}")
print(f"Summary saved to: {summary_path}")
print(f"Dataset split saved to: {split_path}")
print(f"Initial weights saved to: {initial_weights_path}")
