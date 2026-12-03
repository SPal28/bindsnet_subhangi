
import argparse
import os

import matplotlib
matplotlib.use("Agg")  # Allows plots to be saved on the HPC without a display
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

job_id = os.environ.get("SLURM_JOB_ID", "local")

parser = argparse.ArgumentParser()

parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--n_neurons", type=int, default=100)
parser.add_argument("--n_epochs", type=int, default=1)
parser.add_argument("--examples", type=int, default=10000)
parser.add_argument("--n_workers", type=int, default=0)
parser.add_argument("--time", type=int, default=250)
parser.add_argument("--dt", type=float, default=1.0)
parser.add_argument("--intensity", type=float, default=64)
parser.add_argument("--progress_interval", type=int, default=10)
parser.add_argument("--update_interval", type=int, default=250)
parser.add_argument(
    "--block_size",
    type=int,
    default=1000,
    help="Images per graph-saving block"
)
parser.add_argument("--gpu", dest="gpu", action="store_true")
parser.set_defaults(gpu=False)

args = parser.parse_args()

seed = args.seed
n_neurons = args.n_neurons
n_epochs = args.n_epochs
examples = args.examples
n_workers = args.n_workers
time = args.time
dt = args.dt
intensity = args.intensity
progress_interval = args.progress_interval
update_interval = args.update_interval
block_size = args.block_size
gpu = args.gpu


# --------------------------------------------------
# 2. Set random seeds and device
# --------------------------------------------------

np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

device = torch.device(
    "cuda" if torch.cuda.is_available() and gpu else "cpu"
)

if device.type == "cuda":
    torch.cuda.manual_seed_all(seed)
else:
    gpu = False

# Respect SLURM CPU allocation
slurm_cpus = os.environ.get("SLURM_CPUS_PER_TASK")

if slurm_cpus is not None:
    torch.set_num_threads(int(slurm_cpus))
else:
    torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))

print("Running on Device =", device)


# --------------------------------------------------
# 3. Build network
# --------------------------------------------------

network = Network(dt=dt)

# Input layer: 784 neurons
inpt = Input(784, shape=(1, 28, 28), traces=True)
network.add_layer(inpt, name="I")

# Reservoir layer
reservoir = LIFNodes(
    n_neurons,
    traces=True,
    thresh=-70 + np.random.randn(n_neurons).astype(float)
)
network.add_layer(reservoir, name="R")

# Output layer: 10 neurons representing digits 0-9
output = LIFNodes(10, traces=True, thresh=-51)
network.add_layer(output, name="O")


# --------------------------------------------------
# 4. Build connections
# --------------------------------------------------

# Input -> Reservoir
C1_w = 0.5 * torch.randn(inpt.n, reservoir.n)

IR_weight_feature = Weight(
    name="IRweight",
    value=C1_w
)

C1 = MulticompartmentConnection(
    source=inpt,
    target=reservoir,
    device=device,
    pipeline=[IR_weight_feature]
)


# Reservoir -> Reservoir (recurrent)
C2_w = 0.5 * torch.randn(reservoir.n, reservoir.n)

RR_weight_feature = Weight(
    name="RRweight",
    value=C2_w
)

C2 = MulticompartmentConnection(
    source=reservoir,
    target=reservoir,
    device=device,
    pipeline=[RR_weight_feature]
)


# Reservoir -> Output (with STDP)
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
    pipeline=[RO_weight_feature]
)


# Output -> Output (recurrent inhibition)
inh = -5.0 * (
    torch.ones(output.n, output.n) - torch.eye(output.n)
)

output_inhibition_weight_feature = Weight(
    name="O_inh",
    value=inh
)

C4 = MulticompartmentConnection(
    source=output,
    target=output,
    device=device,
    pipeline=[output_inhibition_weight_feature]
)


# Add connections to network
network.add_connection(C1, source="I", target="R")
network.add_connection(C2, source="R", target="R")
network.add_connection(C3, source="R", target="O")
network.add_connection(C4, source="O", target="O")


# --------------------------------------------------
# 5. Set up spike monitors
# --------------------------------------------------

spikes = {}

for layer_name in network.layers:
    spikes[layer_name] = Monitor(
        network.layers[layer_name],
        ["s"],
        time=time,
        device=device
    )

    network.add_monitor(
        spikes[layer_name],
        name=f"{layer_name}_spikes"
    )


# Move network to GPU if requested
if gpu:
    network.to("cuda")


# --------------------------------------------------
# 6. Load MNIST training dataset
# --------------------------------------------------

dataset = MNIST(
    PoissonEncoder(time=time, dt=dt),
    None,
    root=os.path.join("..", "..", "data", "MNIST"),
    download=True,
    train=True,
    transform=transforms.Compose([
        transforms.ToTensor(),
        transforms.Lambda(lambda x: x * intensity)
    ]),
)

dataloader = torch.utils.data.DataLoader(
    dataset,
    batch_size=1,
    shuffle=False,
    num_workers=n_workers,
    pin_memory=gpu
)


# --------------------------------------------------
# 7. Set up graph directories
# --------------------------------------------------

dir_res_spike = (
    "/cluster/home/spal02/bindsnet_graphs/reservoirspiking/"
)

dir_out_spike = (
    "/cluster/home/spal02/bindsnet_graphs/outputspiking/"
)

os.makedirs(dir_res_spike, exist_ok=True)
os.makedirs(dir_out_spike, exist_ok=True)


# --------------------------------------------------
# 8. Function to save reservoir and output spike graphs
# --------------------------------------------------

def save_spike_graphs(
    reservoir_spikes,
    output_spikes,
    block_start,
    completed_images,
    block_number
):
    """
    Save reservoir and output spike raster plots
    for the last image in a completed block.
    """

    # Convert spike tensors to CPU arrays
    res_spike_np = (
        reservoir_spikes.detach().cpu().numpy()
    )

    out_spike_np = (
        output_spikes.detach().cpu().numpy()
    )

    # ----------------------------------------------
    # Reservoir Layer Spiking Raster Graph
    # ----------------------------------------------

    time_steps_idx, neuron_idx = np.where(res_spike_np > 0)

    plt.figure(figsize=(10, 4))

    plt.scatter(
        time_steps_idx,
        neuron_idx,
        s=1,
        color="black"
    )

    plt.title(
        f"Reservoir Spikes (Last Image in Block {block_number})\n"
        f"Images {block_start}-{completed_images}"
    )

    plt.xlabel("Time (ms)")
    plt.ylabel("Reservoir Neuron Index")

    plt.xlim(0, time)
    plt.ylim(-1, n_neurons)

    plt.savefig(
        os.path.join(
            dir_res_spike,
            f"reservoir_spikes_images_{block_start}_"
            f"{completed_images}_job_{job_id}.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


    # ----------------------------------------------
    # Output Layer Spiking Raster Graph
    # ----------------------------------------------

    time_steps_out, neuron_out = np.where(out_spike_np > 0)

    plt.figure(figsize=(10, 3))

    plt.scatter(
        time_steps_out,
        neuron_out,
        s=5,
        color="red"
    )

    plt.title(
        f"Output Spikes (Last Image in Block {block_number})\n"
        f"Images {block_start}-{completed_images}"
    )

    plt.xlabel("Time (ms)")
    plt.ylabel("Output Neuron Index")

    plt.xlim(0, time)
    plt.ylim(-1, 10)
    plt.yticks(range(10))

    plt.savefig(
        os.path.join(
            dir_out_spike,
            f"output_spikes_images_{block_start}_"
            f"{completed_images}_job_{job_id}.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"Saved spike graphs for images "
        f"{block_start}-{completed_images}"
    )


# --------------------------------------------------
# 9. Run network with supervised output clamping
# --------------------------------------------------

pbar = tqdm(enumerate(dataloader), total=examples)

processed_images = 0

# Keep the most recent image's spikes so we can save
# a graph for a final incomplete block.
last_reservoir_spikes = None
last_output_spikes = None

for i, dataPoint in pbar:

    if i >= examples:
        break

    # ----------------------------------------------
    # Prepare encoded MNIST image
    # ----------------------------------------------

    datum = dataPoint["encoded_image"].view(
        int(time / dt),
        1,
        1,
        28,
        28
    ).to(device)

    true_label = dataPoint["label"].item()


    # ----------------------------------------------
    # Create output clamping masks
    # ----------------------------------------------

    clamp_mask = torch.zeros(
        output.n,
        dtype=torch.bool,
        device=device
    )

    unclamp_mask = torch.ones(
        output.n,
        dtype=torch.bool,
        device=device
    )

    # Allow ONLY the correct output neuron to spike
    clamp_mask[true_label] = True

    # Prevent all other output neurons from spiking
    unclamp_mask[true_label] = False


    # ----------------------------------------------
    # Run network with supervised output clamping
    # ----------------------------------------------

    network.run(
        inputs={"I": datum},
        time=time,
        clamp={"O": clamp_mask},
        unclamp={"O": unclamp_mask}
    )


    # ----------------------------------------------
    # Retrieve reservoir and output spikes
    # ----------------------------------------------

    reservoir_spikes = (
        spikes["R"].get("s").squeeze(1)
    )

    output_spikes = (
        spikes["O"].get("s").squeeze(1)
    )


    # Save a copy of the current image's spike data.
    # This is used for the final incomplete block.
    last_reservoir_spikes = reservoir_spikes.detach().clone()
    last_output_spikes = output_spikes.detach().clone()


    # ----------------------------------------------
    # Verify output clamping for first 5 images
    # ----------------------------------------------

    correct_neuron_spikes = output_spikes[:, true_label]

    other_neuron_spikes = output_spikes[
        :,
        torch.arange(10, device=device) != true_label
    ]

    if i < 5:

        print(f"\nImage {i}, True Label: {true_label}")

        print(
            "Correct neuron spiked at every timestep:",
            torch.all(correct_neuron_spikes > 0).item()
        )

        print(
            "Other neurons remained silent:",
            torch.all(other_neuron_spikes == 0).item()
        )


    # ----------------------------------------------
    # Save graphs at the end of each block
    # ----------------------------------------------

    processed_images = i + 1

    if processed_images % block_size == 0:

        completed_images = processed_images

        block_number = completed_images // block_size

        block_start = completed_images - block_size + 1

        save_spike_graphs(
            reservoir_spikes,
            output_spikes,
            block_start,
            completed_images,
            block_number
        )


    # Reset network state before processing next image
    network.reset_state_variables()


# --------------------------------------------------
# 10. Save graphs for final incomplete block
# --------------------------------------------------

if (
    processed_images > 0
    and processed_images % block_size != 0
):

    completed_images = processed_images

    block_number = (completed_images - 1) // block_size + 1

    block_start = ((completed_images - 1) // block_size) * block_size + 1

    save_spike_graphs(
        last_reservoir_spikes,
        last_output_spikes,
        block_start,
        completed_images,
        block_number
    )


# --------------------------------------------------
# 11. Finish
# --------------------------------------------------

print("\nSupervised clamping run completed successfully!")
print(f"Total images processed: {processed_images}")
print(f"Reservoir spike graphs saved in: {dir_res_spike}")
print(f"Output spike graphs saved in: {dir_out_spike}")
