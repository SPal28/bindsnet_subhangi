import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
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

# Checks if the script is running on SLURM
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
parser.add_argument("--block_size", type=int, default=1000, help="Images per evaluation/saving block")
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

np.random.seed(seed)
torch.cuda.manual_seed_all(seed)
torch.manual_seed(seed)

# Sets up GPU use
device = torch.device("cuda" if torch.cuda.is_available() and gpu else "cpu")
if device.type == "cuda":
    torch.cuda.manual_seed_all(seed)
else:
    gpu = False

# Respect SLURM CPU allocation if available
slurm_cpus = os.environ.get("SLURM_CPUS_PER_TASK")
if slurm_cpus is not None:
    torch.set_num_threads(int(slurm_cpus))
else:
    torch.set_num_threads(max(1, os.cpu_count() - 1))

print("Running on Device =", device)

# Build network
network = Network(dt=dt)

# Input layer - 784 neurons
inpt = Input(784, shape=(1, 28, 28), traces=True)
network.add_layer(inpt, name="I")

# Reservoir layer
reservoir = LIFNodes(n_neurons, traces=True, thresh=-70 + np.random.randn(n_neurons).astype(float))
network.add_layer(reservoir, name="R")

# Output layer - 10 neurons (representing digits 0-9)
output = LIFNodes(10, traces=True, thresh=-51)
network.add_layer(output, name="O")

# Input -> Reservoir connection
C1_w = 0.5 * torch.randn(inpt.n, reservoir.n)
IR_weight_feature = Weight(name="IRweight", value=C1_w)
C1 = MulticompartmentConnection(source=inpt, target=reservoir, device=device, pipeline=[IR_weight_feature])

# Reservoir -> Reservoir connection (recurrent)
C2_w = 0.5 * torch.randn(reservoir.n, reservoir.n)
RR_weight_feature = Weight(name="RRweight", value=C2_w)
C2 = MulticompartmentConnection(source=reservoir, target=reservoir, device=device, pipeline=[RR_weight_feature])

# Reservoir -> Output connection (with STDP)
C3_w = 0.5 * torch.rand(reservoir.n, output.n)
RO_weight_feature = Weight(
    name="ROweight",
    value=C3_w,
    learning_rule=PostPre,
    nu=(1e-2, 1e-2),
    enforce_polarity=True,
)
C3 = MulticompartmentConnection(source=reservoir, target=output, device=device, pipeline=[RO_weight_feature])

# Output -> Output recurrent inhibition
inh = -5.0 * (torch.ones(output.n, output.n) - torch.eye(output.n))
output_inhibition_weight_feature = Weight(name="O_inh", value=inh)
C4 = MulticompartmentConnection(source=output, target=output, 
                                device=device, pipeline=[output_inhibition_weight_feature])

network.add_connection(C1, source="I", target="R")
network.add_connection(C2, source="R", target="R")
network.add_connection(C3, source="R", target="O")
network.add_connection(C4, source="O", target="O")

# Monitors
spikes = {}
for l in network.layers:
    spikes[l] = Monitor(network.layers[l], ["s"], time=time, device=device)
    network.add_monitor(spikes[l], name="%s_spikes" % l)

voltages = {
    "R": Monitor(network.layers["R"], ["v"], time=time, device=device),
    "O": Monitor(network.layers["O"], ["v"], time=time, device=device),
}
network.add_monitor(voltages["R"], name="R_voltages")
network.add_monitor(voltages["O"], name="O_voltages")

if gpu:
    network.to("cuda")

# Load MNIST Test Dataset for evaluation
dataset = MNIST(
    PoissonEncoder(time=time, dt=dt),
    None,
    root=os.path.join("..", "..", "data", "MNIST"),
    download=True,
    train=True,
    transform=transforms.Compose(
        [transforms.ToTensor(), transforms.Lambda(lambda x: x * intensity)]
    ),
)

dataloader = torch.utils.data.DataLoader(
    dataset, batch_size=1, shuffle=False, num_workers=n_workers, pin_memory=gpu
)



pbar = tqdm(enumerate(dataloader), total=examples)
for i, dataPoint in pbar:
    if i >= examples:
        break
    
    
    datum = dataPoint["encoded_image"].view(
        int(time / dt), 1, 1, 28, 28
    ).to(device)

    true_label = dataPoint["label"].item()

    # Create output clamping masks
    clamp_mask = torch.zeros(output.n, dtype=torch.bool, device=device)
    unclamp_mask = torch.ones(output.n, dtype=torch.bool, device=device)

    # Allow ONLY the output neuron corresponding to the true label to spike
    clamp_mask[true_label] = True

    # Prevent all other output neurons from spiking
    unclamp_mask[true_label] = False

    # Run network with supervised output clamping
    network.run(
        inputs={"I": datum},
        time=time,
        clamp={"O": clamp_mask},
        unclamp={"O": unclamp_mask}
    )

    output_spikes = spikes["O"].get("s").squeeze(1)

    # Verify output clamping
    correct_neuron_spikes = output_spikes[:, true_label]

    other_neuron_spikes = output_spikes[
        :, torch.arange(10, device=device) != true_label
    ]

    if i < 5:
        print(f"\nImage {i}, True Label: {true_label}")
        print("Correct neuron spiked at every timestep:",
            torch.all(correct_neuron_spikes > 0).item())
        print("Other neurons remained silent:",
            torch.all(other_neuron_spikes == 0).item())


    
    network.reset_state_variables()

print("Evaluation completed successfully!")