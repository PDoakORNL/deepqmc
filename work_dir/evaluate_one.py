import os

import deepqmc
import jax
import jax_dataclasses as jdc
from deepqmc.physics import laplacian

import jax.numpy as jnp

import haiku as hk

from pathlib import Path

from hydra import compose, initialize_config_dir

from hydra.utils import instantiate



from deepqmc.app import instantiate_ansatz
from deepqmc.molecule import Molecule

from deepqmc.hamil import MolecularHamiltonian

from deepqmc.log import CheckpointStore

from deepqmc.types import PhysicalConfiguration



# ==========================================
# 1. RECREATE THE ANSATZ (Your training setup)

# ==========================================

mol = Molecule(coords=[[0.0, 0.0, 0.0]], charges=[2], charge=0, spin=0, unit='bohr')
H = MolecularHamiltonian(mol=mol)



deepqmc_dir = os.path.dirname(deepqmc.__file__)
config_dir = os.path.join(deepqmc_dir, 'conf/ansatz')



with initialize_config_dir(version_base=None, config_dir=config_dir):
    cfg = compose(config_name='default')



_ansatz = instantiate(cfg, _recursive_=True, _convert_='all')

ansatz = instantiate_ansatz(H, _ansatz)



# ==========================================

# 2. LOAD THE TRAINED WEIGHTS
# ==========================================

checkpoint_path = "runs/02/training/chkpt-10000.pt"

step, train_state = CheckpointStore.load(Path(checkpoint_path))

params = train_state.params

# --- VERIFICATION STEP ---
# Check if the first dimension is replicated across devices
def check_replication(x):
    if hasattr(x, 'ndim') and x.ndim > 0 and x.shape[0] > 1:
        # Compare the first slice with the second slice
        return jnp.array_equal(x[0], x[1])
    return True

is_replicated = jax.tree_util.tree_reduce(
    lambda acc, x: acc and check_replication(x), 
    params, 
    initializer=True
)

if is_replicated:
    print("Verification: Parameters are REPLICATED. Dropping device dimensions is safe.")
else:
    print("WARNING: Parameters are SHARDED. Dropping dimensions will corrupt the model!")
# -------------------------

# Remove the first two dimensions (e.g., pmap device dimensions) 
# to ensure compatibility with single-device inference.
def drop_first_two_dims(x):
    if hasattr(x, 'ndim') and x.ndim >= 2:
        return x[0, 0]
    return x

params = jax.tree_util.tree_map(drop_first_two_dims, params)



# ==========================================

# 3. INFERENCE FUNCTION

# ==========================================

def get_psi_value(nuclear_coords, electron_coords, mol_idx=0):

    # Create the PhysicalConfiguration object required by the Ansatz

    phys_conf = PhysicalConfiguration(
        R=jnp.array(nuclear_coords),

        r=jnp.array(electron_coords),

        mol_idx=jnp.array([mol_idx])
    )



    # Apply the loaded params to the architecture
    psi = ansatz.apply(params, phys_conf)



    # Convert from (sign, log_abs) to actual value

    return psi.sign * jnp.exp(psi.log)


def get_psi_grad(nuclear_coords, electron_coords, mol_idx=0):
    phys_conf = PhysicalConfiguration(
        R=jnp.array(nuclear_coords),
        r=jnp.array(electron_coords),
        mol_idx=jnp.array([mol_idx])
    )
    
    def log_psi_fn(r):
        return ansatz.apply(params, jdc.replace(phys_conf, r=r.reshape(-1, 3))).log

    # laplacian() returns (lap_log_psi, quantum_force)
    # quantum_force is -grad(log_psi)
    _, quantum_force = laplacian(log_psi_fn)(phys_conf.r.flatten())
    
    # To get grad(psi), we use grad(psi) = psi * grad(log_psi)
    psi_val = get_psi_value(nuclear_coords, electron_coords, mol_idx)
    return -psi_val * quantum_force.reshape(-1, 3)


def get_psi_laplacian(nuclear_coords, electron_coords, mol_idx=0):
    phys_conf = PhysicalConfiguration(
        R=jnp.array(nuclear_coords),
        r=jnp.array(electron_coords),
        mol_idx=jnp.array([mol_idx])
    )
    
    def log_psi_fn(r):
        return ansatz.apply(params, jdc.replace(phys_conf, r=r.reshape(-1, 3))).log

    lap_log_psi, _ = laplacian(log_psi_fn)(phys_conf.r.flatten())
    
    # lap(psi) = psi * (lap(log_psi) + |grad(log_psi)|^2)
    # quantum_force is -grad(log_psi)
    _, quantum_force = laplacian(log_psi_fn)(phys_conf.r.flatten())
    grad_log_psi_sq = jnp.sum(quantum_force**2, axis=-1).reshape(-1)
    
    psi_val = get_psi_value(nuclear_coords, electron_coords, mol_idx)
    return psi_val * (lap_log_psi + grad_log_psi_sq)


# Example usage:
R = [[0.0, 0.0, 0.0]]

r = [[0.1, 0.1, 0.1], [-0.1, -0.1, -0.1]]
value = get_psi_value(R, r)
grad = get_psi_grad(R, r)
laplacian = get_psi_laplacian(R, r)

print(f"Wavefunction value: {value}")
print(f"Gradient:\n{grad}")
print(f"Laplacian: {laplacian}")
