import os

import deepqmc
import jax

import jax.numpy as jnp

import deepqmc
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

# If the model was trained with pmap, params will have a leading device dimension.
# We need to remove it for single-device inference.
# We check if the first leaf of the params pytree has more dimensions than expected.
# A common way to handle this is to take the first element of the device dimension.
first_leaf = jax.tree_util.tree_leaves(params)[0]
if first_leaf.ndim > 0:
    # This assumes the parameters are replicated across devices.
    # We use tree_map to index into the first device for all parameters.
    params = jax.tree_util.tree_map(lambda x: x[0] if x.ndim > 0 else x, params)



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



# Example usage:
R = [[0.0, 0.0, 0.0]]

r = [[0.1, 0.1, 0.1], [-0.1, -0.1, -0.1]]
value = get_psi_value(R, r)

print(f"Wavefunction value: {value}")
