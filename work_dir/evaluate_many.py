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
# 1. RECREATE THE ANSATZ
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

def drop_first_two_dims(x):
    if hasattr(x, 'ndim') and x.ndim >= 2:
        return x[0, 0]
    return x

params = jax.tree_util.tree_map(drop_first_two_dims, params)

# ==========================================
# 3. BATCHED INFERENCE FUNCTIONS
# ==========================================

@jax.jit
def get_psi_value(nuclear_coords, electron_coords, mol_idx=0):
    # electron_coords shape: (batch, n_elec, 3)
    electron_coords = jnp.array(electron_coords)
    batch_size = electron_coords.shape[0]

    phys_conf = PhysicalConfiguration(
        R=jnp.tile(jnp.array(nuclear_coords), (batch_size, 1, 1)),
        r=electron_coords,
        mol_idx=jnp.full((batch_size,), mol_idx)
    )

    psi = jax.vmap(lambda pc: ansatz.apply(params, pc))(phys_conf)
    return psi.sign * jnp.exp(psi.log)

@jax.jit
def get_psi_grad(nuclear_coords, electron_coords, mol_idx=0):
    # electron_coords shape: (batch, n_elec, 3)
    electron_coords = jnp.array(electron_coords)

    def single_grad(r_single):
        phys_conf = PhysicalConfiguration(
            R=jnp.array(nuclear_coords),
            r=r_single,
            mol_idx=jnp.array([mol_idx])
        )
        def log_psi_fn(r_flat):
            return ansatz.apply(params, jdc.replace(phys_conf, r=r_flat.reshape(-1, 3))).log

        _, quantum_force = laplacian(log_psi_fn)(r_single.flatten())
        return -quantum_force # returns grad(log_psi)

    grad_log_psi_batch = jax.vmap(single_grad)(electron_coords)
    psi_vals = get_psi_value(nuclear_coords, electron_coords, mol_idx)

    return psi_vals[:, None, None] * grad_log_psi_batch.reshape(electron_coords.shape[0], -1, 3)

@jax.jit
def get_psi_laplacian(nuclear_coords, electron_coords, mol_idx=0):
    # electron_coords shape: (batch, n_elec, 3)
    electron_coords = jnp.array(electron_coords)

    def single_lap(r_single):
        phys_conf = PhysicalConfiguration(
            R=jnp.array(nuclear_coords),
            r=r_single,
            mol_idx=jnp.array([mol_idx])
        )
        def log_psi_fn(r_flat):
            return ansatz.apply(params, jdc.replace(phys_conf, r=r_flat.reshape(-1, 3))).log

        lap_log_psi, quantum_force = laplacian(log_psi_fn)(r_single.flatten())
        grad_log_psi_sq = jnp.sum(quantum_force**2)
        return lap_log_psi + grad_log_psi_sq

    lap_sum_batch = jax.vmap(single_lap)(electron_coords)
    psi_vals = get_psi_value(nuclear_coords, electron_coords, mol_idx)

    return psi_vals * lap_sum_batch

# ==========================================
# 4. BENCHMARKING
# ==========================================
if __name__ == "__main__":
    import time
    
    R = jnp.array([[0.0, 0.0, 0.0]])
    batch_size = 3
    n_elec = 2
    n_iters = 100

    # Initial call to trigger JIT compilation
    r_init = jax.random.normal(jax.random.PRNGKey(0), (batch_size, n_elec, 3))
    get_psi_value(R, r_init)
    get_psi_grad(R, r_init)
    get_psi_laplacian(R, r_init)
    print("JIT compilation complete.")

    # Benchmark loop
    times = []
    for i in range(n_iters):
        # Generate random sensible coordinates
        r_batch = jax.random.uniform(jax.random.PRNGKey(i), (batch_size, n_elec, 3), minval=-1.0, maxval=1.0)
        
        start = time.time()
        _ = get_psi_value(R, r_batch)
        _ = get_psi_grad(R, r_batch)
        _ = get_psi_laplacian(R, r_batch)
        # Ensure JAX has finished execution before stopping timer
        jax.block_until_ready(_) 
        times.append(time.time() - start)

    avg_time = jnp.mean(jnp.array(times))
    print(f"Average evaluation time over {n_iters} iterations: {avg_time:.6f}s")
    print(f"Stable per-batch cost: {avg_time * 1000:.3f}ms")
