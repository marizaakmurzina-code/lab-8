# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved or recomputed? | Why |
|---|---|---|
| Q-table | Saved | Contains learned action values |
| Visit counts | Saved | Required for the learning rate schedule |
| Days trained | Saved | Tracks total training progress |
| Fee | Saved | Defines the inventory environment |
| Seed | Saved | Identifies the training configuration |
| Alpha | Saved | Preserves the initial learning rate |
| Half-life | Saved | Preserves the learning rate schedule |
| Epsilon | Saved | Preserves exploration probability |
| Agent RNG state | Saved | Preserves future action selection |
| Environment RNG state | Saved | Preserves future demand generation |
| Environment stock | Saved | Restores the current inventory |
| Environment day | Saved | Preserves the episode position |
| Format version | Saved | Detects unsupported checkpoint formats |
| SHA-256 checksum | Saved | Detects accidental checkpoint corruption |
| Legal action mask | Recomputed | Derived from shop parameters |
| Greedy policy | Recomputed | Derived from the Q-table |
| Policy score | Recomputed | Calculated during evaluation |
| Optimal score | Recomputed | Calculated using value iteration |
| Regret | Recomputed | Difference between optimum and score |
| Q-table hash | Recomputed | Identifies the current Q-table |

Replaying previous training would require repeating all
previous interactions with the environment. Its computational
cost increases with the number of previously trained days.

Replay could also produce different results if the algorithm,
random number generation or environment behaviour changed.

Saving the complete training state avoids this unnecessary work.

## 2. Tools and storage

| Component | Selected tool | Alternative | Reason |
|---|---|---|---|
| Checkpoint format | JSON | Pickle | Human-readable format with explicit validation |
| CLI library | argparse | Click | Built into Python and requires no extra dependency |
| Test tool | pytest | unittest | Supports readable assertions and parameterized tests |
| Dependency pinning | requirements.txt | uv.lock | Simple installation using pip and exact versions |
| Continuous integration | GitHub Actions | GitLab CI | Integrated directly with the GitHub repository |

NumPy is used for numerical calculations, Q-tables and
random number generation.

Checkpoint files include a SHA-256 checksum to detect
accidental corruption.

The checkpoint is first written to a temporary file and then
moved into place using os.replace. This reduces the risk of
leaving a partially written checkpoint.

Invalid actions are represented internally by negative
infinity. Their stored values are replaced with zero for JSON
serialization and restored using the legal action mask.

## 3. Failure behaviour

| Failure | Program behaviour | Test |
|---|---|---|
| Missing checkpoint | Raises a readable error | test_missing_checkpoint |
| Damaged checkpoint | Rejects invalid checkpoint data | test_damaged_checkpoint |
| Unsupported version | Rejects the checkpoint | test_invalid_version |
| Invalid CLI argument | Returns a non-zero exit code | test_cli_invalid_arguments |
| Resume settings mismatch | Rejects training without writing output | test_cli_resume_mismatch |
| Incorrect state restoration | Detected through Q-table comparison | test_checkpoint_resume |
| Training differs from reference | Detected through Q-table comparison | test_reference_training |

The local test suite completed with 16 passed tests in 1.51 seconds.

Checkpoint restoration is tested at different stopping points,
including episode boundaries and positions inside an episode.

One limitation is that concurrent processes writing to the
same checkpoint are not coordinated. Supporting this would
require file locking or another concurrency-control mechanism.

## 4. AI-use declaration

I used ChatGPT to help me understand how to work with the terminal, write Python code.

I independently set up the development environment, executed all commands, ran and verified the tests, managed the Git repository, created commits, and uploaded the project to GitHub.

The supplied `lab08_core.py` was retained unchanged.