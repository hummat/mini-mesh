# Security Policy

## Supported Versions

| Version | Supported          |
| ------- | ------------------ |
| 0.2.x   | :white_check_mark: |
| < 0.2   | :x:                |

## Reporting a Vulnerability

If you discover a security vulnerability, please report it responsibly:

1. **Do not** open a public issue
2. Email the maintainer directly (see [pyproject.toml](../pyproject.toml) for contact)
3. Include:
   - Description of the vulnerability
   - Steps to reproduce
   - Potential impact
   - Suggested fix (if any)

You can expect:
- Acknowledgment within 48 hours
- Status update within 7 days
- Credit in the fix (unless you prefer anonymity)

## Security Considerations

### Docker Usage

The Docker image runs with:
- User-level permissions (not root)
- GPU access via nvidia-container-toolkit
- Mounted volumes for input/output data, plus only the model caches the pipeline uses from the host's `~/.cache` (`huggingface`, `torch`, `u2net`)
- The viewer port published on `127.0.0.1` unless `MINI_MESH_DOCKER_PORT` names another address
- X11 forwarding off unless requested (`MINI_MESH_DOCKER_X11` or `--show`); when on, `xhost` authorizes only the current user

### Environment Variables

- `WANDB_API_KEY`: Forwarded into a container only when its command logs to Weights & Biases (`--vis wandb` or `--vis viewer+wandb`). Keep your API key secure.
- `HF_TOKEN`: Forwarded into a container only when its command uses SAM 3 (`--mask sam3` or `scripts/sam3_masks.py`), which downloads the gated weights. The containers always mount the host's `~/.cache/huggingface`, which holds a token stored by `hf auth login`.
- The interactive shell of `docker/start.sh` (no command) gets neither token.

### External Dependencies

This project depends on several external tools and libraries. Security updates to these dependencies are tracked via Dependabot.
