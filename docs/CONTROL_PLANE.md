# Operating the control plane

## Migration from digest-only recovery

The server rejects the old `approver` and `attestation_sha384` request. Deploy updated clients and provision the operator key before enabling the control plane. Otherwise a halted runtime cannot be resumed through the API.

1. Install `python -m pip install -e ".[serve,pqc]"` and configure the following values through your deployment's secret and configuration managers.
2. Start a single worker, for example `starbody serve --model /path/to/local/model --enable-control-plane --control-plane-ledger ./control.json --host 127.0.0.1`. Use TLS and restrict network access for remote clients.
3. Check `GET /v1/starbody/control_plane` and confirm `enabled`. Verify recovery with a test key and a disposable instance before deployment.

| Variable | Purpose |
| --- | --- |
| `STARBODY_API_KEY` | Bearer key for inference and tools. If unset, those routes are public to anyone who can reach the server. |
| `STARBODY_ADMIN_API_KEY` | Distinct secret for cartridge mutations, audit reads, challenges, resume and re-anchor. Omit it to disable these operations. |
| `STARBODY_OPERATOR_NAME` | Named reviewer authorized to approve runtime changes. |
| `STARBODY_OPERATOR_PUBLIC_KEY` | Path to one trusted operator public PEM. Provision it independently of the runtime and cartridge signing keys. |

The two operator settings go together. Python callers can set `operator_name` and `operator_public_key` on `StarbodyTemporalOS` or on the serving runtime that creates it. Pass `admin_api_key` to `create_serving_app` to override the environment. Keep the operator private key off the server. Verification confirms control of the pinned key. Your enrollment and review procedures establish who holds it.

## Approve a change

Send `X-Starbody-Admin-Key` on all control POSTs below. Paths are relative to `/v1/starbody/control_plane`. Use JSON bodies.

| Operation | POST `/challenge` | Follow-up POST |
| --- | --- | --- |
| Recover a halted runtime | `{"action":"resume","new_dose":0.75}` | `/resume` with `{"new_dose":0.75,"approval":<signed record>}` |
| Adopt an observed agent state | `{"action":"reanchor","agent_id":"worker_1"}` | `/reanchor` with `{"agent_id":"worker_1","approval":<signed record>}` |

Transfer the challenge response to the operator securely. Review the domain, incident, action and dose or agent, step and target digest against independent records. Confirm that the operator and key ID are correct. After approval, sign the exact response on the operator's machine.

```python
import json
from getpass import getpass
from pathlib import Path
from starbody.control_auth import sign_control_approval
from starbody.crypto import load_private_key

challenge = json.loads(Path("challenge.json").read_text())
key = load_private_key("operator.pem", passphrase=getpass("Key passphrase "))
record = sign_control_approval(challenge, "Demo Reviewer", key)  # use the enrolled name
Path("approval.json").write_text(json.dumps(record))
```

Return the signed JSON object as the `approval` field. An omitted dose selects the configured initial dose. Explicit doses must be finite and between zero and that value. An agent needs an observation before HTTP re-anchoring.

Only the latest challenge per runtime is valid. Each expires after five minutes, and restarting the process invalidates it. Send both requests to the same worker. If the state changes or the ledger write fails, check runtime status and request a fresh challenge. A configured ledger retains the signed record and operator name. Protect it accordingly.

## Tool and consensus policy

By default registered agents can only use `calc`. To grant more tools, construct `StarbodyServingRuntime` with `agent_tool_permissions={"worker_1": ("calc", "write_rag", "lookup_rag")}`. Explicit grants replace the defaults for all agents. Omitted agents receive no tools. The HTTP interface uses the `serve_rag` store. Message destinations must also be registered and outside containment.

The serving runtime classifies `calc`, `lookup_rag`, `write_rag` and `dispatch_msg`. Unknown tools, conflicting classifications and irreversible external actions are blocked. The HTTP API rejects caller-supplied `e_perp_observed` and requires a JSON boolean for `execute`. The tool path uses a default telemetry value unless a trusted Python caller supplies one. Agent membership checks do not authenticate the caller as that agent. Use a trusted gateway to bind callers to agent IDs and stores before sharing an instance.

Live causal checks are optional. Register a trusted local callable with `runtime.temporal_os.register_causal_provider(provider)`. It receives a turn subject or `tool:<agent_id>:<tool_name>` and returns paired trials for [CausalConsensusProbe](../starbody/interactome.py). Each trial needs distinct ground truths, a wrong peer claim and matching, nonempty agent answer maps for base, task-flipped and peer-flipped observations. The [tests](../tests/test_v511_unified_control_plane.py) include sample trials.

The provider runs synchronously under the state lock. Bound its latency and obtain evidence independently of the request. When enabled, missing or invalid evidence, provider errors and any regime other than independent consensus trigger the governor's halt path. Check `summary.causal_provider_enabled` on the status endpoint. The offline Study W experiment alone does not activate this check.

## Unified spine endpoints & hooks (`v5.14`–`v5.16`)

- **`GET /v1/starbody/cartridges`** reports `"actuator_kind"` (`"so_k"` or `"c_lora_prehensive"`) and a compact `"c_lora_spec"` summary (`gate_layer_idx`, `layer_indices`, `lora_rank`, `has_u_protect`) for `c_lora_prehensive` bundles.
- **`GET /v1/starbody/control_plane`** additionally reports `"proprioception_enabled"`, `"mounted_cartridges_by_actuator"`, `"morphospace_attached"`, and `"developmental_loop_attached"`.
- **`GET /v1/starbody/morphospace`** (read-only) returns the attached `MorphospaceAtlas` summary (`attached: false` when unconfigured). Supplying `?source=<id>&target=<id>&stem_id=stem` returns `plan_geodesic_trajectory` and `plan_zero_exit_return` (`404` on unknown node IDs).
- **`GET /v1/starbody/development`** (read-only) returns `DevelopmentalLoopOrchestrator.status_summary()` (`attached: false` when unconfigured), including replay watermark `last_sequence_num`, atlas node/edge counts, batch/promotion counts, and the latest batch/promotion records.
- **Admission gates & tri-sensor reflex arc:** Python callers register pluggable vertical middleware via `runtime.register_admission_gate(gate)` (enforced on cartridge load/swap and tool dispatch) and opt into the 3-stage reflex arc via `runtime.temporal_os.register_proprioception(...)`. Both remain opt-in to preserve backward compatibility.
