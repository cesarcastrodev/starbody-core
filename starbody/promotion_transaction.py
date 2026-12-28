"""Write-ahead publication for a single-owner developmental vault.

Before pending.json is durable, only disposable files exist. Afterwards the
only permitted operation is roll-forward of those exact signed bytes.
"""

from contextlib import ExitStack, contextmanager
import hashlib
import os
from pathlib import Path
import shutil
import tempfile

from starbody.crypto import (
    HybridKeypair, StarbodyIntegrityError, StarbodyPolicyError, load_public_key,
    sign_payload, strict_json_bytes, strict_json_loads, verify_payload,
)
from starbody.helix_ratchet import _PROTECTED_ROOT_LEDGER
from starbody.replay import _exclusive_file_lock
from starbody.ledger import StarbodyLedger, compute_entry_sha384

_CONTEXT = b"starbody.developmental_publication.v1"
_FILES = ("sequence", "ledger", "state", "cartridge")


def _digest(path):
    if not path.exists():
        return None
    h = hashlib.sha384()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _sync_dir(path):
    if os.name != "nt":
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _publish(source, target):
    """Replace on the destination filesystem, retaining the staged original."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            with source.open("rb") as src:
                shutil.copyfileobj(src, out)
            out.flush()
            os.fsync(out.fileno())
            out.close()
            os.replace(tmp, target)
            _sync_dir(target.parent)
        finally:
            out.close()
            tmp.unlink(missing_ok=True)


def _signed(plan, key):
    keys = (key.ml_dsa_87, key.ed25519) if isinstance(key, HybridKeypair) else (key,)
    body = strict_json_bytes(plan)
    signatures = {}
    for component in keys:
        sig = sign_payload(body, component, context=_CONTEXT)
        signatures[sig["alg"]] = sig["signature"].hex()
    return strict_json_bytes({"plan": plan, "signatures": signatures})


def _verified(path, public_key):
    record = strict_json_loads(path.read_bytes())
    keys = load_public_key(public_key)
    if not isinstance(keys, dict):
        keys = {keys.alg: keys}
    if not keys or set(record["signatures"]) != set(keys):
        raise StarbodyIntegrityError("Publication signature set does not match the pinned key.")
    body = strict_json_bytes(record["plan"])
    for alg, key in keys.items():
        verify_payload(body, bytes.fromhex(record["signatures"][alg]), key, context=_CONTEXT, alg=alg)
    return record["plan"]


class PromotionTransaction:
    def __init__(self, engine, guard, scope):
        self.engine = engine
        self.guard = guard
        self.scope = scope
        self.root = engine.state_path.resolve().parent / "promotions"
        self.stage = self.root / "stage"
        self.pending = self.root / "pending.json"
        self.latest = self.root / (hashlib.sha384(scope.encode()).hexdigest() + ".json")

    @contextmanager
    def lock(self):
        with _exclusive_file_lock(self.root / ".vault.lock"):
            if not self.engine.persist_state or self.guard.state_path is None:
                raise StarbodyPolicyError("Durable promotion requires persist_state and sequence_state_path.")
            yield

    def _targets(self, output, ledger):
        paths = dict(zip(_FILES, (
            self.guard.state_path.resolve(), Path(ledger).resolve(),
            self.engine.state_path.resolve(), Path(output).resolve(),
        )))
        if (len(set(paths.values())) != len(paths)
                or any(p == _PROTECTED_ROOT_LEDGER or self.root in p.parents or p == self.root
                       for p in paths.values())):
            raise StarbodyPolicyError("Unsafe or overlapping promotion destinations.")
        return paths

    @contextmanager
    def destinations(self, output, ledger):
        self.targets = self._targets(output, ledger)
        with ExitStack() as stack:
            for path in sorted(self.targets.values()):
                stack.enter_context(_exclusive_file_lock(path.with_name(f".{path.name}.lock")))
            yield

    @contextmanager
    def prepare(self, output, ledger, atlas, public_key):
        with self.lock():
            if self.pending.exists():
                raise StarbodyPolicyError("Pending promotion. Call recover_promotion before continuing.")
            previous = None
            if self.latest.exists():
                previous = self.read(public_key)
                if previous["atlas"]["atlas_sha384"] != atlas.atlas_sha384():
                    raise StarbodyPolicyError("Stale Atlas. Restore the last promotion before continuing.")
            with self.destinations(output, ledger):
                if previous is not None:
                    if previous["targets"]["ledger"] != str(self.targets["ledger"]):
                        raise StarbodyPolicyError("Cannot change the promotion ledger for an existing scope.")
                    self.verify_committed(previous)
                    self.guard._load()
                    if self.guard.last_sequence_for(self.scope) != previous["report"]["sequence_num"]:
                        raise StarbodyIntegrityError("Replay state diverged from the last promotion.")
                if self.targets["cartridge"].exists():
                    raise StarbodyPolicyError("Promotion requires an unused cartridge path.")
                if self.stage.exists():
                    shutil.rmtree(self.stage)
                self.stage.mkdir(mode=0o700)
                try:
                    self.before = {name: _digest(p) for name, p in self.targets.items()}
                    self.engine._check_revision(self.before["state"])
                    for name in ("ledger", "sequence"):
                        if self.before[name] is not None:
                            shutil.copyfile(self.targets[name], self.stage / name)
                    yield self.stage
                finally:
                    if not self.pending.exists():
                        shutil.rmtree(self.stage, ignore_errors=True)

    def seal(self, atlas, report, signing_key, public_key):
        plan = {
            "scope": self.scope, "atlas": atlas.to_dict(), "report": report.to_dict(),
            "targets": {k: str(v) for k, v in self.targets.items()},
            "before": self.before, "after": {},
        }
        for name in _FILES:
            path = self.stage / name
            with path.open("r+b" if os.name == "nt" else "rb") as stream:
                os.fsync(stream.fileno())
            plan["after"][name] = _digest(path)
        doc = self.stage / "record"
        doc.write_bytes(_signed(plan, signing_key))
        _verified(doc, public_key)
        _sync_dir(self.stage)
        _publish(doc, self.pending)

    def read(self, public_key):
        plan = _verified(self.pending if self.pending.exists() else self.latest, public_key)
        targets = plan["targets"]
        expected = self._targets(targets["cartridge"], targets["ledger"])
        if plan["scope"] != self.scope or targets != {k: str(v) for k, v in expected.items()}:
            raise StarbodyIntegrityError("Promotion scope or vault mismatch.")
        return plan

    def verify_committed(self, plan):
        # The ledger may legitimately have grown since the last promotion.
        if _digest(Path(plan["targets"]["cartridge"])) != plan["after"]["cartridge"]:
            raise StarbodyIntegrityError("Published cartridge is missing or changed.")
        ledger = StarbodyLedger(self.targets["ledger"])
        ledger.verify_chain()
        entries = ledger.load_entries()
        index = plan["report"]["ratchet_report"]["ledger_entry_index"]
        if (not 1 <= index <= len(entries)
                or compute_entry_sha384(entries[index - 1]) != plan["report"]["ratchet_report"]["ledger_head_sha384"]
                or entries[index - 1]["payload"].get("cartridge_sha384") != plan["after"]["cartridge"]):
            raise StarbodyIntegrityError("Published promotion is missing from the ledger.")

        # Only count the signed prefix, even if a different scope has since appended.
        return sum(entry["entry_type"] == "HELICAL_RATCHET_COMMIT"
                   and entry["payload"].get("scope_id") == self.scope for entry in entries[:index])

    def finish(self, plan):
        # Preflight *all* files before advancing even one. Never overwrite drift.
        remaining = []
        for name, target in self.targets.items():
            current = _digest(target)
            if current == plan["after"][name]:
                continue
            if (current != plan["before"][name]
                    or _digest(self.stage / name) != plan["after"][name]):
                raise StarbodyIntegrityError(f"Promotion conflict or invalid staged {name}.")
            remaining.append(name)
        for name in remaining:
            _publish(self.stage / name, self.targets[name])
        os.replace(self.pending, self.latest)
        _sync_dir(self.root)
        shutil.rmtree(self.stage, ignore_errors=True)
