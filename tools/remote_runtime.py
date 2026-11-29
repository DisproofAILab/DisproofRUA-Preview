"""Run the frozen private device service over SSH, keeping model credentials local."""
from __future__ import annotations

import argparse
import fcntl
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from functools import partial
import hashlib
import io
import json
import os
import re
from pathlib import Path, PurePosixPath
import shlex
import shutil
import signal
import socket
import socketserver
import subprocess
import sys
import tarfile
import time
from typing import Any, Mapping, TYPE_CHECKING
import uuid

from disproof_rua.settings import RuntimeSettings, Settings
from disproof_rua.utils import Tracer, public_value, write_json

if TYPE_CHECKING:
    from disproof_rua.runner import RunResult, Session


@dataclass(frozen=True)
class RemoteDevice:
    """SSH location of the private device service; the model stays on this host."""
    host: str
    ssh_config: Path
    python: str
    directory: str
    environment: dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        if not re.fullmatch(r'[A-Za-z0-9_.@-]+', self.host) or self.host.startswith('-'):
            raise ValueError('Use an SSH host alias or user@host')
        if not isinstance(self.ssh_config, Path):
            raise TypeError('ssh_config must be a Path')
        if not self.python.startswith('/') or not self.directory.startswith('/') or self.directory == '/':
            raise ValueError('Remote Python and working directory must be absolute paths')
        if any(not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', key) or not isinstance(value, str)
               for key, value in self.environment.items()):
            raise ValueError('Remote environment must contain variable names and string values')

    @classmethod
    def from_dict(cls, data):
        return cls(**{**data, 'ssh_config': Path(data['ssh_config']).expanduser()})


def source_digest(source: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(source.rglob('*')):
        if path.is_file() and '__pycache__' not in path.parts and path.suffix != '.pyc':
            digest.update(path.relative_to(source).as_posix().encode() + b'\0')
            digest.update(path.read_bytes())
    return digest.hexdigest()


def _source_member(member: tarfile.TarInfo) -> tarfile.TarInfo | None:
    path = PurePosixPath(member.name)
    if '__pycache__' in path.parts or path.suffix == '.pyc':
        return None
    return member


def _run_ssh(command: list[str], *, timeout_s: float,
             data: bytes | None = None,
             attempt_timeout_s: float | None = None) -> subprocess.CompletedProcess[bytes]:
    """Retry connection failures only for idempotent upload/archival operations."""
    deadline = time.monotonic() + timeout_s
    attempt = 1
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise subprocess.TimeoutExpired(command, timeout_s)
        limit = remaining if attempt_timeout_s is None else min(remaining, attempt_timeout_s)
        try:
            result = subprocess.run(command, input=data, capture_output=True, timeout=limit)
        except subprocess.TimeoutExpired:
            if attempt == 3:
                raise
        else:
            if result.returncode != 255 or attempt == 3:
                return result
        attempt += 1
        time.sleep(min(1., max(0., deadline - time.monotonic())))


def _exchange(path: Path, payload: bytes, timeout_s: float) -> bytes:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(timeout_s)
        connection.connect(str(path))
        connection.sendall(payload)
        with connection.makefile('rb') as stream:
            response = stream.readline()
    if not response.endswith(b'\n'):
        raise ConnectionError('Device reply was interrupted')
    json.loads(response)
    return response


class SSHRelay:
    """Keep one local endpoint while replacing a broken SSH tunnel."""
    def __init__(self, configuration: dict, path: Path, deadline: float, trace: Tracer):
        self.configuration = configuration
        self.path = path
        self.deadline = deadline
        self.trace = trace
        self.process = None

    def close(self):
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            self.process = None

    def _connect(self, recovery_deadline):
        if self.process is not None and self.process.poll() is None:
            return
        self.close()
        self.path.unlink(missing_ok=True)
        configuration = self.configuration
        self.process = subprocess.Popen([
            *configuration['ssh'], '-o', 'ExitOnForwardFailure=yes', '-o', 'StreamLocalBindUnlink=yes',
            '-N', '-L', f'{self.path}:{configuration["remote_socket"]}', configuration['host']],
            stdout=subprocess.DEVNULL)
        deadline = min(self.deadline, recovery_deadline, time.monotonic() + 20)
        while not self.path.exists():
            if self.process.poll() is not None:
                raise ConnectionError('SSH tunnel exited before listening')
            if time.monotonic() >= deadline:
                raise TimeoutError('SSH tunnel did not start')
            time.sleep(.05)

    def request(self, payload: bytes) -> bytes:
        data = json.loads(payload)
        request_id = uuid.uuid4().hex
        data['_request_id'] = request_id
        wire = json.dumps(data, allow_nan=False).encode() + b'\n'
        deadline = self.deadline
        attempt = 0
        while True:
            try:
                self._connect(deadline)
                response = _exchange(self.path, wire, max(.01, min(75, deadline - time.monotonic())))
                if attempt:
                    self.trace.write('harness', 'remote_recovered', {
                        'request_id': request_id, 'attempts': attempt})
                return response
            except (OSError, ValueError) as error:
                self.close()
                attempt += 1
                self.trace.write('harness', 'remote_reconnect', {
                    'request_id': request_id, 'attempt': attempt, 'error': str(error)})
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ConnectionError('Remote request could not recover within its transport deadline') from error
                configuration = self.configuration
                try:
                    status = _run_ssh([*configuration['ssh'], configuration['host'], configuration['status']],
                                      timeout_s=min(10, remaining))
                    if status.returncode == 0 and not json.loads(status.stdout)['alive']:
                        raise RuntimeError('Remote device process ended; its episode cannot be resumed') from error
                except (subprocess.SubprocessError, ValueError):
                    pass  # A failed health probe does not prove the remote process is dead.
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ConnectionError('Remote transport recovery deadline reached') from error
                time.sleep(min(remaining, min(5, attempt)))


def relay(home: Path, socket_path: Path):
    configuration = json.loads((home / 'relay.json').read_text())
    deadline = (float('inf') if configuration['deadline_unix'] is None
                else time.monotonic() + max(.01, configuration['deadline_unix'] - time.time()))
    tunnel = SSHRelay(configuration, home / 'forward.sock', deadline, Tracer(stream=sys.stdout))
    stopping = False
    failure = None

    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            nonlocal stopping, failure
            payload = self.rfile.readline()
            if not payload.strip():
                return  # A socket availability probe is not a device request.
            try:
                data = json.loads(payload)
                if not isinstance(data, dict):
                    raise ValueError('Device request must be a JSON object')
            except ValueError as error:
                try:
                    self.wfile.write(json.dumps({'error': {'type': 'argument', 'message': str(error)}}).encode() + b'\n')
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return
            try:
                response = tunnel.request(payload)
                stopping = data.get('command') == 'close'
            except Exception as error:
                failure = error
                stopping = True
                return
            try:
                self.wfile.write(response)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def stop(signum, frame):
        raise InterruptedError('Local remote-device relay stopping')

    signal.signal(signal.SIGTERM, stop)
    try:
        with socketserver.UnixStreamServer(str(socket_path), Handler) as server:
            server.timeout = .2
            while not stopping:
                server.handle_request()
    except InterruptedError:
        pass
    finally:
        tunnel.close()
        socket_path.unlink(missing_ok=True)
    if failure is not None:
        raise failure


@contextmanager
def device_process(remote: RemoteDevice, source: Path, adapter: Path,
                   runtime: RuntimeSettings, local_socket: Path, timeout_s: float | None):
    """Start one detached device, then relay requests through reconnectable SSH."""
    started = time.monotonic()
    home = PurePosixPath(remote.directory) / local_socket.parent.name
    remote_socket = PurePosixPath('/tmp') / (local_socket.parent.name + '.sock')
    ssh = ['ssh', '-F', str(remote.ssh_config), '-o', 'BatchMode=yes',
           '-o', 'ConnectTimeout=15', '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=8']
    runtime = replace(runtime, adapter_path=Path(str(home / 'external_adapter.py')))
    launcher = local_socket.with_name('remote_runtime.py')
    shutil.copyfile(Path(__file__), launcher)
    metadata: dict[str, Any] = {'source_sha256': source_digest(source),
                'adapter_sha256': hashlib.sha256(adapter.read_bytes()).hexdigest(),
                'launcher_sha256': hashlib.sha256(launcher.read_bytes()).hexdigest()}
    packages = [path for path in source.parent.iterdir()
                if path != source and (path / '__init__.py').is_file()]
    metadata['private_packages_sha256'] = {path.name: source_digest(path) for path in packages}
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode='w:gz') as bundle:
        bundle.add(source, arcname='package/disproof_rua', filter=_source_member)
        for package in packages:
            bundle.add(package, arcname='package/' + package.name, filter=_source_member)
        bundle.add(adapter, arcname='external_adapter.py')
        bundle.add(launcher, arcname='remote_runtime.py')
        for name, value in [('server.json', public_value(runtime)), ('provenance.json', metadata)]:
            data = json.dumps(value).encode()
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(data), 0o600
            bundle.addfile(info, io.BytesIO(data))
    environment = {**remote.environment, 'PYTHONDONTWRITEBYTECODE': '1'}
    environment['PYTHONPATH'] = str(home / 'package') + ':' + environment.get('PYTHONPATH', '')
    prefix = ['env', *(f'{key}={value}' for key, value in environment.items()), remote.python,
              str(home / 'remote_runtime.py')]
    mkdir = shlex.join(['mkdir', '-p', remote.directory])
    create = shlex.join(['mkdir', '-p', '-m', '700', str(home)])
    unpack = shlex.join(['tar', '-xzf', '-', '-C', str(home)])
    uploaded = _run_ssh([*ssh, remote.host, mkdir + ' && ' + create + ' && ' + unpack],
                        data=archive.getvalue(), timeout_s=120 if timeout_s is None else min(120, timeout_s), attempt_timeout_s=40)
    uploaded.check_returncode()
    process = None
    try:
        remaining = None if timeout_s is None else max(.01, timeout_s - (time.monotonic() - started))
        command = [*prefix, 'start', str(home), '--socket', str(remote_socket)]
        if remaining is not None:
            command.extend(['--timeout', str(remaining)])
        started_remote = _run_ssh([*ssh, remote.host, shlex.join(command)],
                                  timeout_s=180 if remaining is None else min(180, remaining))
        started_remote.check_returncode()
        configuration = {'ssh': ssh, 'host': remote.host, 'remote_socket': str(remote_socket),
                         'status': shlex.join([*prefix, 'status', str(home), '--socket', str(remote_socket)]),
                         'deadline_unix': None if timeout_s is None else time.time() + max(.01, timeout_s - (time.monotonic() - started))}
        local_socket.with_name('relay.json').write_text(json.dumps(configuration))
        process = subprocess.Popen([sys.executable, str(launcher), 'relay', str(local_socket.parent),
                                    '--socket', str(local_socket)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
        yield process
    finally:
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        operation = 'archive' if runtime.save_trace else 'summary'
        collected = _run_ssh([*ssh, remote.host, shlex.join(
            [*prefix, operation, str(home), '--socket', str(remote_socket)])],
            timeout_s=900, attempt_timeout_s=900)
        if collected.returncode:
            raise RuntimeError('Remote device collection failed; files retained: ' +
                               collected.stderr.decode(errors='replace')[-1000:])
        if runtime.save_trace:
            receipt = json.loads(collected.stdout)
            local_socket.with_name('archive-receipt.json').write_text(json.dumps(receipt))
            archive = local_socket.with_name('remote-evidence.tar.gz')
            download_archive(ssh, remote.host, receipt, archive)
            with tarfile.open(archive) as bundle:
                for name in ('remote-events.jsonl', 'remote-runtime.log'):
                    source_file = bundle.extractfile(name)
                    if source_file is None:
                        raise ValueError('Remote evidence is missing ' + name)
                    with source_file, local_socket.with_name(name).open('wb') as output:
                        shutil.copyfileobj(source_file, output)
        else:
            summary = json.loads(collected.stdout)
            if summary.get('provenance') != metadata:
                raise ValueError('Remote summary provenance differs from the deployed worker')
            if summary.get('case') != runtime.adapter_config.get('case'):
                raise ValueError('Remote summary belongs to another case')
            write_json(local_socket.with_name('remote-summary.json'), summary)
        cleanup = shlex.join([*prefix, 'cleanup', str(home), '--socket', str(remote_socket)])
        exists = shlex.join(['test', '-d', str(home)])
        remove_socket = shlex.join(['rm', '-f', str(remote_socket)])
        removed = _run_ssh([*ssh, remote.host,
                           f'if {exists}; then {cleanup}; else {remove_socket}; fi'],
                           timeout_s=60, attempt_timeout_s=20)
        if removed.returncode:
            raise RuntimeError('Remote device cleanup failed: ' + removed.stderr.decode(errors='replace')[-1000:])


def worker_status(home: Path) -> dict:
    for name in ['worker.pid', 'start.pid']:
        path = home / name
        if path.exists():
            pid = int(path.read_text())
            command = Path(f'/proc/{pid}/cmdline')
            if command.exists() and str(home).encode() in command.read_bytes():
                return {'alive': True, 'pid': pid}
    return {'alive': False}


def start_worker(home: Path, socket_path: Path, timeout_s: float | None):
    """Start this episode once, even if its SSH launch acknowledgement is lost."""
    with (home / 'start.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        marker = home / 'started'
        if not marker.exists():
            marker.write_text('started\n')
            with (home / 'worker.log').open('ab', buffering=0) as log:
                command = [sys.executable, str(Path(__file__).resolve()), 'serve', str(home), '--socket', str(socket_path)]
                if timeout_s is not None:
                    command = ['timeout', '--signal=TERM', '--kill-after=10', str(timeout_s), *command]
                process = subprocess.Popen(command,
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            (home / 'start.pid').write_text(str(process.pid))
        deadline = time.monotonic() + (175 if timeout_s is None else min(175, timeout_s))
        while not socket_path.exists():
            if not worker_status(home)['alive']:
                raise RuntimeError('Remote device failed to initialize; inspect worker.log')
            if time.monotonic() >= deadline:
                raise TimeoutError('Remote device initialization timed out')
            time.sleep(.1)


def serve(home: Path, socket_path: Path):
    # Keep native C/C++ stdout out of the JSON event channel as well as Python prints.
    events = os.fdopen(os.dup(sys.stdout.fileno()), 'w', buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    if os.getsid(0) != os.getpid():
        os.setsid()
    (home / 'worker.pid').write_text(str(os.getpid()))
    metadata = json.loads((home / 'provenance.json').read_text())
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != metadata['launcher_sha256']:
        raise RuntimeError('Remote launcher differs from the frozen script')
    if source_digest(home / 'package/disproof_rua') != metadata['source_sha256']:
        raise RuntimeError('Remote source differs from the frozen package')
    for name, expected in metadata.get('private_packages_sha256', {}).items():
        if source_digest(home / 'package' / name) != expected:
            raise RuntimeError('Remote private bindings differ from the frozen package')
    if hashlib.sha256((home / 'external_adapter.py').read_bytes()).hexdigest() != metadata['adapter_sha256']:
        raise RuntimeError('Remote adapter differs from the frozen adapter')
    from disproof_rua.server import create_episode, serve as serve_episode

    settings = RuntimeSettings.from_dict(json.loads((home / 'server.json').read_text()))
    journal_context = (home / 'events.jsonl').open('x', buffering=1) if settings.save_trace else nullcontext(None)
    with events, journal_context as journal:
        trace = Tracer(stream=events, journal=journal, compact=not settings.save_trace)
        error = None
        try:
            episode = create_episode(settings, trace)

            def stop(signum, frame):
                signal.signal(signal.SIGTERM, signal.SIG_IGN)
                episode.stopping = True
                raise InterruptedError('Remote device service stopping')

            signal.signal(signal.SIGTERM, stop)
            serve_episode(episode, socket_path)
        except BaseException as exc:
            error = f'{type(exc).__name__}: {exc}'
            raise
        finally:
            if not settings.save_trace:
                write_json(home / 'summary.json', {'provenance': metadata,
                    'case': settings.adapter_config.get('case'), 'metrics': trace.summary(),
                    'error': trace.redact(error) if error else None})


def download_archive(ssh, host, receipt, destination: Path):
    """Persist every received prefix; an interrupted transfer never restarts at zero."""
    if destination.exists() and destination.stat().st_size == receipt['bytes']:
        with destination.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() == receipt['sha256']:
                return
    partial = destination.with_name(destination.name + '.partial')
    deadline = time.monotonic() + 3600
    partial.touch(exist_ok=True)
    while partial.stat().st_size < receipt['bytes']:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError('Remote evidence transfer deadline reached; partial archive retained')
        offset = partial.stat().st_size
        command = [*ssh, host, shlex.join(['tail', '-c', '+' + str(offset + 1), receipt['path']])]
        with partial.open('ab') as output:
            try:
                result = subprocess.run(command, stdout=output, stderr=subprocess.PIPE,
                                        timeout=min(60, remaining))
            except subprocess.TimeoutExpired:
                result = None
        size = partial.stat().st_size
        if not offset <= size <= receipt['bytes']:
            raise ValueError('Remote evidence transfer returned an invalid byte range')
        if size == offset:
            if result is not None and result.returncode not in (0, 255):
                raise RuntimeError('Remote evidence is unavailable: ' + result.stderr.decode(errors='replace')[-500:])
            time.sleep(min(2., max(0., deadline - time.monotonic())))
    with partial.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != receipt['sha256']:
            raise ValueError('Remote evidence archive SHA256 mismatch')
    partial.replace(destination)


def stop_worker(home: Path, socket_path: Path):
    """Stop only the owned worker before reading its final artifacts."""
    for name in ['worker.pid', 'start.pid']:
        pid_file = home / name
        if not pid_file.exists():
            continue
        pid = int(pid_file.read_text())
        command = Path(f'/proc/{pid}/cmdline')
        if command.exists() and str(home).encode() in command.read_bytes():
            os.killpg(pid, signal.SIGTERM)
            for _ in range(20):
                if not command.exists():
                    break
                time.sleep(.1)
            if command.exists() and str(home).encode() in command.read_bytes():
                os.killpg(pid, signal.SIGKILL)
    socket_path.unlink(missing_ok=True)


def collect(home: Path, socket_path: Path):
    """Stop the worker and return its journal before any session files are removed."""
    stop_worker(home, socket_path)
    journal = home / 'events.jsonl'
    if journal.exists():
        sys.stdout.write(journal.read_text())
    log = home / 'worker.log'
    if log.exists():
        # Worker stdout also contains the event stream. Keep its unique warnings
        # without sending every RGB-D record twice over the archival connection.
        recorded = set()
        if journal.exists():
            with journal.open('rb') as stream:
                recorded = {hashlib.sha256(line).digest() for line in stream}
        with log.open('rb') as stream:
            for line in stream:
                if hashlib.sha256(line).digest() not in recorded:
                    sys.stderr.write(line.decode(errors='replace'))


def archive_logs(home: Path, socket_path: Path):
    """Create one immutable compressed artifact; return only its transfer receipt."""
    stop_worker(home, socket_path)
    with (home / 'archive.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        archive = home / 'evidence.tar.gz'
        if not archive.exists():
            create_archive(home, archive)
        with archive.open('rb') as stream:
            receipt = {'path': str(archive), 'bytes': archive.stat().st_size,
                       'sha256': hashlib.file_digest(stream, 'sha256').hexdigest()}
    print(json.dumps(receipt), flush=True)


def collect_summary(home: Path, socket_path: Path):
    """Return only the small final JSON, after the native process has stopped."""
    stop_worker(home, socket_path)
    path = home / 'summary.json'
    if not path.exists():
        # A hard process crash cannot certify task failure or success.
        write_json(path, {'provenance': json.loads((home / 'provenance.json').read_text()),
            'case': json.loads((home / 'server.json').read_text())['adapter_config'].get('case'),
            'metrics': {'episode': None}, 'error': 'Native process exited before writing its final summary'})
    print(path.read_text(), end='', flush=True)


def create_archive(home: Path, archive: Path):
    """Keep the complete event journal and the worker log's distinct diagnostics."""
    journal, log = home / 'events.jsonl', home / 'worker.log'
    diagnostics = home / 'archival-diagnostics.log'
    recorded = set()
    if journal.exists():
        with journal.open('rb') as stream:
            recorded = {hashlib.sha256(line).digest() for line in stream}
    with diagnostics.open('wb') as output:
        if log.exists():
            with log.open('rb') as stream:
                for line in stream:
                    if hashlib.sha256(line).digest() not in recorded:
                        output.write(line)
    temporary = home / 'evidence.partial'
    with tarfile.open(temporary, 'w:gz', compresslevel=1) as bundle:
        if journal.exists():
            bundle.add(journal, arcname='remote-events.jsonl')
        bundle.add(diagnostics, arcname='remote-runtime.log')
    temporary.replace(archive)


def cleanup(home: Path, socket_path: Path):
    socket_path.unlink(missing_ok=True)
    if home.exists():
        shutil.rmtree(home)


def load_remote_settings(path: Path) -> tuple[Settings, RemoteDevice]:
    """Separate deployment configuration before loading the core run settings."""
    data = json.loads(path.read_text())
    remote = data.pop('remote_device', None)
    if not isinstance(remote, dict):
        raise ValueError('Remote execution requires remote_device settings')
    return Settings.from_dict(data), RemoteDevice.from_dict(remote)


def recover_remote_events(session: Session, journal: Path, host: str):
    """Keep the raw journal and append only records missing from the SSH stream."""
    shutil.copyfile(journal, session.output / 'remote_trace.jsonl')
    existing = {json.dumps(json.loads(line), sort_keys=True) for line in session.trace.records}
    recovered = 0
    lines = journal.read_text().splitlines(keepends=True)
    for index, line in enumerate(lines):
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            if index != len(lines) - 1 or line.endswith('\n'):
                raise
            session.trace.write('harness', 'remote_trace_incomplete_tail', {'bytes': len(line.encode())})
            break
        event['clock_domain'] = host
        key = json.dumps(event, sort_keys=True)
        if key not in existing:
            session.trace.record(event)
            existing.add(key)
            recovered += 1
    if recovered:
        session.trace.write('harness', 'remote_event_recovery', {'records': recovered})


@contextmanager
def launch_device(remote: RemoteDevice, session: Session, runtime: RuntimeSettings):
    """Supply the runner's device-process interface and recover the remote journal."""
    try:
        with device_process(remote, session.source, runtime.adapter_path, runtime,
                            session.socket, session.timeout()) as process:
            launcher = session.home / 'remote_runtime.py'
            session.trace.write('harness', 'remote_deployment', {
                'config': public_value(remote),
                'launcher_sha256': hashlib.sha256(launcher.read_bytes()).hexdigest()})
            yield process, process.stdout, process.stderr, remote.host
    finally:
        summary_path = session.home / 'remote-summary.json'
        if summary_path.exists():
            summary = json.loads(summary_path.read_text())
            session.trace.write('harness', 'remote_summary', summary)
            episode = summary['metrics'].get('episode')
            if episode is not None:
                session.trace.record({'source': 'runtime', 'kind': 'episode', 'time': time.time(),
                                      'clock_domain': remote.host, 'payload': episode})
            elif summary.get('error'):
                raise RuntimeError(summary['error'])
        for name in ('archive-receipt.json', 'remote-evidence.tar.gz.partial', 'remote-evidence.tar.gz'):
            artifact = session.home / name
            if artifact.exists():
                shutil.copyfile(artifact, session.output / name)
        journal = session.home / 'remote-events.jsonl'
        if journal.exists():
            recover_remote_events(session, journal, remote.host)
        log = session.home / 'remote-runtime.log'
        if log.exists():
            session.runtime_log.extend(log.read_text().splitlines(keepends=True))


def run(case: Mapping[str, Any], output: Path, *, settings: Settings, remote: RemoteDevice) -> RunResult:
    # Only the local launcher loads model orchestration; remote workers serve devices.
    from disproof_rua.runner import run as run_case

    private_paths = tuple(dict.fromkeys((*settings.private_paths, remote.ssh_config.resolve(), Path.home() / '.ssh')))
    return run_case(case, output, settings=replace(settings, private_paths=private_paths),
                    device_launcher=partial(launch_device, remote))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    operations = parser.add_subparsers(dest='operation', required=True)
    execute = operations.add_parser('run', help='Run a local agent against an SSH device service')
    execute.add_argument('case', type=Path)
    execute.add_argument('--output', type=Path, required=True)
    execute.add_argument('--settings', type=Path, required=True)
    execute.add_argument('--adapter', type=Path)
    for operation in ('serve', 'start', 'status', 'relay', 'collect', 'archive', 'summary', 'cleanup'):
        worker = operations.add_parser(operation)
        worker.add_argument('home', type=Path)
        worker.add_argument('--socket', type=Path, required=True)
        if operation == 'start':
            worker.add_argument('--timeout', type=float)
    args = parser.parse_args()
    if args.operation == 'run':
        settings, remote = load_remote_settings(args.settings)
        if args.adapter is not None:
            settings = replace(settings, adapter_path=args.adapter)
        result = run(json.loads(args.case.read_text()), args.output, settings=settings, remote=remote)
        print(json.dumps(public_value(result)))
        if result.error or result.codex_status == 'case_timeout':
            raise SystemExit(1)
        return
    if not args.home.name.startswith('disproof-rua-') or args.home.parent == args.home:
        raise ValueError('Remote operations require a generated session directory')
    if args.operation == 'serve':
        serve(args.home, args.socket)
    elif args.operation == 'start':
        start_worker(args.home, args.socket, args.timeout)
    elif args.operation == 'status':
        print(json.dumps(worker_status(args.home)))
    elif args.operation == 'relay':
        relay(args.home, args.socket)
    elif args.operation == 'collect':
        collect(args.home, args.socket)
    elif args.operation == 'archive':
        archive_logs(args.home, args.socket)
    elif args.operation == 'summary':
        collect_summary(args.home, args.socket)
    else:
        cleanup(args.home, args.socket)


if __name__ == '__main__':
    main()
