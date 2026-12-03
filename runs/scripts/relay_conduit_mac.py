"""Forward the VM's 127.0.0.1:8317 to this Mac's Relay over one SSH channel.

Instabox's gateway refuses ssh -R, so this muxes TCP over the SSH stdin/stdout.
Run it in the background; runs/scripts/relay_conduit_supervisor.sh restarts it.
"""
import os, socket, struct, subprocess, sys, threading

HOST = "instabox-omarchy-mpv0"
SSH_CONFIG = "/tmp/instabox_ssh_config"
VM_SCRIPT = "/tmp/relay_mux_vm.py"
RELAY = ("127.0.0.1", 8317)


def ensure_vm_script() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    subprocess.run(["instabox", "exec", "omarchy-mpv0", "--", "bash", "-lc",
                    "test -s " + VM_SCRIPT + " || echo missing"],
                   capture_output=True)
    probe = subprocess.run(["instabox", "exec", "omarchy-mpv0", "--", "bash", "-lc",
                            "test -s " + VM_SCRIPT + " && echo ok"],
                           capture_output=True, text=True)
    if "ok" not in (probe.stdout or ""):
        subprocess.run(["instabox", "cp", os.path.join(here, "relay_mux_vm.py"),
                        "omarchy-mpv0:" + VM_SCRIPT], check=True)


def main() -> None:
    subprocess.run("instabox ssh-config omarchy-mpv0 > " + SSH_CONFIG, shell=True, check=True)
    ensure_vm_script()
    ssh = ["ssh", "-T", "-F", SSH_CONFIG,
           "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4",
           "-o", "TCPKeepAlive=yes", HOST, "python3 " + VM_SCRIPT]
    proc = subprocess.Popen(ssh, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    print("conduit up", flush=True)
    out, lock, conns = proc.stdout, threading.Lock(), {}

    def send(typ, cid, payload=b""):
        with lock:
            try:
                proc.stdin.write(struct.pack("!cII", typ, cid, len(payload)) + payload)
                proc.stdin.flush()
            except (BrokenPipeError, ValueError):
                sys.exit(1)

    def pump(cid, sock):
        try:
            while True:
                data = sock.recv(65536)
                if not data:
                    break
                send(b"D", cid, data)
        except OSError:
            pass
        finally:
            send(b"C", cid)
            conns.pop(cid, None)
            try:
                sock.close()
            except OSError:
                pass

    while True:
        header = out.read(9)
        if len(header) < 9:
            sys.exit(1)
        typ, cid, size = struct.unpack("!cII", header)
        payload = out.read(size) if size else b""
        if typ == b"O":
            sock = socket.create_connection(RELAY)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conns[cid] = sock
            threading.Thread(target=pump, args=(cid, sock), daemon=True).start()
        elif typ == b"D":
            sock = conns.get(cid)
            if sock:
                try:
                    sock.sendall(payload)
                except OSError:
                    pass
        elif typ == b"C":
            sock = conns.pop(cid, None)
            if sock:
                sock.close()


if __name__ == "__main__":
    main()
