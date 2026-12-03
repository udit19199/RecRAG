import os, socket, struct, sys, threading

LISTEN = ("127.0.0.1", 8317)
lock = threading.Lock()
conns = {}

def send(typ, cid, payload=b""):
    with lock:
        sys.stdout.buffer.write(struct.pack("!cII", typ, cid, len(payload)) + payload)
        sys.stdout.buffer.flush()

def handle(cid, sock):
    try:
        while True:
            d = sock.recv(65536)
            if not d:
                break
            send(b"D", cid, d)
    except OSError:
        pass
    finally:
        send(b"C", cid)
        conns.pop(cid, None)
        try:
            sock.close()
        except OSError:
            pass

def reader():
    inp = sys.stdin.buffer
    while True:
        h = inp.read(9)
        if len(h) < 9:
            os._exit(0)
        typ, cid, ln = struct.unpack("!cII", h)
        p = inp.read(ln) if ln else b""
        if typ == b"D":
            s = conns.get(cid)
            if s:
                try:
                    s.sendall(p)
                except OSError:
                    pass
        elif typ == b"C":
            s = conns.pop(cid, None)
            if s:
                try:
                    s.close()
                except OSError:
                    pass

threading.Thread(target=reader, daemon=True).start()
srv = socket.socket()
srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
srv.bind(LISTEN)
srv.listen(128)
cid = 0
while True:
    c, _ = srv.accept()
    c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    conns[cid] = c
    send(b"O", cid)
    threading.Thread(target=handle, args=(cid, c), daemon=True).start()
    cid += 1
