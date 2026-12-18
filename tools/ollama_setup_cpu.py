import os, shutil, subprocess, time, urllib.request
os.environ["OLLAMA_MODELS"] = "/tmp/ollama_models"
subprocess.run("apt-get -qq update && apt-get -qq install -y zstd pciutils lshw > /dev/null", shell=True)


def find_ollama():
    for p in [shutil.which("ollama"), "/usr/local/bin/ollama", "/usr/bin/ollama", "/tmp/ollama/bin/ollama"]:
        if p and os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return None


r = subprocess.run("curl -fsSL https://ollama.com/install.sh | sh", shell=True, capture_output=True, text=True)
print((r.stdout + r.stderr)[-1200:])
OLLAMA = find_ollama()
if OLLAMA is None:
    # The install script did not leave a binary on PATH: unpack the release archive directly.
    os.makedirs("/tmp/ollama", exist_ok=True)
    for url, cmd in [("https://github.com/ollama/ollama/releases/latest/download/ollama-linux-amd64.tar.zst",
                      "zstd -dc /tmp/ollama.pkg | tar -x -C /tmp/ollama"),
                     ("https://github.com/ollama/ollama/releases/latest/download/ollama-linux-amd64.tgz",
                      "tar -xzf /tmp/ollama.pkg -C /tmp/ollama")]:
        if subprocess.run(f"curl -fsSL -o /tmp/ollama.pkg {url} && {cmd}", shell=True).returncode == 0:
            break
    OLLAMA = find_ollama()
if OLLAMA is None:
    raise SystemExit("Ollama could not be installed: see the lines above")
os.environ["PATH"] = os.path.dirname(OLLAMA) + os.pathsep + os.environ["PATH"]
print("ollama:", OLLAMA)
server = subprocess.Popen([OLLAMA, "serve"], stdout=open("/kaggle/working/ollama.log", "w"), stderr=subprocess.STDOUT)
for _ in range(90):
    try:
        urllib.request.urlopen("http://localhost:11434/api/tags", timeout=5); print("ollama ready"); break
    except Exception:
        time.sleep(2)
else:
    raise SystemExit("Ollama server did not start: see /kaggle/working/ollama.log")
