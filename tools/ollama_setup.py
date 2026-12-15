import os, subprocess, time, urllib.request
os.environ["OLLAMA_MODELS"] = "/tmp/ollama_models"
subprocess.run("apt-get -qq update && apt-get -qq install -y zstd pciutils lshw > /dev/null", shell=True)
r = subprocess.run("curl -fsSL https://ollama.com/install.sh | sh", shell=True, capture_output=True, text=True)
print((r.stdout + r.stderr)[-1500:])
if r.returncode != 0:
    raise SystemExit("Ollama install failed: see the lines above")
server = subprocess.Popen(["ollama", "serve"], stdout=open("/kaggle/working/ollama.log", "w"), stderr=subprocess.STDOUT)
for _ in range(60):
    try:
        urllib.request.urlopen("http://localhost:11434/api/tags", timeout=5); print("ollama ready"); break
    except Exception:
        time.sleep(2)
import shutil
if shutil.which("nvidia-smi") is None:
    raise SystemExit("No GPU in this session: set Accelerator to GPU T4 x2 in the right panel, then run again")
subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"])
