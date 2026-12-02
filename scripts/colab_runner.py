# Keeps the Colab kernel BUSY (so the runtime is not reclaimed as idle) while the shell job runs.
import subprocess, time
p = subprocess.Popen(["bash", "/content/rerun_all.sh"], stdout=open("/content/rerun.log", "w"), stderr=subprocess.STDOUT)
while p.poll() is None:
    time.sleep(60); print(time.strftime("%H:%M:%S"), "running", flush=True)
print("exit", p.returncode)
