import subprocess
import sys
from pathlib import Path

failed = []
for script in sorted((Path(__file__).parent / "models").glob("*.py")):
    print(f"\n=== {script.stem} ===", flush=True)
    if subprocess.run([sys.executable, str(script)]).returncode:
        failed.append(script.stem)
print("\nFailed:", ", ".join(failed) if failed else "none")
