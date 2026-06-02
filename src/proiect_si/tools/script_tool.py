# tools/script_tool.py
import subprocess
from crewai.tools import tool

@tool("Run Local Python Script")
def run_local_script(script_path: str) -> str:
    """
    Ruteaza un script Python local si returneaza output-ul acestuia din consola.
    Foloseste acest tool pentru a antrena modelele.
    Args:
        script_path: Numele sau calea catre fisierul .py (ex: 'cls_adaboost.py').
    """
    try:
        # Executa scriptul si captureaza output-ul din consola
        result = subprocess.run(
            ["python", script_path],
            capture_output=True,
            text=True,
            check=True
        )
        return result.stdout
    except subprocess.CalledProcessError as e:
        return f"Eroare la rularea scriptului {script_path}:\n{e.stderr}"