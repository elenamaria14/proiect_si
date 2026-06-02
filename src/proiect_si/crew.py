import os
import subprocess

from crewai import Agent, Crew, Process, Task, LLM
from crewai.project import CrewBase, agent, crew, task
from crewai.agents.agent_builder.base_agent import BaseAgent
from crewai.tools import tool

from proiect_si.tools.script_tool import run_local_script


@tool("run_local_python_script")
def run_local_script(script_name: str) -> str:
    """Executes a Python script. Pass ONLY the exact file name (e.g. 'cls_1_adaboost.py')."""
    nume_curat = script_name.split('/')[-1]
    script_path = os.path.join(os.getcwd(), "src", "proiect_si", nume_curat)

    try:
        print(f"\n[ AGENTUL RULEAZA:] {script_path}")
        res = subprocess.run(["uv", "run", "python", script_path], capture_output=True, text=True)
        if res.returncode == 0:
            return res.stdout
        else:
            return f"Eroare in script: {res.stderr}"
    except Exception as e:
        return f"Eroare de sistem: {str(e)}"

@CrewBase
class ProiectSi():
    """ProiectSi crew - Boosting Classification & Regression with Visuals"""

    agents: list[BaseAgent]
    tasks: list[Task]

    OLLAMA_MODEL = "ollama/llama3.1"
    OLLAMA_BASE_URL = "http://localhost:11434"
    llm = LLM(model=OLLAMA_MODEL, base_url=OLLAMA_BASE_URL)

    @agent
    def classification_engineer(self) -> Agent:
        return Agent(
            config=self.agents_config['classification_engineer'],
            verbose=True,
            llm=self.llm,
            tools=[run_local_script]
        )

    @agent
    def regression_engineer(self) -> Agent:
        return Agent(
            config=self.agents_config['regression_engineer'],
            verbose=True,
            llm=self.llm,
            tools=[run_local_script]
        )

    @agent
    def lead_evaluator(self) -> Agent:
        return Agent(
            config=self.agents_config['lead_evaluator'],
            verbose=True,
            llm=self.llm
        )

    @task
    def classification_task(self) -> Task:
        return Task(
            config=self.tasks_config['classification_task'],
        )

    @task
    def regression_task(self) -> Task:
        return Task(
            config=self.tasks_config['regression_task'],
        )

    @task
    def evaluation_task(self) -> Task:
        return Task(
            config=self.tasks_config['evaluation_task'],
            output_file='raport_suprem_boosting.md'
        )

    @crew
    def crew(self) -> Crew:
        return Crew(
            agents=self.agents,
            tasks=self.tasks,
            process=Process.sequential,
            verbose=True,
        )