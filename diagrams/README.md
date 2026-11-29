# Diagrams

Each diagram has a [Mermaid](https://mermaid.js.org/) source file (`.mmd`, the one to edit) and a rendered image (`.png`, for slides and the demo video).

| Diagram | Source | Image | Shows |
|---|---|---|---|
| Architecture | [architecture.mmd](architecture.mmd) | [architecture.png](architecture.png) | The whole system: UI/CLI → FastAPI → LangGraph graph → 5 tools → SQLite |
| Agent graph | [agent_graph.mmd](agent_graph.mmd) | [agent_graph.png](agent_graph.png) | The compiled LangGraph graph, generated from the code (`graph.get_graph().draw_mermaid()`) |
| Approval flow | [confirm_flow.mmd](confirm_flow.mmd) | [confirm_flow.png](confirm_flow.png) | How a change is pre-checked, approved or cancelled (`/chat` → `interrupt()` → `/chat/resume`) |
| Database | [database_er.mmd](database_er.mmd) | [database_er.png](database_er.png) | The three tables and how they link |

## Re-exporting the images

The PNGs were rendered locally with mermaid-cli at 3× scale on a white background. After editing a `.mmd` file, re-render it with Node.js and Chrome installed:

```powershell
npx -y @mermaid-js/mermaid-cli@11.4.2 -i diagrams/architecture.mmd -o diagrams/architecture.png -s 3 -b white -w 1400
```

Or paste the `.mmd` into <https://mermaid.live> and export from there.

`agent_graph.mmd` is generated, so after changing the graph, regenerate it from the project folder:

```powershell
python -c "import agent; from langchain_core.language_models.fake_chat_models import GenericFakeChatModel as F; open('diagrams/agent_graph.mmd','w').write(agent.build_graph(F(messages=iter([]))).get_graph().draw_mermaid())"
```
