import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from vaidh.search import Index
from vaidh.graph import build_graph
from vaidh.ingest import reset_demo
g = build_graph(Index()); print(len(g["records"]), "records", len(g["edges"]), "edges", g["ambiguous_section_mentions_not_linked"], "ambiguous")
print("duplicate:", reset_demo())
