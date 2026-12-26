import sys, time; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from vaidh.search import build_index
t = time.time(); print(build_index(), f"built in {time.time()-t:.0f}s")
