from genesis import grid_tools, grids


def test_tools_are_cut_from_the_programs_that_solved_tasks():
    progs = ["recolor∘crop∘dedupe", "crop∘dedupe", "flip_h", "rule:colour", "scale:2x2∘tool[crop∘dedupe]"]
    tools = grid_tools.learn(progs)
    assert tools[0] == ["dedupe", "crop"]  # used three times, counting the program that used it as a tool
    assert ["dedupe", "crop", "scale:2x2"] in tools
    assert all(len(t) >= 2 for t in tools)


def test_a_tool_makes_a_three_step_program_reachable(monkeypatch):
    from genesis import grid_search
    monkeypatch.setattr(grid_search, "search", lambda task, **kw: [])  # the deep search in C would find it too
    # crop the drawing, then flip it, then scale it by two: three steps that no single search goes through
    def make(cells):
        g = [[0] * 7 for _ in range(7)]
        for (i, j), c in cells.items():
            g[i][j] = c
        small = grids.crop(g)
        flipped = [row[::-1] for row in small]
        return {"input": g, "output": grids.upscale(flipped, 2, 2)}
    task = {"train": [make({(1, 1): 1, (1, 2): 2, (2, 2): 3}), make({(3, 3): 4, (4, 3): 5, (4, 5): 6})],
            "test": [make({(2, 4): 7, (2, 5): 8, (3, 6): 9})]}
    want = task["test"][0]["output"]
    assert want not in [a["grid"] for a in grids.solve(task, tools=[])[0]]
    found = grids.solve(task, tools=[["crop", "flip_h"]])[0]
    assert want in [a["grid"] for a in found]


def test_tools_round_trip_through_a_file(tmp_path):
    path = str(tmp_path / "tools.json")
    grid_tools.save([["crop", "flip_h"]], path)
    assert grid_tools.load(path) == [["crop", "flip_h"]]
