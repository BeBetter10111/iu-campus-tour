import traceback

import config
from graphics.mesh import create_box
from graphics.obj_loader import load_obj
from graphics.texture import Texture
from scene.scene import Scene, SceneObject

DATA_DIR = config.DATA_DIR


def _texture(filename, color_a, color_b):
    path = config.TEXTURE_DIR / filename
    if path.exists():
        return Texture.from_file(path)
    print(f"[Texture] Could not find {filename} -> using a temporary checker texture")
    return Texture.checker(color_a=color_a, color_b=color_b)


def _optional(path, loader):
    return loader(path) if path.exists() else None


def build_campus(strict=False):
    """Build the real campus from OSM data.

    Without data (or on an error) a small test scene is returned, with a warning in
    ``scene.warnings``; with ``strict`` the error is raised instead."""
    data_path = DATA_DIR / "campus_osm.json"
    if data_path.exists():
        try:
            from scene.osm_campus import load_json, load_overrides, build_campus_from_osm
            from scene.tour_route import load_tour_spec
            return build_campus_from_osm(load_json(data_path),
                                         load_overrides(DATA_DIR / "building_overrides.json"),
                                         ground_texture=_optional(config.TEXTURE_DIR / "ground.jpg", Texture.from_file),
                                         tour_spec=_optional(DATA_DIR / "tour.json", load_tour_spec),
                                         landscape=_optional(DATA_DIR / "landscape.json", load_json))
        except Exception:
            if strict:
                raise
            print("[Campus] Error loading OSM data -> using test scene:")
            traceback.print_exc()
            warning = "WARNING: OSM data error; using test scene"
    else:
        if strict:
            raise FileNotFoundError(data_path)
        print(f"[Campus] Missing {data_path.name} (run tools/fetch_osm.py) -> using test scene")
        warning = f"WARNING: missing {data_path.name}; using test scene"
    scene = build_test_campus()
    scene.warnings = [warning]
    return scene


def build_test_campus():
    """Four box houses and an optional OBJ model on a checkered ground."""
    scene = Scene()
    ground_tex = _texture("ground.jpg", (90, 150, 80), (70, 125, 60))
    wall_a = _texture("wall_a.jpg", (215, 200, 170), (190, 175, 145))
    wall_b = _texture("wall_b.jpg", (190, 110, 90), (165, 90, 70))

    scene.add(SceneObject(create_box((300, 0.2, 300), tex_size=6.0), ground_tex, position=(0, -0.1, 0),
                          cast_shadow=False, collidable=False, specular=0.02, shininess=8.0))
    buildings = [
        ((40, 14, 16), (0, -40), wall_a),
        ((16, 22, 16), (-35, -15), wall_b),
        ((16, 22, 16), (35, -15), wall_b),
        ((24, 10, 12), (30, 30), wall_a),
    ]
    for size, (x, z), tex in buildings:
        scene.add(SceneObject(create_box(size, tex_size=4.0), tex, position=(x, size[1] / 2, z), specular=0.15))

    obj_path = config.MODEL_DIR / "test.obj"
    if obj_path.exists():
        scene.add(SceneObject(load_obj(obj_path), wall_b, position=(6, 0, 0), scale=(1.5, 1.5, 1.5), specular=0.15))
    return scene
