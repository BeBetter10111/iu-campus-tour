import traceback

import config
from graphics.mesh import create_box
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
    data_path = DATA_DIR / "campus_osm.json"
    if data_path.exists():
        try:
            from scene.osm_campus import load_json, load_overrides, build_campus_from_osm
            return build_campus_from_osm(load_json(data_path),
                                         load_overrides(DATA_DIR / "building_overrides.json"),
                                         ground_texture=_optional(config.TEXTURE_DIR / "ground.jpg", Texture.from_file),
                                         landscape=_optional(DATA_DIR / "landscape.json", load_json))
        except Exception:
            pass
    else:
        pass
    return scene

