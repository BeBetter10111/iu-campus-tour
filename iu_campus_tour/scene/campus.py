import config
from graphics.texture import Texture
from scene.osm_campus import build_campus_from_osm, load_json, load_overrides

DATA_DIR = config.DATA_DIR


def _optional(path, loader):
    return loader(path) if path.exists() else None


def build_campus():
    data_path = DATA_DIR / "campus_osm.json"
    return build_campus_from_osm(
        load_json(data_path),
        load_overrides(DATA_DIR / "building_overrides.json"),
        ground_texture=_optional(config.TEXTURE_DIR / "ground.jpg", Texture.from_file),
        landscape=_optional(DATA_DIR / "landscape.json", load_json),
    )
