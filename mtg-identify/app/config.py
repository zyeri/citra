from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    db_path: str = "data/mtg_cards.db"
    faiss_index_path: str = "data/faiss_index.bin"
    faiss_id_map_path: str = "data/faiss_id_map.npy"
    onnx_model_path: str = "data/models/clip_vit_b32_visual.onnx"
    images_dir: str = "data/images"
    faiss_nprobe: int = 32
    phash_hamming_threshold: int = 10
    embed_confidence_threshold: float = 0.85
    max_upload_size_mb: int = 10
    onnx_num_threads: int = 4
    admin_api_key: str = "change-me"
    scryfall_user_agent: str = "mtg-identify/1.0"
    refresh_interval_hours: int = 12

    model_config = {"env_file": ".env"}
