"""
Build the FAISS IVFFlat index from CLIP embeddings of all card images.
Must be run after 03_build_phash_db.py and 05_export_clip_onnx.py.

Usage:
    python scripts/04_build_faiss_index.py [--batch-size 32] [--nlist 512] [--output data/faiss_index.bin]
"""
import argparse
import asyncio
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

DATA_DIR = Path("data")
NORMAL_DIR = DATA_DIR / "images" / "normal"


async def load_scryfall_ids_with_images(db_path: str) -> list[tuple[str, int | None]]:
    """Returns list of (scryfall_id, existing_faiss_id) for all cards with images."""
    import aiosqlite
    results = []
    async with aiosqlite.connect(db_path) as db:
        async with db.execute(
            "SELECT scryfall_id, faiss_id FROM printings WHERE image_path IS NOT NULL"
        ) as cur:
            async for row in cur:
                img_path = NORMAL_DIR / f"{row[0]}.jpg"
                if img_path.exists():
                    results.append((row[0], row[1]))
    return results


async def update_faiss_ids(db_path: str, id_map: dict[str, int]) -> None:
    import aiosqlite
    async with aiosqlite.connect(db_path) as db:
        for scryfall_id, faiss_id in id_map.items():
            await db.execute(
                "UPDATE printings SET faiss_id = ? WHERE scryfall_id = ?",
                (faiss_id, scryfall_id),
            )
        await db.commit()


def main(batch_size: int, nlist: int, output: str, nprobe: int):
    try:
        import faiss
        import onnxruntime as ort
        import cv2
    except ImportError as e:
        print(f"Missing dependency: {e}", file=sys.stderr)
        sys.exit(1)

    db_path = str(DATA_DIR / "mtg_cards.db")
    model_path = str(DATA_DIR / "models" / "clip_vit_b32_visual.onnx")

    if not Path(model_path).exists():
        print("ONNX model not found. Run 05_export_clip_onnx.py first.", file=sys.stderr)
        sys.exit(1)

    print("Loading ONNX session...")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])

    CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
    CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)

    def embed_images(paths: list[Path]) -> np.ndarray:
        imgs = []
        for p in paths:
            img = cv2.imread(str(p))
            if img is None:
                imgs.append(np.zeros((224, 224, 3), dtype=np.float32))
                continue
            img = cv2.resize(img, (224, 224))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            img = (img - CLIP_MEAN) / CLIP_STD
            imgs.append(img.transpose(2, 0, 1))
        batch = np.stack(imgs, axis=0).astype(np.float32)
        out = sess.run(["pooler_output"], {"pixel_values": batch})[0]
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms = np.where(norms > 0, norms, 1.0)
        return (out / norms).astype(np.float32)

    print("Loading card list from DB...")
    cards = asyncio.run(load_scryfall_ids_with_images(db_path))
    print(f"Found {len(cards)} cards with images")

    D = 512
    actual_nlist = min(nlist, max(1, len(cards) // 10))
    print(f"Building IVFFlat index (D={D}, nlist={actual_nlist})...")
    quantizer = faiss.IndexFlatIP(D)
    index = faiss.IndexIDMap(faiss.IndexIVFFlat(quantizer, D, actual_nlist, faiss.METRIC_INNER_PRODUCT))

    # Build embeddings in batches
    all_embeddings = []
    all_faiss_ids = []
    id_map: dict[str, int] = {}  # scryfall_id -> faiss_id (row index)
    scryfall_id_map = []          # faiss_id (int) -> scryfall_id string

    for i in range(0, len(cards), batch_size):
        batch = cards[i : i + batch_size]
        paths = [NORMAL_DIR / f"{sid}.jpg" for sid, _ in batch]
        embs = embed_images(paths)
        for j, (sid, _) in enumerate(batch):
            faiss_id = i + j
            all_embeddings.append(embs[j])
            all_faiss_ids.append(faiss_id)
            id_map[sid] = faiss_id
            scryfall_id_map.append(sid)
        if (i // batch_size) % 20 == 0:
            print(f"  Embedded {i + len(batch)}/{len(cards)}")

    embeddings = np.stack(all_embeddings, axis=0).astype("float32")
    faiss_ids_arr = np.array(all_faiss_ids, dtype="int64")

    print("Training IVF centroids...")
    # IVFFlat needs the underlying index trained, not the IDMap wrapper
    index.index.train(embeddings)
    print("Adding vectors...")
    index.add_with_ids(embeddings, faiss_ids_arr)
    index.index.nprobe = nprobe

    output_path = Path(output)
    map_path = output_path.with_suffix("") .parent / "faiss_id_map.npy"

    print(f"Writing index to {output_path}...")
    faiss.write_index(index, str(output_path))

    print(f"Writing id map to {map_path}...")
    np.save(str(map_path), np.array(scryfall_id_map, dtype=object))

    print("Updating faiss_id in SQLite...")
    asyncio.run(update_faiss_ids(db_path, id_map))

    print(f"Done. {index.ntotal} vectors indexed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--nlist", type=int, default=512)
    parser.add_argument("--nprobe", type=int, default=32)
    parser.add_argument("--output", default="data/faiss_index.bin")
    args = parser.parse_args()
    main(args.batch_size, args.nlist, args.output, args.nprobe)
