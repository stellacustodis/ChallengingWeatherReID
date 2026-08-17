#!/usr/bin/env python
"""Market-1501 Rank-k 재현 하네스 — 결과보고서 [그림 19] 검증용.

query 디렉토리만 바꿔가며 동일 gallery(bounding_box_test)에 대해
LUPerson/fast-reid 모델의 Rank-1/5/10 · mAP 를 계산한다.
열화 쿼리셋과 복원 쿼리셋을 같은 조건에서 비교하는 것이 목적이다.

환경변수
    FASTREID_ROOT  LUPerson/fast-reid clone 경로 (필수)
    MARKET_ROOT    Market-1501 경로. bounding_box_{train,test} 를 포함 (필수)
    REID_WEIGHTS   평가할 체크포인트 (필수)
    REID_CONFIG    설정 파일. 기본값 configs/Market1501/bagtricks_R101-ibn.yml

사용
    FASTREID_ROOT=~/LUPerson/fast-reid \
    MARKET_ROOT=~/dataset/market1501 \
    REID_WEIGHTS=~/logs/market1501/bagtricks_R101-ibn/model_final.pth \
    python repro_reid.py "clean=$MARKET_ROOT/query" "snow=$MARKET_ROOT/snow_query"
"""
import glob
import json
import os
import re
import sys
import time
import warnings

warnings.filterwarnings("ignore")

FASTREID = os.path.expanduser(os.environ["FASTREID_ROOT"])
MARKET = os.path.expanduser(os.environ["MARKET_ROOT"])
WEIGHTS = os.path.expanduser(os.environ["REID_WEIGHTS"])
CONFIG = os.environ.get("REID_CONFIG", "configs/Market1501/bagtricks_R101-ibn.yml")
sys.path.insert(0, FASTREID)

import torch
from fastreid.config import get_cfg
from fastreid.engine import DefaultTrainer
from fastreid.data.datasets import DATASET_REGISTRY
from fastreid.data.datasets.bases import ImageDataset
from fastreid.utils.logger import setup_logger


@DATASET_REGISTRY.register()
class MarketSwap(ImageDataset):
    """Market-1501 과 동일하되 query 디렉토리만 QUERY_DIR 로 교체."""

    _junk_pids = [0, -1]
    dataset_name = "market1501"

    def __init__(self, root="datasets", **kwargs):
        self.train_dir = os.path.join(MARKET, "bounding_box_train")
        self.query_dir = os.environ["QUERY_DIR"]
        self.gallery_dir = os.path.join(MARKET, "bounding_box_test")
        self.check_before_run([self.train_dir, self.query_dir, self.gallery_dir])
        super().__init__(self.process_dir(self.train_dir),
                         self.process_dir(self.query_dir, is_train=False),
                         self.process_dir(self.gallery_dir, is_train=False), **kwargs)

    def process_dir(self, dir_path, is_train=True):
        # 복원 결과가 .png 로 저장된 경우가 있어 두 확장자 모두 수집
        paths = sorted(glob.glob(os.path.join(dir_path, "*.jpg")) +
                       glob.glob(os.path.join(dir_path, "*.png")))
        pattern = re.compile(r"([-\d]+)_c(\d)")
        data = []
        for p in paths:
            pid, camid = map(int, pattern.search(os.path.basename(p)).groups())
            if pid == -1:                      # junk
                continue
            camid -= 1
            if is_train:
                pid, camid = f"{self.dataset_name}_{pid}", f"{self.dataset_name}_{camid}"
            data.append((p, pid, camid))
        return data


def build_cfg():
    cfg = get_cfg()
    cfg.merge_from_file(os.path.join(FASTREID, CONFIG))
    cfg.MODEL.BACKBONE.PRETRAIN = False    # 전체 가중치를 아래에서 직접 적재
    cfg.MODEL.WEIGHTS = WEIGHTS
    cfg.MODEL.HEADS.NUM_CLASSES = 751      # Market-1501 train ID 수 (eval-only 라 직접 지정)
    cfg.DATASETS.NAMES = cfg.DATASETS.TESTS = ("MarketSwap",)
    cfg.TEST.IMS_PER_BATCH = 256
    cfg.OUTPUT_DIR = os.environ.get("REID_OUT", "/tmp/repro_reid_out")
    cfg.freeze()
    return cfg


def main():
    pairs = [a.split("=", 1) for a in sys.argv[1:]]
    if not pairs:
        sys.exit(__doc__)
    setup_logger(output=os.environ.get("REID_OUT", "/tmp/repro_reid_out"), name="fastreid")

    os.environ["QUERY_DIR"] = pairs[0][1]
    cfg = build_cfg()
    model = DefaultTrainer.build_model(cfg)
    state = torch.load(WEIGHTS, map_location="cpu")
    missing, unexpected = model.load_state_dict(state.get("model", state), strict=False)
    model.eval()
    # 양자화 버퍼(scale_factor/zero_point)는 FP32 체크포인트에 없으므로 missing 으로 잡힌다.
    print(f"weights loaded: missing={len(missing)} unexpected={len(unexpected)}")

    for label, query_dir in pairs:
        os.environ["QUERY_DIR"] = os.path.expanduser(query_dir)
        t0 = time.time()
        res = DefaultTrainer.test(cfg, model)
        m = res if "Rank-1" in res else list(res.values())[0]
        print("RESULT " + json.dumps({
            "label": label,
            "Rank-1": round(float(m["Rank-1"]) * 100, 2),
            "Rank-5": round(float(m["Rank-5"]) * 100, 2),
            "Rank-10": round(float(m["Rank-10"]) * 100, 2),
            "mAP": round(float(m["mAP"]) * 100, 2),
            "seconds": round(time.time() - t0, 1),
        }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
