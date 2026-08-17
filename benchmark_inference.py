"""복원 모델 추론 시간 측정.
구조1(res_det.sh)은 1920x1080 프레임을 4분할(960x540)해 복원,
구조2(det_res.sh)는 64x128 사람 크롭을 복원한다. 두 경우를 각각 측정.
"""
import sys, os, time, argparse, warnings, types
warnings.filterwarnings('ignore')
import torch

# ptflops는 FLOPs 계산용으로만 import되므로 스텁으로 대체 (추론 경로에 영향 없음)
if 'ptflops' not in sys.modules:
    _m = types.ModuleType('ptflops')
    _m.get_model_complexity_info = lambda *a, **k: (0, 0)
    sys.modules['ptflops'] = _m

def load_ckpt(path):
    try:
        return torch.load(path, map_location=DEV, weights_only=False)
    except TypeError:          # torch < 2.0
        return torch.load(path, map_location=DEV)

ROOT = os.environ.get('CWR_ROOT', './ChallengingWeatherReID')  # 외부 모델 clone 경로
PRE = ROOT + '/pretrained'
DEV = 'cuda:0'

SIZES = [
    ('사람 크롭 (구조2)',   64,  128),
    ('1/4 타일 (구조1)',   540,  960),
    ('전체 프레임',       1080, 1920),
]

def timeit(fn, x, n=10, warmup=3):
    for _ in range(warmup):
        with torch.no_grad(): fn(x)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n):
        with torch.no_grad(): fn(x)
    torch.cuda.synchronize()
    return (time.time() - t0) / n

def report(name, fn, sizes=SIZES):
    print(f'\n===== {name} =====', flush=True)
    for label, h, w in sizes:
        x = torch.randn(1, 3, h, w, device=DEV)
        try:
            t = timeit(fn, x)
            mem = torch.cuda.max_memory_allocated() / 1e9
            print(f'  {label:22s} {h:4d}x{w:<5d}  {t*1000:9.2f} ms/장  ({t:7.4f} s)  peak {mem:.2f} GB', flush=True)
        except RuntimeError as e:
            print(f'  {label:22s} {h:4d}x{w:<5d}  실패: {str(e)[:70]}', flush=True)
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()

def bench_c2pnet():
    d = ROOT + '/models/C2PNet'
    sys.path.insert(0, d); os.chdir(d)
    from models.C2PNet import C2PNet
    net = C2PNet(gps=3, blocks=19).to(DEV).eval()
    ckp = load_ckpt(PRE + '/C2PNet/OTS.pkl')
    net.load_state_dict(ckp['model'])
    report('C2PNet (안개 제거)', net)
    sys.path.pop(0)

def bench_mprnet(task='Deraining'):
    d = ROOT + f'/models/MPRNet/{task}'
    if not os.path.isdir(d): d = ROOT + '/models/MPRNet'
    sys.path.insert(0, d); os.chdir(d)
    from MPRNet import MPRNet
    net = MPRNet().to(DEV).eval()
    ck = load_ckpt(PRE + '/MPRNet/model_deraining.pth')
    sd = ck.get('state_dict', ck)
    net.load_state_dict({k.replace('module.', ''): v for k, v in sd.items()})
    report(f'MPRNet ({task}, 비 제거)', lambda x: net(x)[0])
    sys.path.pop(0)

def bench_lmqformer():
    d = ROOT + '/models/LMQFormer'
    sys.path.insert(0, d); os.chdir(d)
    from models.LMQFormer import LMQFORMER as Net
    net = Net().to(DEV).eval()
    ck = load_ckpt(PRE + '/LMQFormer/Snow100K.pth')
    sd = ck.get('state_dict', ck)
    net.load_state_dict({k.replace('module.', ''): v for k, v in sd.items()}, strict=False)
    def fwd(x):
        o = net(x)
        return o[0] if isinstance(o, (tuple, list)) else o
    report('LMQFormer (눈 제거)', fwd)
    sys.path.pop(0)

def bench_retinexformer():
    d = ROOT + '/models/Retinexformer'
    sys.path.insert(0, d); os.chdir(d)
    from basicsr.models.archs.RetinexFormer_arch import RetinexFormer
    net = RetinexFormer(stage=1, n_feat=40, num_blocks=[1, 2, 2]).to(DEV).eval()
    ck = load_ckpt(PRE + '/Retinexformer/NTIRE.pth')
    sd = ck.get('params', ck.get('state_dict', ck))
    net.load_state_dict({k.replace('module.', ''): v for k, v in sd.items()}, strict=False)
    report('RetinexFormer (저조도 개선)', net)
    sys.path.pop(0)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('model')
    a = ap.parse_args()
    print(f'torch {torch.__version__} / {torch.cuda.get_device_name(0)}')
    {'c2pnet': bench_c2pnet, 'mprnet': bench_mprnet,
     'lmqformer': bench_lmqformer, 'retinexformer': bench_retinexformer}[a.model]()
