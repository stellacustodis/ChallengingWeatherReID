"""weather-reid 파이프라인 실동작 검증.
market1501 / AI-Hub 공원 CCTV 데이터로 합성 -> 분류 -> 복원을 실제로 돌린다.
실행: Retinexformer env (cv2 4.9 + torch 1.13.1)
"""
import os, sys, glob, warnings, importlib.util
warnings.filterwarnings('ignore')
import numpy as np, cv2, torch

CWR = os.environ.get('CWR_ROOT', './ChallengingWeatherReID')  # 외부 모델·가중치 clone 경로
REAL = CWR + '/data/real'
PRE = CWR + '/pretrained'
OUT = os.path.dirname(os.path.abspath(__file__)) + '/verify'
DEV = 'cuda:0'
os.makedirs(OUT, exist_ok=True)

# ---------- 원본 synthesize.py 의 함수부만 로드 (하단 실행 스크립트는 제외) ----------
src = open(REAL + '/synthesize.py').read().split(
    '#' * 50)[0]                      # 함수 정의부까지만
syn = {}
exec(compile(src, 'synthesize.py', 'exec'), syn)
OutputRainNoise = syn['OutputRainNoise']
SynthesizeRainyImage = syn['SynthesizeRainyImage']

RAIN_PRESET = {'heavy_rain': 0, 'rain': 1, 'snow': -1}

def synth_weather(img_bgr, kind):
    """원본 코드 그대로 비/눈 합성."""
    noise = OutputRainNoise(img_bgr, RAIN_PRESET[kind])
    out = SynthesizeRainyImage(img_bgr / 255.0, noise, synthe_type='random')
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)

def synth_lowlight(img_bgr, gamma=0.15):
    """보고서 2.6.1 ① Intensity Transformation (감마 0.15)."""
    n = img_bgr / 255.0
    return (np.power(n, 1.0 / gamma) * 255).astype(np.uint8) if gamma > 1 else \
           (np.power(n, 1.0 / max(gamma, 1e-6)) * 255).astype(np.uint8)

# ---------- 날씨 분류기 ----------
CLASSES = {0: '00000 맑음', 1: '00001 야간', 2: '00010 안개', 3: '01000 눈',
           4: '10000 비', 5: '01001 야간+눈', 6: '10001 야간+비'}

def load_classifier(stride=1, ckpt='resnet_18_val_98_71_test_99_06.pth'):
    d = CWR + '/models/ResNet'
    sys.path.insert(0, d)
    from models import ResNet, BasicBlock
    net = ResNet(bn_norm='BN', with_ibn=True, with_se=False, with_nl=False,
                 block=BasicBlock, layers=[2, 2, 2, 2], non_layers=[0, 0, 0, 0],
                 stride=stride)
    sd = torch.load(PRE + '/weather_Resnet/' + ckpt, map_location='cpu')
    missing = net.load_state_dict(sd, strict=False)
    net.to(DEV).eval()
    return net, missing

def classify(net, img_bgr):
    x = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = torch.from_numpy(x).permute(2, 0, 1)[None].to(DEV)
    with torch.no_grad():
        return net(x).argmax(1).item()

# ---------- 검증 A: 합성 파이프라인 ----------
def test_synthesis():
    print('\n' + '='*66)
    print('검증 A — 날씨 합성 (원본 data/real/synthesize.py 그대로 사용)')
    print('='*66)
    srcs = sorted(glob.glob(os.environ.get('MARKET1501', './market1501/bounding_box_test') + '/*.jpg'))[:6]
    print(f'market1501 입력 {len(srcs)}장  (예: {os.path.basename(srcs[0])})')
    ok = 0
    for kind in ['rain', 'heavy_rain', 'snow']:
        diffs = []
        for p in srcs:
            img = cv2.imread(p)
            out = synth_weather(img, kind)
            assert out.shape == img.shape and out.dtype == np.uint8
            diffs.append(float(np.abs(out.astype(int) - img.astype(int)).mean()))
            cv2.imwrite(f'{OUT}/syn_{kind}_{os.path.basename(p)}', out)
        print(f'  {kind:11s} OK  평균 픽셀 변화 {np.mean(diffs):5.1f}/255')
        ok += 1
    for p in srcs[:2]:
        img = cv2.imread(p)
        out = synth_lowlight(img)
        cv2.imwrite(f'{OUT}/syn_lowlight_{os.path.basename(p)}', out)
    print(f'  lowlight    OK  평균 밝기 {cv2.imread(srcs[0]).mean():.1f} -> '
          f'{synth_lowlight(cv2.imread(srcs[0])).mean():.1f}')
    return ok == 3

# ---------- 검증 B: 분류기 ----------
def test_classifier():
    print('\n' + '='*66)
    print('검증 B — 날씨 분류기 (resnet_18_val_98_71_test_99_06.pth)')
    print('='*66)
    net, miss = load_classifier(stride=1)
    print(f'  가중치 로드: missing={len(miss.missing_keys)} unexpected={len(miss.unexpected_keys)}')
    srcs = sorted(glob.glob(os.environ.get('MARKET1501', './market1501/bounding_box_test') + '/*.jpg'))[:40]
    cases = [('맑음(원본)', lambda i: i, 0),
             ('비',        lambda i: synth_weather(i, 'rain'), 4),
             ('눈',        lambda i: synth_weather(i, 'snow'), 3),
             ('야간',      lambda i: synth_lowlight(i), 1)]
    total_ok = 0; total_n = 0
    for name, fn, expect in cases:
        preds = []
        for p in srcs:
            preds.append(classify(net, fn(cv2.imread(p))))
        hit = sum(1 for q in preds if q == expect)
        from collections import Counter
        dist = ', '.join(f'{CLASSES[k].split()[1]}×{v}' for k, v in Counter(preds).most_common(3))
        print(f'  {name:11s} 정답={CLASSES[expect]:12s} 적중 {hit:2d}/{len(preds)}  분포: {dist}')
        total_ok += hit; total_n += len(preds)
    print(f'  → 전체 {total_ok}/{total_n} = {100*total_ok/total_n:.1f}%')
    return total_ok, total_n

if __name__ == '__main__':
    print(f'torch {torch.__version__} / cv2 {cv2.__version__} / {torch.cuda.get_device_name(0)}')
    test_synthesis()
    test_classifier()

# ---------- 검증 C: 실제 프로젝트 데이터(1920x1080 실촬영)로 분류기 검증 ----------
GT = {'clear': 0, 'night': 1, 'clear_haze': 2, 'clear_snow': 3,
      'clear_rain': 4, 'night_snow': 5, 'night_rain': 6}

def test_real_data(n_per_class=40, stride=2, ckpt='resnet_18_1280_new2.pth'):
    print('\n' + '='*74)
    print(f'검증 C — 실촬영 1920x1080 데이터, 구조1 분류기 (stride={stride})')
    print('='*74)
    net, miss = load_classifier(stride=stride, ckpt=ckpt)
    print(f'  체크포인트 {ckpt}: missing={len(miss.missing_keys)} unexpected={len(miss.unexpected_keys)}\n')
    from collections import Counter
    tot_ok = tot_n = 0
    for folder, expect in GT.items():
        ps = sorted(glob.glob(f'{REAL}/{folder}/**/*.jpg', recursive=True))
        if not ps:
            print(f'  {folder:12s} 이미지 없음'); continue
        step = max(1, len(ps)//n_per_class)
        ps = ps[::step][:n_per_class]
        preds = [classify(net, cv2.imread(p)) for p in ps]
        ok = sum(1 for q in preds if q == expect)
        dist = ', '.join(f'{CLASSES[k].split()[1]}×{v}' for k, v in Counter(preds).most_common(2))
        mark = '✅' if ok/len(preds) >= 0.9 else ('⚠️ ' if ok/len(preds) >= 0.5 else '❌')
        print(f'  {mark} {folder:12s} 정답={CLASSES[expect]:12s} {ok:3d}/{len(preds)} '
              f'({100*ok/len(preds):5.1f}%)  {dist}')
        tot_ok += ok; tot_n += len(preds)
    print(f'\n  → 전체 {tot_ok}/{tot_n} = {100*tot_ok/tot_n:.1f}%')
    return tot_ok, tot_n

# ---------- 검증 D: 복원기 (실촬영 GT 쌍으로 PSNR/SSIM) ----------
def psnr(a, b):
    m = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 100.0 if m == 0 else 10 * np.log10(255.0**2 / m)

def test_restoration(n=30):
    print('\n' + '='*74)
    print('검증 D — 복원기 (실촬영 clear = GT, 합성/복원 쌍 PSNR)')
    print('='*74)
    pairs = [('비',   'clear_rain',  'clear_rain_enhanced',  'MPRNet'),
             ('눈',   'clear_snow',  'clear_snow_enhanced',  'LMQFormer'),
             ('안개', 'clear_haze',  'clear_haze_enhanced',  'C2PNet'),
             ('야간', 'night',       'night_enhanced',       'RetinexFormer')]
    for name, deg_d, enh_d, model in pairs:
        rows = []
        for p in sorted(glob.glob(f'{REAL}/{deg_d}/**/*.jpg', recursive=True)):
            rel = os.path.relpath(p, f'{REAL}/{deg_d}')
            gt_p, enh_p = f'{REAL}/clear/{rel}', f'{REAL}/{enh_d}/{rel}'
            if not (os.path.exists(gt_p) and os.path.exists(enh_p)):
                continue
            gt, deg, enh = cv2.imread(gt_p), cv2.imread(p), cv2.imread(enh_p)
            if gt is None or deg is None or enh is None or gt.shape != deg.shape:
                continue
            if enh.shape != gt.shape:
                enh = cv2.resize(enh, (gt.shape[1], gt.shape[0]))
            rows.append((psnr(deg, gt), psnr(enh, gt)))
            if len(rows) >= n:
                break
        if not rows:
            print(f'  {name:5s} ({model:14s}) GT 쌍 없음 — 건너뜀')
            continue
        b = np.mean([r[0] for r in rows]); a = np.mean([r[1] for r in rows])
        mark = '✅' if a > b else '❌'
        print(f'  {mark} {name:5s} ({model:14s}) {len(rows):3d}쌍  '
              f'열화 {b:5.2f} dB → 복원 {a:5.2f} dB  ({a-b:+.2f} dB)')

# ---------- 검증 E: 검출기 (AI-Hub 공원 CCTV) ----------
def test_detection(n=20):
    print('\n' + '='*74)
    print('검증 E — 사람 검출 YOLO (AI-Hub 공원 CCTV 프레임)')
    print('='*74)
    from ultralytics import YOLO
    w = PRE + '/yolo11/yolo11m.pt'
    if not os.path.exists(w):
        cands = glob.glob(PRE + '/yolo11/*.pt') + glob.glob(PRE + '/*.pt')
        w = cands[0] if cands else None
    if w is None:
        print('  YOLO 가중치 없음'); return
    print(f'  가중치: {os.path.basename(w)}')
    model = YOLO(w)
    ps = sorted(glob.glob(os.environ.get('CCTV_FRAMES', './frames') + '/*.jpg'))[:n]
    tot, withp = 0, 0
    for p in ps:
        r = model.predict(p, conf=0.5, verbose=False)[0]
        cls = r.boxes.cls.cpu().numpy() if r.boxes is not None else np.array([])
        k = int((cls == 0).sum())
        tot += k; withp += 1 if k else 0
    print(f'  {len(ps)}프레임 → 사람 검출 {tot}건, 검출된 프레임 {withp}/{len(ps)}')
