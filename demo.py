"""Train a compact complete PIFRNet and export an offline saliency explorer."""
import argparse
import base64
from io import BytesIO
import html
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.nn import functional as F

from pifrnet import ModelConfig, PIFRNet
from pifrnet.checkpoint import atomic_save, load_model, seed_everything
from pifrnet.inference import overlay, save_prediction
from pifrnet.losses import SaliencyLoss
from pifrnet.synthetic import make_scene


def uri(image):
    stream = BytesIO()
    image.save(stream, format="PNG")
    return "data:image/png;base64,"+base64.b64encode(stream.getvalue()).decode("ascii")


def build_report(output, image, target, probability, stages, summary):
    output = Path(output)
    reference = Image.fromarray((target*255).astype(np.uint8)) if target is not None else image
    reference.save(output/"ground_truth.png")
    saliency = Image.fromarray(np.rint(probability*255).astype(np.uint8))
    blended = overlay(image, probability)
    panel = Image.new("RGB", (1200, 356), "#102033")
    draw = ImageDraw.Draw(panel)
    draw.text((16, 10), "PIFRNet | POSITION-GUIDED SALIENCY", fill="#e9f3ff")
    items = [("Input", image), ("Ground truth" if target is not None else "Input reference", reference),
             ("Predicted saliency", saliency), ("Prediction overlay", blended)]
    for index, (label, content) in enumerate(items):
        draw.text((12+300*index, 31), label, fill="#a5bfd3")
        panel.paste(content.convert("RGB").resize((280, 280), Image.Resampling.NEAREST), (10+300*index, 51))
    draw.text((16, 339), "Synthetic software demonstration. Not measured remote-sensing benchmark accuracy." if target is not None else "Inference using the supplied checkpoint.", fill="#a5bfd3")
    panel.save(output/"preview.png")
    stage_html = "".join(f'<figure><img alt="Stage P{i+1} saliency" src="{uri(stage)}"><figcaption>P{i+1}</figcaption></figure>' for i, stage in enumerate(stages))
    details = html.escape(json.dumps(summary, indent=2))
    report = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>PIFRNet saliency explorer</title><style>
:root{{color-scheme:dark}}*{{box-sizing:border-box}}body{{margin:0;background:#0c1725;color:#e9f3ff;font:16px/1.6 system-ui,sans-serif}}
main{{max-width:1160px;margin:auto;padding:40px 24px}}.eyebrow{{font:12px monospace;letter-spacing:.16em;color:#65d8b6}}h1{{font-size:38px;line-height:1.15}}h2{{font-size:20px}}
.intro{{color:#a9bfd2;max-width:800px}}.notice{{border-left:3px solid #65d8b6;padding:12px 18px;background:#12283a;color:#bdd1e0}}
.grid{{display:grid;grid-template-columns:2fr 1fr;gap:24px;margin:26px 0}}.card{{border:1px solid #284459;background:#122236;border-radius:14px;padding:20px}}
.viewer{{position:relative;aspect-ratio:{image.width}/{image.height};background:#08111d}}.viewer img,.viewer canvas{{width:100%;height:100%;object-fit:contain;image-rendering:pixelated}}#overlay{{position:absolute;inset:0}}
.controls{{display:flex;gap:14px;align-items:center;flex-wrap:wrap;margin-top:18px}}input{{accent-color:#65d8b6}}button{{background:#25505e;color:#eafff9;border:1px solid #4a8090;border-radius:6px;padding:8px 14px;cursor:pointer}}
.reference{{width:100%;image-rendering:pixelated}}.stages{{display:grid;grid-template-columns:repeat(5,1fr);gap:14px}}figure{{margin:0}}figure img{{width:100%;image-rendering:pixelated}}figcaption{{text-align:center;color:#a9bfd2}}
pre{{overflow:auto;font:12px/1.6 monospace;color:#a9bfd2}}summary{{cursor:pointer}}@media(max-width:720px){{.grid{{grid-template-columns:1fr}}h1{{font-size:28px}}.stages{{grid-template-columns:repeat(3,1fr)}}}}</style></head>
<body><main><div class="eyebrow">REMOTE SENSING / PIFRNET</div><h1>Inspect saliency.<br>Explore positional reconstruction.</h1>
<p class="intro">Hybrid local and global features, coordinate attention, relative-position attention and content-aware reconstruction in one complete prediction pipeline.</p>
<p class="notice">{html.escape(summary['interpretation'])}</p><div class="grid"><section class="card"><h2>Interactive prediction</h2>
<div class="viewer"><img alt="Input image" src="{uri(image)}"><canvas id="overlay" width="{image.width}" height="{image.height}"></canvas></div>
<div class="controls"><label>Threshold <input id="threshold" type="range" min="0" max="255" value="128"></label><span id="threshold-value">0.50</span></div>
<div class="controls"><label>Opacity <input id="opacity" type="range" min="0" max="100" value="65"></label><button id="toggle" type="button" aria-pressed="true">Hide prediction</button></div>
<p id="area">Loading the embedded saliency map.</p></section><aside class="card"><h2>{'Ground truth' if target is not None else 'Input reference'}</h2><img class="reference" alt="Reference map" src="{uri(reference)}">
<p class="intro">Thresholding changes the displayed mask, not the model prediction. All assets are embedded and this page works offline.</p></aside></div>
<section class="card"><h2>Five supervised saliency predictions</h2><div class="stages">{stage_html}</div><p class="intro">P1 is the final reconstructed prediction. P2-P5 are the auxiliary stage predictions.</p></section>
<details class="card" style="margin-top:24px"><summary>Run settings and measured software output</summary><pre>{details}</pre></details></main>
<script>
const canvas=document.getElementById('overlay'),ctx=canvas.getContext('2d'),threshold=document.getElementById('threshold'),opacity=document.getElementById('opacity'),toggle=document.getElementById('toggle');
let pixels=null;const map=new Image();
function render(){{if(!pixels)return;const data=ctx.createImageData(canvas.width,canvas.height);let count=0;for(let i=0;i<canvas.width*canvas.height;i++){{const visible=pixels[4*i]>=Number(threshold.value);if(visible)count++;data.data[4*i]=34;data.data[4*i+1]=219;data.data[4*i+2]=175;data.data[4*i+3]=visible?Math.round(Number(opacity.value)*2.55):0;}}ctx.putImageData(data,0,0);document.getElementById('threshold-value').textContent=(Number(threshold.value)/255).toFixed(2);document.getElementById('area').textContent='Foreground pixels: '+count+' / '+(canvas.width*canvas.height);}}
map.onload=()=>{{const temp=document.createElement('canvas');temp.width=canvas.width;temp.height=canvas.height;const context=temp.getContext('2d');context.drawImage(map,0,0);pixels=context.getImageData(0,0,temp.width,temp.height).data;render();}};
map.src='{uri(saliency)}';threshold.addEventListener('input',render);opacity.addEventListener('input',render);
toggle.addEventListener('click',()=>{{const hidden=canvas.style.visibility==='hidden';canvas.style.visibility=hidden?'visible':'hidden';toggle.textContent=hidden?'Hide prediction':'Show prediction';toggle.setAttribute('aria-pressed',String(hidden));}});
</script></body></html>'''
    (output/"index.html").write_text(report, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--size", type=int, default=96)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", default="outputs/demo")
    parser.add_argument("--checkpoint")
    parser.add_argument("--image")
    args = parser.parse_args()
    if args.steps < 1 or args.size < 64 or args.threads < 1:
        parser.error("steps >= 1, size >= 64 and threads >= 1 are required")
    if bool(args.checkpoint) != bool(args.image):
        parser.error("Supply both --checkpoint and --image, or neither")
    torch.set_num_threads(args.threads)
    seed_everything(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    losses, target = [], None
    if args.checkpoint:
        model, checkpoint = load_model(args.checkpoint, device)
        with Image.open(args.image) as stream:
            image = stream.convert("RGB")
        tensor = torch.from_numpy(np.array(image.resize((args.size, args.size), Image.Resampling.BILINEAR))).permute(2, 0, 1).float()/255
    else:
        cfg = ModelConfig(cnn="tiny", pvt="tiny", channels=16, attention_heads=2, query_chunk=128,
                          checkpoint_attention=False, msam_window=4, reconstruction_kernel=3)
        model = PIFRNet(cfg).to(device)
        criterion = SaliencyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=.002)
        data = [make_scene(args.seed+i, args.size) for i in range(4)]
        training = torch.stack([x[0] for x in data]).to(device)
        masks = torch.stack([x[1] for x in data]).to(device)
        model.train()
        for step in range(args.steps):
            loss = criterion(model(training), masks)
            if not torch.isfinite(loss["total"]):
                raise FloatingPointError("Nonfinite demo loss")
            optimizer.zero_grad(set_to_none=True)
            loss["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            losses.append({"total": float(loss["total"].detach()), "stages": [float(x.detach()) for x in loss["stages"]]})
            if (step+1) % 20 == 0:
                print(f"Demo training: {step+1}/{args.steps} updates", flush=True)
        tensor, mask = make_scene(args.seed+1000, args.size)
        image = Image.fromarray(np.rint(tensor.permute(1, 2, 0).numpy()*255).astype(np.uint8))
        target = mask[0].numpy()
        atomic_save({"model": model.state_dict(), "model_config": cfg.to_dict(), "synthetic_only": True}, output/"demo.pt")
    model.eval()
    with torch.no_grad():
        prediction = model(tensor[None].to(device))
        probabilities = [F.interpolate(x.sigmoid(), size=(image.height, image.width), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
                         for x in prediction["stages"]]
    probability = probabilities[0]
    save_prediction(image, probability, output)
    stages = []
    for i, value in enumerate(probabilities, 1):
        stage = Image.fromarray(np.rint(value*255).astype(np.uint8))
        stage.save(output/f"stage_{i}.png")
        stages.append(stage)
    summary = {"mode": "synthetic" if target is not None else "checkpoint", "training_steps": len(losses), "seed": args.seed,
               "size": args.size, "model_config": model.config.to_dict(), "parameters": sum(p.numel() for p in model.parameters()),
               "losses": losses, "seconds": round(time.perf_counter()-start, 3), "torch": str(torch.__version__), "device": str(device),
               "foreground_pixels_at_0_5": int((probability >= .5).sum()),
               "interpretation": "Procedurally generated aerial-like scenes. All model parameters are trained briefly. This is a software demonstration, not measured ORSSD, EORSSD or ORSI-4199 accuracy." if target is not None else "Inference using the supplied checkpoint. Interpret output according to that checkpoint's training data."}
    (output/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    build_report(output, image, target, probability, stages, summary)
    print(f"PIFRNet: {len(losses)} training updates, {summary['seconds']}s. Open {output.resolve()/'index.html'}")


if __name__ == "__main__":
    main()
