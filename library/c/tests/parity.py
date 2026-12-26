"""Check interleaved half-resolution mask/confidence logits against LiteRT."""
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image
from ai_edge_litert.interpreter import Interpreter

root = Path(__file__).resolve().parents[3]
runtime = Interpreter(model_path=str(root / "library/rust/models/model.tflite"), num_threads=2)
runtime.allocate_tensors()
output = runtime.get_output_details()[0]["index"]
inp = runtime.get_input_details()[0]["index"]
binary = Path(sys.argv[1]).resolve()
weights = root / "library/c/models/bubblepop_fp16.bin"
for page, expected in (("page-1.jpg", 10), ("page-2.jpg", 7)):
    rgb = Image.open(root / "web-demo/assets" / page).convert("RGB")
    image = rgb.convert("L")
    scale = min(768/image.width, 1024/image.height)
    resized = image.resize(tuple(round(s*scale) for s in image.size), Image.Resampling.BILINEAR)
    canvas = Image.new("L", (768, 1024), 255)
    canvas.paste(resized, ((768-resized.width)//2, (1024-resized.height)//2))
    pixels = np.asarray(canvas)
    x = (pixels.astype(np.float32)/255 - .449)/.226
    runtime.set_tensor(inp, x[None, :, :, None])
    runtime.invoke()
    ref = runtime.get_tensor(output)[0, :, :, ::2]
    with tempfile.TemporaryDirectory() as tmp:
        gray = Path(tmp) / "page.gray"
        logits = Path(tmp) / "logits.f32"
        source = Path(tmp) / "original.rgb"
        source.write_bytes(rgb.tobytes())
        test = binary.with_name("bubblepop_test" + binary.suffix)
        result = subprocess.check_output(
            [test, weights, source, str(rgb.width), str(rgb.height)], text=True
        )
        print(result.strip())
        assert int(result.split()[0]) == expected
        pixels.tofile(gray)
        # Row buffers are private to each worker, including at strip boundaries.
        subprocess.run([binary, weights, "1", "1", gray, logits], check=True)
        single = logits.read_bytes()
        subprocess.run([binary, weights, "2", "1", gray, logits], check=True)
        assert logits.read_bytes() == single, f"{page}: logits changed with thread count"
        half = np.fromfile(logits, dtype=np.float32).reshape(512,384,2)
    # Bilinear interpolation of logits, before applying sigmoid.
    result = np.stack([np.asarray(Image.fromarray(half[:,:,i]).resize(
        (768,1024), Image.Resampling.BILINEAR)) for i in range(2)], axis=-1)
    diff = np.abs(result-ref)
    match = ((result[:,:,0]>=0) == (ref[:,:,0]>=0)).mean()
    print(page, "mean abs", diff.mean(), "max abs", diff.max(), "mask agreement", match)
    assert diff.mean() < .01 and match > .999
