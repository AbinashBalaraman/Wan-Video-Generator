import contextlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import wangen as w
import wangen_comfy as comfy

class PlanTests(unittest.TestCase):
    def test_frame_rounding_and_modes(self):
        p=w.Request("lake",num_frames=16).plan()
        self.assertEqual((p["mode"],p["num_frames"],p["pipeline_frames"]),("t2v",16,17))
        self.assertEqual(w.Request("lake",memory="dual-balanced").plan()["minimum_cuda_devices"],2)
        for bad in (dict(width=30),dict(num_frames=0),dict(steps=-1),dict(fp8="yes"),dict(fp8=True,memory="dual-balanced")):
            with self.assertRaises(ValueError):w.Request("x",**bad).plan()

    def test_batch_validates_image_and_path(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); (root/"start.png").touch()
            manifest=root/"j.jsonl";manifest.write_text('{"prompt":"lake","image":"start.png"}\n')
            r=w.batch_requests(manifest)[0]
            self.assertEqual(r.plan()["mode"],"i2v")
            self.assertEqual(Path(r.image),root/"start.png")
            manifest.write_text('{"unknown":"field"}\n')
            with self.assertRaisesRegex(ValueError,"line 1"):w.batch_requests(manifest)

    def test_plan_outputs_no_files_and_refuses_existing(self):
        with tempfile.TemporaryDirectory() as td:
            out=Path(td)/"v.mp4"
            with contextlib.redirect_stdout(io.StringIO()) as buf:
                self.assertEqual(w.main(["--prompt","test","--output",str(out)]),0)
            self.assertEqual(json.loads(buf.getvalue())["status"],"plan-only")
            self.assertFalse(out.exists())
            out.write_bytes(b"existing")
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(w.main(["--prompt","test","--output",str(out),"--execute"]),2)
            self.assertEqual(out.read_bytes(),b"existing")

    def test_comfy_requires_exact_existing_text_input(self):
        g={"7":{"class_type":"CLIPTextEncode","inputs":{"text":"old"}}}
        prepared=comfy.prepare(g,"7","new")
        self.assertEqual(prepared["7"]["inputs"]["text"],"new")
        self.assertEqual(g["7"]["inputs"]["text"],"old")
        for graph,node in [(g,"99"),({"nodes":[]}, "7")]:
            with self.assertRaises(ValueError):comfy.prepare(graph,node,"x")

    def test_compatibility_import(self):
        from Wan22_Diffusers_T4 import generate_video
        self.assertIs(generate_video,w.generate_video)

@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"),"FFmpeg and FFprobe required for real MP4 acceptance")
class PipelineWiring(unittest.TestCase):
    def test_i2v_wiring_real_encode_trim_no_download_and_no_overwrite(self):
        from PIL import Image
        received={}
        class Pipe:
            @classmethod
            def from_pretrained(cls, model, **kw):
                received["model"]=model;received["load"]=kw
                self=cls();self.vae=SimpleNamespace(enable_tiling=lambda:None);return self
            def enable_model_cpu_offload(self):received["offload"]=True
            def __call__(self,**kw):
                received["call"]=kw
                frames=[Image.new("RGB",(kw["width"],kw["height"]),(i*8,80,90)) for i in range(kw["num_frames"])]
                return SimpleNamespace(frames=[frames])
        class Generator:
            def __init__(self,device):pass
            def manual_seed(self,value):return value
        fake_torch=SimpleNamespace(cuda=SimpleNamespace(is_available=lambda:True,device_count=lambda:1,is_bf16_supported=lambda:False),float32="float32",float16="float16",Generator=Generator)
        fake_diffusers=SimpleNamespace(WanImageToVideoPipeline=Pipe,WanPipeline=None,AutoencoderKLWan=SimpleNamespace(from_pretrained=lambda *args,**kw:object()))
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);im=root/"input.png";Image.new("RGB",(32,32),"red").save(im)
            out=root/"clip.mp4"
            with patch.dict(sys.modules,{"torch":fake_torch,"diffusers":fake_diffusers}):
                w.generate_video("a moving shape",image=str(im),width=32,height=32,num_frames=8,fps=4,seed=11,output=out)
            self.assertEqual(received["model"],w.MODELS["i2v"])
            self.assertTrue(received["load"]["local_files_only"] and received["offload"])
            self.assertEqual(received["call"]["num_frames"],9)
            self.assertEqual(received["call"]["generator"],11)
            streams=json.loads(subprocess.check_output(["ffprobe","-v","error","-show_streams","-of","json",str(out)]))["streams"]
            self.assertEqual(len(streams),1)
            self.assertEqual((streams[0]["codec_name"],streams[0]["width"],streams[0]["height"],int(streams[0]["nb_frames"])),("h264",32,32,8))
            with self.assertRaises(FileExistsError):w.save_mp4([Image.new("RGB",(32,32))],out,4)

class DispatchAndComfy(unittest.TestCase):
    def test_text_only_fp8_both_denoisers_and_gpu_gate(self):
        class Tor:
            cuda=SimpleNamespace(is_available=lambda:True,device_count=lambda:1,is_bf16_supported=lambda:True)
            float32="float32";bfloat16="bf16";float8_e4m3fn="fp8"
            Generator=lambda *a,**k:SimpleNamespace(manual_seed=lambda s:s)
        calls=[]
        def component(name):
            return SimpleNamespace(enable_layerwise_casting=lambda **kw:calls.append((name,kw)))
        class Pipe:
            @classmethod
            def from_pretrained(cls,model,**kw):
                calls.append(("model",model))
                o=cls();o.transformer=component("high");o.transformer_2=component("low")
                o.vae=SimpleNamespace(enable_tiling=lambda:None);return o
            def enable_sequential_cpu_offload(self):calls.append(("memory","sequential"))
            def __call__(self,**kw):
                selftest.assertNotIn("image",kw)
                return SimpleNamespace(frames=[["synthetic-frame"]*kw["num_frames"]])
        selftest=self
        module=SimpleNamespace(WanPipeline=Pipe,WanImageToVideoPipeline=None,AutoencoderKLWan=SimpleNamespace(from_pretrained=lambda *a,**k:None))
        with tempfile.TemporaryDirectory() as td,patch.dict(sys.modules,{"torch":Tor,"diffusers":module}),patch.object(w,"save_mp4",return_value=Path(td)/"a.mp4") as encode:
            req=w.Request("lake",memory="sequential-offload",fp8=True,num_frames=1)
            w.run(req,output=Path(td)/"a.mp4")
            self.assertIn(("model",w.MODELS["t2v"]),calls)
            for part in ("high","low"):self.assertIn((part,{"storage_dtype":"fp8","compute_dtype":"bf16"}),calls)
            self.assertIn(("memory","sequential"),calls);encode.assert_called_once()
            with self.assertRaisesRegex(RuntimeError,"2 visible CUDA"):
                w.run(w.Request("test",memory="dual-balanced"),output=Path(td)/"b.mp4")

    def test_comfy_loopback_submission_reports_queue_not_render(self):
        from http.server import BaseHTTPRequestHandler, HTTPServer
        import threading
        observed=[]
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*a):pass
            def do_POST(self):
                observed.append((self.path,json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
                self.send_response(200);self.send_header("Content-Type","application/json");self.end_headers()
                self.wfile.write(b'{"prompt_id":"fake-local-queue-id"}')
        server=HTTPServer(("127.0.0.1",0),Handler)
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                graph=Path(td)/"graph.json";graph.write_text('{"9":{"class_type":"CLIPTextEncode","inputs":{"text":"old"}}}')
                with contextlib.redirect_stdout(io.StringIO()) as buf:
                    self.assertEqual(comfy.main([str(graph),"--node","9","--prompt","cloud","--port",str(server.server_port),"--submit"]),0)
                self.assertEqual(json.loads(buf.getvalue())["status"],"queued")
                self.assertEqual(observed[0][0],"/prompt")
                self.assertEqual(observed[0][1]["prompt"]["9"]["inputs"]["text"],"cloud")
        finally:
            server.shutdown();thread.join();server.server_close()
