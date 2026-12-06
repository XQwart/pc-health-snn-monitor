"""GPU load for the gpu_stress stage: Cycles renders a heavy scene on an NVIDIA (OptiX/CUDA) or AMD (HIP) GPU.

    blender -b --factory-startup --python blender_gpu_load.py -- --seconds 300
             [--vendor auto|nvidia|amd] [--device OPTIX|CUDA|HIP]
             [--parent-pid PID] [--heartbeat FILE [--heartbeat-limit 3]] [--chunk-seconds 30]
    blender -b --factory-startup --python blender_gpu_load.py -- --check [--vendor auto|nvidia|amd]

The device is OptiX, CUDA (NVIDIA) or HIP (AMD); Cycles never silently falls back to the CPU here:
without a usable GPU device the script prints GPU_LOAD_ERROR to stderr and exits with code 3.
Rendering runs in n equal chunks limited by the Cycles time limit (no output files), so the GPU stays
busy for --seconds. The chunks are equal because with persistent data Cycles keeps the time limit of
the first render: a shorter last chunk would still last as long as the first one.
A watcher thread, started before anything else, exits when the parent process is not --parent-pid
(the controller died, even during start-up) or when the controller's heartbeat file (8-byte
CLOCK_BOOTTIME stamp) is older than --heartbeat-limit seconds (the controller is stopped or hung).
Exit codes: 0 finished or check passed, 2 bad arguments, 3 no usable GPU, 4 render failed, 5 parent lost.
"""
from __future__ import annotations
import argparse
import math
import os
import struct
import sys
import threading
import time

import bpy
import bmesh

VERSION="1.2.0"
DEVICE_ORDER=("OPTIX","CUDA","HIP")
VENDOR_DEVICES={"auto":DEVICE_ORDER,"nvidia":("OPTIX","CUDA"),"amd":("HIP",)}
CHUNK_SECONDS=30.  # longest render call; persistent data keeps the restart gap short
MAX_SAMPLES=1<<24


def say(text):print("GPU_LOAD "+text,flush=True)


def fail(text,code):
    print("GPU_LOAD_ERROR "+text,file=sys.stderr,flush=True)
    sys.stdout.flush()
    # Blender ignores SystemExit codes of --python scripts unless --python-exit-code is given.
    os._exit(code)


def parse(argv):
    argv=argv[argv.index("--")+1:] if "--" in argv else []
    parser=argparse.ArgumentParser(prog="blender -b --factory-startup --python blender_gpu_load.py --",description=__doc__,
                                   formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seconds",type=float,default=None,help="render for this many seconds")
    parser.add_argument("--check",action="store_true",help="select the GPU, render one small frame and exit")
    parser.add_argument("--device",choices=DEVICE_ORDER,default=None,help="force OPTIX, CUDA or HIP")
    parser.add_argument("--vendor",choices=tuple(VENDOR_DEVICES),default="auto",help="GPU vendor filter: auto, nvidia or amd")
    parser.add_argument("--parent-pid",type=int,default=None,help="expected parent (the controller); default: the parent at start")
    parser.add_argument("--heartbeat",default=None,help="controller heartbeat file (CLOCK_BOOTTIME stamp, 8 bytes)")
    parser.add_argument("--heartbeat-limit",type=float,default=3.,help="stop when the heartbeat is older than this, s")
    parser.add_argument("--chunk-seconds",type=float,default=CHUNK_SECONDS,help="longest single render, s")
    try:args=parser.parse_args(argv)
    except SystemExit as exc:os._exit(0 if exc.code==0 else 2)
    if args.check==(args.seconds is not None):fail("нужен ровно один из параметров: --seconds N или --check",2)
    if args.seconds is not None and not 0<args.seconds<=24*3600:fail("--seconds должно быть от 0 до 86400",2)
    if not 0<args.chunk_seconds<=3600 or not 0<args.heartbeat_limit<=600:fail("--chunk-seconds или --heartbeat-limit вне диапазона",2)
    return args


def select_gpu(forced=None,vendor="auto"):
    """Enable only GPU devices of the first working Cycles backend (OptiX/CUDA/HIP); never accept CPU fallback."""
    try:prefs=bpy.context.preferences.addons["cycles"].preferences
    except KeyError:fail("в этой сборке Blender нет движка Cycles",3)
    order=(forced,) if forced else VENDOR_DEVICES.get(vendor,DEVICE_ORDER)
    tried=[]
    for kind in order:
        try:prefs.compute_device_type=kind
        except TypeError:
            tried.append(kind+": не поддерживается сборкой");continue
        refresh=getattr(prefs,"refresh_devices",None) or prefs.get_devices
        try:refresh()
        except Exception as exc:
            tried.append(kind+": "+type(exc).__name__);continue
        devices=[device for device in prefs.devices if device.type==kind]
        if devices:
            for device in prefs.devices:device.use=device.type==kind
            return kind,[device.name for device in devices]
        tried.append(kind+": устройств нет")
    if vendor=="amd" or forced=="HIP":
        hint="Проверьте ROCm/HIP runtime (rocm-hip-runtime / hip-runtime-amd), права в группах video/render и официальную сборку Blender с blender.org (или запустите run_experiment.py с --skip-gpu-stress / --no-gpu)"
        who="видеокарта AMD (HIP)"
    elif vendor=="nvidia" or forced in ("OPTIX","CUDA"):
        hint="Проверьте драйвер NVIDIA (nvidia-smi) и официальную сборку Blender с поддержкой CUDA/OptiX"
        who="видеокарта NVIDIA"
    else:
        hint="Проверьте драйвер NVIDIA (OptiX/CUDA) или AMD ROCm/HIP и сборку Blender, либо запустите run_experiment.py с --no-gpu"
        who="видеокарта (NVIDIA OptiX/CUDA или AMD HIP)"
    fail(f"{who} для Cycles недоступна ({'; '.join(tried)}). {hint}",3)


def set_input(node,names,value):
    for name in names:
        socket=node.inputs.get(name)
        if socket is not None:
            socket.default_value=value;return


def node_of(tree,kind):return next(node for node in tree.nodes if node.type==kind)


def enable_nodes(block):
    # Blender 5 always uses nodes and deprecates the flag; older versions need it.
    if bpy.app.version<(5,0,0):block.use_nodes=True


def surface_material(name,color,roughness,transmission=0.,metallic=0.,emission=0.):
    material=bpy.data.materials.new(name);enable_nodes(material)
    shader=node_of(material.node_tree,"BSDF_PRINCIPLED")
    set_input(shader,("Base Color",),(*color,1.))
    set_input(shader,("Roughness",),roughness)
    set_input(shader,("Metallic",),metallic)
    set_input(shader,("Transmission Weight","Transmission"),transmission)
    set_input(shader,("IOR",),1.45)
    if emission:
        set_input(shader,("Emission Color","Emission"),(*color,1.))
        set_input(shader,("Emission Strength",),emission)
    return material


def volume_material():
    material=bpy.data.materials.new("fog");enable_nodes(material)
    tree=material.node_tree
    for node in list(tree.nodes):tree.nodes.remove(node)
    output=tree.nodes.new("ShaderNodeOutputMaterial");volume=tree.nodes.new("ShaderNodeVolumePrincipled")
    set_input(volume,("Density",),.04);set_input(volume,("Anisotropy",),.4)
    tree.links.new(volume.outputs[0],output.inputs["Volume"])
    return material


def mesh_object(name,mesh,location):
    obj=bpy.data.objects.new(name,mesh);obj.location=location
    bpy.context.scene.collection.objects.link(obj)
    return obj


def make_mesh(name,build,smooth=False):
    bm=bmesh.new();build(bm)
    if smooth:
        for face in bm.faces:face.smooth=True
    mesh=bpy.data.meshes.new(name);bm.to_mesh(mesh);bm.free()
    return mesh


def build_scene(small=False):
    """Glass and metal spheres inside fog with several lights: long paths, many bounces, volumes."""
    scene=bpy.context.scene
    for obj in list(bpy.data.objects):bpy.data.objects.remove(obj,do_unlink=True)
    glass=surface_material("glass",(.9,.95,1.),.04,transmission=1.)
    metal=surface_material("metal",(.95,.6,.3),.25,metallic=1.)
    glow=surface_material("glow",(1.,.5,.2),.5,emission=8.)
    floor=surface_material("floor",(.5,.5,.55),.15,metallic=.3)
    subdivisions=2 if small else 5
    sphere=make_mesh("sphere",lambda bm:bmesh.ops.create_icosphere(bm,subdivisions=subdivisions,radius=.55),smooth=True)
    meshes={"glass":sphere.copy(),"metal":sphere.copy(),"glow":sphere.copy()}
    for key,material in (("glass",glass),("metal",metal),("glow",glow)):meshes[key].materials.append(material)
    grid=3 if small else 9
    for i in range(grid):
        for j in range(grid):
            key="glow" if (i*grid+j)%11==0 else "glass" if (i+j)%2 else "metal"
            mesh_object(f"s{i}_{j}",meshes[key],((i-(grid-1)/2)*1.25,(j-(grid-1)/2)*1.25,.55+.35*math.sin(i+j)))
    plane=make_mesh("floor",lambda bm:bmesh.ops.create_grid(bm,x_segments=1,y_segments=1,size=40.))
    plane.materials.append(floor);mesh_object("floor",plane,(0,0,0))
    cube=make_mesh("fog",lambda bm:bmesh.ops.create_cube(bm,size=30.))
    cube.materials.append(volume_material());mesh_object("fog",cube,(0,0,10))
    for index,(x,y,z,energy) in enumerate(((5,-5,8,3000),(-6,3,6,2000),(0,8,10,2500))):
        light=bpy.data.lights.new(f"area{index}","AREA");light.energy=energy;light.size=2.5
        holder=bpy.data.objects.new(f"area{index}",light);holder.location=(x,y,z)
        holder.rotation_euler=(math.atan2(math.hypot(x,y),z),0,math.atan2(x,-y))
        scene.collection.objects.link(holder)
    camera=bpy.data.objects.new("camera",bpy.data.cameras.new("camera"))
    camera.location=(0,-13,6.5);camera.rotation_euler=(math.radians(66),0,0)
    scene.collection.objects.link(camera);scene.camera=camera
    world=bpy.data.worlds.new("world");scene.world=world;enable_nodes(world)
    background=node_of(world.node_tree,"BACKGROUND")
    set_input(background,("Color",),(.05,.07,.12,1.));set_input(background,("Strength",),1.)


def configure(small=False):
    scene=bpy.context.scene;cycles=scene.cycles
    scene.render.engine="CYCLES";cycles.device="GPU"
    scene.render.resolution_x,scene.render.resolution_y=(64,36) if small else (1280,720)
    scene.render.resolution_percentage=100
    cycles.samples=4 if small else MAX_SAMPLES
    cycles.use_adaptive_sampling=False;cycles.use_denoising=False
    cycles.max_bounces=16;cycles.diffuse_bounces=8;cycles.glossy_bounces=8
    cycles.transmission_bounces=16;cycles.volume_bounces=4;cycles.transparent_max_bounces=8
    for name,value in (("caustics_reflective",True),("caustics_refractive",True),("blur_glossy",0.)):
        try:setattr(cycles,name,value)
        except (AttributeError,TypeError):pass
    scene.render.use_persistent_data=True


def watch_parent(parent=None,heartbeat=None,limit=3.):
    """Stop a render orphaned by a killed controller or left by a stopped one; Blender releases the GIL
    while rendering. Called first: a controller killed while Blender starts is noticed as well."""
    parent=parent or os.getppid()
    if os.getppid()!=parent:fail("родительский процесс уже завершился, нагрузка не запущена",5)
    fd=None
    if heartbeat:
        try:fd=os.open(heartbeat,os.O_RDONLY)
        except OSError as exc:fail("нет файла сердцебиения управляющего скрипта: "+str(exc),5)
    def stale():
        if fd is None:return False
        try:stamp,=struct.unpack("<d",os.pread(fd,8,0))
        except (OSError,struct.error):return True
        return time.clock_gettime(time.CLOCK_BOOTTIME)-stamp>=limit
    def loop():
        while True:
            if os.getppid()!=parent:
                print("GPU_LOAD_ERROR родительский процесс завершился, нагрузка остановлена",file=sys.stderr,flush=True);os._exit(5)
            if stale():
                print(f"GPU_LOAD_ERROR управляющий скрипт не отвечает больше {limit:g} с, нагрузка остановлена",file=sys.stderr,flush=True)
                os._exit(5)
            time.sleep(.5)
    threading.Thread(target=loop,daemon=True).start()


def chunk_plan(seconds,longest=CHUNK_SECONDS):
    """n equal chunks of at most `longest` seconds covering `seconds`."""
    count=max(1,math.ceil(seconds/longest-1e-9))
    return count,seconds/count


def main():
    args=parse(sys.argv)
    if not args.check:watch_parent(args.parent_pid,args.heartbeat,args.heartbeat_limit)
    kind,names=select_gpu(args.device,args.vendor)
    say(f"device={kind} gpu={'; '.join(names)} blender={bpy.app.version_string} script={VERSION}")
    build_scene(small=args.check);configure(small=args.check)
    scene=bpy.context.scene
    if args.check:
        started=time.monotonic()
        try:bpy.ops.render.render(write_still=False)
        except Exception as exc:fail("пробный рендер не выполнен: "+type(exc).__name__+": "+str(exc),4)
        say(f"check=ok render_s={time.monotonic()-started:.1f}")
        os._exit(0)
    count,chunk=chunk_plan(args.seconds,args.chunk_seconds)
    started=time.monotonic();end=started+args.seconds;renders=0
    scene.cycles.time_limit=chunk  # set once: later renders keep the first limit anyway
    say(f"start seconds={args.seconds:g} chunks={count} chunk_s={chunk:.2f} resolution={scene.render.resolution_x}x{scene.render.resolution_y}")
    while renders<count and end-time.monotonic()>=.5:
        try:bpy.ops.render.render(write_still=False)
        except Exception as exc:fail("рендер прерван: "+type(exc).__name__+": "+str(exc),4)
        renders+=1
    say(f"done renders={renders} elapsed_s={time.monotonic()-started:.1f}")
    os._exit(0)


main()
