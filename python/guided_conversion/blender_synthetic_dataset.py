"""Blender 5.0 synthetic dataset pipeline for 3DGS optimization.

Loads a GLTF/GLB model, normalizes it, lights it with a user-provided HDR
environment map, sets up a camera rig (Fibonacci sphere main views +
surface-aligned close-ups + eval ring), and renders a globally-illuminated
image plus mesh-attribute AOVs as a single multilayer OpenEXR file per view,
plus NeRF-style transforms JSON.

Lighting:
- The only light source is an HDRI environment map; punctual lights imported
  from the GLTF are deleted.
- Train views are rendered under a single training HDRI.
- Each test view is rendered under the training HDRI (the primary
  test/r_{i:03d}.exr) and additionally under several extra test HDRIs, each
  saved as a separate image-only EXR test/r_{i:03d}_{mapstem}.exr.

Camera rig:
- Main train views: N_main camera positions on a Fibonacci-distributed sphere
  at radius_main from the origin, all looking at the origin.
- Close-up train views: N_close samples on the mesh surface (area-weighted);
  for each sample (P, N) the camera is placed at P + N * radius_close and
  looks at P. This guarantees full object coverage and that the framed
  surface feature stays centered (no cropping). Optional `close_jitter_deg`
  rotates the view direction off the normal in the tangent plane.
- Test views: deterministic ring of N_test cameras at radius_main looking at
  the origin.

In Blender 5.0, CompositorNodeOutputFile is restricted to OPEN_EXR_MULTILAYER,
so each view produces exactly one .exr containing all layers below.

Per view i, the file <output_dir>/<split>/r_{i:03d}.exr contains layers:
  image        RGBA Combined (HDRI-lit GI render; alpha = object matte)
  depth        single channel, linear distance from camera
  albedo       RGB, scene-linear
  roughness    single channel, raw [0, 1]
  metallic     single channel, raw [0, 1]
  ior_level    single channel, raw [0, 1]
               (Principled BSDF "Specular IOR Level"
                = KHR_materials_specular.specularFactor)
  normal_world RGB, signed [-1, 1], world-space bumped/normal-mapped normal

All channels are stored at 32-bit float (Blender 5.0 multilayer EXR uses a
single global bit depth per file).

Rendering uses Cycles GPU global illumination. view_transform = 'Raw' keeps
the EXR scene-linear (no tone-mapping). Adaptive sampling stops at --samples
per pixel and Open Image Denoise removes the residual grain.

Example (the defaults are the settings used for the paper's datasets:
1200x1200, 16 samples, 100 main + 100 close-up train views, 30 test views):
  blender -b -P blender_synthetic_dataset.py -- \
    --gltf path/to/model.glb \
    --output_dir path/to/dataset \
    --hdri_dir path/to/hdri
"""

import argparse
import bisect
import json
import math
import os
import random
import sys
import time

import bpy
from mathutils import Vector


AOV_SPECS = [
    ("albedo", "COLOR"),
    ("roughness", "VALUE"),
    ("metallic", "VALUE"),
    ("ior_level", "VALUE"),
    ("normal_world", "COLOR"),
]


# (layer_name_in_exr, render_layer_output_name, socket_type)
# socket_type is from rna_enum_node_socket_data_type_items in Blender 5.0:
# FLOAT (1ch), RGBA (4ch), VECTOR (3ch), etc.
COMPOSITOR_SLOTS = [
    ("image",        "Image",        "RGBA"),
    ("depth",        "Depth",        "FLOAT"),
    ("albedo",       "albedo",       "RGBA"),
    ("roughness",    "roughness",    "FLOAT"),
    ("metallic",     "metallic",     "FLOAT"),
    ("ior_level",    "ior_level",    "FLOAT"),
    ("normal_world", "normal_world", "RGBA"),
]


# Cycles GI bounce count, applied to every bounce type.
DEFAULT_BOUNCES = 8
# Adaptive-sampling ceiling; Open Image Denoise runs on top.
DEFAULT_SAMPLES = 16


# ----------------------------------------------------------------------------
# Scene helpers
# ----------------------------------------------------------------------------

def reset_scene():
    for obj in list(bpy.data.objects):
        if obj.type not in {"CAMERA", "LIGHT"}:
            bpy.data.objects.remove(obj, do_unlink=True)
    for material in list(bpy.data.materials):
        bpy.data.materials.remove(material, do_unlink=True)
    for texture in list(bpy.data.textures):
        bpy.data.textures.remove(texture, do_unlink=True)
    for image in list(bpy.data.images):
        bpy.data.images.remove(image, do_unlink=True)


def scene_root_objects():
    for obj in bpy.context.scene.objects.values():
        if not obj.parent:
            yield obj


def scene_meshes():
    for obj in bpy.context.scene.objects.values():
        if isinstance(obj.data, bpy.types.Mesh):
            yield obj


def scene_bbox():
    bbox_min = (math.inf,) * 3
    bbox_max = (-math.inf,) * 3
    found = False
    for obj in scene_meshes():
        found = True
        for coord in obj.bound_box:
            coord = obj.matrix_world @ Vector(coord)
            bbox_min = tuple(min(x, y) for x, y in zip(bbox_min, coord))
            bbox_max = tuple(max(x, y) for x, y in zip(bbox_max, coord))
    if not found:
        raise RuntimeError("no meshes in scene to compute bounding box for")
    return Vector(bbox_min), Vector(bbox_max)


def normalize_scene(model_scale):
    """Bake all imported transforms, then scale + translate so the longest bbox
    edge becomes `model_scale` and the centered bbox sits at the world origin.

    Returns a dict describing the transform that takes a point in the
    *original GLTF* world-space to the normalized world-space:

        p_norm = scale * p_gltf + offset

    so the inverse mapping is `p_gltf = (p_norm - offset) / scale`.
    """
    bpy.ops.object.select_all(action="DESELECT")
    for obj in bpy.data.objects:
        if obj.type == "MESH":
            # transform_apply mutates the mesh datablock; if it's shared by
            # multiple objects Blender aborts. Copy to a private datablock first.
            if obj.data is not None and obj.data.users > 1:
                obj.data = obj.data.copy()
            bpy.context.view_layer.objects.active = obj
            obj.select_set(True)
            bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
            obj.select_set(False)

    bbox_min_orig, bbox_max_orig = scene_bbox()
    extent = max(bbox_max_orig - bbox_min_orig)
    scale = model_scale / extent
    for obj in scene_root_objects():
        obj.scale = obj.scale * scale
    bpy.context.view_layer.update()
    bbox_min_scaled, bbox_max_scaled = scene_bbox()
    offset = -(bbox_min_scaled + bbox_max_scaled) / 2
    for obj in scene_root_objects():
        obj.matrix_world.translation += offset
    bpy.context.view_layer.update()
    bbox_min_final, bbox_max_final = scene_bbox()
    bpy.ops.object.select_all(action="DESELECT")
    print(f"normalize_scene: scale={scale}, offset={offset}")
    return {
        "scale": float(scale),
        "offset": [float(offset.x), float(offset.y), float(offset.z)],
        "model_scale_target": float(model_scale),
        "original_bbox_min": [float(v) for v in bbox_min_orig],
        "original_bbox_max": [float(v) for v in bbox_max_orig],
        "normalized_bbox_min": [float(v) for v in bbox_min_final],
        "normalized_bbox_max": [float(v) for v in bbox_max_final],
    }


def listify_matrix(matrix):
    return [list(row) for row in matrix]


# ----------------------------------------------------------------------------
# Cycles setup (GPU global illumination, adaptive sampling, denoising) + view-layer AOVs
# ----------------------------------------------------------------------------

def setup_renderer(resolution, samples, bounces=DEFAULT_BOUNCES):
    context = bpy.context
    scene = context.scene
    render = scene.render

    prefs = context.preferences.addons["cycles"].preferences
    prefs.get_devices()
    # compute_device_type defaults to NONE, which silently forces CPU rendering
    # — unacceptable for GI at high spp. Select the best available GPU backend.
    available = {d.type for d in prefs.devices}
    for backend in ("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL"):
        if backend in available:
            prefs.compute_device_type = backend
            break
    prefs.get_devices()
    print("compute_device_type:", prefs.compute_device_type)
    for d in prefs.devices:
        # Enable every device matching the chosen GPU backend.
        d["use"] = 1 if d.type == prefs.compute_device_type else 0
        print(d.name, d.type, "use=", d["use"])

    render.engine = "CYCLES"
    render.resolution_x = resolution
    render.resolution_y = resolution
    render.resolution_percentage = 100
    render.film_transparent = True
    render.use_border = False
    render.use_persistent_data = True

    # Single-layer EXR for the (unused) main render output. The compositor
    # File Output node handles per-AOV writing.
    render.image_settings.file_format = "OPEN_EXR"
    render.image_settings.color_mode = "RGBA"
    render.image_settings.color_depth = "32"
    render.image_settings.exr_codec = "ZIP"

    scene.cycles.device = "GPU"
    scene.cycles.samples = samples
    scene.cycles.pixel_filter_type = "BLACKMAN_HARRIS"

    # Global illumination: the object is lit entirely by the HDRI world.
    scene.cycles.max_bounces = bounces
    scene.cycles.diffuse_bounces = bounces
    scene.cycles.glossy_bounces = bounces
    scene.cycles.transmission_bounces = bounces
    scene.cycles.volume_bounces = bounces
    scene.cycles.transparent_max_bounces = 22

    # Adaptive sampling: `samples` is the ceiling; flat HDRI-lit regions finish
    # early. Open Image Denoise removes the residual grain on top.
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.01
    scene.cycles.adaptive_min_samples = 0
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"

    # Raw view transform: the EXR stays scene-linear, no filmic curve. AOV
    # values are written verbatim.
    scene.view_settings.view_transform = "Raw"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0
    scene.display_settings.display_device = "sRGB"

    # Compositor drives the per-AOV File Output node (set up later via
    # scene.compositing_node_group; Blender 5.0 deprecated scene.use_nodes).

    view_layer = scene.view_layers[0]
    view_layer.use_pass_combined = True
    view_layer.use_pass_z = True


def register_view_layer_aovs():
    view_layer = bpy.context.scene.view_layers[0]
    existing = {a.name for a in view_layer.aovs}
    for name, kind in AOV_SPECS:
        if name in existing:
            continue
        aov = view_layer.aovs.add()
        aov.name = name
        aov.type = kind


# ----------------------------------------------------------------------------
# Per-material AOV taps
# ----------------------------------------------------------------------------

def _find_principled(node_tree):
    for n in node_tree.nodes:
        if n.bl_idname == "ShaderNodeBsdfPrincipled":
            return n
    return None


def _new_aov(node_tree, name, x, y):
    out = node_tree.nodes.new("ShaderNodeOutputAOV")
    out.name = "AOV_" + name
    out.aov_name = name
    out.location = (x, y)
    return out


def _socket_input_or_constant(node_tree, socket):
    """Return (from_node, from_socket) producing the value flowing into `socket`.
    Materializes a constant node if the socket is unconnected so that AOVs
    always have an input wired."""
    if socket.is_linked:
        link = socket.links[0]
        return link.from_node, link.from_socket
    if socket.type == "VALUE":
        n = node_tree.nodes.new("ShaderNodeValue")
        n.outputs[0].default_value = float(socket.default_value)
        return n, n.outputs[0]
    if socket.type == "RGBA":
        n = node_tree.nodes.new("ShaderNodeRGB")
        v = socket.default_value
        n.outputs[0].default_value = (v[0], v[1], v[2], v[3])
        return n, n.outputs[0]
    if socket.type == "VECTOR":
        n = node_tree.nodes.new("ShaderNodeCombineXYZ")
        v = socket.default_value
        n.inputs[0].default_value = v[0]
        n.inputs[1].default_value = v[1]
        n.inputs[2].default_value = v[2]
        return n, n.outputs[0]
    raise RuntimeError(f"unsupported socket type {socket.type}")


def inject_aov_taps_in_material(mat):
    # Blender 5.0 deprecated Material.use_nodes; presence of node_tree is the
    # authoritative signal.
    if mat is None or mat.node_tree is None:
        return False
    nt = mat.node_tree
    bsdf = _find_principled(nt)
    if bsdf is None:
        return False

    bx = bsdf.location.x + 400
    by = bsdf.location.y

    # Base Color -> albedo
    _, src = _socket_input_or_constant(nt, bsdf.inputs["Base Color"])
    nt.links.new(src, _new_aov(nt, "albedo", bx, by).inputs["Color"])

    # Roughness -> roughness
    _, src = _socket_input_or_constant(nt, bsdf.inputs["Roughness"])
    nt.links.new(src, _new_aov(nt, "roughness", bx, by - 200).inputs["Value"])

    # Metallic -> metallic
    _, src = _socket_input_or_constant(nt, bsdf.inputs["Metallic"])
    nt.links.new(src, _new_aov(nt, "metallic", bx, by - 400).inputs["Value"])

    # Specular IOR Level -> ior_level (KHR_materials_specular.specularFactor)
    if "Specular IOR Level" in bsdf.inputs:
        spec_socket = bsdf.inputs["Specular IOR Level"]
    elif "Specular" in bsdf.inputs:
        spec_socket = bsdf.inputs["Specular"]  # legacy fallback
    else:
        spec_socket = None
    if spec_socket is not None:
        _, src = _socket_input_or_constant(nt, spec_socket)
        nt.links.new(src, _new_aov(nt, "ior_level", bx, by - 600).inputs["Value"])

    # World-space bumped normal. Cycles' Normal Map and Bump nodes already
    # output in world space, so connect the upstream Normal socket directly.
    # If unconnected, fall back to Geometry > Normal (world-space smooth
    # shading normal — no bump perturbation).
    aov_n = _new_aov(nt, "normal_world", bx, by - 800)
    if bsdf.inputs["Normal"].is_linked:
        from_socket = bsdf.inputs["Normal"].links[0].from_socket
        nt.links.new(from_socket, aov_n.inputs["Color"])
    else:
        geom = nt.nodes.new("ShaderNodeNewGeometry")
        geom.location = (bx - 200, by - 800)
        nt.links.new(geom.outputs["Normal"], aov_n.inputs["Color"])
    return True


def inject_aov_taps_all_materials():
    count = 0
    for mat in bpy.data.materials:
        if inject_aov_taps_in_material(mat):
            count += 1
    print(f"injected AOV taps into {count} materials")


# ----------------------------------------------------------------------------
# HDRI environment lighting
# ----------------------------------------------------------------------------

def delete_all_lights():
    """Remove every light object. The HDRI world is the only light source, so
    punctual lights imported from the GLTF must go."""
    n = 0
    for obj in list(bpy.data.objects):
        if obj.type == "LIGHT":
            bpy.data.objects.remove(obj, do_unlink=True)
            n += 1
    print(f"deleted {n} imported light(s)")


def setup_world_hdri():
    """Build the World shader: Environment Texture -> Background -> World Output.

    Returns the Environment Texture node so the caller can swap its image
    between renders via `set_world_hdri`.
    """
    scene = bpy.context.scene
    world = scene.world
    if world is None:
        world = bpy.data.worlds.new("World")
        scene.world = world

    # Blender 5.0 worlds already carry a node_tree; only fall back to the
    # deprecated use_nodes / explicit creation if it is somehow absent.
    if world.node_tree is None and hasattr(world, "use_nodes"):
        world.use_nodes = True
    if world.node_tree is None:
        world.node_tree = bpy.data.node_groups.new("WorldNodes",
                                                   type="ShaderNodeTree")
    nt = world.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)

    env = nt.nodes.new("ShaderNodeTexEnvironment")
    env.name = "HDRI_Env"
    env.location = (-600, 0)
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.location = (-300, 0)
    bg.inputs["Strength"].default_value = 1.0
    out = nt.nodes.new("ShaderNodeOutputWorld")
    out.location = (0, 0)
    nt.links.new(env.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    return env


def set_world_hdri(env_node, hdri_path):
    """Load `hdri_path` and assign it to the world Environment Texture node."""
    # bpy.data.images.load resolves relative paths against the .blend location
    # (absent in -b -P runs), so always hand it an absolute path.
    hdri_path = os.path.abspath(hdri_path)
    if not os.path.isfile(hdri_path):
        raise RuntimeError(f"HDRI not found: {hdri_path}")
    img = bpy.data.images.load(hdri_path, check_existing=True)
    env_node.image = img
    print(f"world HDRI -> {hdri_path}")
    return img


def discover_hdris(hdri_dir):
    """Scan `<hdri_dir>/train` and `<hdri_dir>/test` for environment maps.

    Returns (train_map_path, [test_map_paths...]). `train/` must contain exactly
    one map; `test/` may contain any number.
    """
    exts = (".hdr", ".exr")

    def _scan(sub):
        d = os.path.join(hdri_dir, sub)
        if not os.path.isdir(d):
            return []
        return sorted(os.path.abspath(os.path.join(d, f))
                      for f in os.listdir(d)
                      if os.path.splitext(f)[1].lower() in exts)

    train = _scan("train")
    test = _scan("test")
    if len(train) != 1:
        raise RuntimeError(
            f"expected exactly 1 HDRI in {os.path.join(hdri_dir, 'train')}, "
            f"found {len(train)}")
    return train[0], test


# ----------------------------------------------------------------------------
# Camera + sphere samplers
# ----------------------------------------------------------------------------

def create_camera(focal_length, sensor_width=32.0):
    cam_data = bpy.data.cameras.new(name="Camera")
    cam_obj = bpy.data.objects.new("Camera", cam_data)
    cam_data.lens = focal_length
    cam_data.sensor_width = sensor_width
    cam_data.clip_start = 0.01
    cam_data.clip_end = 1000.0
    bpy.context.scene.collection.objects.link(cam_obj)
    bpy.context.scene.camera = cam_obj

    target = bpy.data.objects.new("CamTarget", None)
    target.location = (0, 0, 0)
    bpy.context.scene.collection.objects.link(target)

    constr = cam_obj.constraints.new(type="TRACK_TO")
    constr.track_axis = "TRACK_NEGATIVE_Z"
    constr.up_axis = "UP_Y"
    constr.target = target

    bpy.context.view_layer.update()
    return cam_obj


def fibonacci_sphere(n):
    """n unit vectors approximately uniformly distributed on the sphere."""
    pts = []
    phi = math.pi * (3.0 - math.sqrt(5.0))  # golden angle
    for i in range(n):
        z = 1.0 - 2.0 * (i + 0.5) / n
        r = math.sqrt(max(0.0, 1.0 - z * z))
        theta = phi * i
        pts.append((math.cos(theta) * r, math.sin(theta) * r, z))
    return pts


def sample_mesh_surface(n, seed=0):
    """Area-weighted random sampling of (point_world, normal_world) pairs across
    every mesh in the scene. Returns up to n samples; empty list if there are
    no triangles."""
    rng = random.Random(seed)
    triangles = []  # (v0, v1, v2, normal_world, area)
    for obj in bpy.data.objects:
        if obj.type != "MESH" or obj.data is None:
            continue
        mesh = obj.data
        mesh.calc_loop_triangles()
        mw = obj.matrix_world
        # Inverse-transpose for correct normal transformation under non-uniform
        # scale; falls back to identity-like when matrix is singular.
        try:
            normal_mat = mw.to_3x3().inverted().transposed()
        except ValueError:
            normal_mat = mw.to_3x3()
        for tri in mesh.loop_triangles:
            v0 = mw @ mesh.vertices[tri.vertices[0]].co
            v1 = mw @ mesh.vertices[tri.vertices[1]].co
            v2 = mw @ mesh.vertices[tri.vertices[2]].co
            area = 0.5 * (v1 - v0).cross(v2 - v0).length
            if area <= 1e-12:
                continue
            n_world = (normal_mat @ Vector(tri.normal))
            if n_world.length_squared <= 1e-20:
                continue
            n_world.normalize()
            triangles.append((v0, v1, v2, n_world, area))

    if not triangles:
        return []

    total_area = sum(t[4] for t in triangles)
    cum = []
    s = 0.0
    for t in triangles:
        s += t[4] / total_area
        cum.append(s)

    samples = []
    for _ in range(n):
        u = rng.random()
        idx = min(bisect.bisect_left(cum, u), len(triangles) - 1)
        v0, v1, v2, normal, _ = triangles[idx]
        # Uniform barycentric sampling on a triangle.
        r1 = rng.random()
        r2 = rng.random()
        if r1 + r2 > 1.0:
            r1 = 1.0 - r1
            r2 = 1.0 - r2
        b0, b1, b2 = 1.0 - r1 - r2, r1, r2
        point = v0 * b0 + v1 * b1 + v2 * b2
        samples.append((point, normal))
    return samples


def close_up_views_surface(n, distance, jitter_deg=0.0, seed=0):
    """Surface-aligned close-ups.

    Returns n (cam_position, target_point) Vector pairs. For each area-weighted
    surface sample (P, N), the camera sits along N at `distance` from P and
    looks at P. `jitter_deg` rotates the view direction off the normal by up to
    that many degrees in the tangent plane (azimuth uniform), trading some
    face-on framing for viewpoint variety.
    """
    surf = sample_mesh_surface(n, seed)
    if not surf:
        # Fallback: orbit at `distance` on a fibonacci sphere targeting origin.
        return [(Vector(d) * distance, Vector((0.0, 0.0, 0.0)))
                for d in fibonacci_sphere(n)]

    rng = random.Random(seed + 1)
    views = []
    for point, normal in surf:
        view_dir = Vector(normal)
        if jitter_deg > 0.0:
            # Build an orthonormal tangent frame around `view_dir`.
            up = Vector((0.0, 0.0, 1.0))
            if abs(view_dir.dot(up)) > 0.95:
                up = Vector((1.0, 0.0, 0.0))
            t = view_dir.cross(up).normalized()
            b = view_dir.cross(t).normalized()
            theta = math.radians(rng.uniform(0.0, jitter_deg))
            phi = rng.uniform(0.0, 2.0 * math.pi)
            view_dir = (view_dir * math.cos(theta) +
                        (t * math.cos(phi) + b * math.sin(phi)) * math.sin(theta))
            view_dir.normalize()
        cam_pos = Vector(point) + view_dir * distance
        views.append((cam_pos, Vector(point)))
    return views


def deterministic_ring(n, elevation_deg=30.0):
    pts = []
    phi = math.radians(90.0 - elevation_deg)
    for i in range(n):
        theta = 2.0 * math.pi * i / n
        pts.append((math.sin(phi) * math.cos(theta),
                    math.sin(phi) * math.sin(theta),
                    math.cos(phi)))
    return pts


# ----------------------------------------------------------------------------
# Compositor: per-AOV File Output node
# ----------------------------------------------------------------------------

def setup_compositor():
    """Build a compositor tree: RLayers -> two File Output nodes.

    Returns (file_out_full, file_out_image):
    - file_out_full writes the multilayer EXR with `image` + all AOV layers.
    - file_out_image writes an EXR with only the RGBA `image` layer.
    Exactly one is left un-muted per render; a muted File Output node does not
    write. Per view, the caller sets the active node's directory / file_name.
    """
    scene = bpy.context.scene

    # Blender 5.0: scene.node_tree / scene.use_nodes are gone/deprecated.
    # The compositor is now a NodeGroup of type CompositorNodeTree assigned to
    # scene.compositing_node_group.
    tree = scene.compositing_node_group
    if tree is None:
        tree = bpy.data.node_groups.new(name="Compositor",
                                        type="CompositorNodeTree")
        scene.compositing_node_group = tree
    for n in list(tree.nodes):
        tree.nodes.remove(n)

    rl = tree.nodes.new("CompositorNodeRLayers")
    rl.location = (-400, 0)

    out = tree.nodes.new("CompositorNodeOutputFile")
    out.location = (200, 0)
    # Blender 5.0 restricts CompositorNodeOutputFile to multilayer EXR.
    out.format.file_format = "OPEN_EXR_MULTILAYER"
    out.format.color_depth = "32"
    out.format.exr_codec = "ZIP"

    # Blender 5.0 unified file_slots / layer_slots into `file_output_items`.
    # Each item gets a socket_type and a name (which becomes the EXR layer
    # name). The node's inputs[i] corresponds to file_output_items[i].
    out.file_output_items.clear()
    for layer_name, _rl_output, socket_type in COMPOSITOR_SLOTS:
        out.file_output_items.new(socket_type, layer_name)

    for i, (_layer_name, rl_output, _socket_type) in enumerate(COMPOSITOR_SLOTS):
        if rl_output in rl.outputs:
            tree.links.new(rl.outputs[rl_output], out.inputs[i])
        else:
            print(f"WARNING: render layer has no output named '{rl_output}'")

    # Image-only output for extra test-map renders. The AOVs are map-invariant,
    # so extra HDRIs only need the lit RGBA `image` layer re-rendered.
    out_img = tree.nodes.new("CompositorNodeOutputFile")
    out_img.location = (200, -400)
    out_img.format.file_format = "OPEN_EXR_MULTILAYER"
    out_img.format.color_depth = "32"
    out_img.format.exr_codec = "ZIP"
    out_img.file_output_items.clear()
    out_img.file_output_items.new("RGBA", "image")
    if "Image" in rl.outputs:
        tree.links.new(rl.outputs["Image"], out_img.inputs[0])
    else:
        print("WARNING: render layer has no output named 'Image'")

    return out, out_img


# ----------------------------------------------------------------------------
# Render driver
# ----------------------------------------------------------------------------

def import_gltf(path):
    bpy.ops.import_scene.gltf(filepath=path, merge_vertices=True)


def render_one_view(cam_obj, cam_pos, target_pos, file_out_node, directory,
                    file_name):
    """Render a single view to <directory>/<file_name>.exr via file_out_node.

    The camera's TRACK_TO target ("CamTarget") is moved to target_pos so the
    camera looks at that point, then placed at cam_pos.
    """
    target = bpy.data.objects.get("CamTarget")
    if target is not None:
        target.location = (target_pos[0], target_pos[1], target_pos[2])
    cam_obj.location = (cam_pos[0], cam_pos[1], cam_pos[2])
    bpy.context.view_layer.update()

    # Blender 5.0: directory + file_name. With an explicit file_name, the node
    # writes directly to <directory>/<file_name>.exr (no frame suffix appended).
    file_out_node.directory = directory
    file_out_node.file_name = file_name

    # Dummy main render output (we ignore it; compositor writes the EXR).
    bpy.context.scene.render.filepath = os.path.join(directory, "_render_main.exr")
    bpy.ops.render.render(write_still=False)

    out_path = os.path.join(directory, f"{file_name}.exr")
    if not os.path.exists(out_path):
        raise RuntimeError(
            f"render output not found (expected {out_path})")


def render_views(cam_obj, file_out, view_specs, split_name, output_dir,
                 start_idx=0):
    """Render the full multilayer EXR (image + AOVs) for each view.

    view_specs: iterable of (cam_position, target_position) Vector pairs.
    Returns transforms-JSON frame dicts.
    """
    split_dir = os.path.join(output_dir, split_name)
    os.makedirs(split_dir, exist_ok=True)
    frames = []
    for i, (cam_pos, target_pos) in enumerate(view_specs):
        idx = start_idx + i
        render_one_view(cam_obj, cam_pos, target_pos, file_out, split_dir,
                        f"r_{idx:03d}")
        frames.append({
            "file_path": f"./{split_name}/r_{idx:03d}",
            "transform_matrix": listify_matrix(cam_obj.matrix_world),
        })
        print(f"[{split_name}] {i + 1}/{len(view_specs)} -> "
              f"{split_dir}/r_{idx:03d}.exr")
    return frames


def render_views_extra_map(cam_obj, file_out_image, view_specs, output_dir,
                           map_stem, start_idx=0):
    """Render test views under an extra HDRI; one image-only EXR per view at
    test/r_{idx:03d}_{map_stem}.exr."""
    split_dir = os.path.join(output_dir, "test")
    os.makedirs(split_dir, exist_ok=True)
    for i, (cam_pos, target_pos) in enumerate(view_specs):
        idx = start_idx + i
        file_name = f"r_{idx:03d}_{map_stem}"
        render_one_view(cam_obj, cam_pos, target_pos, file_out_image,
                        split_dir, file_name)
        print(f"[test:{map_stem}] {i + 1}/{len(view_specs)} -> "
              f"{split_dir}/{file_name}.exr")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gltf", type=str, required=True, help="Path to .gltf or .glb")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--hdri_dir", type=str, required=True,
                        help="Directory with train/ (exactly 1 HDRI) and "
                             "test/ (N extra HDRIs) subdirectories.")
    parser.add_argument("--resolution", type=int, default=1200)
    parser.add_argument("--samples", type=int, default=DEFAULT_SAMPLES,
                        help="Cycles path-tracing samples (adaptive ceiling; "
                             "HDRI-lit GI). Open Image Denoise runs on top.")
    parser.add_argument("--num_main", type=int, default=100,
                        help="Train views on Fibonacci sphere at radius_main.")
    parser.add_argument("--num_close", type=int, default=100,
                        help="Surface-aligned close-up views (area-weighted "
                             "samples on the mesh; camera placed along the "
                             "surface normal at --radius_close, looking at "
                             "the sample point).")
    parser.add_argument("--num_test", type=int, default=30,
                        help="Test views on deterministic ring at radius_main.")
    parser.add_argument("--radius_main", type=float, default=4.0)
    parser.add_argument("--radius_close", type=float, default=1.5,
                        help="Camera-to-surface distance for close-up views "
                             "(NOT distance to origin).")
    parser.add_argument("--focal_length", type=float, default=50.0)
    parser.add_argument("--sensor_width", type=float, default=32.0)
    parser.add_argument("--model_scale", type=float, default=2.0,
                        help="Normalize scene so longest bbox edge = this value.")
    parser.add_argument("--close_jitter_deg", type=float, default=20.0,
                        help="Off-normal angular jitter for close-up view "
                             "directions (0 = pure face-on).")
    parser.add_argument("--test_elevation_deg", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=0)

    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = parser.parse_args(argv)
    # The compositor's File Output node doesn't resolve relative paths against the working directory (Blender puts
    # them under the drive root), so make the output path absolute.
    args.output_dir = os.path.abspath(args.output_dir)

    os.makedirs(args.output_dir, exist_ok=True)

    train_hdri, extra_test_hdris = discover_hdris(args.hdri_dir)
    print(f"train HDRI: {train_hdri}")
    print(f"extra test HDRIs ({len(extra_test_hdris)}): "
          f"{[os.path.basename(p) for p in extra_test_hdris]}")

    import datetime
    started_at = datetime.datetime.now().astimezone().isoformat()
    t0 = time.time()
    reset_scene()
    import_gltf(args.gltf)
    delete_all_lights()
    normalization = normalize_scene(args.model_scale)

    setup_renderer(args.resolution, args.samples)
    register_view_layer_aovs()
    inject_aov_taps_all_materials()
    file_out, file_out_image = setup_compositor()
    env_node = setup_world_hdri()

    cam_obj = create_camera(args.focal_length, args.sensor_width)
    camera_angle_x = cam_obj.data.angle_x

    origin = Vector((0.0, 0.0, 0.0))

    # Train: Fibonacci sphere main views (target = origin) + surface-aligned
    # close-ups (target = sampled surface point). All under the training HDRI.
    main_views = [(Vector(d) * args.radius_main, origin)
                  for d in fibonacci_sphere(args.num_main)]
    close_views = close_up_views_surface(args.num_close, args.radius_close,
                                         args.close_jitter_deg, args.seed)

    set_world_hdri(env_node, train_hdri)
    file_out.mute = False
    file_out_image.mute = True

    train_frames = []
    train_frames += render_views(cam_obj, file_out, main_views,
                                 "train", args.output_dir, start_idx=0)
    train_frames += render_views(cam_obj, file_out, close_views,
                                 "train", args.output_dir,
                                 start_idx=args.num_main)

    with open(os.path.join(args.output_dir, "transforms_train.json"), "w") as f:
        json.dump({"camera_angle_x": camera_angle_x, "frames": train_frames}, f, indent=4)

    # Test: deterministic ring at radius_main, target = origin.
    test_views = [(Vector(d) * args.radius_main, origin)
                  for d in deterministic_ring(args.num_test, args.test_elevation_deg)]

    # Primary test render under the training HDRI -> full multilayer EXR.
    set_world_hdri(env_node, train_hdri)
    file_out.mute = False
    file_out_image.mute = True
    test_frames = render_views(cam_obj, file_out, test_views,
                               "test", args.output_dir, start_idx=0)
    with open(os.path.join(args.output_dir, "transforms_test.json"), "w") as f:
        json.dump({"camera_angle_x": camera_angle_x, "frames": test_frames}, f, indent=4)

    # Extra test HDRIs -> image-only EXRs test/r_{idx:03d}_{mapstem}.exr.
    file_out.mute = True
    file_out_image.mute = False
    extra_map_stems = []
    for map_path in extra_test_hdris:
        stem = os.path.splitext(os.path.basename(map_path))[0]
        extra_map_stems.append(stem)
        set_world_hdri(env_node, map_path)
        render_views_extra_map(cam_obj, file_out_image, test_views,
                               args.output_dir, stem, start_idx=0)

    elapsed = time.time() - t0
    finished_at = datetime.datetime.now().astimezone().isoformat()
    gltf_abs = os.path.abspath(args.gltf)
    try:
        gltf_size = os.path.getsize(gltf_abs)
        gltf_mtime = datetime.datetime.fromtimestamp(
            os.path.getmtime(gltf_abs)).astimezone().isoformat()
    except OSError:
        gltf_size = None
        gltf_mtime = None

    blender_version = (".".join(str(v) for v in bpy.app.version)
                       if hasattr(bpy.app, "version") else "unknown")
    meta = {
        "schema_version": 2,
        "args": vars(args),
        "input": {
            "gltf_path": gltf_abs,
            "gltf_size_bytes": gltf_size,
            "gltf_mtime": gltf_mtime,
        },
        "normalization": normalization,
        "lighting": {
            "train_hdri": os.path.abspath(train_hdri),
            "test_hdris": [os.path.abspath(p) for p in extra_test_hdris],
            "primary_test_hdri": os.path.abspath(train_hdri),
            "extra_test_exr_pattern": "test/r_{idx:03d}_{mapstem}.exr",
            "extra_test_map_stems": extra_map_stems,
            "samples": args.samples,
            "bounces": DEFAULT_BOUNCES,
            "adaptive_sampling": True,
            "adaptive_threshold": 0.01,
            "denoiser": "OPENIMAGEDENOISE",
            "world_strength": 1.0,
        },
        "render": {
            "blender_version": blender_version,
            "blender_version_string": getattr(bpy.app, "version_string", ""),
            "started_at": started_at,
            "finished_at": finished_at,
            "elapsed_seconds": elapsed,
        },
        "dataset": {
            "num_train_views": len(train_frames),
            "num_test_views": len(test_frames),
            "resolution": [args.resolution, args.resolution],
            "camera_angle_x_radians": float(camera_angle_x),
            "focal_length_mm": float(args.focal_length),
            "sensor_width_mm": float(args.sensor_width),
        },
    }
    with open(os.path.join(args.output_dir, "dataset_meta.json"), "w") as f:
        json.dump(meta, f, indent=4)

    print(f"done in {elapsed:.1f}s; train={len(train_frames)}, "
          f"test={len(test_frames)}, output={args.output_dir}")


if __name__ == "__main__":
    main()
