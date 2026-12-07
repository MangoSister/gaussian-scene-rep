#pragma once
#include "config.h"

namespace ks
{

// Registers the asset types that don't need meshes: shader_field_1..4, texture, normal_map, bsdf and
// camera_animation. Asset types load in registration order, so call this before registering types that refer to
// these (e.g. register_mesh_assets() in mesh_asset.h).
void register_basic_assets(ConfigService &cfg);

} // namespace ks
