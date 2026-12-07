#include "basic_assets.h"
#include "bsdf.h"
#include "camera.h"
#include "normal_map.h"
#include "shader_field.h"
#include "texture.h"

namespace ks
{

void register_basic_assets(ConfigService &cfg)
{
    // Shader fields are defined in place most of the time, but their parsers must be registered.
    cfg.register_asset("shader_field_1", create_shader_field_color<1>);
    cfg.register_asset("shader_field_2", create_shader_field_color<2>);
    cfg.register_asset("shader_field_3", create_shader_field_color<3>);
    cfg.register_asset("shader_field_4", create_shader_field_color<4>);
    cfg.register_asset("texture", create_texture);
    cfg.register_asset("normal_map", create_normal_map);
    cfg.register_asset("bsdf", create_bsdf);
    cfg.register_asset("camera_animation", create_camera_animation);
}

} // namespace ks
