#pragma once
#include "aabb.h"
#include "assertion.h"
#include "config.h"
#include "maths.h"
#include "ray.h"
#include <memory>

namespace ks
{

struct Camera
{
    Camera() = default;
    Camera(const Transform &to_world, float vfov, float aspect);
    Camera(const vec3 &position, const vec3 &target, const vec3 &up, float vfov, float aspect);
    Camera(const Transform &to_world, float left, float right, float bottom, float top, float near_clip,
           float far_clip);
    Camera(const vec3 &position, const vec3 &target, const vec3 &up, float left, float right, float bottom, float top,
           float near_clip, float far_clip);

    Ray spawn_ray(const vec2 &film_pos, const vec2i &film_res, int spp) const;

    vec3 position() const { return vec3(camera_to_world.m(0, 3), camera_to_world.m(1, 3), camera_to_world.m(2, 3)); }

    vec3 direction() const
    {
        return -(vec3(camera_to_world.m(0, 2), camera_to_world.m(1, 2), camera_to_world.m(2, 2))).normalized();
    }

    Transform world_to_proj;
    Transform proj_to_world;
    Transform proj_to_camera;
    Transform camera_to_world;

    bool orthographic = false;
    // Keep these around for convenience.
    // perspective:
    float vfov, aspect, near_clip, far_clip;
};

ks::mat4 look_at(const ks::vec3 &position, const ks::vec3 &target, ks::vec3 up);
ks::mat4 look_at_view(const ks::vec3 &position, const ks::vec3 &target, ks::vec3 up);
ks::mat4 rev_inf_projection(float vfov, float aspect, float near_clip = 0.1f);
ks::mat4 rev_orthographic(float left, float right, float bottom, float top, float near_clip, float far_clip);

struct ConfigArgs;
std::unique_ptr<Camera> create_camera(const ConfigArgs &args);

struct CameraAnimation : public Configurable
{
    uint32_t n_frames() const { return translation_keys.size(); }

    float duration() const { return translation_keys.back(); }

    Camera eval(float time) const;

    // TODO: also support animating FOV? GLTF doesn't support it...
    bool perspective;
    float vfov, aspect;
    float left, right, bottom, top, near_clip, far_clip;

    std::vector<float> translation_keys;
    std::vector<vec3> translation_values;
    std::vector<float> rotation_keys;
    std::vector<quat> rotation_values;
};

std::unique_ptr<CameraAnimation> create_camera_animation(const ConfigArgs &args);

// Turntable camera that orbits around world_up. The orbit math works in a local frame whose +Z is world_up;
// up_rotation maps it to world space (exactly the identity for the default +Z up).
struct BlenderStyleCameraController
{
    BlenderStyleCameraController() = default;
    BlenderStyleCameraController(vec3 pos, vec3 target, float vfov, float aspect,
                                 const vec3 &world_up = vec3(0.0f, 0.0f, 1.0f), float orbit_sensitivity = 2.0f * pi,
                                 float pan_sensitivity = 0.2f, float zoom_sensitivity = 0.02f,
                                 float min_dist_to_target = 1.0f, float max_dist_to_target = 100.0f)
        : target(target), vfov(vfov), aspect(aspect), orbit_sensitivity(orbit_sensitivity),
          pan_sensitivity(pan_sensitivity), zoom_sensitivity(zoom_sensitivity), min_dist_to_target(min_dist_to_target),
          max_dist_to_target(max_dist_to_target)
    {
        ASSERT(target != pos);
        set_world_up(world_up);
        dist_to_target = (target - pos).norm();
        to_spherical(to_local((pos - target).normalized()), turntable_yaw, turntable_pitch);
    }

    BlenderStyleCameraController(const Transform &existing_camera_to_world, float vfov, float aspect,
                                 const AABB3 &scene_bound = AABB3(), const vec3 &world_up = vec3(0.0f, 0.0f, 1.0f),
                                 float orbit_sensitivity = 2.0f * pi, float pan_sensitivity = 0.02f,
                                 float zoom_sensitivity = 0.1f, float min_dist_to_target = 1.0f,
                                 float max_dist_to_target = 100.0f)
        : vfov(vfov), aspect(aspect), orbit_sensitivity(orbit_sensitivity), pan_sensitivity(pan_sensitivity),
          zoom_sensitivity(zoom_sensitivity), min_dist_to_target(min_dist_to_target),
          max_dist_to_target(max_dist_to_target)
    {
        set_world_up(world_up);
        vec3 forward = -(vec3(existing_camera_to_world.m(0, 2), existing_camera_to_world.m(1, 2),
                              existing_camera_to_world.m(2, 2)))
                            .normalized();
        vec3 pos = existing_camera_to_world.m.col(3).head(3);
        if (scene_bound.isEmpty()) {
            dist_to_target = 1.0f;
        } else {
            // If a bound is provided, set the target distance to the projected distance of bound center along the
            // camera forward axis (but clamp to the positive side).
            vec3 center = scene_bound.center();
            dist_to_target = (center - pos).dot(forward);
            dist_to_target = std::max(dist_to_target, 0.01f);
        }
        target = pos + forward * dist_to_target;
        to_spherical(to_local((pos - target).normalized()), turntable_yaw, turntable_pitch);
    }

    void set_world_up(const vec3 &up)
    {
        world_up = up.normalized();
        up_rotation = quat::FromTwoVectors(vec3(0.0f, 0.0f, 1.0f), world_up);
    }

    vec3 to_local(const vec3 &v) const { return up_rotation.conjugate() * v; }
    vec3 to_world(const vec3 &v) const { return up_rotation * v; }

    // Normalized screen-space coordinate. 1 means screen width/height.
    void orbit(float delta_x, float delta_y)
    {
        turntable_yaw += -delta_x * orbit_sensitivity;
        turntable_pitch = std::clamp(turntable_pitch - delta_y * orbit_sensitivity, 0.0f, pi);
    }

    // Normalized screen-space coordinate. 1 means screen width/height.
    void pan(float delta_x, float delta_y)
    {
        // Scale pan speed by distance for consistent feel.
        float adjusted_pan_speed = pan_sensitivity * dist_to_target;

        target -= right() * delta_x * adjusted_pan_speed;
        target += up() * delta_y * adjusted_pan_speed;
    }

    // Typically assume mouse scroll input, such as the yoffset passed from GLFW scroll callback.
    void zoom(float delta)
    {
        // Scale zoom speed by distance for consistent feel.
        dist_to_target -= delta * zoom_sensitivity * dist_to_target;
        dist_to_target = std::clamp(dist_to_target, min_dist_to_target, max_dist_to_target);
    }

    vec3 position() const
    {
        vec3 offset = dist_to_target * to_world(to_cartesian(turntable_yaw, turntable_pitch));
        return target + offset;
    }

    vec3 right() const
    {
        //
        return to_world(vec3(-std::sin(turntable_yaw), std::cos(turntable_yaw), 0.0f));
    }

    vec3 up() const
    {
        //
        return ((position() - target).cross(right())).normalized();
    }

    vec3 back() const
    {
        //
        return (position() - target).normalized();
    }

    Camera get_camera() const
    {
        //
        return Camera(position(), target, world_up, vfov, aspect);
    }

    vec3 target;
    float dist_to_target;
    float turntable_yaw;
    float turntable_pitch;
    vec3 world_up = vec3(0.0f, 0.0f, 1.0f);
    quat up_rotation = quat::Identity();

    float orbit_sensitivity = 2.0f * pi;
    float pan_sensitivity = 0.2f;
    float zoom_sensitivity = 0.02f;
    float min_dist_to_target = 1.0f;
    float max_dist_to_target = 100.0f;

    // Caching these for camera creation.
    float vfov;
    float aspect;
};

BlenderStyleCameraController create_camera_controller(const ConfigArgs &args, float aspect,
                                                      const AABB3 &scene_bound = AABB3());

struct FpsCameraController
{
    FpsCameraController() = default;
    FpsCameraController(vec3 pos, vec3 target, float vfov, float aspect, float look_sensitivity = 1.0f * pi,
                        float move_speed = 4.0f)
        : position(pos), vfov(vfov), aspect(aspect), look_sensitivity(look_sensitivity), move_speed(move_speed)
    {
        ASSERT(target != pos);
        to_spherical((target - pos).normalized(), turntable_yaw, turntable_pitch);
    }

    // Normalized screen-space coordinate. 1 means screen width/height.
    void look(float delta_x, float delta_y)
    {
        turntable_yaw += -delta_x * look_sensitivity;
        turntable_pitch = std::clamp(turntable_pitch + delta_y * look_sensitivity, 0.0f, pi);
    }

    bool update(float dt)
    {
        int move_x = static_cast<int>(move_right) - static_cast<int>(move_left);
        int move_y = static_cast<int>(move_forward) - static_cast<int>(move_backward);
        position += right() * move_x * move_speed * dt;
        position += forward() * move_y * move_speed * dt;
        return move_x != 0 || move_y != 0;
    }

    vec3 forward() const { return to_cartesian(turntable_yaw, turntable_pitch); }

    vec3 right() const { return vec3(std::sin(turntable_yaw), -std::cos(turntable_yaw), 0.0f); }

    vec3 up() const { return forward().cross(right()).normalized(); }

    vec3 back() const { return -forward(); }

    Camera get_camera() const { return Camera(position, position + forward(), vec3(0.0f, 0.0f, 1.0f), vfov, aspect); }

    vec3 position;
    float turntable_yaw;
    float turntable_pitch;

    float look_sensitivity = 1.0f * pi;
    float move_speed = 4.0f;

    bool move_forward = false;
    bool move_backward = false;
    bool move_left = false;
    bool move_right = false;

    // Caching these for camera creation.
    float vfov;
    float aspect;
};

FpsCameraController create_fps_camera_controller(const ConfigArgs &args, float aspect);

} // namespace ks
