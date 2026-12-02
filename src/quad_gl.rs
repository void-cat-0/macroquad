//! Legacy module, code should be either removed or moved to different modules

use miniquad::*;

pub use miniquad::{FilterMode, TextureId as MiniquadTexture, UniformDesc};

use crate::{color::Color, logging::warn, telemetry, texture::Texture2D, tobytes::ToBytes, Error};

pub(crate) use crate::models::Vertex;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DrawMode {
    Triangles,
    Lines,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlPipeline(usize);

#[derive(Clone)]
struct MaterialTexture {
    id: MiniquadTexture,
    // A managed texture may have no other strong owner by the time we flush.
    _owner: Texture2D,
}

struct DrawCall {
    vertices_count: usize,
    indices_count: usize,
    vertices_start: usize,
    indices_start: usize,

    clip: Option<(i32, i32, i32, i32)>,
    viewport: Option<(i32, i32, i32, i32)>,
    texture: Option<miniquad::TextureId>,
    /// With a slotted pipeline, the textures this call samples, by slot
    /// (the first is `texture`).
    slot_textures: Vec<Option<miniquad::TextureId>>,

    model: glam::Mat4,

    draw_mode: DrawMode,
    pipeline: GlPipeline,
    uniforms: Option<Vec<u8>>,
    material_textures: Vec<Option<MaterialTexture>>,
    render_pass: Option<RenderPass>,
    capture: bool,
}

impl DrawCall {
    const fn new(
        texture: Option<miniquad::TextureId>,
        model: glam::Mat4,
        draw_mode: DrawMode,
        pipeline: GlPipeline,
        render_pass: Option<RenderPass>,
    ) -> DrawCall {
        DrawCall {
            vertices_start: 0,
            indices_start: 0,
            vertices_count: 0,
            indices_count: 0,
            viewport: None,
            clip: None,
            texture,
            slot_textures: Vec::new(),
            model,
            draw_mode,
            pipeline,
            uniforms: None,
            material_textures: Vec::new(),
            render_pass,
            capture: false,
        }
    }
}

struct MagicSnapshotter {
    pipeline: Pipeline,
    bindings: Bindings,
    pass: Option<RenderPass>,

    screen_texture: Option<miniquad::TextureId>,
}

mod snapshotter_shader {
    use miniquad::{ShaderMeta, UniformBlockLayout};

    pub const VERTEX: &str = r#"#version 100
    attribute vec2 position;
    attribute vec2 texcoord;

    varying lowp vec2 uv;

    void main() {
        gl_Position = vec4(position, 0, 1);
        uv = texcoord;
    }"#;

    pub const FRAGMENT: &str = r#"#version 100
    varying lowp vec2 uv;

    uniform sampler2D Texture;

    void main() {
        gl_FragColor = texture2D(Texture, uv);
    }"#;

    pub const METAL: &str = r#"#include <metal_stdlib>
    using namespace metal;

    struct Vertex
    {
        float2 position    [[attribute(0)]];
        float2 texcoord    [[attribute(1)]];
    };

    struct RasterizerData
    {
        float4 position [[position]];
        float2 uv [[user(locn1)]];
    };

    vertex RasterizerData vertexShader(Vertex v [[stage_in]])
    {
        RasterizerData out;

        out.position = float4(v.position, 0, 1);
        out.uv = v.texcoord;

        return out;
    }

    fragment float4 fragmentShader(RasterizerData in [[stage_in]], texture2d<float> tex [[texture(0)]], sampler texSmplr [[sampler(0)]])
    {
        return tex.sample(texSmplr, in.uv);
    }"#;

    pub fn meta() -> ShaderMeta {
        ShaderMeta {
            images: vec!["Texture".to_string()],
            uniforms: UniformBlockLayout { uniforms: vec![] },
        }
    }
}

impl MagicSnapshotter {
    fn new(ctx: &mut dyn RenderingBackend) -> MagicSnapshotter {
        let shader = ctx
            .new_shader(
                match ctx.info().backend {
                    Backend::OpenGl => ShaderSource::Glsl {
                        vertex: snapshotter_shader::VERTEX,
                        fragment: snapshotter_shader::FRAGMENT,
                    },
                    Backend::Metal => ShaderSource::Msl {
                        program: snapshotter_shader::METAL,
                    },
                },
                snapshotter_shader::meta(),
            )
            .unwrap_or_else(|e| panic!("Failed to load shader: {e}"));

        let pipeline = ctx.new_pipeline(
            &[BufferLayout::default()],
            &[
                VertexAttribute::new("position", VertexFormat::Float2),
                VertexAttribute::new("texcoord", VertexFormat::Float2),
            ],
            shader,
            PipelineParams::default(),
        );

        #[rustfmt::skip]
        let vertices: [f32; 16] = [
             -1.0, -1.0, 0., 0.,
             1.0, -1.0, 1., 0. ,
             1.0,  1.0, 1., 1. ,
            -1.0,  1.0, 0., 1. ,
        ];
        let vertex_buffer = ctx.new_buffer(
            BufferType::VertexBuffer,
            BufferUsage::Immutable,
            BufferSource::slice(&vertices),
        );

        let indices: [u16; 6] = [0, 1, 2, 0, 2, 3];
        let index_buffer = ctx.new_buffer(
            BufferType::IndexBuffer,
            BufferUsage::Immutable,
            BufferSource::slice(&indices),
        );

        let bindings = Bindings {
            vertex_buffers: vec![vertex_buffer],
            index_buffer,
            images: vec![ctx.new_texture_from_rgba8(1, 1, &[0, 0, 0, 0])],
        };

        MagicSnapshotter {
            pipeline,
            bindings,
            pass: None,
            screen_texture: None,
        }
    }

    fn snapshot(&mut self, ctx: &mut dyn RenderingBackend, camera_render_pass: Option<RenderPass>) {
        if let Some(camera_render_pass) = camera_render_pass {
            let texture = ctx.render_pass_texture(camera_render_pass);
            if self.pass.is_none() {
                let miniquad::TextureParams {
                    width,
                    height,
                    format,
                    ..
                } = ctx.texture_params(texture);
                let color_img = ctx.new_render_texture(TextureParams {
                    width,
                    height,
                    format,
                    ..Default::default()
                });

                self.pass = Some(ctx.new_render_pass(color_img, None));
                self.screen_texture = Some(color_img);
            }

            if self.bindings.images.is_empty() {
                self.bindings.images.push(texture);
            } else {
                self.bindings.images[0] = texture;
            }
            ctx.begin_pass(
                Some(self.pass.unwrap()),
                PassAction::clear_color(1.0, 0.0, 1.0, 1.),
            );
            ctx.apply_pipeline(&self.pipeline);
            ctx.apply_bindings(&self.bindings);
            ctx.draw(0, 6, 1);
            ctx.end_render_pass();
        } else {
            let (screen_width, screen_height) = miniquad::window::screen_size();
            if self.screen_texture.is_none()
                || self
                    .screen_texture
                    .map(|t| {
                        let (w, h) = ctx.texture_size(t);
                        w != screen_width as _ || h != screen_height as _
                    })
                    .unwrap_or(false)
            {
                self.screen_texture = Some(ctx.new_render_texture(TextureParams {
                    width: screen_width as _,
                    height: screen_height as _,
                    ..Default::default()
                }));
            }

            let texture = self.screen_texture.unwrap();
            Texture2D::unmanaged(texture).grab_screen();
        }
    }
}

struct GlState {
    texture: Option<miniquad::TextureId>,
    draw_mode: DrawMode,
    clip: Option<(i32, i32, i32, i32)>,
    viewport: Option<(i32, i32, i32, i32)>,
    model_stack: Vec<glam::Mat4>,
    pipeline: Option<GlPipeline>,
    depth_test_enable: bool,

    break_batching: bool,
    snapshotter: MagicSnapshotter,

    render_pass: Option<RenderPass>,
    capture: bool,
}

impl GlState {
    fn model(&self) -> glam::Mat4 {
        *self.model_stack.last().unwrap()
    }
}

#[derive(Clone, Debug)]
struct Uniform {
    name: String,
    uniform_type: UniformType,
    byte_offset: usize,
    byte_size: usize,
}

struct PipelineExt {
    pipeline: miniquad::Pipeline,
    shader: ShaderId,
    wants_screen_texture: bool,
    uniforms: Vec<Uniform>,
    uniforms_data: Vec<u8>,
    texture_names: Vec<String>,
    texture_bindings: Vec<Option<MaterialTexture>>,
    /// How many textures one draw call may sample; see
    /// [`QuadGl::set_texture_slots`].
    texture_slots: usize,
}

impl PipelineExt {
    /// Returns whether the stored value changed.
    fn set_uniform<T>(&mut self, name: &str, uniform: T) -> bool {
        Self::write_uniform(&self.uniforms, &mut self.uniforms_data, name, uniform)
    }

    fn write_uniform<T>(uniforms: &[Uniform], data: &mut [u8], name: &str, uniform: T) -> bool {
        let uniform_meta = uniforms.iter().find(
            |Uniform {
                 name: uniform_name, ..
             }| uniform_name == name,
        );
        if uniform_meta.is_none() {
            warn!("Trying to set non-existing uniform: {}", name);
            return false;
        }
        let uniform_meta = uniform_meta.unwrap();
        let uniform_format = uniform_meta.uniform_type;
        let uniform_byte_size = uniform_format.size();
        let uniform_byte_offset = uniform_meta.byte_offset;

        if size_of::<T>() != uniform_byte_size {
            warn!(
                "Trying to set uniform {} sized {} bytes value of {} bytes",
                name,
                uniform_byte_size,
                size_of::<T>()
            );
            return false;
        }
        if uniform_byte_size != uniform_meta.byte_size {
            warn!("set_uniform do not support uniform arrays");
            return false;
        }
        let mut changed = false;
        macro_rules! transmute_uniform {
            ($uniform_size:expr_2021, $byte_offset:expr_2021, $n:expr_2021) => {
                if $uniform_size == $n {
                    let bytes: [u8; $n] = unsafe { std::mem::transmute_copy(&uniform) };
                    let slot = &mut data[$byte_offset..$byte_offset + $n];
                    if slot != bytes {
                        slot.copy_from_slice(&bytes);
                        changed = true;
                    }
                }
            };
        }
        transmute_uniform!(uniform_byte_size, uniform_byte_offset, 4);
        transmute_uniform!(uniform_byte_size, uniform_byte_offset, 8);
        transmute_uniform!(uniform_byte_size, uniform_byte_offset, 12);
        transmute_uniform!(uniform_byte_size, uniform_byte_offset, 16);
        transmute_uniform!(uniform_byte_size, uniform_byte_offset, 64);
        changed
    }

    /// Returns whether the stored value changed.
    fn set_uniform_array<T: ToBytes>(&mut self, name: &str, uniform: &[T]) -> bool {
        let uniform_meta = self.uniforms.iter().find(
            |Uniform {
                 name: uniform_name, ..
             }| uniform_name == name,
        );
        if uniform_meta.is_none() {
            warn!("Trying to set non-existing uniform: {}", name);
            return false;
        }
        let uniform_meta = uniform_meta.unwrap();
        let uniform_byte_size = uniform_meta.byte_size;
        let uniform_byte_offset = uniform_meta.byte_offset;

        let data = uniform.to_bytes();
        if data.len() != uniform_byte_size {
            warn!(
                "Trying to set uniform {} sized {} bytes value of {} bytes",
                name,
                uniform_byte_size,
                size_of::<T>()
            );
            return false;
        }
        let slot = &mut self.uniforms_data[uniform_byte_offset..uniform_byte_offset + uniform_byte_size];
        if *slot == data[..uniform_byte_size] {
            return false;
        }
        slot.copy_from_slice(&data[..uniform_byte_size]);
        true
    }
}

struct PipelinesStorage {
    pipelines: Vec<Option<PipelineExt>>,
    first_hole: usize,
    removed: Vec<GlPipeline>,
}

impl PipelinesStorage {
    const TRIANGLES_PIPELINE: GlPipeline = GlPipeline(0);
    const LINES_PIPELINE: GlPipeline = GlPipeline(1);
    const TRIANGLES_DEPTH_PIPELINE: GlPipeline = GlPipeline(2);
    const LINES_DEPTH_PIPELINE: GlPipeline = GlPipeline(3);

    fn new(ctx: &mut dyn RenderingBackend) -> PipelinesStorage {
        let shader = ctx
            .new_shader(
                match ctx.info().backend {
                    Backend::OpenGl => ShaderSource::Glsl {
                        vertex: shader::VERTEX,
                        fragment: shader::FRAGMENT,
                    },
                    Backend::Metal => ShaderSource::Msl {
                        program: shader::METAL,
                    },
                },
                shader::meta(),
            )
            .unwrap_or_else(|e| panic!("Failed to load shader: {e}"));

        let params = PipelineParams {
            color_blend: Some(BlendState::new(
                Equation::Add,
                BlendFactor::Value(BlendValue::SourceAlpha),
                BlendFactor::OneMinusValue(BlendValue::SourceAlpha),
            )),
            // "Over" for alpha too, so a window cleared opaque stays opaque
            // under translucent draws.
            alpha_blend: Some(BlendState::new(
                Equation::Add,
                BlendFactor::One,
                BlendFactor::OneMinusValue(BlendValue::SourceAlpha),
            )),
            ..Default::default()
        };

        let mut storage = PipelinesStorage {
            pipelines: Default::default(),
            first_hole: 0,
            removed: Vec::new(),
        };

        let triangles_pipeline = storage.make_pipeline(
            ctx,
            shader,
            PipelineParams {
                primitive_type: PrimitiveType::Triangles,
                ..params
            },
            false,
            vec![],
            vec![],
        );
        assert_eq!(triangles_pipeline, Self::TRIANGLES_PIPELINE);

        let lines_pipeline = storage.make_pipeline(
            ctx,
            shader,
            PipelineParams {
                primitive_type: PrimitiveType::Lines,
                ..params
            },
            false,
            vec![],
            vec![],
        );
        assert_eq!(lines_pipeline, Self::LINES_PIPELINE);

        let triangles_depth_pipeline = storage.make_pipeline(
            ctx,
            shader,
            PipelineParams {
                depth_write: true,
                depth_test: Comparison::LessOrEqual,
                primitive_type: PrimitiveType::Triangles,
                ..params
            },
            false,
            vec![],
            vec![],
        );
        assert_eq!(triangles_depth_pipeline, Self::TRIANGLES_DEPTH_PIPELINE);

        let lines_depth_pipeline = storage.make_pipeline(
            ctx,
            shader,
            PipelineParams {
                depth_write: true,
                depth_test: Comparison::LessOrEqual,
                primitive_type: PrimitiveType::Lines,
                ..params
            },
            false,
            vec![],
            vec![],
        );
        assert_eq!(lines_depth_pipeline, Self::LINES_DEPTH_PIPELINE);

        storage
    }

    fn make_pipeline(
        &mut self,
        ctx: &mut dyn RenderingBackend,
        shader: ShaderId,
        params: PipelineParams,
        wants_screen_texture: bool,
        mut uniforms: Vec<UniformDesc>,
        textures: Vec<String>,
    ) -> GlPipeline {
        let pipeline = ctx.new_pipeline(
            &[BufferLayout::default()],
            &[
                VertexAttribute::new("position", VertexFormat::Float3),
                VertexAttribute::new("texcoord", VertexFormat::Float2),
                VertexAttribute::new("color0", VertexFormat::Byte4),
                VertexAttribute::new("normal", VertexFormat::Float4),
            ],
            shader,
            params,
        );

        while self
            .pipelines
            .get(self.first_hole)
            .is_some_and(|it| it.is_some())
        {
            self.first_hole += 1;
        }
        if self.first_hole == self.pipelines.len() {
            self.pipelines.push(None);
        }
        let id = self.first_hole;

        let mut max_offset = 0;

        for (name, kind) in shader::uniforms().into_iter().rev() {
            uniforms.insert(0, UniformDesc::new(name, kind));
        }

        let uniforms = uniforms
            .iter()
            .scan(0, |offset, uniform| {
                let byte_size = uniform.uniform_type.size() * uniform.array_count;
                let uniform = Uniform {
                    name: uniform.name.clone(),
                    uniform_type: uniform.uniform_type,
                    byte_size,
                    byte_offset: *offset,
                };
                *offset += byte_size;
                max_offset = *offset;

                Some(uniform)
            })
            .collect();

        self.pipelines[id] = Some(PipelineExt {
            pipeline,
            shader,
            wants_screen_texture,
            uniforms,
            uniforms_data: vec![0; max_offset],
            texture_bindings: vec![None; textures.len()],
            texture_names: textures,
            texture_slots: 1,
        });

        GlPipeline(id)
    }

    const fn get(&self, draw_mode: DrawMode, depth_enabled: bool) -> GlPipeline {
        match (draw_mode, depth_enabled) {
            (DrawMode::Triangles, false) => Self::TRIANGLES_PIPELINE,
            (DrawMode::Triangles, true) => Self::TRIANGLES_DEPTH_PIPELINE,
            (DrawMode::Lines, false) => Self::LINES_PIPELINE,
            (DrawMode::Lines, true) => Self::LINES_DEPTH_PIPELINE,
        }
    }

    fn get_quad_pipeline_mut(&mut self, pip: GlPipeline) -> &mut PipelineExt {
        self.pipelines[pip.0].as_mut().unwrap()
    }

    fn delete_pipeline(&mut self, pip: GlPipeline) {
        self.removed.push(pip);
    }

    fn garbage_collect(&mut self, ctx: &mut dyn RenderingBackend) {
        for pip in self.removed.drain(..) {
            if let Some(pipeline) = self.pipelines[pip.0].take() {
                ctx.delete_pipeline(pipeline.pipeline);
                ctx.delete_shader(pipeline.shader);
                self.first_hole = self.first_hole.min(pip.0);
            }
        }
    }
}

/// Work the batcher handed to the GPU driver, counted as it flushes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DrawCounters {
    /// Draw calls issued.
    pub draw_calls: u32,
    /// Vertices uploaded.
    pub vertices: u32,
    /// Indices uploaded.
    pub indices: u32,
    /// Render passes begun (the screen or an offscreen target).
    pub passes: u32,
}

struct GroupBuffers {
    vertex_buffer: BufferId,
    vertex_capacity: usize,
    index_buffer: BufferId,
    index_capacity: usize,
}

pub struct QuadGl {
    pipelines: PipelinesStorage,

    draw_calls: Vec<DrawCall>,
    draw_calls_count: usize,
    /// Vertex and index buffers shared by the draw calls of one flush, one
    /// pair per run of draw calls that fits a 16-bit index range.
    group_buffers: Vec<GroupBuffers>,
    /// Indices of the current run, rebased onto its first vertex.
    group_indices: Vec<u16>,
    /// The uniforms most recently sent, to skip identical ones.
    last_uniforms: Vec<u8>,
    images: Vec<miniquad::TextureId>,
    counters: DrawCounters,
    state: GlState,
    /// Used in place of the built-in triangle pipeline while set.
    default_pipeline: Option<GlPipeline>,
    start_time: f64,

    pub(crate) white_texture: miniquad::TextureId,
    max_vertices: usize,
    max_indices: usize,

    batch_vertex_buffer: Vec<Vertex>,
    batch_index_buffer: Vec<u16>,
}

impl QuadGl {
    pub fn new(
        ctx: &mut dyn miniquad::RenderingBackend,
        max_vertices: usize,
        max_indices: usize,
    ) -> QuadGl {
        let white_texture = ctx.new_texture_from_rgba8(1, 1, &[255, 255, 255, 255]);

        QuadGl {
            pipelines: PipelinesStorage::new(ctx),
            state: GlState {
                clip: None,
                viewport: None,
                texture: None,
                model_stack: vec![glam::Mat4::IDENTITY],
                draw_mode: DrawMode::Triangles,
                pipeline: None,
                break_batching: false,
                depth_test_enable: false,
                snapshotter: MagicSnapshotter::new(ctx),
                render_pass: None,
                capture: false,
            },
            draw_calls: Vec::with_capacity(200),
            draw_calls_count: 0,
            group_buffers: Vec::new(),
            group_indices: Vec::new(),
            last_uniforms: Vec::new(),
            images: Vec::new(),
            counters: DrawCounters::default(),
            default_pipeline: None,
            start_time: miniquad::date::now(),

            white_texture,
            batch_vertex_buffer: Vec::with_capacity(max_vertices),
            batch_index_buffer: Vec::with_capacity(max_indices),
            max_vertices,
            max_indices,
        }
    }

    pub fn make_pipeline(
        &mut self,
        ctx: &mut dyn miniquad::RenderingBackend,
        shader: miniquad::ShaderSource,
        params: PipelineParams,
        uniforms: Vec<UniformDesc>,
        textures: Vec<String>,
    ) -> Result<GlPipeline, Error> {
        let mut shader_meta: ShaderMeta = shader::meta();

        for uniform in &uniforms {
            shader_meta.uniforms.uniforms.push(uniform.clone());
        }

        for texture in &textures {
            if texture == "Texture" {
                panic!(
                    "you can't use name `Texture` for your texture. This name is reserved for the texture that will be drawn with that material"
                );
            }
            if texture == "_ScreenTexture" {
                panic!(
                    "you can't use name `_ScreenTexture` for your texture in shaders. This name is reserved for screen texture"
                );
            }
            shader_meta.images.push(texture.clone());
        }

        let source = match shader {
            ShaderSource::Glsl { fragment, .. } => fragment,
            ShaderSource::Msl { program } => program,
        };
        let wants_screen_texture = source.contains("_ScreenTexture");
        let shader = ctx.new_shader(shader, shader_meta)?;
        Ok(self.pipelines.make_pipeline(
            ctx,
            shader,
            params,
            wants_screen_texture,
            uniforms,
            textures,
        ))
    }

    pub(crate) fn clear(&mut self, ctx: &mut dyn miniquad::RenderingBackend, color: Color) {
        crate::retained::end_pass_if_active(ctx);
        let clear = PassAction::clear_color(color.r, color.g, color.b, color.a);

        if let Some(current_pass) = self.state.render_pass {
            ctx.begin_pass(Some(current_pass), clear);
        } else {
            ctx.begin_default_pass(clear);
        }
        ctx.end_render_pass();

        self.clear_draw_calls();
    }

    /// Reset only draw calls state
    pub fn clear_draw_calls(&mut self) {
        for dc in &mut self.draw_calls[..self.draw_calls_count] {
            dc.material_textures.clear();
        }
        self.draw_calls_count = 0;
        self.batch_index_buffer.clear();
        self.batch_vertex_buffer.clear();
    }

    /// Reset internal state to known default
    pub fn reset(&mut self) {
        self.state.clip = None;
        self.state.texture = None;
        self.state.model_stack = vec![glam::Mat4::IDENTITY];

        self.clear_draw_calls();
    }

    pub fn draw(&mut self, ctx: &mut dyn miniquad::RenderingBackend, projection: glam::Mat4) {
        // Immediate geometry must not inherit a retained render pass.
        crate::retained::end_pass_if_active(ctx);

        let white_texture = self.white_texture;
        let (screen_width, screen_height) = miniquad::window::screen_size();
        let time = (miniquad::date::now() - self.start_time) as f32;
        let time = glam::vec4(time, time.sin(), time.cos(), 0.);

        let mut current_pass: Option<Option<RenderPass>> = None;
        // State the previous draw call left, to skip repeating it. Reset
        // whenever a pass begins or the screen is snapshotted.
        let mut last_pipeline: Option<GlPipeline> = None;
        let mut last_viewport: Option<(i32, i32, i32, i32)> = None;
        let mut last_scissor: Option<(i32, i32, i32, i32)> = None;
        let mut uniforms_valid = false;

        // Upload the flush in runs of draw calls whose vertices fit one
        // 16-bit index range (usually all of them): one vertex and one index
        // upload per run instead of two per draw call, and the vertex
        // attributes stay bound across the run.
        let count = self.draw_calls_count;
        let mut first = 0;
        let mut group = 0;
        while first < count {
            let base = self.draw_calls[first].vertices_start;
            let mut end = first;
            while end < count {
                let dc = &self.draw_calls[end];
                if end > first && dc.vertices_start + dc.vertices_count - base > u16::MAX as usize + 1 {
                    break;
                }
                end += 1;
            }
            let last = &self.draw_calls[end - 1];
            let vertex_end = last.vertices_start + last.vertices_count;
            self.group_indices.clear();
            for dc in &mut self.draw_calls[first..end] {
                let offset = (dc.vertices_start - base) as u16;
                let source = &self.batch_index_buffer[dc.indices_start..dc.indices_start + dc.indices_count];
                dc.indices_start = self.group_indices.len();
                self.group_indices.extend(source.iter().map(|index| index + offset));
            }
            let vertices = vertex_end - base;
            let indices = self.group_indices.len();
            if group == self.group_buffers.len()
                || self.group_buffers[group].vertex_capacity < vertices
                || self.group_buffers[group].index_capacity < indices
            {
                let vertex_capacity = vertices.max(self.max_vertices).next_power_of_two().min(u16::MAX as usize + 1);
                let index_capacity = indices.max(self.max_indices).next_power_of_two();
                let buffers = GroupBuffers {
                    vertex_buffer: ctx.new_buffer(
                        BufferType::VertexBuffer,
                        BufferUsage::Stream,
                        BufferSource::empty::<Vertex>(vertex_capacity),
                    ),
                    vertex_capacity,
                    index_buffer: ctx.new_buffer(
                        BufferType::IndexBuffer,
                        BufferUsage::Stream,
                        BufferSource::empty::<u16>(index_capacity),
                    ),
                    index_capacity,
                };
                if group == self.group_buffers.len() {
                    self.group_buffers.push(buffers);
                } else {
                    let old = std::mem::replace(&mut self.group_buffers[group], buffers);
                    ctx.delete_buffer(old.vertex_buffer);
                    ctx.delete_buffer(old.index_buffer);
                }
            }
            let buffers = &self.group_buffers[group];
            ctx.buffer_update(
                buffers.vertex_buffer,
                BufferSource::slice(&self.batch_vertex_buffer[base..vertex_end]),
            );
            ctx.buffer_update(buffers.index_buffer, BufferSource::slice(&self.group_indices));
            let mut bindings = Bindings {
                vertex_buffers: vec![buffers.vertex_buffer],
                index_buffer: buffers.index_buffer,
                images: std::mem::take(&mut self.images),
            };

            for dc in &mut self.draw_calls[first..end] {
                let pipeline = self.pipelines.get_quad_pipeline_mut(dc.pipeline);

                let (width, height) = if let Some(render_pass) = dc.render_pass {
                    let render_texture = ctx.render_pass_texture(render_pass);
                    ctx.texture_size(render_texture)
                } else {
                    (screen_width as u32, screen_height as u32)
                };

                if pipeline.wants_screen_texture {
                    if current_pass.is_some() {
                        ctx.end_render_pass();
                        current_pass = None;
                    }
                    self.state.snapshotter.snapshot(ctx, dc.render_pass);
                    last_pipeline = None;
                }

                if current_pass != Some(dc.render_pass) {
                    if current_pass.is_some() {
                        ctx.end_render_pass();
                    }
                    self.counters.passes += 1;
                    if let Some(render_pass) = dc.render_pass {
                        ctx.begin_pass(Some(render_pass), PassAction::Nothing);
                    } else {
                        ctx.begin_default_pass(PassAction::Nothing);
                    }
                    current_pass = Some(dc.render_pass);
                    last_pipeline = None;
                }

                bindings.images.clear();
                bindings.images.push(dc.texture.unwrap_or(white_texture));
                bindings.images.push(self.state.snapshotter.screen_texture.unwrap_or(white_texture));
                // Slots past the first take the place of the first material
                // textures.
                let extra_slots = pipeline.texture_slots - 1;
                bindings.images.extend((1..=extra_slots).map(|slot| {
                    dc.slot_textures.get(slot).copied().flatten().unwrap_or(white_texture)
                }));
                bindings.images.extend(
                    dc.material_textures
                        .iter()
                        .skip(extra_slots)
                        .map(|texture| texture.as_ref().map_or(white_texture, |texture| texture.id)),
                );

                if last_pipeline != Some(dc.pipeline) {
                    ctx.apply_pipeline(&pipeline.pipeline);
                    last_pipeline = Some(dc.pipeline);
                    last_viewport = None;
                    last_scissor = None;
                    uniforms_valid = false;
                }
                let viewport = dc.viewport.unwrap_or((0, 0, width as i32, height as i32));
                if last_viewport != Some(viewport) {
                    ctx.apply_viewport(viewport.0, viewport.1, viewport.2, viewport.3);
                    last_viewport = Some(viewport);
                }
                let scissor = match dc.clip {
                    Some(clip) => (clip.0, height as i32 - (clip.1 + clip.3), clip.2, clip.3),
                    None => (0, 0, width as i32, height as i32),
                };
                if last_scissor != Some(scissor) {
                    ctx.apply_scissor_rect(scissor.0, scissor.1, scissor.2, scissor.3);
                    last_scissor = Some(scissor);
                }
                ctx.apply_bindings(&bindings);

                // Set built-ins on the queued snapshot, not the live material.
                let uniforms = dc.uniforms.as_mut().unwrap_or(&mut pipeline.uniforms_data);
                PipelineExt::write_uniform(&pipeline.uniforms, uniforms, "Projection", projection);
                PipelineExt::write_uniform(&pipeline.uniforms, uniforms, "Model", dc.model);
                PipelineExt::write_uniform(&pipeline.uniforms, uniforms, "_Time", time);
                if !uniforms_valid || self.last_uniforms != *uniforms {
                    ctx.apply_uniforms_from_bytes(uniforms.as_ptr(), uniforms.len());
                    self.last_uniforms.clone_from(uniforms);
                    uniforms_valid = true;
                }
                ctx.draw(dc.indices_start as i32, dc.indices_count as i32, 1);
                self.counters.draw_calls += 1;
                self.counters.vertices += dc.vertices_count as u32;
                self.counters.indices += dc.indices_count as u32;

                if dc.capture {
                    telemetry::track_drawcall(&pipeline.pipeline, &bindings, dc.indices_count);
                    // The capture draws on its own.
                    last_pipeline = None;
                }

                dc.vertices_count = 0;
                dc.indices_count = 0;
                dc.vertices_start = 0;
                dc.indices_start = 0;
            }
            self.images = std::mem::take(&mut bindings.images);
            first = end;
            group += 1;
        }

        if current_pass.is_some() {
            ctx.end_render_pass();
        }

        self.clear_draw_calls();
        self.pipelines.garbage_collect(ctx);
    }

    /// What the flushes since the last call submitted, resetting the count.
    pub fn take_counters(&mut self) -> DrawCounters {
        std::mem::take(&mut self.counters)
    }

    pub(crate) fn capture(&mut self, capture: bool) {
        self.state.capture = capture;
    }

    pub fn get_projection_matrix(&self) -> glam::Mat4 {
        // get_projection_matrix is a way plugins used to get macroquad's current projection
        // back in the days when projection was a part of static batcher
        // now it is not, so here we go with this hack

        crate::get_context().projection_matrix()
    }

    pub const fn get_active_render_pass(&self) -> Option<RenderPass> {
        self.state.render_pass
    }

    pub const fn is_depth_test_enabled(&self) -> bool {
        self.state.depth_test_enable
    }

    pub fn render_pass(&mut self, render_pass: Option<RenderPass>) {
        self.state.render_pass = render_pass;
    }

    pub fn depth_test(&mut self, enable: bool) {
        self.state.depth_test_enable = enable;
    }

    pub fn texture(&mut self, texture: Option<&Texture2D>) {
        let ctx = crate::get_context();
        self.state.texture = texture.map(|t| ctx.raw_miniquad_id(&t.texture));
    }

    pub fn get_scissor(&mut self) -> Option<(i32, i32, i32, i32)> {
        self.state.clip
    }

    /// Whether any immediate geometry is waiting to be submitted.
    pub(crate) fn has_pending_draw_calls(&self) -> bool {
        self.draw_calls_count > 0
    }

    pub fn scissor(&mut self, clip: Option<(i32, i32, i32, i32)>) {
        self.state.clip = clip;
    }

    pub fn viewport(&mut self, viewport: Option<(i32, i32, i32, i32)>) {
        self.state.viewport = viewport;
    }

    pub fn get_viewport(&self) -> (i32, i32, i32, i32) {
        self.state.viewport.unwrap_or((
            0,
            0,
            crate::window::screen_width() as _,
            crate::window::screen_height() as _,
        ))
    }

    /// The raw viewport override, if one was set.
    ///
    /// Unlike Self::get_viewport, this does not substitute the screen size,
    /// so callers can save and restore the exact state.
    pub fn get_viewport_raw(&self) -> Option<(i32, i32, i32, i32)> {
        self.state.viewport
    }

    pub fn push_model_matrix(&mut self, matrix: glam::Mat4) {
        self.state.model_stack.push(self.state.model() * matrix);
    }

    pub fn pop_model_matrix(&mut self) {
        if self.state.model_stack.len() > 1 {
            self.state.model_stack.pop();
        }
    }

    pub fn pipeline(&mut self, pipeline: Option<GlPipeline>) {
        // No forced split: `geometry` already starts a new draw call when the
        // pipeline differs from the last one, and uniform or texture changes
        // split on their own. Switching away and back to the same material
        // (a material scope around each draw) then keeps one batch.
        self.state.pipeline = pipeline;
    }

    /// The material pipeline currently selected, if any.
    pub fn get_pipeline(&self) -> Option<GlPipeline> {
        self.state.pipeline
    }

    /// Draw with `pipeline` wherever the built-in triangle pipeline would be
    /// used (no material selected, no depth test), or go back to the
    /// built-in one with `None`. Affine model matrices are still baked into
    /// the vertices, so `pipeline`'s vertex shader must transform `position`
    /// by `Model` and `Projection` as the built-in one does.
    pub fn set_default_pipeline(&mut self, pipeline: Option<GlPipeline>) {
        self.default_pipeline = pipeline;
    }

    /// The pipeline set with [`Self::set_default_pipeline`].
    pub fn default_pipeline(&self) -> Option<GlPipeline> {
        self.default_pipeline
    }

    /// Let one draw call with `pipeline` sample up to `slots` textures, so
    /// geometry with different textures still batches. Slot 0 is bound to
    /// `Texture`; slots 1 and up to the pipeline's first `slots - 1`
    /// material textures, which the batcher then owns. Each vertex gets its
    /// slot added to `normal.w`: keep `normal.w` a multiple of 16 in
    /// geometry drawn with such a pipeline, and read the slot in the shader
    /// as `mod(normal.w, 16.0)`. `slots` is clamped to 1..=16 and to the
    /// material textures there are.
    pub fn set_texture_slots(&mut self, pipeline: GlPipeline, slots: usize) {
        let pipeline = self.pipelines.get_quad_pipeline_mut(pipeline);
        pipeline.texture_slots = slots.clamp(1, 16).min(pipeline.texture_names.len() + 1);
    }

    pub fn draw_mode(&mut self, mode: DrawMode) {
        self.state.draw_mode = mode;
    }

    /// The current primitive draw mode.
    pub fn get_draw_mode(&self) -> DrawMode {
        self.state.draw_mode
    }

    pub fn geometry(&mut self, vertices: &[Vertex], indices: &[u16]) {
        self.geometry_with(vertices, indices, |vertex| *vertex);
    }

    /// Like [`Self::geometry`], passing each vertex through `map` on its way
    /// into the batch: moving or fading cached geometry this way costs no
    /// copy of its own.
    pub fn geometry_with(&mut self, vertices: &[Vertex], indices: &[u16], map: impl Fn(&Vertex) -> Vertex) {
        if vertices.len() >= self.max_vertices || indices.len() >= self.max_indices {
            warn!("geometry() exceeded max drawcall size, clamping");
        }

        let vertices = &vertices[0..self.max_vertices.min(vertices.len())];
        let indices = &indices[0..self.max_indices.min(indices.len())];

        let pip = self.state.pipeline.unwrap_or(
            match (self.default_pipeline, self.state.draw_mode, self.state.depth_test_enable) {
                (Some(pipeline), DrawMode::Triangles, false) => pipeline,
                _ => self.pipelines.get(self.state.draw_mode, self.state.depth_test_enable),
            },
        );
        let slots = self.pipelines.get_quad_pipeline_mut(pip).texture_slots;
        let texture = self.state.texture;

        // With the built-in pipelines an affine model matrix is baked into the
        // vertex positions, so geometry under different transforms (animated
        // or nested UI) still shares one draw call. Custom materials may read
        // the `Model` uniform themselves, and perspective matrices need the
        // GPU's per-fragment perspective, so those keep the matrix.
        let model = self.state.model();
        let bake = self.state.pipeline.is_none()
            && model != glam::Mat4::IDENTITY
            && model.row(3) == glam::Vec4::W;
        let model = if bake { glam::Mat4::IDENTITY } else { model };

        let previous_dc_ix = if self.draw_calls_count == 0 {
            None
        } else {
            Some(self.draw_calls_count - 1)
        };
        let previous_dc = previous_dc_ix.and_then(|ix| self.draw_calls.get(ix));

        if previous_dc.is_none_or(|draw_call| {
            (if slots > 1 {
                draw_call.pipeline != pip
                    || (!draw_call.slot_textures.contains(&texture) && draw_call.slot_textures.len() >= slots)
            } else {
                draw_call.texture != texture
            })
                || draw_call.clip != self.state.clip
                || draw_call.viewport != self.state.viewport
                || draw_call.model != model
                || draw_call.pipeline != pip
                || draw_call.render_pass != self.state.render_pass
                || draw_call.draw_mode != self.state.draw_mode
                || draw_call.vertices_count >= self.max_vertices - vertices.len()
                || draw_call.indices_count >= self.max_indices - indices.len()
                || draw_call.capture != self.state.capture
                || self.state.break_batching
        }) {
            if self.draw_calls_count >= self.draw_calls.len() {
                self.draw_calls.push(DrawCall::new(
                    self.state.texture,
                    model,
                    self.state.draw_mode,
                    pip,
                    self.state.render_pass,
                ));
            }
            let dc = &mut self.draw_calls[self.draw_calls_count];
            if self.state.pipeline.is_some() {
                let pipeline = self.pipelines.get_quad_pipeline_mut(pip);
                dc.uniforms
                    .get_or_insert_with(Vec::new)
                    .clone_from(&pipeline.uniforms_data);
                dc.material_textures.clone_from(&pipeline.texture_bindings);
            } else {
                dc.uniforms = None;
            }
            dc.texture = texture;
            dc.slot_textures.clear();
            dc.slot_textures.push(texture);
            dc.vertices_count = 0;
            dc.indices_count = 0;
            dc.clip = self.state.clip;
            dc.viewport = self.state.viewport;
            dc.model = model;
            dc.pipeline = pip;
            dc.render_pass = self.state.render_pass;
            dc.capture = self.state.capture;
            dc.indices_start = self.batch_index_buffer.len();
            dc.vertices_start = self.batch_vertex_buffer.len();

            self.draw_calls_count += 1;
            self.state.break_batching = false;
        };
        let dc = &mut self.draw_calls[self.draw_calls_count - 1];

        let slot = if slots > 1 {
            match dc.slot_textures.iter().position(|slot| *slot == texture) {
                Some(slot) => slot,
                None => {
                    dc.slot_textures.push(texture);
                    dc.slot_textures.len() - 1
                }
            }
        } else {
            0
        };
        let start = self.batch_vertex_buffer.len();
        if bake {
            let matrix = self.state.model();
            self.batch_vertex_buffer.extend(vertices.iter().map(|vertex| {
                let vertex = map(vertex);
                Vertex {
                    position: matrix.transform_point3(vertex.position),
                    ..vertex
                }
            }));
        } else {
            self.batch_vertex_buffer.extend(vertices.iter().map(map));
        }
        if slot > 0 {
            for vertex in &mut self.batch_vertex_buffer[start..] {
                vertex.normal.w += slot as f32;
            }
        }
        self.batch_index_buffer
            .extend(indices.iter().map(|x| *x + dc.vertices_count as u16));

        dc.vertices_count += vertices.len();
        dc.indices_count += indices.len();
    }

    pub fn delete_pipeline(&mut self, pipeline: GlPipeline) {
        // A dropped material should stop affecting new draws, but its queued
        // draws still need both the pipeline and its shader.
        if self.state.pipeline == Some(pipeline) {
            self.pipeline(None);
        }
        self.pipelines.delete_pipeline(pipeline);
    }

    pub fn set_uniform<T>(&mut self, pipeline: GlPipeline, name: &str, uniform: T) {
        // Rewriting the same value (a clip scope re-applying its uniforms for
        // every draw, say) keeps the batch: queued geometry already holds it.
        if self
            .pipelines
            .get_quad_pipeline_mut(pipeline)
            .set_uniform(name, uniform)
        {
            self.state.break_batching = true;
        }
    }
    pub fn set_uniform_array<T: ToBytes>(
        &mut self,
        pipeline: GlPipeline,
        name: &str,
        uniform: &[T],
    ) {
        if self
            .pipelines
            .get_quad_pipeline_mut(pipeline)
            .set_uniform_array(name, uniform)
        {
            self.state.break_batching = true;
        }
    }

    pub fn set_texture(&mut self, pipeline: GlPipeline, name: &str, texture: Texture2D) {
        let id = texture.raw_miniquad_id();
        self.set_texture_with_id(pipeline, name, texture, id);
    }

    pub(crate) fn set_texture_with_id(
        &mut self,
        pipeline: GlPipeline,
        name: &str,
        texture: Texture2D,
        id: MiniquadTexture,
    ) {
        let pipeline = self.pipelines.get_quad_pipeline_mut(pipeline);
        let texture = MaterialTexture {
            id,
            _owner: texture,
        };
        let mut found = false;
        let mut changed = false;
        for (slot_name, slot) in pipeline
            .texture_names
            .iter()
            .zip(&mut pipeline.texture_bindings)
        {
            if slot_name == name {
                changed |= slot.as_ref().is_none_or(|bound| bound.id != texture.id);
                *slot = Some(texture.clone());
                found = true;
            }
        }
        if !found {
            warn!("unknown material texture '{name}'");
            return;
        }
        // Split only when the binding changed. Previously queued geometry
        // keeps its own bindings and can still be submitted at the normal
        // flush point. The pipeline may be inactive now and selected again
        // before the next draw, which then must not join a batch that holds
        // the old binding.
        self.state.break_batching |= changed;
    }

    pub(crate) fn update_drawcall_capacity(
        &mut self,
        ctx: &mut dyn miniquad::RenderingBackend,
        max_vertices: usize,
        max_indices: usize,
    ) {
        self.max_vertices = max_vertices;
        self.max_indices = max_indices;
        self.clear_draw_calls();

        for draw_call in &mut self.draw_calls {
            draw_call.indices_start = 0;
            draw_call.vertices_start = 0;
        }
        // Shared buffers grow on demand; drop them so they are sized anew.
        for buffers in self.group_buffers.drain(..) {
            ctx.delete_buffer(buffers.vertex_buffer);
            ctx.delete_buffer(buffers.index_buffer);
        }
    }
}

mod shader {
    use miniquad::{ShaderMeta, UniformBlockLayout, UniformDesc, UniformType};

    pub const VERTEX: &str = r#"#version 100
    attribute vec3 position;
    attribute vec2 texcoord;
    attribute vec4 color0;
    attribute vec4 normal;

    varying lowp vec2 uv;
    varying lowp vec4 color;

    uniform mat4 Model;
    uniform mat4 Projection;

    void main() {
        gl_Position = Projection * Model * vec4(position, 1);
        color = color0 / 255.0;
        uv = texcoord;
    }"#;

    pub const FRAGMENT: &str = r#"#version 100
    varying lowp vec4 color;
    varying lowp vec2 uv;

    uniform sampler2D Texture;

    void main() {
        gl_FragColor = color * texture2D(Texture, uv) ;
    }"#;

    pub const METAL: &str = r#"
#include <metal_stdlib>
    using namespace metal;

    struct Uniforms
    {
        float4x4 Model;
        float4x4 Projection;
    };

    struct Vertex
    {
        float3 position    [[attribute(0)]];
        float2 texcoord    [[attribute(1)]];
        float4 color0      [[attribute(2)]];
    };

    struct RasterizerData
    {
        float4 position [[position]];
        float4 color [[user(locn0)]];
        float2 uv [[user(locn1)]];
    };

    vertex RasterizerData vertexShader(Vertex v [[stage_in]], constant Uniforms& uniforms [[buffer(0)]])
    {
        RasterizerData out;

        out.position = uniforms.Model * uniforms.Projection * float4(v.position, 1);
        out.color = v.color0 / 255.0;
        out.uv = v.texcoord;

        return out;
    }

    fragment float4 fragmentShader(RasterizerData in [[stage_in]], texture2d<float> tex [[texture(0)]], sampler texSmplr [[sampler(0)]])
    {
        return in.color * tex.sample(texSmplr, in.uv);
    }
    "#;
    pub fn uniforms() -> Vec<(&'static str, UniformType)> {
        vec![
            ("Projection", UniformType::Mat4),
            ("Model", UniformType::Mat4),
            ("_Time", UniformType::Float4),
        ]
    }

    pub fn meta() -> ShaderMeta {
        ShaderMeta {
            images: vec!["Texture".to_string(), "_ScreenTexture".to_string()],
            uniforms: UniformBlockLayout {
                uniforms: uniforms()
                    .into_iter()
                    .map(|(name, kind)| UniformDesc::new(name, kind))
                    .collect(),
            },
        }
    }
}
